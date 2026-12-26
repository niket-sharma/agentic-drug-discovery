import asyncio
import fcntl
import os
import re
import shutil
import signal
import warnings
from pathlib import Path
from time import monotonic
from typing import IO, Literal
from uuid import uuid4

from pydantic import Field

from workbench.folding_jobs.adapters import (
    FoldingJob,
    WorkerConfig,
    collect,
    paths_for,
    prepare,
)
from workbench.protein_folding.confidence_qc import check_confidence
from workbench.shared.audit import digest_file, json_bytes
from workbench.shared.schemas import Contract, Sha256

JobStatus = Literal[
    "QUEUED", "RUNNING", "SUCCEEDED", "REJECTED", "FAILED", "CANCELLED", "TIMED_OUT"
]


class JobState(Contract):
    id: str
    status: JobStatus
    provider: str
    version: str
    weights_sha256: Sha256
    input_sha256: Sha256
    elapsed_seconds: float | None = None
    peak_device_memory_mib: int | None = None
    artifact_sha256: Sha256 | None = None
    result_sha256: Sha256 | None = None
    reasons: list[str] = Field(default_factory=list)


async def memory_used() -> int | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        process = await asyncio.create_subprocess_exec(
            "nvidia-smi",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            raw, _ = await asyncio.wait_for(process.communicate(), timeout=1.0)
        except TimeoutError:
            process.kill()
            await process.wait()
            return None
        return (
            max(int(line) for line in raw.decode().splitlines())
            if process.returncode == 0
            else None
        )
    except (OSError, ValueError):
        return None


class JobQueue:
    """Persistent results with a single scheduler process per spool directory."""

    def __init__(self, spool: Path, config: WorkerConfig):
        self.spool = spool.resolve()
        self.config = config
        self.semaphore = asyncio.Semaphore(config.max_concurrent)
        self.tasks: dict[str, asyncio.Task[None]] = {}
        self.lock: IO[bytes] | None = None

    def start(self) -> None:
        self.spool.mkdir(parents=True, exist_ok=True)
        lock = (self.spool / ".scheduler.lock").open("ab")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for provider in self.config.providers.values():
                if (
                    provider.weights_path is not None
                    and digest_file(provider.weights_path) != provider.weight_sha256
                ):
                    raise ValueError(
                        f"provider weights checksum mismatch for {provider.version}"
                    )
            for path in self.spool.glob("*/state.json"):
                state = JobState.model_validate_json(path.read_bytes())
                if state.status in {"QUEUED", "RUNNING"}:
                    self._update(state, "FAILED", reasons=["INTERRUPTED_BY_RESTART"])
        except BaseException:
            lock.close()
            raise
        self.lock = lock

    async def close(self) -> None:
        for job in list(self.tasks):
            self.cancel(job)
        await asyncio.gather(*self.tasks.values(), return_exceptions=True)
        if self.lock is not None:
            self.lock.close()
            self.lock = None

    def directory(self, identifier: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{32}", identifier):
            raise FileNotFoundError("invalid job id")
        directory = self.spool / identifier
        if directory.is_symlink():
            raise FileNotFoundError("invalid job directory")
        return directory

    def get(self, identifier: str) -> JobState:
        return JobState.model_validate_json(
            (self.directory(identifier) / "state.json").read_bytes()
        )

    def _save(self, state: JobState) -> None:
        directory = self.directory(state.id)
        temp = directory / ".state.tmp"
        temp.write_bytes(json_bytes(state))
        temp.replace(directory / "state.json")

    def _update(self, state: JobState, status: JobStatus, **fields: object) -> None:
        self._save(
            JobState.model_validate({**state.model_dump(), "status": status, **fields})
        )

    def submit(self, job: FoldingJob) -> JobState:
        if len(self.tasks) >= self.config.max_pending:
            raise RuntimeError("worker queue is full")
        config = self.config.providers.get(job.backend)
        if config is None or (
            job.backend == "af3_academic" and not self.config.allow_academic
        ):
            raise ValueError("backend is disabled")
        if job.backend == "af3_academic":
            warnings.warn("AlphaFold 3 model use is restricted to authorized non-commercial work.",
                          stacklevel=2)

        identifier = uuid4().hex
        directory = self.directory(identifier)
        directory.mkdir(mode=0o700)
        input_file = directory / "job.json"
        try:
            input_file.write_bytes(json_bytes(job))
            command = prepare(job, config, directory)
        except (OSError, ValueError):
            shutil.rmtree(directory)
            raise
        state = JobState(
            id=identifier,
            status="QUEUED",
            provider=job.backend,
            version=config.version,
            weights_sha256=config.weight_sha256,
            input_sha256=digest_file(input_file),
        )
        self._save(state)
        task = asyncio.create_task(self._execute(job, state, command))
        self.tasks[identifier] = task
        task.add_done_callback(lambda _: self.tasks.pop(identifier, None))
        return state

    def cancel(self, identifier: str) -> JobState:
        state = self.get(identifier)
        if state.status in {"QUEUED", "RUNNING"}:
            task = self.tasks.get(identifier)
            if task is not None:
                task.cancel()
            self._update(state, "CANCELLED")
            state = self.get(identifier)
        return state

    async def _execute(
        self, job: FoldingJob, state: JobState, command: list[str]
    ) -> None:
        directory = self.directory(state.id)
        config = self.config.providers[job.backend]
        process = None
        peak = None
        started = monotonic()
        try:
            async with self.semaphore:
                started = monotonic()
                self._update(state, "RUNNING")
                with (directory / "worker.log").open("wb") as log:
                    async with asyncio.timeout(config.timeout):
                        process = await asyncio.create_subprocess_exec(
                            *command,
                            cwd=directory,
                            stdout=log,
                            stderr=log,
                            start_new_session=True,
                        )
                        while process.returncode is None:
                            used = await memory_used()
                            if used is not None:
                                peak = max(used, peak or 0)
                            try:
                                await asyncio.wait_for(process.wait(), timeout=0.5)
                            except TimeoutError:
                                pass
                if process.returncode != 0:
                    raise RuntimeError("provider process failed")
                prediction = collect(job, config, paths_for(directory)[2])
                qc = check_confidence(prediction, [])
                if job.request.ligand_smiles is not None and prediction.iptm is None:
                    qc.reasons.append("IPTM_UNAVAILABLE")
                cif = directory / "prediction.cif"
                shutil.copyfile(prediction.cif, cif)
                result = prediction.model_copy(update={"cif": Path("prediction.cif")})
                (directory / "result.json").write_bytes(json_bytes(result))
                self._update(
                    state,
                    "REJECTED" if qc.reasons else "SUCCEEDED",
                    reasons=qc.reasons,
                    elapsed_seconds=monotonic() - started,
                    peak_device_memory_mib=peak,
                    artifact_sha256=digest_file(cif),
                    result_sha256=digest_file(directory / "result.json"),
                )
        except (
            TimeoutError,
            asyncio.CancelledError,
            OSError,
            ValueError,
            RuntimeError,
            KeyError,
        ) as error:
            if process is not None and process.returncode is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await process.wait()
            if isinstance(error, TimeoutError):
                status: JobStatus = "TIMED_OUT"
            elif isinstance(error, asyncio.CancelledError):
                status = "CANCELLED"
            else:
                status = "FAILED"
            self._update(
                state,
                status,
                reasons=[type(error).__name__],
                elapsed_seconds=monotonic() - started,
                peak_device_memory_mib=peak,
            )
