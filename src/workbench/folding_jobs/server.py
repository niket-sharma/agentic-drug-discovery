import argparse
import hmac
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import uvicorn
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse

from workbench.folding_jobs.adapters import FoldingJob, WorkerConfig
from workbench.folding_jobs.queue import JobQueue, JobState
from workbench.shared.audit import digest_file


def create_app(spool: Path, config: WorkerConfig) -> FastAPI:
    queue = JobQueue(spool, config)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        queue.start()
        try:
            yield
        finally:
            await queue.close()

    app = FastAPI(title="Workbench folding jobs", lifespan=lifespan)

    def authorize(authorization: str | None) -> None:
        if config.bearer_token is not None and not hmac.compare_digest(
            (authorization or "").encode(),
            ("Bearer " + config.bearer_token.get_secret_value()).encode(),
        ):
            raise HTTPException(401, "Authentication required")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/jobs", status_code=202)
    async def submit(
        job: FoldingJob, authorization: Annotated[str | None, Header()] = None
    ) -> JobState:
        authorize(authorization)
        try:
            return queue.submit(job)
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        except RuntimeError as error:
            raise HTTPException(429, str(error)) from error

    @app.get("/jobs/{identifier}")
    def get(
        identifier: str, authorization: Annotated[str | None, Header()] = None
    ) -> JobState:
        authorize(authorization)
        try:
            return queue.get(identifier)
        except FileNotFoundError as error:
            raise HTTPException(404, "Unknown job") from error

    @app.delete("/jobs/{identifier}")
    async def cancel(
        identifier: str, authorization: Annotated[str | None, Header()] = None
    ) -> JobState:
        authorize(authorization)
        try:
            return queue.cancel(identifier)
        except FileNotFoundError as error:
            raise HTTPException(404, "Unknown job") from error

    @app.get("/jobs/{identifier}/structure", response_model=None)
    def structure(
        identifier: str, authorization: Annotated[str | None, Header()] = None
    ) -> FileResponse:
        state = get(identifier, authorization)
        if state.status != "SUCCEEDED":
            raise HTTPException(404, "No accepted prediction")
        path = queue.directory(identifier) / "prediction.cif"
        if (
            path.is_symlink()
            or not path.is_file()
            or digest_file(path) != state.artifact_sha256
        ):
            raise HTTPException(409, "Prediction integrity check failed")
        return FileResponse(path, media_type="chemical/x-mmcif")

    @app.get("/jobs/{identifier}/result", response_model=None)
    def result(
        identifier: str, authorization: Annotated[str | None, Header()] = None
    ) -> FileResponse:
        state = get(identifier, authorization)
        if state.status not in {"SUCCEEDED", "REJECTED"}:
            raise HTTPException(404, "No completed prediction")
        path = queue.directory(identifier) / "result.json"
        if (
            path.is_symlink()
            or not path.is_file()
            or digest_file(path) != state.result_sha256
        ):
            raise HTTPException(409, "Prediction result integrity check failed")
        return FileResponse(path, media_type="application/json")

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--spool", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    config = WorkerConfig.model_validate_json(args.config.read_bytes())
    if (
        args.host not in {"127.0.0.1", "::1", "localhost"}
        and config.bearer_token is None
    ):
        parser.error("a bearer token is required for a non-loopback binding")
    uvicorn.run(create_app(args.spool, config), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
