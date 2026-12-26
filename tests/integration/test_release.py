import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from playwright.sync_api import sync_playwright

from workbench.cli import main
from workbench.shared.audit import verify_run
from workbench.shared.schemas import Dossier

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "evals/fixtures/egfr_run.json"


def test_mcp_stdio_transport(tmp_path):
    async def exercise():
        parameters = StdioServerParameters(
            command=sys.executable,
            args=["-m", "workbench.mcp_server.server", "--input", str(FIXTURE), "--runs", str(tmp_path)],
        )
        async with asyncio.timeout(20), stdio_client(parameters) as (read, write), ClientSession(read, write) as client:
            await client.initialize()
            assert len((await client.list_tools()).tools) == 7
            rejected = await client.call_tool("validate_and_canonicalize_smiles", {"smiles": "C1CC"})
            assert not rejected.isError
            assert rejected.structuredContent == {"status": "REJECTED", "rejection_reasons": ["INVALID_SMILES"]}

    asyncio.run(exercise())


def test_cpu_docking_and_compose_browser(tmp_path):
    runs = tmp_path / "runs"
    offline = runs / "offline"
    actual = runs / "vina"
    assert main(["run", "--input", str(FIXTURE), "--out", str(offline)]) == 0
    request = json.loads(FIXTURE.read_bytes())
    request["cpu"]["docking_mode"] = "vina"
    request["candidates"] = request["candidates"][:1]
    file = tmp_path / "vina.json"
    file.write_text(json.dumps(request))
    # Copy the reviewed input bundle into the same workspace as the altered request.
    import shutil

    shutil.copytree(FIXTURE.parent / "egfr", tmp_path / "egfr")
    assert main(["run", "--input", str(file), "--out", str(actual)]) == 0
    manifest = verify_run(actual)
    assert manifest.provider_versions["vina"]
    dossier = Dossier.model_validate_json((actual / "dossier.json").read_bytes())
    pose = dossier.candidate_outcomes[0].evidence["docking"]
    assert pose.status == "OK"
    assert dossier.ranked_ids == ["erlotinib"]
    assert pose.payload["score_kcal_mol"] < 0

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    origin = f"http://127.0.0.1:{port}"
    env = {**os.environ, "WORKBENCH_PORT": str(port), "WORKBENCH_RUNS_DIR": str(runs)}
    compose = ["docker", "compose", "-p", f"workbench-test-{uuid4().hex[:10]}"]

    def docker(*args):
        return subprocess.run([*compose, *args], env=env, cwd=ROOT, check=True, timeout=180)

    try:
        docker("up", "-d")
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            try:
                if httpx.get(origin + "/health", timeout=1).is_success:
                    break
            except httpx.TransportError:
                pass
            time.sleep(0.2)
        else:
            docker("logs")
            raise AssertionError("Compose viewer did not become ready")

        with sync_playwright() as engine:
            browser = engine.chromium.launch(args=["--enable-unsafe-swiftshader"])
            page = browser.new_page()
            unexpected = []

            def route(request):
                if urlsplit(request.request.url).netloc == urlsplit(origin).netloc:
                    request.continue_()
                else:
                    unexpected.append(request.request.url)
                    request.abort()

            page.route("**/*", route)
            page.goto(origin + "/runs/offline")
            page.locator('[data-format="cif"][data-loaded="true"] canvas').wait_for(timeout=20000)
            page.locator('[data-format="pdb"][data-loaded="true"] canvas').wait_for(timeout=10000)
            assert "pose-4.sdf" not in page.content()
            assert page.get_by_text("bond_lengths", exact=False).is_visible()
            page.goto(origin + "/runs/vina")
            page.locator('[data-format="pdb"][data-loaded="true"] canvas').wait_for(timeout=10000)
            assert not unexpected
    finally:
        docker("down", "--remove-orphans")
