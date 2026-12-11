"""
Tests for ISSUE-038 (GitHub #39): `tools/vite_render.mjs`, the dev-server half of the render loop.

The Node tool has its own suite (`cd tools && npm test`); this file pins the seam the Python
orchestrator uses in ISSUE-040 — one JSON line on stdout, the process staying alive *while stdin
stays open*, and a clean shutdown when it closes — and skips when Vite is not installed
(`cd tools && npm install`).

Projects are built from `tools/react_template` inside `tools/`, because that is the only place a
render root can resolve its plugins (see `src.codegen.render_project`).
"""

import asyncio
import json
import shutil
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).parent.parent / "tools"
SCRIPT = TOOLS_DIR / "vite_render.mjs"
TEMPLATE = TOOLS_DIR / "react_template"
NODE = shutil.which("node")
HAS_VITE = NODE is not None and (TOOLS_DIR / "node_modules" / "vite").exists() and SCRIPT.exists()

needs_vite = pytest.mark.skipif(not HAS_VITE, reason="Node.js and/or tools/node_modules/vite not installed")

APP_JSX = """export default function App() {
  return <div className="p-4">hello</div>;
}
"""

APP_BROKEN = """export default function App() {
  return <div><p>hello</div>;
}
"""


def make_project(app_source=APP_JSX, name=None):
    """A render root under `tools/`: the template shell plus a generated App."""
    root = TOOLS_DIR / ".pytest-vite-render" / (name or uuid.uuid4().hex)
    shutil.copytree(TEMPLATE, root, ignore=shutil.ignore_patterns("node_modules"))
    (root / "src" / "App.jsx").write_text(app_source, encoding="utf-8")
    return root


@pytest.fixture
def project(request):
    roots = []

    def build(app_source=APP_JSX):
        roots.append(make_project(app_source))
        return roots[-1]

    yield build
    for root in roots:
        shutil.rmtree(root, ignore_errors=True)


async def read_render(project_dir, *, timeout=90.0):
    """Start the tool and return `(payload, process)` after its first JSON line.

    stdin stays open on purpose: closing it is the tool's stop signal.
    """
    proc = await asyncio.create_subprocess_exec(
        NODE, str(SCRIPT), cwd=str(TOOLS_DIR),
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE)
    proc.stdin.write(json.dumps({"project_dir": str(project_dir)}).encode() + b"\n")
    await proc.stdin.drain()
    line = await asyncio.wait_for(proc.stdout.readline(), timeout=timeout)
    assert line, "the tool printed nothing"
    return json.loads(line), proc


async def stop(proc):
    """Close stdin, which is how the orchestrator says "done"."""
    if proc.returncode is None and proc.stdin is not None and not proc.stdin.is_closing():
        proc.stdin.close()
    try:
        await asyncio.wait_for(proc.wait(), timeout=20)
    except asyncio.TimeoutError:                          # pragma: no cover - defensive
        proc.kill()
        await proc.wait()


def http_status(url):
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            return response.status
    except urllib.error.HTTPError as exc:
        return exc.code
    except Exception:
        return 0


def run(coro):
    return asyncio.run(coro)


@needs_vite
def test_a_valid_project_returns_a_reachable_url(project):
    async def scenario():
        payload, proc = await read_render(project())
        try:
            assert payload["url"].startswith("http://127.0.0.1:")
            assert payload["modules"] >= 3, "only src/ is compiled"
            assert http_status(payload["url"]) == 200
            assert http_status(payload["url"] + "src/App.jsx") == 200
        finally:
            await stop(proc)

    run(scenario())


@needs_vite
def test_the_generated_project_needs_no_node_modules_of_its_own(project):
    """React and the JSX transform come from the toolchain, so rendering never needs `npm install`."""
    root = project()
    assert not (root / "node_modules").exists()

    async def scenario():
        payload, proc = await read_render(root)
        try:
            assert http_status(payload["url"] + "src/main.jsx") == 200
        finally:
            await stop(proc)

    run(scenario())


@needs_vite
def test_a_compile_error_is_reported_instead_of_a_url(project):
    """Vite answers `/` with 200 for a broken component, so the tool compiles every module itself."""

    async def scenario():
        payload, proc = await read_render(project(APP_BROKEN))
        await asyncio.wait_for(proc.wait(), timeout=20)
        assert "url" not in payload
        assert "src/App.jsx" in payload["error"]
        assert proc.returncode == 1

    run(scenario())


@needs_vite
def test_a_missing_project_directory_is_a_tool_error():
    async def scenario():
        payload, proc = await read_render(TOOLS_DIR / "nope-does-not-exist")
        await asyncio.wait_for(proc.wait(), timeout=20)
        assert "does not exist" in payload["error"]
        assert proc.returncode == 1

    run(scenario())


@needs_vite
def test_a_request_without_project_dir_is_a_caller_bug():
    async def scenario():
        proc = await asyncio.create_subprocess_exec(
            NODE, str(SCRIPT), cwd=str(TOOLS_DIR),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE)
        proc.stdin.write(b"{}\n")
        await proc.stdin.drain()
        payload = json.loads(await asyncio.wait_for(proc.stdout.readline(), timeout=20))
        await asyncio.wait_for(proc.wait(), timeout=20)
        assert "project_dir is required" in payload["error"]
        assert proc.returncode == 2

    run(scenario())


@needs_vite
def test_closing_stdin_releases_the_port(project):
    """`#41` runs the render per attempt; a leaked dev server would poison the next one.

    This is also the crash case: if Python dies, its end of the pipe closes and the server goes
    with it.
    """

    async def scenario():
        payload, proc = await read_render(project())
        url = payload["url"]
        assert http_status(url) == 200
        await stop(proc)
        assert proc.returncode == 0, "closing stdin is a clean stop, not a crash"

        for _ in range(25):
            if http_status(url) == 0:
                return
            await asyncio.sleep(0.1)
        pytest.fail("the dev server still answers after stdin was closed")

    run(scenario())
