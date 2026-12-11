"""
Tests for ISSUE-039 (GitHub #40): `tools/playwright_shoot.mjs`, the screenshot half of the render
loop, plus the seam with ISSUE-038 that makes it useful.

This is the only place where the two tools run together — a real Vite server, a real Chromium — and
the property the correction loop depends on is that the same project photographed twice produces
the same bytes. Skips when Node, `tools/node_modules/playwright` or the Chromium download is
missing (`cd tools && npm install && npx playwright install chromium`).
"""

import asyncio
import json
import os
import shutil
import struct
import sys
import uuid
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).parent.parent / "tools"
RENDER = TOOLS_DIR / "vite_render.mjs"
SHOOT = TOOLS_DIR / "playwright_shoot.mjs"
NODE = shutil.which("node")


def _browsers_dir() -> Path:
    override = os.environ.get("PLAYWRIGHT_BROWSERS_PATH")
    if override:
        return Path(override)
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA", "")) / "ms-playwright"
    return Path.home() / ".cache" / "ms-playwright"


HAS_PLAYWRIGHT = (
    NODE is not None
    and (TOOLS_DIR / "node_modules" / "playwright").exists()
    and _browsers_dir().exists()
)
HAS_VITE = NODE is not None and (TOOLS_DIR / "node_modules" / "vite").exists()
needs_render_loop = pytest.mark.skipif(
    not (HAS_PLAYWRIGHT and HAS_VITE),
    reason="Node + tools/node_modules/{vite,playwright} + `npx playwright install chromium` needed",
)

TEMPLATE = TOOLS_DIR / "react_template"
# A layout with real Tailwind-ish classes and a colour, so the screenshot is not a blank page.
APP_JSX = """export default function App() {
  return (
    <div style={{ width: "100vw", height: "100vh", background: "#0f172a", color: "#fff",
                  display: "flex", alignItems: "center", justifyContent: "center" }}>
      <h1 style={{ fontFamily: "system-ui", fontSize: 32 }}>mirror-ui</h1>
    </div>
  );
}
"""
APP_BROKEN = """export default function App() {
  return <div><p>hello</div>;
}
"""


def make_project(app_source=APP_JSX, name="app"):
    """A render root under `tools/` — the template shell plus the given App.

    It cannot live in `tmp_path`: a render root outside `tools/` cannot resolve its plugins, and
    the page would render unstyled instead of failing.
    """
    root = TOOLS_DIR / ".pytest-shoot" / f"{name}-{uuid.uuid4().hex[:8]}"
    shutil.copytree(TEMPLATE, root, ignore=shutil.ignore_patterns("node_modules"))
    (root / "src" / "App.jsx").write_text(app_source, encoding="utf-8")
    return root


def run(coro):
    return asyncio.run(coro)


async def spawn_tool(script, request, *, timeout=180.0):
    proc = await asyncio.create_subprocess_exec(
        NODE, str(script), cwd=str(TOOLS_DIR),
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE)
    proc.stdin.write(json.dumps(request).encode() + b"\n")
    await proc.stdin.drain()
    # stdin stays open: closing it is how the render tool is told to stop serving.
    line = await asyncio.wait_for(proc.stdout.readline(), timeout=timeout)
    assert line, "the tool printed nothing"
    return json.loads(line), proc


async def stop(proc):
    if proc.returncode is None and proc.stdin is not None and not proc.stdin.is_closing():
        proc.stdin.close()
    try:
        await asyncio.wait_for(proc.wait(), timeout=15)
    except asyncio.TimeoutError:                      # pragma: no cover - defensive
        pass
    if proc.returncode is None:
        proc.terminate()
    try:
        await asyncio.wait_for(proc.wait(), timeout=15)
    except asyncio.TimeoutError:                      # pragma: no cover - defensive
        proc.kill()
        await proc.wait()


def png_size(path: Path):
    data = path.read_bytes()
    assert data[:8].hex() == "89504e470d0a1a0a", "not a PNG"
    return struct.unpack(">II", data[16:24])


@needs_render_loop
def test_the_rendered_project_is_captured_at_the_requested_viewport(tmp_path):
    output = tmp_path / "shot.png"

    async def scenario():
        render, render_proc = await spawn_tool(RENDER, {"project_dir": str(make_project())})
        try:
            shot, shot_proc = await spawn_tool(SHOOT, {
                "url": render["url"] + "/",
                "viewport_width": 900,
                "viewport_height": 600,
                "output_path": str(output),
            })
            await asyncio.wait_for(shot_proc.wait(), timeout=60)
        finally:
            await stop(render_proc)

        assert shot_proc.returncode == 0, shot
        assert output.exists()
        assert png_size(output) == (900, 600)
        assert shot["width"] == 900 and shot["height"] == 600

    run(scenario())


@needs_render_loop
def test_the_same_project_twice_gives_the_same_bytes(tmp_path):
    """The comparison stage scores images: identical input must give an identical file."""

    async def scenario():
        project = make_project()
        shots = []
        for index in (1, 2):
            render, render_proc = await spawn_tool(RENDER, {"project_dir": str(project)})
            try:
                output = tmp_path / f"shot-{index}.png"
                _, shot_proc = await spawn_tool(SHOOT, {
                    "url": render["url"] + "/",
                    "viewport_width": 640,
                    "viewport_height": 480,
                    "output_path": str(output),
                })
                await asyncio.wait_for(shot_proc.wait(), timeout=60)
                shots.append(output.read_bytes())
            finally:
                await stop(render_proc)
        return shots

    first, second = run(scenario())
    assert first == second, "two screenshots of the same project differ"


@needs_render_loop
def test_a_project_that_does_not_compile_never_reaches_the_shooter(tmp_path):
    """ISSUE-038 refuses to hand out a URL, so no blank page is ever photographed."""

    async def scenario():
        payload, proc = await spawn_tool(
            RENDER, {"project_dir": str(make_project(APP_BROKEN, name="broken"))})
        await asyncio.wait_for(proc.wait(), timeout=90)
        assert "url" not in payload
        assert proc.returncode == 1

    run(scenario())
