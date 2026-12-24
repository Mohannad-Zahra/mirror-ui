"""Zero-dependency `.env` loader for Mirror-UI CLI and demo entry points."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping, MutableMapping, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_PATH = REPO_ROOT / ".env"


def _strip_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1]
    return value


def parse_dotenv_lines(text: str) -> dict[str, str]:
    """Parse KEY=VALUE pairs from `.env` file content."""
    parsed: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, raw_value = line.split("=", 1)
        key = key.strip()
        if not key or not all(ch.isalnum() or ch == "_" for ch in key) or key[0].isdigit():
            continue
        value = raw_value.strip()
        if value and value[0] not in ("'", '"') and " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        parsed[key] = _strip_quotes(value)
    return parsed


def load_repo_dotenv(
    env_path: Optional[Path] = None,
    *,
    override: bool = False,
    environ: Optional[MutableMapping[str, str]] = None,
) -> Optional[Path]:
    """
    Load environment variables from `.env` into ``os.environ`` (or ``environ``).

    Existing environment variables are preserved unless ``override=True``.
    Returns the loaded path if the file existed, otherwise ``None``.
    """
    target = Path(env_path) if env_path is not None else DEFAULT_ENV_PATH
    if not target.is_file():
        return None
    dest: MutableMapping[str, str] = os.environ if environ is None else environ
    values = parse_dotenv_lines(target.read_text(encoding="utf-8"))
    for key, value in values.items():
        if override or key not in dest:
            dest[key] = value
    return target


def dotenv_keys(env_path: Optional[Path] = None) -> Mapping[str, str]:
    """Return parsed keys from ``env_path`` without mutating ``os.environ``."""
    target = Path(env_path) if env_path is not None else DEFAULT_ENV_PATH
    if not target.is_file():
        return {}
    return parse_dotenv_lines(target.read_text(encoding="utf-8"))
