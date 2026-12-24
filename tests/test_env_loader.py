"""Tests for zero-dependency repository `.env` loader."""

from __future__ import annotations

from pathlib import Path

from src.common.env import load_repo_dotenv


def test_load_repo_dotenv_missing_file_returns_none(tmp_path: Path) -> None:
    env: dict[str, str] = {}
    result = load_repo_dotenv(tmp_path / ".env", environ=env)
    assert result is None
    assert env == {}


def test_load_repo_dotenv_parses_quotes_comments_and_export(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "# Remote GPU tunnel settings",
                "",
                "MIRROR_UI_REMOTE_URL=https://example.trycloudflare.com",
                'MIRROR_UI_REMOTE_API_KEY="secret-double"',
                "MIRROR_UI_LLM_API_KEY='secret-single'",
                "export MIRROR_UI_PROFILE=benchmark",
                "MIRROR_UI_LLM_TIMEOUT_S=180 # seconds",
                "INVALID LINE WITHOUT EQUALS",
                "123_BAD_KEY=nope",
            ]
        ),
        encoding="utf-8",
    )

    env: dict[str, str] = {}
    loaded = load_repo_dotenv(env_file, environ=env)
    assert loaded == env_file
    assert env == {
        "MIRROR_UI_REMOTE_URL": "https://example.trycloudflare.com",
        "MIRROR_UI_REMOTE_API_KEY": "secret-double",
        "MIRROR_UI_LLM_API_KEY": "secret-single",
        "MIRROR_UI_PROFILE": "benchmark",
        "MIRROR_UI_LLM_TIMEOUT_S": "180",
    }


def test_load_repo_dotenv_preserves_existing_env_by_default(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "MIRROR_UI_PROFILE=benchmark\nMIRROR_UI_REMOTE_URL=https://from-file.example\n",
        encoding="utf-8",
    )

    env = {"MIRROR_UI_PROFILE": "laptop"}
    load_repo_dotenv(env_file, environ=env)
    assert env["MIRROR_UI_PROFILE"] == "laptop"
    assert env["MIRROR_UI_REMOTE_URL"] == "https://from-file.example"

    load_repo_dotenv(env_file, override=True, environ=env)
    assert env["MIRROR_UI_PROFILE"] == "benchmark"
