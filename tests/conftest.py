"""Shared pytest configuration."""


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "remote: opt-in live end-to-end test calling a hosted Qwen2-VL Space (requires MIRROR_UI_REMOTE_E2E=1)",
    )
