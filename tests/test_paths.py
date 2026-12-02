"""Корень репозитория не зависит от того, из какой папки запущен pytest."""

from backend.paths import REPO


def test_repo_root_holds_data_and_both_packages():
    """Корень репозитория содержит данные и оба каталога кода"""
    assert (REPO / "data" / "system_prompt.md").is_file()
    assert (REPO / "data" / "forecast" / "series" / "brent-spot.csv").is_file()
    assert (REPO / "backend" / "forecast.py").is_file()
    assert (REPO / "frontend" / "app.py").is_file()
    assert (REPO / "frontend" / "ui.css").is_file()
    assert (REPO / "frontend" / ".streamlit" / "config.toml").is_file()
