from pathlib import Path

from multi_agent_research_lab.core.config import Settings


def test_settings_defaults() -> None:
    settings = Settings()
    assert settings.openai_model
    assert settings.max_iterations >= 1


def test_dotenv_overrides_process_environment(
    tmp_path: Path,
    monkeypatch: object,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "process-key")  # type: ignore[attr-defined]
    env_file = tmp_path / ".env"
    env_file.write_text("OPENAI_API_KEY=dotenv-key\n", encoding="utf-8")

    settings = Settings(_env_file=env_file)

    assert settings.openai_api_key == "dotenv-key"
