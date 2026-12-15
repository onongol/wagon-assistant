from app.tracing.config import LangfuseSettings


def make_settings(**overrides):
    return LangfuseSettings(_env_file=None, **overrides)


def test_values_are_read_from_prefixed_environment(monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-public")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-secret")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://us.cloud.langfuse.com")
    settings = make_settings()
    assert settings.model_dump(exclude={"secret_key"}) == {
        "public_key": "pk-lf-public",
        "base_url": "https://us.cloud.langfuse.com",
    }
    assert settings.secret_key.get_secret_value() == "sk-lf-secret"


def test_tracing_is_off_by_default():
    settings = make_settings()
    assert settings.public_key is None
    assert settings.secret_key is None


def test_base_url_defaults_to_cloud():
    assert make_settings().base_url == "https://cloud.langfuse.com"


def test_secret_key_is_hidden_when_printed():
    settings = make_settings(secret_key="sk-lf-secret")
    assert "sk-lf-secret" not in repr(settings)
    assert "sk-lf-secret" not in str(settings)
