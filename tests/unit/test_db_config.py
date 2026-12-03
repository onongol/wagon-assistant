import pytest
from pydantic import ValidationError

from app.db_config import DatabaseSettings


@pytest.fixture(autouse=True)
def clean_database_env(monkeypatch):
    for name in DatabaseSettings.model_fields:
        monkeypatch.delenv(f"POSTGRES_{name.upper()}", raising=False)


def make_settings(**overrides):
    return DatabaseSettings(_env_file=None, **overrides)


def test_values_are_read_from_prefixed_environment(monkeypatch):
    monkeypatch.setenv("POSTGRES_HOST", "db.example")
    monkeypatch.setenv("POSTGRES_PORT", "6000")
    monkeypatch.setenv("POSTGRES_USER", "inspector")
    monkeypatch.setenv("POSTGRES_PASSWORD", "secret")
    monkeypatch.setenv("POSTGRES_DB", "wagons")
    settings = make_settings()
    assert settings.model_dump(exclude={"password"}) == {
        "host": "db.example",
        "port": 6000,
        "user": "inspector",
        "db": "wagons",
    }
    assert settings.password.get_secret_value() == "secret"


def test_password_is_required():
    with pytest.raises(ValidationError, match="password"):
        make_settings()


@pytest.mark.parametrize("port", [0, 65536])
def test_port_out_of_range_is_rejected(port):
    with pytest.raises(ValidationError, match="port"):
        make_settings(password="secret", port=port)


@pytest.mark.parametrize("port", [1, 65535])
def test_boundary_ports_are_accepted(port):
    assert make_settings(password="secret", port=port).port == port


def test_password_is_hidden_when_printed():
    settings = make_settings(password="secret")
    assert "secret" not in repr(settings)
    assert "secret" not in str(settings)
