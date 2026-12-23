"""Security tests: authentication, CORS policy, configuration, and secret handling."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from fastapi import HTTPException, Request
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError
from pydantic_settings.exceptions import SettingsError
from starlette.datastructures import State

import rag_app.api.auth as auth_module
from rag_app.api.auth import get_api_key
from rag_app.core.config import Settings, settings

CONFIG_ENV_KEYS = (
    "PROJECT_NAME",
    "ENVIRONMENT",
    "API_KEY",
    "CORS_ORIGINS",
    "OPENAI_API_KEY",
    "BASE_URL",
    "base_url",
    "OPENAI_MODEL",
    "OPENAI_TIMEOUT_SECONDS",
    "MODEL_CONTEXT_WINDOW_TOKENS",
    "LOG_LEVEL",
    "DATABASE_URL",
    "HOST",
    "PORT",
)


def _enable_auth(
    monkeypatch: pytest.MonkeyPatch, key: str = "super-secret-key"
) -> None:
    monkeypatch.setattr(settings, "API_KEY", SecretStr(key))


def _clear_config_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in CONFIG_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
        monkeypatch.delenv(key.upper(), raising=False)


@pytest.fixture(autouse=True)
def _disable_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests isolated from the repository .env file."""
    monkeypatch.setattr(
        Settings, "model_config", {**Settings.model_config, "env_file": None}
    )


def _request_with_settings(settings: Settings) -> Request[State]:
    return cast(
        Request[State],
        SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(settings=settings))),
    )


# ---------------------------------------------------------------------------
# API-key authentication
# ---------------------------------------------------------------------------


def test_request_without_credentials_is_rejected(client, fake_llm, monkeypatch):
    _enable_auth(monkeypatch)

    response = client.post("/api/v1/chat", json={"message": "Hi"})

    assert response.status_code == 401
    assert response.json() == {"detail": "Missing API key"}
    assert response.headers["www-authenticate"] == "Bearer"
    assert fake_llm.calls == []


def test_wrong_bearer_token_is_rejected(client, fake_llm, monkeypatch):
    _enable_auth(monkeypatch)

    response = client.post(
        "/api/v1/chat",
        json={"message": "Hi"},
        headers={"Authorization": "Bearer wrong-key"},
    )

    assert response.status_code == 401
    assert response.json() == {"detail": "Invalid API key"}
    assert response.headers["www-authenticate"] == "Bearer"
    assert fake_llm.calls == []


def test_valid_bearer_token_is_accepted(client, fake_llm, monkeypatch):
    _enable_auth(monkeypatch)
    fake_llm.reply = "authorized"

    response = client.post(
        "/api/v1/chat",
        json={"message": "Hi"},
        headers={"Authorization": "Bearer super-secret-key"},
    )

    assert response.status_code == 200
    assert response.json() == {"reply": "authorized"}
    assert len(fake_llm.calls) == 1


def test_valid_x_api_key_header_is_accepted(client, fake_llm, monkeypatch):
    _enable_auth(monkeypatch)
    fake_llm.reply = "authorized"

    response = client.post(
        "/api/v1/chat",
        json={"message": "Hi"},
        headers={"X-API-Key": "super-secret-key"},
    )

    assert response.status_code == 200
    assert response.json() == {"reply": "authorized"}


def test_wrong_x_api_key_is_rejected(client, fake_llm, monkeypatch):
    _enable_auth(monkeypatch)

    response = client.post(
        "/api/v1/chat",
        json={"message": "Hi"},
        headers={"X-API-Key": "wrong-key"},
    )

    assert response.status_code == 401
    assert response.json() == {"detail": "Invalid API key"}
    assert fake_llm.calls == []


@pytest.mark.parametrize(
    "headers",
    [
        {"Authorization": "Basic dXNlcjpwYXNz"},
        {"Authorization": "Bearer"},
        {"Authorization": "Bearer "},
        {"Authorization": "Token super-secret-key"},
        {"X-API-Key": ""},
    ],
)
def test_malformed_or_non_bearer_credentials_are_rejected(
    client, fake_llm, monkeypatch, headers
):
    _enable_auth(monkeypatch)

    response = client.post(
        "/api/v1/chat",
        json={"message": "Hi"},
        headers=headers,
    )

    assert response.status_code == 401
    assert fake_llm.calls == []


def test_any_valid_credential_header_is_accepted(client, fake_llm, monkeypatch):
    _enable_auth(monkeypatch)
    fake_llm.reply = "ok"

    response = client.post(
        "/api/v1/chat",
        json={"message": "Hi"},
        headers={
            "Authorization": "Bearer super-secret-key",
            "X-API-Key": "wrong-key",
        },
    )

    assert response.status_code == 200
    assert response.json() == {"reply": "ok"}


def test_all_public_endpoints_require_authentication(client, monkeypatch):
    _enable_auth(monkeypatch)
    requests: list[tuple[str, str, dict[str, Any]]] = [
        ("POST", "/api/v1/chat", {"json": {"message": "Hi"}}),
        (
            "POST",
            "/api/v1/documents",
            {"json": {"title": "title", "content": "content"}},
        ),
        ("GET", "/api/v1/documents/1", {}),
        (
            "POST",
            "/api/v1/documents/1/chat",
            {"json": {"question": "What is this?"}},
        ),
        (
            "POST",
            "/api/v1/files/upload",
            {"files": {"file": ("notes.txt", b"hello", "text/plain")}},
        ),
    ]

    for method, url, kwargs in requests:
        response = client.request(method, url, **kwargs)
        assert response.status_code == 401, f"{method} {url} was not protected"


def test_authentication_is_disabled_when_api_key_is_unset(client, fake_llm):
    assert settings.API_KEY is None
    fake_llm.reply = "open dev mode"

    response = client.post("/api/v1/chat", json={"message": "Hi"})

    assert response.status_code == 200
    assert response.json() == {"reply": "open dev mode"}


def test_authentication_uses_constant_time_comparison(monkeypatch):
    _enable_auth(monkeypatch)
    observed: list[tuple[str, str]] = []
    original_compare = auth_module.hmac.compare_digest

    def spy_compare(left: str, right: str) -> bool:
        observed.append((left, right))
        return original_compare(left, right)

    monkeypatch.setattr(auth_module.hmac, "compare_digest", spy_compare)
    request = _request_with_settings(settings)

    assert (
        get_api_key(request=request, auth=None, x_api_key="super-secret-key")
        == "super-secret-key"
    )
    assert (b"super-secret-key", b"super-secret-key") in observed


def test_non_ascii_api_key_is_rejected_with_401_not_crash(monkeypatch):
    """Invalid non-ASCII header values must return 401, never an unhandled 500."""
    _enable_auth(monkeypatch)
    request = _request_with_settings(settings)

    with pytest.raises(HTTPException) as exc_info:
        get_api_key(request=request, auth=None, x_api_key="sécret-key")

    assert exc_info.value.status_code == 401


def test_custom_app_enforces_its_own_api_key(fake_llm):
    """Authentication must use the settings of the app handling the request."""
    from rag_app.api import deps
    from rag_app.main import create_app

    assert settings.API_KEY is None
    custom_settings = Settings(
        OPENAI_API_KEY=SecretStr("sk-test"),
        BASE_URL=SecretStr("https://provider.example/v1"),
        ENVIRONMENT="production",
        API_KEY=SecretStr("custom-secret-key"),
        LOG_LEVEL="CRITICAL",
    )
    custom_app = create_app(custom_settings)
    custom_app.dependency_overrides[deps.get_llm_client] = lambda: fake_llm
    fake_llm.reply = "authorized"
    client = TestClient(custom_app, raise_server_exceptions=False)
    try:
        unauthenticated = client.post("/api/v1/chat", json={"message": "Hi"})
        assert unauthenticated.status_code == 401
        assert unauthenticated.json() == {"detail": "Missing API key"}

        wrong_key = client.post(
            "/api/v1/chat",
            json={"message": "Hi"},
            headers={"X-API-Key": "wrong-key"},
        )
        assert wrong_key.status_code == 401
        assert wrong_key.json() == {"detail": "Invalid API key"}
        assert fake_llm.calls == []

        valid = client.post(
            "/api/v1/chat",
            json={"message": "Hi"},
            headers={"X-API-Key": "custom-secret-key"},
        )
        assert valid.status_code == 200
        assert valid.json() == {"reply": "authorized"}
    finally:
        client.close()


def test_separate_app_instances_enforce_their_own_api_keys(fake_llm):
    """Two app instances must not share each other's configured API key."""
    from rag_app.api import deps
    from rag_app.main import create_app

    def _custom_app(key: str):
        app_settings = Settings(
            OPENAI_API_KEY=SecretStr("sk-test"),
            BASE_URL=SecretStr("https://provider.example/v1"),
            ENVIRONMENT="production",
            API_KEY=SecretStr(key),
            LOG_LEVEL="CRITICAL",
        )
        app = create_app(app_settings)
        app.dependency_overrides[deps.get_llm_client] = lambda: fake_llm
        return app

    first = _custom_app("first-key")
    second = _custom_app("second-key")
    fake_llm.reply = "ok"
    first_client = TestClient(first, raise_server_exceptions=False)
    second_client = TestClient(second, raise_server_exceptions=False)
    try:
        assert (
            first_client.post(
                "/api/v1/chat",
                json={"message": "Hi"},
                headers={"X-API-Key": "second-key"},
            ).status_code
            == 401
        )
        assert (
            first_client.post(
                "/api/v1/chat",
                json={"message": "Hi"},
                headers={"X-API-Key": "first-key"},
            ).status_code
            == 200
        )
        assert (
            second_client.post(
                "/api/v1/chat",
                json={"message": "Hi"},
                headers={"X-API-Key": "first-key"},
            ).status_code
            == 401
        )
        assert (
            second_client.post(
                "/api/v1/chat",
                json={"message": "Hi"},
                headers={"X-API-Key": "second-key"},
            ).status_code
            == 200
        )
    finally:
        first_client.close()
        second_client.close()


# ---------------------------------------------------------------------------
# CORS
# ---------------------------------------------------------------------------


def test_default_cors_blocks_cross_origin_responses(client, fake_llm):
    fake_llm.reply = "ok"

    response = client.post(
        "/api/v1/chat",
        json={"message": "Hi"},
        headers={"Origin": "https://evil.example"},
    )

    assert response.status_code == 200
    assert "access-control-allow-origin" not in response.headers
    assert "access-control-allow-credentials" not in response.headers


def test_default_cors_rejects_evil_preflight(client):
    response = client.options(
        "/api/v1/chat",
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "POST",
        },
    )

    assert response.status_code == 400
    assert "access-control-allow-origin" not in response.headers


def test_configured_cors_allows_only_trusted_origin_without_credentials():
    import rag_app.main as main_module

    original_origins = settings.CORS_ORIGINS
    settings.CORS_ORIGINS = ["https://trusted.example"]
    try:
        reloaded = importlib.reload(main_module)
        cors_client = TestClient(reloaded.app, raise_server_exceptions=False)
        try:
            trusted = cors_client.options(
                "/api/v1/chat",
                headers={
                    "Origin": "https://trusted.example",
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "Authorization, Content-Type",
                },
            )
            assert trusted.status_code == 200
            assert (
                trusted.headers["access-control-allow-origin"]
                == "https://trusted.example"
            )
            assert "access-control-allow-credentials" not in trusted.headers
            assert "POST" in trusted.headers["access-control-allow-methods"]

            evil = cors_client.options(
                "/api/v1/chat",
                headers={
                    "Origin": "https://evil.example",
                    "Access-Control-Request-Method": "POST",
                },
            )
            assert evil.status_code == 400
            assert "access-control-allow-origin" not in evil.headers

            disallowed_method = cors_client.options(
                "/api/v1/chat",
                headers={
                    "Origin": "https://trusted.example",
                    "Access-Control-Request-Method": "DELETE",
                },
            )
            assert disallowed_method.status_code == 400
        finally:
            cors_client.close()
    finally:
        settings.CORS_ORIGINS = original_origins
        importlib.reload(main_module)


# ---------------------------------------------------------------------------
# Settings / secret handling
# ---------------------------------------------------------------------------


def test_settings_defaults_are_secure(monkeypatch):
    _clear_config_environment(monkeypatch)

    config = Settings(
        BASE_URL=SecretStr("https://provider.example/v1"),
        OPENAI_API_KEY=SecretStr("sk-test"),
    )

    assert config.ENVIRONMENT == "development"
    assert config.API_KEY is None
    assert config.CORS_ORIGINS == []
    assert config.OPENAI_MODEL == "openrouter/free"
    assert config.OPENAI_TIMEOUT_SECONDS == 30.0
    assert config.MODEL_CONTEXT_WINDOW_TOKENS == 128_000
    assert config.LOG_LEVEL == "INFO"
    assert "documents.db" in config.DATABASE_URL
    assert "sqlite:///./" not in config.DATABASE_URL


def test_settings_requires_base_url(monkeypatch):
    _clear_config_environment(monkeypatch)

    with pytest.raises(ValidationError) as exc_info:
        Settings.model_validate({"OPENAI_API_KEY": "sk-test"})

    assert any(
        error["loc"] == ("BASE_URL",) and error["type"] == "missing"
        for error in exc_info.value.errors()
    )


def test_settings_requires_openai_api_key(monkeypatch):
    _clear_config_environment(monkeypatch)

    with pytest.raises(ValidationError) as exc_info:
        Settings.model_validate({"BASE_URL": "https://provider.example/v1"})

    assert any(
        error["loc"] == ("OPENAI_API_KEY",) and error["type"] == "missing"
        for error in exc_info.value.errors()
    )


@pytest.mark.parametrize("field", ["API_KEY", "OPENAI_API_KEY", "BASE_URL"])
@pytest.mark.parametrize("blank", ["", "   ", "\t\n"])
def test_settings_rejects_blank_secret_values(monkeypatch, field, blank):
    _clear_config_environment(monkeypatch)
    values = {
        "OPENAI_API_KEY": "sk-test",
        "BASE_URL": "https://provider.example/v1",
    }
    values[field] = blank

    with pytest.raises(ValidationError) as exc_info:
        Settings.model_validate(values)

    assert any(error["loc"] == (field,) for error in exc_info.value.errors())


@pytest.mark.parametrize(
    ("env_line", "field"),
    [
        ("OPENAI_API_KEY=", "OPENAI_API_KEY"),
        ("API_KEY=", "API_KEY"),
        ("BASE_URL=   ", "BASE_URL"),
    ],
)
def test_settings_rejects_blank_values_from_env_file(
    monkeypatch, tmp_path, env_line, field
):
    _clear_config_environment(monkeypatch)
    env_file = tmp_path / "blank.env"
    defaults = {
        "OPENAI_API_KEY": "OPENAI_API_KEY=sk-test",
        "BASE_URL": "BASE_URL=https://provider.example/v1",
    }
    defaults[field] = env_line
    env_file.write_text("\n".join(defaults.values()), encoding="utf-8")
    monkeypatch.setattr(
        Settings, "model_config", {**Settings.model_config, "env_file": env_file}
    )

    with pytest.raises(ValidationError) as exc_info:
        Settings.model_validate({})

    assert any(error["loc"] == (field,) for error in exc_info.value.errors())


def test_settings_accepts_legacy_lowercase_base_url(monkeypatch):
    _clear_config_environment(monkeypatch)

    config = Settings.model_validate(
        {
            "OPENAI_API_KEY": "sk-test",
            "base_url": "https://legacy.example/v1",
        }
    )

    assert config.BASE_URL.get_secret_value() == "https://legacy.example/v1"


def test_settings_rejects_invalid_context_window(monkeypatch):
    _clear_config_environment(monkeypatch)

    for value in (0, -1):
        with pytest.raises(ValidationError):
            Settings(
                BASE_URL=SecretStr("https://provider.example/v1"),
                OPENAI_API_KEY=SecretStr("sk-test"),
                MODEL_CONTEXT_WINDOW_TOKENS=value,
            )


def test_settings_rejects_context_window_without_document_capacity(monkeypatch):
    """A window too small for any document content must fail config load."""
    _clear_config_environment(monkeypatch)

    with pytest.raises(ValidationError):
        Settings(
            BASE_URL=SecretStr("https://provider.example/v1"),
            OPENAI_API_KEY=SecretStr("sk-test"),
            MODEL_CONTEXT_WINDOW_TOKENS=4096,
        )


def test_settings_accepts_default_context_window(monkeypatch):
    _clear_config_environment(monkeypatch)

    config = Settings(
        BASE_URL=SecretStr("https://provider.example/v1"),
        OPENAI_API_KEY=SecretStr("sk-test"),
    )

    assert config.MODEL_CONTEXT_WINDOW_TOKENS == 128_000


def test_settings_rejects_invalid_log_level(monkeypatch):
    _clear_config_environment(monkeypatch)

    with pytest.raises(ValidationError):
        Settings(
            BASE_URL=SecretStr("https://provider.example/v1"),
            OPENAI_API_KEY=SecretStr("sk-test"),
            LOG_LEVEL="VERBOSE",  # type: ignore[arg-type]  # intentional invalid value test
        )


@pytest.mark.parametrize(("field", "value"), [("LOG_LEVEL", 10), ("ENVIRONMENT", 1)])
def test_settings_rejects_non_string_log_level_and_environment(
    monkeypatch, field, value
):
    _clear_config_environment(monkeypatch)
    kwargs = {
        "BASE_URL": "https://provider.example/v1",
        "OPENAI_API_KEY": "sk-test",
        field: value,
    }

    with pytest.raises(ValidationError) as exc_info:
        Settings.model_validate(kwargs)

    assert any(error["loc"] == (field,) for error in exc_info.value.errors())


def test_settings_loads_values_and_json_cors_origins_from_env_file(
    monkeypatch, tmp_path
):
    _clear_config_environment(monkeypatch)
    env_file = tmp_path / "test.env"
    env_file.write_text(
        "\n".join(  # noqa: FLY002 - readable test env-file fixture
            [
                'CORS_ORIGINS=["https://app.example","https://admin.example"]',
                "OPENAI_API_KEY=sk-env-secret",
                "BASE_URL=https://env.example/v1",
                "API_KEY=env-api-secret",
                "OPENAI_MODEL=env-model",
                "OPENAI_TIMEOUT_SECONDS=9",
                "MODEL_CONTEXT_WINDOW_TOKENS=64000",
                "LOG_LEVEL=debug",
                "ENVIRONMENT=PRODUCTION",
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        Settings, "model_config", {**Settings.model_config, "env_file": env_file}
    )
    config = Settings.model_validate({})

    assert config.CORS_ORIGINS == [
        "https://app.example",
        "https://admin.example",
    ]
    assert config.OPENAI_MODEL == "env-model"
    assert config.OPENAI_TIMEOUT_SECONDS == 9.0
    assert config.MODEL_CONTEXT_WINDOW_TOKENS == 64000
    assert config.API_KEY is not None
    assert config.API_KEY.get_secret_value() == "env-api-secret"
    assert config.BASE_URL.get_secret_value() == "https://env.example/v1"
    assert config.OPENAI_API_KEY.get_secret_value() == "sk-env-secret"
    assert config.LOG_LEVEL == "DEBUG"
    assert config.ENVIRONMENT == "production"


def test_settings_rejects_non_json_cors_origins_environment_value(monkeypatch):
    _clear_config_environment(monkeypatch)
    monkeypatch.setenv("CORS_ORIGINS", "https://app.example")

    with pytest.raises((ValidationError, SettingsError)):
        Settings.model_validate(
            {
                "BASE_URL": "https://provider.example/v1",
                "OPENAI_API_KEY": "sk-test",
            }
        )


def test_settings_secrets_are_masked_in_representations(monkeypatch):
    _clear_config_environment(monkeypatch)

    config = Settings(
        BASE_URL=SecretStr("https://provider.example/v1"),
        API_KEY=SecretStr("super-secret-api-key"),
        OPENAI_API_KEY=SecretStr("sk-super-secret-openai-key"),
    )

    assert "super-secret-api-key" not in str(config)
    assert "super-secret-api-key" not in repr(config)
    assert "sk-super-secret-openai-key" not in str(config)
    assert "sk-super-secret-openai-key" not in repr(config)
    assert config.API_KEY is not None
    assert "super-secret-api-key" not in str(config.API_KEY)
    assert config.API_KEY.get_secret_value() == "super-secret-api-key"


def test_env_file_is_gitignored():
    repo_root = Path(__file__).resolve().parents[1]
    lines = [
        line.strip()
        for line in (repo_root / ".gitignore").read_text(encoding="utf-8").splitlines()
    ]

    assert ".env" in lines
    assert "!.env.example" in lines
