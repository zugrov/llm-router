"""Структурный лог ошибки апстрима: маскирование, WARNING на попытку, итог при 502.

Сеть не используется: провайдер замокан, в теле только заведомо фиктивные строки.
"""
import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import openai
import pytest

from app.config import get_settings
from app.log import ERROR_BODY_LIMIT, redact_error_body
from app.routing import resolve_models
from .conftest import AUTH_HEADERS

# Заведомо фиктивные значения. Ни одно не является настоящим ключом.
FAKE_SK = "sk-FAKEKEY-UPSTREAM-0000000000000000"
FAKE_SK_SHORT = "sk-fake-short"
FAKE_BEARER = "short-fake-bearer"
FAKE_QUERY = "fakequery-apikey-0000000000000000"
FAKE_JSON_TOKEN = "fake-json-token-000000000000"
FAKE_PASSWORD = "fake-password-000000000000"
FAKE_APIKEY = "fake-apikey-value-000000000000"
FAKE_UPPER_KEY = "fake-upper-key-0000"
FAKE_QUERY_PASSWORD = "zz-pw-sentinel"
LONG_TOKEN = "Abcd1234EFGH5678" * 4
PROMPT = "СЕКРЕТНЫЙ_ТЕКСТ_КОТОРОГО_НЕ_ДОЛЖНО_БЫТЬ_В_ЛОГАХ"
PROVIDER_REQUEST_ID = "fake-req-00000000-0000-0000-0000-000000000016"

_LOG_FIELDS = {
    "event",
    "request_id",
    "provider_request_id",
    "upstream_status",
    "error_body",
    "model",
    "max_tokens",
    "task_type",
    "upstream_latency_ms",
}

_ATTEMPT_FIELDS = _LOG_FIELDS | {"upstream_max_tokens", "attempt"}


def _secrets() -> list[str]:
    settings = get_settings()
    return [
        FAKE_SK,
        FAKE_SK_SHORT,
        FAKE_BEARER,
        FAKE_QUERY,
        FAKE_JSON_TOKEN,
        FAKE_PASSWORD,
        FAKE_APIKEY,
        FAKE_UPPER_KEY,
        FAKE_QUERY_PASSWORD,
        LONG_TOKEN,
        settings.routerai_api_key,
        settings.internal_secret,
    ]


def _json_logs(caplog: pytest.LogCaptureFixture, event: str) -> list[tuple[int, dict]]:
    needle = f'"event": "{event}"'
    found = []
    for record in caplog.records:
        if record.name != "llm_router":
            continue
        message = record.getMessage()
        if needle not in message:
            continue
        found.append((record.levelno, json.loads(message)))
    return found


def _upstream_entries(caplog: pytest.LogCaptureFixture) -> list[dict]:
    return [payload for _, payload in _json_logs(caplog, "upstream_error")]


def _attempt_entries(caplog: pytest.LogCaptureFixture) -> list[tuple[int, dict]]:
    return _json_logs(caplog, "upstream_attempt")


def _upstream_502_with_body(payload: dict):
    """Как SDK: текст исключения содержит тело ответа."""
    request = httpx.Request(
        "POST",
        "https://upstream.invalid/api/v1/chat/completions",
    )
    response = httpx.Response(502, request=request, json=payload)
    message = f"Error code: 502 - {payload}"
    return openai.InternalServerError(message, response=response, body=payload)


def _assert_log_has_no_secret(caplog: pytest.LogCaptureFixture, secret: str) -> None:
    parts = [caplog.text]
    for record in caplog.records:
        if record.exc_text:
            parts.append(record.exc_text)
            assert secret not in record.exc_text
    assert secret not in "\n".join(parts)


def _ok_response():
    usage = SimpleNamespace(prompt_tokens=3, completion_tokens=2, total_tokens=5, cost=0.01)
    message = SimpleNamespace(content="ok")
    choice = SimpleNamespace(message=message, finish_reason="stop")
    return SimpleNamespace(choices=[choice], usage=usage)


def _status_error(status_code: int, payload: dict, headers: dict | None = None):
    request = httpx.Request(
        "POST",
        "https://upstream.invalid/api/v1/chat/completions",
    )
    response = httpx.Response(
        status_code,
        request=request,
        json=payload,
        headers=headers or {},
    )
    if status_code == 400:
        return openai.BadRequestError("bad request", response=response, body=payload)
    return openai.APIStatusError("upstream failed", response=response, body=payload)


def _provider_payload() -> dict:
    return {
        "message": "provider returned bad gateway, max_tokens too small",
        "api_key": FAKE_SK,
        "apikey": FAKE_APIKEY,
        "token": FAKE_JSON_TOKEN,
        "authorization": f"Bearer {FAKE_BEARER}",
        "password": FAKE_PASSWORD,
        "API_KEY": FAKE_UPPER_KEY,
        "echo_router_key": get_settings().routerai_api_key,
        "echo_internal": get_settings().internal_secret,
        "debug_url": (
            "https://upstream.invalid/v1"
            f"?api_key={FAKE_QUERY}&token=shortpw&password={FAKE_QUERY_PASSWORD}"
        ),
        "blob": LONG_TOKEN,
        "also": FAKE_SK_SHORT,
        "padding": "pad " * 200,
    }


class TestRedactErrorBody:
    def test_masks_bearer_sk_json_query_and_long_tokens(self):
        kept = "a1" * 15 + "b"
        assert len(kept) == 31
        assert len(LONG_TOKEN) == 64
        body = "\n".join(
            [
                "provider failed, max_tokens too small",
                f"Authorization: Bearer {FAKE_BEARER}",
                f"loose {FAKE_SK} and {FAKE_SK_SHORT}",
                json.dumps(
                    {
                        "api_key": FAKE_SK,
                        "apikey": FAKE_APIKEY,
                        "token": FAKE_JSON_TOKEN,
                        "authorization": f"Bearer {FAKE_BEARER}",
                        "password": FAKE_PASSWORD,
                        "API_KEY": FAKE_UPPER_KEY,
                    },
                    ensure_ascii=False,
                ),
                (
                    "https://upstream.invalid/v1"
                    f"?api_key={FAKE_QUERY}&token=shortpw&password={FAKE_QUERY_PASSWORD}"
                ),
                f"blob {LONG_TOKEN} kept {kept}",
            ]
        )
        result = redact_error_body(body)

        for secret in _secrets():
            assert secret not in result, secret
        assert "shortpw" not in result
        assert "max_tokens too small" in result
        assert kept in result
        assert "Authorization: [REDACTED]" in result
        assert "?api_key=[REDACTED]" in result
        assert len(result) <= ERROR_BODY_LIMIT

    def test_masks_secrets_known_from_config(self):
        settings = get_settings()
        assert len(settings.internal_secret) >= 8
        body = (
            f"echo {settings.routerai_api_key} and {settings.internal_secret} end"
        )
        result = redact_error_body(body)
        assert settings.routerai_api_key not in result
        assert settings.internal_secret not in result
        assert result.count("[REDACTED]") >= 2

    def test_truncates_to_limit(self):
        exact = "err " * (ERROR_BODY_LIMIT // 4)
        assert len(exact) == ERROR_BODY_LIMIT
        assert redact_error_body(exact) == exact

        longer = exact + "Z"
        result = redact_error_body(longer)
        assert result == exact
        assert len(result) == ERROR_BODY_LIMIT
        assert "Z" not in result

    def test_masks_secret_before_truncation(self):
        # Секрет из конфига не попадает под другие правила (не sk-, короче 32).
        # Он начинается до границы обрезки и заканчивается после неё: если обрезать
        # раньше маскирования, префикс остался бы в логе.
        secret = get_settings().internal_secret
        prefix = "err " * 122
        assert len(prefix) == 488
        body = prefix + secret + (" tail" * 40)
        assert body.find(secret) == 488
        assert body.find(secret) + len(secret) > ERROR_BODY_LIMIT

        result = redact_error_body(body)
        assert secret not in result
        assert "test-interna" not in result
        assert len(result) <= ERROR_BODY_LIMIT


S = "QAFAKEsecret_7x9"
_JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJxYSJ9.QAFAKEsig"
_BASIC = "UUFGQUtFOnBhc3M="
_BENIGN = (
    "upstream_connect_error_or_disconnect_reset_before_headers",
    "deepseek/deepseek-v4-pro-0813/providers/fireworks/region-eu",
    "chatcmpl-0123456789abcdef0123456789abcdef",
    "Иванов token limit exceeded",
    "123e4567-e89b-12d3-a456-426614174000",
)
HEX = "qafake" + "0123456789abcdef" * 2 + "deadbeef"
B64L = "qafake_" + "abcdefghijklmnop" * 2 + "-xyz"


def _short_secret_cases() -> list[tuple[str, str, tuple[str, ...]]]:
    nested = {"error": {"details": {"api_key": S}}}
    return [
        (
            "case_01_json_access_token",
            json.dumps({"error": {"message": "bad", "access_token": S}}),
            (S,),
        ),
        ("case_02_query_key", f"GET https://up.example/v1?key={S}&x=1", (S,)),
        ("case_03_json_secret", json.dumps({"secret": S}), (S,)),
        (
            "case_04_escaped_json_api_key",
            json.dumps({"error": json.dumps({"api_key": S})}),
            (S,),
        ),
        ("case_05_refresh_token", json.dumps({"refresh_token": S}), (S,)),
        ("case_05_client_secret", json.dumps({"client_secret": S}), (S,)),
        ("case_05_x_api_key", json.dumps({"x-api-key": S}), (S,)),
        ("case_05_apiKey", json.dumps({"apiKey": S}), (S,)),
        ("case_05_token", json.dumps({"token": S}), (S,)),
        ("case_05_password", json.dumps({"password": S}), (S,)),
        ("case_05_nested_api_key", json.dumps(nested), (S,)),
        ("case_05_spaced_api_key", '{ "api_key"   :   "' + S + '" }', (S,)),
        ("case_06_numeric_token", '{"token": 9876543210123}', ("9876543210123",)),
        ("case_07_query_access_token", f"GET https://up.example/v1?access_token={S}", (S,)),
        ("case_07_query_api_key", f"GET https://up.example/v1?api_key={S}", (S,)),
        ("case_07_query_apiKey", f"GET https://up.example/v1?apiKey={S}", (S,)),
        ("case_07_query_token", f"GET https://up.example/v1?x=1&token={S}", (S,)),
        ("case_08_plain_api_key", f"bad param api_key={S}", (S,)),
        ("case_09_x_api_key_header", f"x-api-key: {S}", (S,)),
        ("case_10_basic", f"Authorization: Basic {_BASIC}", (_BASIC,)),
        ("case_10_bearer_text", f"see Bearer {S} in text", (S,)),
        (
            "case_10_bearer_in_json",
            json.dumps({"request_headers": {"Authorization": f"Bearer {S}"}}),
            (S,),
        ),
        ("case_11_jwt_header", f"Authorization: Bearer {_JWT}", (_JWT, "QAFAKEsig")),
        ("case_11_jwt_bare", _JWT, (_JWT, "QAFAKEsig")),
    ]


class TestShortNamedSecrets:
    @pytest.mark.parametrize(
        ("case_id", "body", "forbidden"),
        _short_secret_cases(),
        ids=[item[0] for item in _short_secret_cases()],
    )
    def test_masks_case(self, case_id: str, body: str, forbidden: tuple[str, ...]):
        result = redact_error_body(body)
        for secret in forbidden:
            assert secret not in result, case_id
        if case_id == "case_01_json_access_token":
            assert "bad" in result

    def test_benign_strings_stay(self):
        for sample in _BENIGN:
            assert redact_error_body(sample) == sample

    def test_no_catastrophic_backtracking_on_10mb(self):
        import time

        started = time.perf_counter()
        redacted = redact_error_body("a " * 5_000_000)
        assert time.perf_counter() - started < 5
        assert redacted.startswith("a ")
        assert len(redacted) == ERROR_BODY_LIMIT
        started = time.perf_counter()
        assert redact_error_body("a" * 10_000_000) == "[REDACTED]"
        assert time.perf_counter() - started < 5
        started = time.perf_counter()
        redact_error_body('"' * 10_000_000)
        assert time.perf_counter() - started < 5


class TestAssignAndLongTokens:
    @pytest.mark.parametrize(
        "body",
        [
            'api_key="QAFAKEsecret_7x9"',
            "api_key='QAFAKEsecret_7x9'",
            "api_key = QAFAKEsecret_7x9",
            "api_key: QAFAKEsecret_7x9",
            "{'api_key': 'QAFAKEsecret_7x9'}",
        ],
        ids=[
            "double_quoted",
            "single_quoted",
            "spaces_around_equals",
            "colon",
            "python_repr",
        ],
    )
    def test_b1_quoted_and_spaced_assignment(self, body: str):
        assert S not in redact_error_body(body)

    @pytest.mark.parametrize(
        "body",
        [
            f"opaque {HEX} end",
            f"value {B64L}",
            '{"credential":"%s"}' % HEX,
            '{"api_key":"%s"}' % HEX,
        ],
        ids=["opaque_hex", "lowercase_b64", "credential_hex", "api_key_hex"],
    )
    def test_b2_long_lowercase_tokens(self, body: str):
        assert len(HEX) == 46
        result = redact_error_body(body)
        assert HEX not in result
        assert B64L not in result

    def test_safe_field_names_keep_short_values(self):
        body = json.dumps(
            {
                "cache_key": "short-cache",
                "idempotency_key": "short-idem",
                "stop_token": "short-stop",
                "bos_token": "short-bos",
            }
        )
        result = redact_error_body(body)
        assert "short-cache" in result
        assert "short-idem" in result
        assert "short-stop" in result
        assert "short-bos" in result

    def test_safe_field_long_value_still_masked(self):
        assert HEX not in redact_error_body(json.dumps({"cache_key": HEX}))

    def test_authorization_without_scheme(self):
        assert S not in redact_error_body(f"Authorization: {S}")

    def test_api_key_header(self):
        assert S not in redact_error_body(f"api-key: {S}")

    def test_cookie_values(self):
        body = f"Cookie: session={S}; theme=light"
        result = redact_error_body(body)
        assert S not in result
        assert "light" not in result
        assert "session=[REDACTED]" in result

    def test_url_userinfo_password(self):
        body = f"https://user:{S}@up.example/v1"
        result = redact_error_body(body)
        assert S not in result
        assert "user:[REDACTED]@" in result

    @pytest.mark.parametrize(
        "body",
        [
            f"api_key => {S}",
            f"api_key := {S}",
            f"api_key:\n  - {S}",
            f"api_key -> {S}",
            f"api_key | {S}",
        ],
        ids=["arrow", "colon_equals", "yaml_list", "arrow_dash", "pipe"],
    )
    def test_b1_other_separators(self, body: str):
        assert S not in redact_error_body(body)

    def test_b2_random_keys_leave_no_fragment(self):
        import base64
        import random

        rng = random.Random(12345)
        keys: list[str] = []
        for _ in range(1000):
            raw = bytes(rng.getrandbits(8) for _ in range(rng.randint(24, 64)))
            kind = rng.randrange(3)
            if kind == 0:
                keys.append(raw.hex())
            elif kind == 1:
                keys.append(base64.b64encode(raw).decode("ascii"))
            else:
                keys.append(base64.urlsafe_b64encode(raw).decode("ascii"))
        for key in keys:
            for body in (f"opaque {key} end", json.dumps({"credential": key})):
                result = redact_error_body(body)
                for offset in range(0, len(key) - 7):
                    assert key[offset:offset + 8] not in result

    def test_b3_partial_token_dropped_before_mask(self):
        from app.log import REDACT_INPUT_LIMIT

        secret = "q" * 40
        body = ("word " * 816) + secret
        assert body.find(secret) < REDACT_INPUT_LIMIT
        assert body.find(secret) + len(secret) > REDACT_INPUT_LIMIT
        assert "qqqqqqqq" not in redact_error_body(body)

    def test_b3_patterns_and_redact_1mb_are_fast(self):
        import time

        from app.log import (
            _API_KEY_HEADER_RE,
            _ASSIGN_SECRET_RE,
            _AUTH_HEADER_RE,
            _BEARER_RE,
            _COOKIE_PAIR_RE,
            _COOKIE_RE,
            _JSON_ESC_SECRET_RE,
            _JSON_SECRET_RE,
            _JWT_RE,
            _LONG_KEY_RE,
            _SK_RE,
            _URL_USERINFO_RE,
            _X_API_KEY_RE,
        )

        million = 1_000_000
        pattern_inputs = [
            ("cookie_pair", _COOKIE_PAIR_RE, "Cookie: " + "a" * million),
            ("cookie", _COOKIE_RE, "Cookie: " + "a" * million),
            ("url_userinfo", _URL_USERINFO_RE, "http://u:" * (million // 9 + 1)),
            ("assign", _ASSIGN_SECRET_RE, "api_key" * (million // 7 + 1)),
            ("json", _JSON_SECRET_RE, '"api_key"' + (" " * million)),
            ("json_escaped", _JSON_ESC_SECRET_RE, '\\"api_key\\"' + "a" * million),
            ("auth", _AUTH_HEADER_RE, "Authorization: " + "a" * million),
            ("x_api_key", _X_API_KEY_RE, "x-api-key: " + "a" * million),
            ("api_key_header", _API_KEY_HEADER_RE, "api-key: " + "a" * million),
            ("bearer", _BEARER_RE, "Bearer " + "a" * million),
            ("sk", _SK_RE, "sk-" + "a" * million),
            ("jwt", _JWT_RE, "eyJ" + "a" * million),
            ("long_key", _LONG_KEY_RE, "a" * million),
            ("json_unclosed", _JSON_SECRET_RE, '"password": "' + "a" * million),
            ("json_backslashes", _JSON_SECRET_RE, '"password": "' + "\\" * million),
            (
                "assign_unclosed",
                _ASSIGN_SECRET_RE,
                'password="' + "a" * million,
            ),
        ]
        for name, pattern, text in pattern_inputs:
            assert len(text) >= million, name
            started = time.perf_counter()
            pattern.sub("", text)
            elapsed = time.perf_counter() - started
            assert elapsed < 0.5, f"{name} {elapsed:.3f}s"
        bodies = [
            "Cookie: " + "a" * million,
            "http://u:" * (million // 9 + 1),
            "a" * million,
            "api_key" * (million // 7 + 1),
            '"api_key"' + (" " * million),
            '"password": "' + "a" * million,
            '"password": "' + "\\" * million,
        ]
        for body in bodies:
            started = time.perf_counter()
            redact_error_body(body)
            elapsed = time.perf_counter() - started
            assert elapsed < 0.5, f"redact {elapsed:.3f}s"


class TestUpstreamErrorLog:
    @pytest.mark.asyncio
    async def test_provider_502_logs_fields_without_secrets(self, client, caplog):
        pair = resolve_models("extraction")
        assert pair is not None

        async def raise_502(*_args, **_kwargs):
            raise _status_error(
                502,
                _provider_payload(),
                headers={"request-id": PROVIDER_REQUEST_ID},
            )

        with caplog.at_level(logging.DEBUG):
            with patch("app.upstream._client") as mock_client:
                mock_client.chat.completions.create = AsyncMock(side_effect=raise_502)
                resp = await client.post(
                    "/v1/complete",
                    json={
                        "project": "cfo-autopilot",
                        "task_type": "extraction",
                        "system": "system",
                        "prompt": PROMPT,
                        "max_tokens": 16,
                        "request_id": "req-max-tokens-16",
                    },
                    headers=AUTH_HEADERS,
                )

        assert resp.status_code == 502
        assert resp.json()["detail"] == {
            "request_id": "req-max-tokens-16",
            "error_code": "MODEL_UNAVAILABLE",
        }
        assert "max_tokens too small" not in resp.text
        calls = mock_client.chat.completions.create.call_args_list
        assert [call.kwargs["model"] for call in calls] == [pair.primary, pair.fallback]
        assert calls[-1].kwargs["max_tokens"] == 16 + get_settings().reasoning_token_buffer

        entries = _upstream_entries(caplog)
        assert len(entries) == 1
        entry = entries[0]
        assert set(entry) == _LOG_FIELDS
        assert entry["event"] == "upstream_error"
        assert entry["request_id"] == "req-max-tokens-16"
        assert entry["provider_request_id"] == PROVIDER_REQUEST_ID
        assert entry["upstream_status"] == 502
        assert entry["model"] == pair.fallback
        assert entry["max_tokens"] == 16
        assert entry["task_type"] == "extraction"
        assert isinstance(entry["upstream_latency_ms"], int)
        assert entry["upstream_latency_ms"] >= 0
        assert "max_tokens too small" in entry["error_body"]
        assert len(entry["error_body"]) <= ERROR_BODY_LIMIT

        attempts = _attempt_entries(caplog)
        assert [level for level, _ in attempts] == [logging.WARNING, logging.WARNING]
        assert [payload["attempt"] for _, payload in attempts] == [1, 2]
        primary, fallback = (payload for _, payload in attempts)
        buffer = get_settings().reasoning_token_buffer
        assert primary["model"] == pair.primary
        assert primary["upstream_max_tokens"] == 16
        assert fallback["model"] == pair.fallback
        assert fallback["upstream_max_tokens"] == 16 + buffer
        assert set(primary) == _ATTEMPT_FIELDS
        assert set(fallback) == _ATTEMPT_FIELDS

        for secret in _secrets() + [PROMPT, AUTH_HEADERS["X-Internal-Secret"]]:
            assert secret not in caplog.text, secret
            assert secret not in resp.text, secret

    @pytest.mark.asyncio
    async def test_network_error_logs_error_type(self, client, caplog):
        pair = resolve_models("extraction")
        assert pair is not None

        def raise_timeout(*_args, **_kwargs):
            request = httpx.Request(
                "POST",
                "https://upstream.invalid/api/v1/chat/completions",
            )
            raise openai.APITimeoutError(request=request)

        with caplog.at_level(logging.DEBUG):
            with patch("app.upstream._client") as mock_client:
                mock_client.chat.completions.create = AsyncMock(side_effect=raise_timeout)
                resp = await client.post(
                    "/v1/complete",
                    json={
                        "project": "cfo-autopilot",
                        "task_type": "extraction",
                        "system": "system",
                        "prompt": "p",
                        "max_tokens": 256,
                        "request_id": "req-timeout",
                    },
                    headers=AUTH_HEADERS,
                )

        assert resp.status_code == 502
        assert resp.json()["detail"]["error_code"] == "MODEL_UNAVAILABLE"
        # primary дважды (сетевой retry) и один fallback.
        assert mock_client.chat.completions.create.call_count == 3
        attempts = _attempt_entries(caplog)
        assert [level for level, _ in attempts] == [logging.WARNING] * 3
        assert [payload["attempt"] for _, payload in attempts] == [1, 2, 3]
        assert [payload["upstream_status"] for _, payload in attempts] == ["APITimeoutError"] * 3
        entries = _upstream_entries(caplog)
        assert len(entries) == 1
        entry = entries[0]
        assert entry["upstream_status"] == "APITimeoutError"
        assert entry["provider_request_id"] is None
        assert entry["max_tokens"] == 256
        assert entry["task_type"] == "extraction"
        assert entry["model"] == pair.fallback
        assert entry["request_id"] == "req-timeout"
        assert entry["error_body"] == "Request timed out."
        assert isinstance(entry["upstream_latency_ms"], int)

    @pytest.mark.asyncio
    async def test_client_error_does_not_log_upstream_body(self, client, caplog):
        async def raise_400(*_args, **_kwargs):
            raise _status_error(400, {"error": {"api_key": FAKE_SK, "message": "bad"}})

        with caplog.at_level(logging.DEBUG):
            with patch("app.upstream._client") as mock_client:
                mock_client.chat.completions.create = AsyncMock(side_effect=raise_400)
                resp = await client.post(
                    "/v1/complete",
                    json={
                        "project": "cfo-autopilot",
                        "task_type": "extraction",
                        "system": "system",
                        "prompt": PROMPT,
                        "max_tokens": 16,
                    },
                    headers=AUTH_HEADERS,
                )

        assert resp.status_code == 422
        assert resp.json()["detail"]["error_code"] == "INVALID_REQUEST"
        assert mock_client.chat.completions.create.call_count == 1
        assert _upstream_entries(caplog) == []
        assert _attempt_entries(caplog) == []
        assert FAKE_SK not in caplog.text
        assert FAKE_SK not in resp.text
        assert PROMPT not in caplog.text

    @pytest.mark.asyncio
    async def test_502_then_success_logs_warning_and_returns_200(self, client, caplog):
        pair = resolve_models("extraction")
        assert pair is not None

        async def fail_then_ok(*_args, **_kwargs):
            if fail_then_ok.calls == 0:
                fail_then_ok.calls += 1
                raise _status_error(
                    502,
                    _provider_payload(),
                    headers={"request-id": PROVIDER_REQUEST_ID},
                )
            return _ok_response()

        fail_then_ok.calls = 0

        with caplog.at_level(logging.DEBUG):
            with patch("app.upstream._client") as mock_client:
                mock_client.chat.completions.create = AsyncMock(side_effect=fail_then_ok)
                resp = await client.post(
                    "/v1/complete",
                    json={
                        "project": "cfo-autopilot",
                        "task_type": "extraction",
                        "system": "system",
                        "prompt": PROMPT,
                        "max_tokens": 16,
                        "request_id": "req-fallback-ok",
                    },
                    headers=AUTH_HEADERS,
                )

        assert resp.status_code == 200
        assert resp.json()["request_id"] == "req-fallback-ok"
        assert resp.json()["content"] == "ok"
        assert resp.json()["model_actual"] == pair.fallback
        assert mock_client.chat.completions.create.call_count == 2
        # Клиент получил 200 — итоговой записи 502 нет.
        assert _upstream_entries(caplog) == []

        attempts = _attempt_entries(caplog)
        assert len(attempts) == 1
        level, entry = attempts[0]
        assert level == logging.WARNING
        assert set(entry) == _ATTEMPT_FIELDS
        assert entry["event"] == "upstream_attempt"
        assert entry["attempt"] == 1
        assert entry["request_id"] == "req-fallback-ok"
        assert entry["provider_request_id"] == PROVIDER_REQUEST_ID
        assert entry["upstream_status"] == 502
        assert entry["model"] == pair.primary
        assert entry["max_tokens"] == 16
        assert entry["upstream_max_tokens"] == 16
        assert entry["task_type"] == "extraction"
        assert isinstance(entry["upstream_latency_ms"], int)
        assert entry["upstream_latency_ms"] >= 0
        assert "max_tokens too small" in entry["error_body"]
        assert len(entry["error_body"]) <= ERROR_BODY_LIMIT

        for secret in _secrets() + [PROMPT, AUTH_HEADERS["X-Internal-Secret"]]:
            assert secret not in caplog.text, secret
            assert secret not in resp.text, secret
            assert secret not in entry["error_body"], secret

    @pytest.mark.asyncio
    async def test_e2e_502_short_access_token_not_in_logs(self, client, caplog):
        payload = {"error": {"message": "bad", "access_token": S}}

        async def raise_502(*_args, **_kwargs):
            raise _status_error(502, payload)

        with caplog.at_level(logging.DEBUG):
            with patch("app.upstream._client") as mock_client:
                mock_client.chat.completions.create = AsyncMock(side_effect=raise_502)
                resp = await client.post(
                    "/v1/complete",
                    json={
                        "project": "cfo-autopilot",
                        "task_type": "extraction",
                        "system": "system",
                        "prompt": "p",
                        "max_tokens": 16,
                        "request_id": "req-access-token",
                    },
                    headers=AUTH_HEADERS,
                )

        assert resp.status_code == 502
        assert resp.json()["detail"]["error_code"] == "MODEL_UNAVAILABLE"
        assert _attempt_entries(caplog)
        assert _upstream_entries(caplog)
        assert S not in caplog.text
        assert S not in resp.text

    @pytest.mark.asyncio
    async def test_log_failure_still_returns_502(self, client, monkeypatch):
        def explode(*_args, **_kwargs):
            raise RuntimeError("log broken")

        monkeypatch.setattr("app.upstream.log_upstream_error", explode)

        async def raise_502(*_args, **_kwargs):
            raise _status_error(502, {"error": {"access_token": S}})

        with patch("app.upstream._client") as mock_client:
            mock_client.chat.completions.create = AsyncMock(side_effect=raise_502)
            resp = await client.post(
                "/v1/complete",
                json={
                    "project": "cfo-autopilot",
                    "task_type": "extraction",
                    "system": "system",
                    "prompt": "p",
                    "max_tokens": 16,
                },
                headers=AUTH_HEADERS,
            )

        assert resp.status_code == 502
        assert resp.json()["detail"]["error_code"] == "MODEL_UNAVAILABLE"
        assert S not in resp.text

    @pytest.mark.asyncio
    async def test_stream_502_logs_redacted_body(self, client, caplog):
        payload = {"error": {"message": "bad", "access_token": S}}

        async def raise_502(*_args, **_kwargs):
            raise _status_error(502, payload)

        with caplog.at_level(logging.DEBUG):
            with patch("app.upstream._client") as mock_client:
                mock_client.chat.completions.create = AsyncMock(side_effect=raise_502)
                async with client.stream(
                    "POST",
                    "/v1/complete/stream",
                    json={
                        "project": "grill",
                        "task_type": "chat",
                        "system": "system",
                        "prompt": "p",
                        "max_tokens": 16,
                        "request_id": "req-stream-502",
                    },
                    headers=AUTH_HEADERS,
                ) as resp:
                    assert resp.status_code == 200
                    streamed = "".join([chunk async for chunk in resp.aiter_text()])

        assert '"error_code": "MODEL_UNAVAILABLE"' in streamed
        assert S not in streamed
        assert S not in caplog.text
        _assert_log_has_no_secret(caplog, S)
        attempts = _attempt_entries(caplog)
        assert attempts
        assert attempts[0][0] == logging.WARNING
        assert attempts[0][1]["request_id"] == "req-stream-502"
        assert _upstream_entries(caplog)

    @pytest.mark.asyncio
    async def test_w1_redact_failure_complete_hides_body(self, client, caplog):
        caplog.set_level(logging.DEBUG)
        payload = {"error": {"message": "bad", "access_token": S}}

        async def raise_502(*_args, **_kwargs):
            raise _upstream_502_with_body(payload)

        with patch("app.log.redact_error_body", side_effect=RuntimeError("boom-redact")):
            with patch("app.upstream._client") as mock_client:
                mock_client.chat.completions.create = AsyncMock(side_effect=raise_502)
                resp = await client.post(
                    "/v1/complete",
                    json={
                        "project": "cfo-autopilot",
                        "task_type": "extraction",
                        "system": "system",
                        "prompt": "p",
                        "max_tokens": 16,
                        "request_id": "req-redact-boom",
                    },
                    headers=AUTH_HEADERS,
                )

        assert resp.status_code == 502
        assert resp.json()["detail"]["error_code"] == "MODEL_UNAVAILABLE"
        assert S not in resp.text
        _assert_log_has_no_secret(caplog, S)
        assert "request_id=req-redact-boom" in caplog.text
        assert "upstream_status=502" in caplog.text

    @pytest.mark.asyncio
    async def test_w1_redact_failure_stream_hides_body(self, client, caplog):
        caplog.set_level(logging.DEBUG)
        payload = {"error": {"message": "bad", "access_token": S}}

        async def raise_502(*_args, **_kwargs):
            raise _upstream_502_with_body(payload)

        with patch("app.log.redact_error_body", side_effect=RuntimeError("boom-redact")):
            with patch("app.upstream._client") as mock_client:
                mock_client.chat.completions.create = AsyncMock(side_effect=raise_502)
                async with client.stream(
                    "POST",
                    "/v1/complete/stream",
                    json={
                        "project": "grill",
                        "task_type": "chat",
                        "system": "system",
                        "prompt": "p",
                        "max_tokens": 16,
                        "request_id": "req-stream-redact-boom",
                    },
                    headers=AUTH_HEADERS,
                ) as resp:
                    assert resp.status_code == 200
                    streamed = "".join([chunk async for chunk in resp.aiter_text()])

        assert '"error_code": "MODEL_UNAVAILABLE"' in streamed
        assert S not in streamed
        _assert_log_has_no_secret(caplog, S)

    @pytest.mark.asyncio
    async def test_w1_log_upstream_error_failure_hides_body(self, client, caplog):
        caplog.set_level(logging.DEBUG)
        payload = {"error": {"message": "bad", "access_token": S}}

        def explode(*_args, **_kwargs):
            raise RuntimeError("boom-log")

        async def raise_502(*_args, **_kwargs):
            raise _upstream_502_with_body(payload)

        with patch("app.upstream.log_upstream_error", side_effect=explode):
            with patch("app.upstream._client") as mock_client:
                mock_client.chat.completions.create = AsyncMock(side_effect=raise_502)
                resp = await client.post(
                    "/v1/complete",
                    json={
                        "project": "cfo-autopilot",
                        "task_type": "extraction",
                        "system": "system",
                        "prompt": "p",
                        "max_tokens": 16,
                    },
                    headers=AUTH_HEADERS,
                )

        assert resp.status_code == 502
        assert resp.json()["detail"]["error_code"] == "MODEL_UNAVAILABLE"
        assert S not in resp.text
        _assert_log_has_no_secret(caplog, S)

    @pytest.mark.asyncio
    async def test_w1_log_upstream_error_failure_stream_hides_body(self, client, caplog):
        caplog.set_level(logging.DEBUG)
        payload = {"error": {"message": "bad", "access_token": S}}

        def explode(*_args, **_kwargs):
            raise RuntimeError("boom-log")

        async def raise_502(*_args, **_kwargs):
            raise _upstream_502_with_body(payload)

        with patch("app.upstream.log_upstream_error", side_effect=explode):
            with patch("app.upstream._client") as mock_client:
                mock_client.chat.completions.create = AsyncMock(side_effect=raise_502)
                async with client.stream(
                    "POST",
                    "/v1/complete/stream",
                    json={
                        "project": "grill",
                        "task_type": "chat",
                        "system": "system",
                        "prompt": "p",
                        "max_tokens": 16,
                    },
                    headers=AUTH_HEADERS,
                ) as resp:
                    assert resp.status_code == 200
                    streamed = "".join([chunk async for chunk in resp.aiter_text()])

        assert '"error_code": "MODEL_UNAVAILABLE"' in streamed
        assert S not in streamed
        _assert_log_has_no_secret(caplog, S)

    @pytest.mark.asyncio
    async def test_runtime_error_in_stream_logs_traceback(self, client, caplog):
        async def boom(*_args, **_kwargs):
            raise RuntimeError("plain-boom")
            yield None

        with caplog.at_level(logging.DEBUG):
            with patch("app.main.stream_complete", boom):
                async with client.stream(
                    "POST",
                    "/v1/complete/stream",
                    json={
                        "project": "grill",
                        "task_type": "chat",
                        "system": "system",
                        "prompt": "p",
                        "max_tokens": 16,
                    },
                    headers=AUTH_HEADERS,
                ) as resp:
                    assert resp.status_code == 200
                    streamed = "".join([chunk async for chunk in resp.aiter_text()])
        assert "STREAM_INTERRUPTED" in streamed
        assert "plain-boom" in caplog.text
        assert "Traceback" in caplog.text
        assert any(record.exc_info for record in caplog.records)

    @pytest.mark.asyncio
    async def test_upstream_502_does_not_log_traceback(self, client, caplog):
        caplog.set_level(logging.DEBUG)
        payload = {"error": {"message": "bad", "access_token": S}}

        async def raise_502(*_args, **_kwargs):
            raise _upstream_502_with_body(payload)

        with patch("app.upstream._client") as mock_client:
            mock_client.chat.completions.create = AsyncMock(side_effect=raise_502)
            resp = await client.post(
                "/v1/complete",
                json={
                    "project": "cfo-autopilot",
                    "task_type": "extraction",
                    "system": "system",
                    "prompt": "p",
                    "max_tokens": 16,
                },
                headers=AUTH_HEADERS,
            )
        assert resp.status_code == 502
        _assert_log_has_no_secret(caplog, S)
        assert "Error code: 502" not in caplog.text


_MARK = "QAFAKEprefix"
_ODD_PASSWORD = f"{_MARK}!pa$$-w0rd%x"


class TestValueIsMaskedWhole:
    @pytest.mark.parametrize(
        "body",
        [
            f"password={_ODD_PASSWORD}",
            f'password="{_ODD_PASSWORD}"',
            f"password:\n  - {_ODD_PASSWORD}",
            f'password="{_MARK} secret words"',
            f"password=`{_ODD_PASSWORD}`",
            f"password=“{_ODD_PASSWORD}”",
            f"password=«{_ODD_PASSWORD}»",
        ],
        ids=[
            "bare_symbols",
            "quoted_symbols",
            "yaml_symbols",
            "quoted_words",
            "backticks",
            "curly_quotes",
            "guillemets",
        ],
    )
    def test_b1_whole_value(self, body: str):
        result = redact_error_body(body)
        assert _ODD_PASSWORD not in result
        assert f"{_MARK} secret words" not in result
        assert "pa$$" not in result

    def test_b1_json_escapes(self):
        raw = '{"password": "QAFAKE\\"mid\\\\end\\/x\\u041f"}'
        result = redact_error_body(raw)
        assert "QAFAKE" not in result
        assert "\\u041f" not in result
        cyr = json.dumps({"password": "Привет"}, ensure_ascii=True)
        assert "\\u041f" not in redact_error_body(cyr)
        assert "Привет" not in redact_error_body(cyr)

    def test_b1_long_value_and_long_number(self):
        long_value = "QAFAKE" + ("x" * 600)
        digits = "9" * 40
        assert long_value not in redact_error_body(f"password={long_value}")
        assert long_value not in redact_error_body(f'password="{long_value}"')
        assert digits not in redact_error_body('{"password": ' + digits + "}")

    def test_userinfo_cut_keeps_at_so_password_is_masked(self):
        from app.log import REDACT_INPUT_LIMIT

        password = "QAFAKEsecret_7x9"
        marker = "https://u:" + password
        # Длинный токен, затем URL. «@» стоит ровно на границе 4096.
        prefix = "a" * (REDACT_INPUT_LIMIT - len(marker) - 1)
        body = prefix + "\n" + marker + "@host/x"
        assert body.index("@") == REDACT_INPUT_LIMIT
        assert password not in redact_error_body(body)


class TestLogRequestFailureHidesUpstreamBody:
    @pytest.mark.asyncio
    async def test_non_stream_log_request_failure(self, client, caplog, monkeypatch):
        async def boom(**_kwargs):
            raise RuntimeError("db-down")

        monkeypatch.setattr("app.main.log_request", boom)
        payload = {"error": {"message": "bad", "access_token": S}}

        async def raise_502(*_args, **_kwargs):
            raise _upstream_502_with_body(payload)

        caplog.set_level(logging.DEBUG)
        with patch("app.upstream._client") as mock_client:
            mock_client.chat.completions.create = AsyncMock(side_effect=raise_502)
            resp = await client.post(
                "/v1/complete",
                json={
                    "project": "cfo-autopilot",
                    "task_type": "extraction",
                    "system": "system",
                    "prompt": "p",
                    "max_tokens": 16,
                    "request_id": "req-db-down",
                },
                headers=AUTH_HEADERS,
            )
        assert resp.status_code == 502
        assert resp.content == (
            b'{"detail":{"request_id":"req-db-down","error_code":"MODEL_UNAVAILABLE"}}'
        )
        _assert_log_has_no_secret(caplog, S)
        assert "Error code: 502" not in caplog.text

    @pytest.mark.asyncio
    async def test_stream_log_request_failure(self, client, caplog, monkeypatch):
        async def boom(**_kwargs):
            raise RuntimeError("db-down")

        monkeypatch.setattr("app.main.log_request", boom)
        payload = {"error": {"message": "bad", "access_token": S}}

        async def raise_502(*_args, **_kwargs):
            raise _upstream_502_with_body(payload)

        caplog.set_level(logging.DEBUG)
        with patch("app.upstream._client") as mock_client:
            mock_client.chat.completions.create = AsyncMock(side_effect=raise_502)
            async with client.stream(
                "POST",
                "/v1/complete/stream",
                json={
                    "project": "grill",
                    "task_type": "chat",
                    "system": "system",
                    "prompt": "p",
                    "max_tokens": 16,
                },
                headers=AUTH_HEADERS,
            ) as resp:
                assert resp.status_code == 200
                streamed = "".join([chunk async for chunk in resp.aiter_text()])
        assert '"error_code": "MODEL_UNAVAILABLE"' in streamed
        assert S not in streamed
        _assert_log_has_no_secret(caplog, S)
        assert "Error code: 502" not in caplog.text
