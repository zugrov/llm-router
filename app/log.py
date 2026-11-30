"""
Логирование запросов в request_log и структурные записи об ошибках апстрима.

В request_log — только метаданные, без сырого prompt/response, без X-Internal-Secret
и без ROUTERAI_API_KEY. Схема таблицы — db/init.sql.

Каждая неудачная попытка с 5xx или сетевой ошибкой пишется в логгер llm_router
(тот же, что в app/main.py) на уровне WARNING — даже если retry или fallback
потом успешен. Когда попытки исчерпаны, дополнительно пишется итоговая запись
ERROR: для POST /v1/complete это ответ 502, для стрима — MODEL_UNAVAILABLE.
В обеих записях тело обрезано и без секретов.
"""
from __future__ import annotations

import json
import logging
import re
import uuid

from sqlalchemy import text
from sqlalchemy.engine.url import make_url

from app.config import get_settings
from app.db import async_session

logger = logging.getLogger("llm_router")

# Тело ошибки в логе: после маскирования секретов оставляем не больше этого.
ERROR_BODY_LIMIT = 500
REDACTED = "[REDACTED]"

# Короче этого порога секрет из конфига не вырезаем подстрокой: иначе значение
# вроде пароля "test" замаскирует обычные слова в тексте ошибки.
_MIN_CONFIG_SECRET_LENGTH = 8

# Имя поля заканчивается на key/token/secret/password/authorization.
# Префикс не длиннее 64: иначе [\w-]* на большом тексте даёт квадратичный поиск.
_SECRET_SUFFIX = "authorization|password|secret|token|key"
_SECRET_NAME = rf"[A-Za-z0-9_-]{{0,64}}(?:{_SECRET_SUFFIX})"
_JSON_VALUE = r'(?:"(?:[^"\\]|\\.)*"|-?\d+(?:\.\d+)?)'
_JSON_SECRET_RE = re.compile(
    rf'"(?P<key>{_SECRET_NAME})"\s*:\s*{_JSON_VALUE}',
    re.IGNORECASE,
)
# То же поле, когда JSON экранирован внутри строки: \"api_key\": \"...\".
_JSON_ESC_SECRET_RE = re.compile(
    rf'\\"(?P<key>{_SECRET_NAME})\\"\s*:\s*'
    rf'(?:\\"(?:[^"\\]|\\.)*\\"|\d+(?:\.\d+)?)',
    re.IGNORECASE,
)
# key=value и в query, и в тексте, без обязательных ? или &.
_ASSIGN_SECRET_RE = re.compile(
    rf"(?<![A-Za-z0-9_-])(?P<key>{_SECRET_NAME})=[^&#\s\"']*",
    re.IGNORECASE,
)
_AUTH_HEADER_RE = re.compile(
    r"(?i)(\bAuthorization\s*:\s*[A-Za-z][A-Za-z0-9._+-]*\s+)[^\s,\"']+"
)
_X_API_KEY_RE = re.compile(r"(?i)(\bx-api-key\s*:\s*)[^\s,\"']+")
# Atomic group: на длинной строке без точек не перебираем откат.
_JWT_RE = re.compile(
    r"(?>eyJ[A-Za-z0-9_-]+)\.(?>eyJ[A-Za-z0-9_-]+)\.[A-Za-z0-9_-]+"
)
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[^\s,\"']+")
_SK_RE = re.compile(r"\bsk-[A-Za-z0-9_\-]{4,}")
# Длинный токен маскируем только если в нём есть заглавная или «+».
# «/» в класс не входит: иначе путь модели склеивается в один токен.
# snake_case без заглавных и id chatcmpl-... остаются как есть.
_LONG_KEY_RE = re.compile(
    r"(?<![A-Za-z0-9_+=-])[A-Za-z0-9_+=-]{32,}(?![A-Za-z0-9_+=-])"
)


async def log_request(
    *,
    request_id: str,
    project: str,
    task_type: str,
    model_requested: str,
    model_actual: str | None,
    input_tokens: int,
    output_tokens: int,
    total_tokens: int,
    estimated_cost_rub: float | None,
    cost_source: str,
    status: str,
    latency_ms: int,
) -> None:
    async with async_session() as session:
        await session.execute(
            text(
                "INSERT INTO request_log ("
                "id, request_id, project, task_type, model_requested, model_actual, "
                "input_tokens, output_tokens, total_tokens, estimated_cost_rub, cost_source, "
                "status, latency_ms"
                ") VALUES ("
                ":id, :request_id, :project, :task_type, :model_requested, :model_actual, "
                ":input_tokens, :output_tokens, :total_tokens, :estimated_cost_rub, :cost_source, "
                ":status, :latency_ms"
                ")"
            ),
            {
                "id": uuid.uuid4(),
                "request_id": request_id,
                "project": project,
                "task_type": task_type,
                "model_requested": model_requested,
                "model_actual": model_actual,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "estimated_cost_rub": estimated_cost_rub,
                "cost_source": cost_source,
                "status": status,
                "latency_ms": latency_ms,
            },
        )
        await session.commit()


def _config_secrets() -> list[str]:
    """Значения ключей, которые роутер сам знает. Длинные — первыми."""
    settings = get_settings()
    values = [settings.routerai_api_key, settings.internal_secret]
    try:
        password = make_url(settings.database_url).password
    except Exception:
        password = None
    if isinstance(password, str):
        values.append(password)

    unique: list[str] = []
    seen: set[str] = set()
    for value in sorted(values, key=len, reverse=True):
        if not isinstance(value, str) or len(value) < _MIN_CONFIG_SECRET_LENGTH:
            continue
        if value in seen:
            continue
        seen.add(value)
        unique.append(value)
    return unique


def _mask_json_secret(match: re.Match[str]) -> str:
    return f'"{match.group("key")}": "{REDACTED}"'


def _mask_escaped_json_secret(match: re.Match[str]) -> str:
    return f'\\"{match.group("key")}\\": \\"{REDACTED}\\"'


def _mask_assign_secret(match: re.Match[str]) -> str:
    return f"{match.group('key')}={REDACTED}"


def _mask_prefix(match: re.Match[str]) -> str:
    return f"{match.group(1)}{REDACTED}"


def _mask_long_key(match: re.Match[str]) -> str:
    token = match.group(0)
    if any(char.isupper() or char == "+" for char in token):
        return REDACTED
    return token


def redact_error_body(body: str, *, limit: int = ERROR_BODY_LIMIT) -> str:
    """Маскирует секреты в тексте ошибки и обрезает результат до limit символов.

    Сначала секреты, потом обрезка: иначе ключ на границе limit остался бы префиксом.
    """
    if not body:
        return ""

    redacted = body
    for secret in _config_secrets():
        redacted = redacted.replace(secret, REDACTED)
    redacted = _JWT_RE.sub(REDACTED, redacted)
    redacted = _AUTH_HEADER_RE.sub(_mask_prefix, redacted)
    redacted = _X_API_KEY_RE.sub(_mask_prefix, redacted)
    redacted = _BEARER_RE.sub(f"Bearer {REDACTED}", redacted)
    redacted = _SK_RE.sub(REDACTED, redacted)
    redacted = _JSON_ESC_SECRET_RE.sub(_mask_escaped_json_secret, redacted)
    redacted = _JSON_SECRET_RE.sub(_mask_json_secret, redacted)
    redacted = _ASSIGN_SECRET_RE.sub(_mask_assign_secret, redacted)
    redacted = _LONG_KEY_RE.sub(_mask_long_key, redacted)
    if len(redacted) > limit:
        return redacted[:limit]
    return redacted


def _redact_provider_request_id(value: str | None) -> str | None:
    """Id из заголовка нужен целиком. Вырезаем только секреты, известные из конфига."""
    if not value:
        return None
    redacted = value
    for secret in _config_secrets():
        redacted = redacted.replace(secret, REDACTED)
    return redacted


def log_upstream_error(
    *,
    request_id: str | None,
    task_type: str,
    model: str | None,
    max_tokens: int | None,
    upstream_status: int | str | None,
    error_body: str,
    upstream_latency_ms: int | None,
    provider_request_id: str | None,
    level: int = logging.ERROR,
    event: str = "upstream_error",
    attempt: int | None = None,
    upstream_max_tokens: int | None = None,
) -> None:
    """Одна JSON-строка в логгер llm_router. Не бросает исключений наружу.

    Итог при 502 клиенту — event=upstream_error, уровень ERROR.
    Отдельная попытка — event=upstream_attempt, уровень WARNING: тогда же
    пишутся attempt и upstream_max_tokens (лимит, реально ушедший в вызов).
    """
    try:
        if not request_id:
            request_id = str(uuid.uuid4())
        payload: dict[str, object] = {
            "event": event,
            "request_id": request_id,
            "provider_request_id": _redact_provider_request_id(provider_request_id),
            "upstream_status": upstream_status,
            "error_body": redact_error_body(error_body),
            "model": model,
            "max_tokens": max_tokens,
        }
        if upstream_max_tokens is not None:
            payload["upstream_max_tokens"] = upstream_max_tokens
        payload["task_type"] = task_type
        payload["upstream_latency_ms"] = upstream_latency_ms
        if attempt is not None:
            payload["attempt"] = attempt
        logger.log(level, "%s", json.dumps(payload, ensure_ascii=False))
    except Exception:
        logger.exception("Не удалось записать структурный лог ошибки апстрима")
