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
# До регулярных выражений обрезаем вход: иначе длинное тело блокирует event loop.
REDACT_INPUT_LIMIT = 4096
REDACTED = "[REDACTED]"

# Короче этого порога секрет из конфига не вырезаем подстрокой: иначе значение
# вроде пароля "test" замаскирует обычные слова в тексте ошибки.
_MIN_CONFIG_SECRET_LENGTH = 8

# Имя поля заканчивается на key/token/secret/password/authorization.
# Префикс не длиннее 64: иначе [\w-]* на большом тексте даёт квадратичный поиск.
_SECRET_SUFFIX = "authorization|password|secret|token|key"
_SECRET_NAME = rf"[A-Za-z0-9_-]{{0,64}}(?:{_SECRET_SUFFIX})"
# Кавычки: всё до пары, с экранированием. Без пары — до конца строки.
# Вход уже обрезан до 4096, повтор тоже ограничен, чтобы 1 МБ не разъехался.
_QUOTED_VALUE = (
    r'"(?:[^"\\\r\n]|\\.){0,4096}(?:"|(?=[\r\n])|$)'
    r"|'(?:[^'\\\r\n]|\\.){0,4096}(?:'|(?=[\r\n])|$)"
    r"|`(?:[^`\\\r\n]|\\.){0,4096}(?:`|(?=[\r\n])|$)"
    r"|“(?:[^”\\\r\n]|\\.){0,4096}(?:”|(?=[\r\n])|$)"
    r"|«(?:[^»\\\r\n]|\\.){0,4096}(?:»|(?=[\r\n])|$)"
)
# Без кавычек: до пробела, переноса, , ; & } ] или конца.
_BARE_VALUE = r"[^\s,;&}\]]{1,4096}"
_JSON_VALUE = rf'(?:{_QUOTED_VALUE}|-?\d{{1,4096}}(?:\.\d{{1,4096}})?)'
_JSON_SECRET_RE = re.compile(
    rf'"(?P<key>{_SECRET_NAME})"[ \t]{{0,16}}:[ \t]{{0,16}}{_JSON_VALUE}',
    re.IGNORECASE,
)
# То же поле, когда JSON экранирован внутри строки: \"api_key\": \"...\".
_JSON_ESC_SECRET_RE = re.compile(
    rf'\\"(?P<key>{_SECRET_NAME})\\"[ \t]{{0,16}}:[ \t]{{0,16}}'
    rf'\\"(?:[^"\\]|\\.){{0,4096}}(?:\\"|$)',
    re.IGNORECASE,
)
# Имена, которые только похожи на секрет. Короткое значение не трогаем.
_SAFE_FIELD_NAMES = frozenset(
    {"cache_key", "idempotency_key", "stop_token", "bos_token"}
)
# После имени нужен = : > | или -. Иначе «token limit» сотрёт следующее слово.
# Пробелов вокруг разделителя — не больше 16. Значение маскируется целиком.
_ASSIGN_SECRET_RE = re.compile(
    rf"(?<![A-Za-z0-9_])"
    rf"(?P<q>')?(?P<key>{_SECRET_NAME})(?(q)')"
    rf"(?P<sep>(?:[ \t]{{0,16}}[:=|>-][ \t\r\n:=|>-]{{0,16}}))"
    rf"(?:{_QUOTED_VALUE}|{_BARE_VALUE})",
    re.IGNORECASE,
)
# Схема необязательна: «Authorization: Bearer …» и «Authorization: <токен>».
_AUTH_HEADER_RE = re.compile(
    r"(?i)(\bAuthorization[ \t]{0,4}:[ \t]{0,4})"
    r"(?:[A-Za-z][A-Za-z0-9._+-]{0,32}[ \t]{1,4})?"
    r"[^\s,\"']{1,512}"
)
_X_API_KEY_RE = re.compile(
    r"(?i)(\bx-api-key[ \t]{0,4}:[ \t]{0,4})[^\s,\"']{1,512}"
)
_API_KEY_HEADER_RE = re.compile(
    r"(?i)(\bapi-key[ \t]{0,4}:[ \t]{0,4})[^\s,\"']{1,512}"
)
_COOKIE_RE = re.compile(r"(?i)(\bCookie[ \t]{0,4}:[ \t]{0,4})([^\r\n]{0,4096})")
# Левая граница, чтобы на строке без «=» не перечитывать её с каждой позиции.
_COOKIE_PAIR_RE = re.compile(
    r"(?<![^\s;])([^\s;=]{1,128})=([^;\s]{1,512})"
)
# user:password@host. Поиск якорится на «://», длины ограничены.
_URL_USERINFO_RE = re.compile(
    r"(?<![A-Za-z0-9+.-])"
    r"([a-zA-Z][a-zA-Z0-9+.-]{1,16}://[^/\s:@]{1,128}:)"
    r"(?>[^@\s]{1,256})@"
)
_JWT_RE = re.compile(
    r"eyJ[A-Za-z0-9_-]{1,256}\.eyJ[A-Za-z0-9_-]{1,256}\.[A-Za-z0-9_-]{1,256}"
)
_BEARER_RE = re.compile(r"(?i)\bBearer[ \t]{1,4}[^\s,\"']{1,512}")
_SK_RE = re.compile(r"\bsk-[A-Za-z0-9_\-]{4,256}")
# «/» и «=» внутри токена, иначе base64 рвётся на куски короче 32.
# «-» в конце класса — литерал, диапазон /= не образуется.
_LONG_KEY_RE = re.compile(
    r"(?<![A-Za-z0-9+_/=-])[A-Za-z0-9+_/=-]{32,}(?![A-Za-z0-9+_/=-])"
)
_UUID_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)
_BENIGN_LONG_TOKENS = frozenset(
    {"upstream_connect_error_or_disconnect_reset_before_headers"}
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
    if _is_safe_field(match.group("key")):
        return match.group(0)
    return f'"{match.group("key")}": "{REDACTED}"'


def _mask_escaped_json_secret(match: re.Match[str]) -> str:
    if _is_safe_field(match.group("key")):
        return match.group(0)
    return f'\\"{match.group("key")}\\": \\"{REDACTED}\\"'


def _is_safe_field(name: str) -> bool:
    return name.lower() in _SAFE_FIELD_NAMES


def _mask_assign_secret(match: re.Match[str]) -> str:
    key = match.group("key")
    if _is_safe_field(key):
        return match.group(0)
    quote = match.group("q") or ""
    return f"{quote}{key}{quote}{match.group('sep')}{REDACTED}"


def _mask_prefix(match: re.Match[str]) -> str:
    return f"{match.group(1)}{REDACTED}"


def _mask_cookie(match: re.Match[str]) -> str:
    values = _COOKIE_PAIR_RE.sub(
        lambda pair: f"{pair.group(1)}={REDACTED}",
        match.group(2),
    )
    return f"{match.group(1)}{values}"


def _mask_url_userinfo(match: re.Match[str]) -> str:
    return f"{match.group(1)}{REDACTED}@"


_PATH_SEGMENT_RE = re.compile(r"[A-Za-z0-9._-]{1,24}")
_CHATCMPL_RE = re.compile(r"chatcmpl-[A-Za-z0-9]{1,40}")


def _is_model_path(token: str) -> bool:
    """Путь модели: несколько коротких сегментов, не любой текст со слэшем."""
    if token.count("/") < 2 or "-" not in token and "." not in token:
        return False
    parts = token.split("/")
    for part in parts:
        if _PATH_SEGMENT_RE.fullmatch(part) is None:
            return False
    return True


def _mask_long_key(match: re.Match[str]) -> str:
    token = match.group(0)
    if token.lower() in _BENIGN_LONG_TOKENS:
        return token
    if _CHATCMPL_RE.fullmatch(token):
        return token
    if _UUID_RE.fullmatch(token):
        return token
    if _is_model_path(token):
        return token
    return REDACTED


def _is_token_char(char: str) -> bool:
    return char.isalnum() or char in "_+/=-"


# Если разрез пришёлся ровно перед «@», пароль в ://user:pass иначе остаётся без маски.
_USERINFO_BEFORE_AT = re.compile(
    r"[a-zA-Z][a-zA-Z0-9+.-]{1,16}://[^/\s:@]{1,128}:[^\s/@]*$"
)


def _truncate_safely(text: str, limit: int) -> str:
    """Обрезка не оставляет хвост токена, разрезанного ровно на границе."""
    if len(text) <= limit:
        return text
    if text[limit] == "@" and _USERINFO_BEFORE_AT.search(text[:limit]):
        return text[: limit + 1]
    if not (_is_token_char(text[limit - 1]) and _is_token_char(text[limit])):
        return text[:limit]
    cut = limit
    while cut > 0 and _is_token_char(text[cut - 1]):
        cut -= 1
    if cut == 0:
        return REDACTED
    return text[:cut]


def redact_error_body(body: str, *, limit: int = ERROR_BODY_LIMIT) -> str:
    """Маскирует секреты в тексте ошибки и обрезает результат до limit символов.

    Сначала секреты, потом обрезка: иначе ключ на границе limit остался бы префиксом.
    """
    if not body:
        return ""

    redacted = _truncate_safely(body, REDACT_INPUT_LIMIT)
    for secret in _config_secrets():
        redacted = redacted.replace(secret, REDACTED)
    redacted = _JWT_RE.sub(REDACTED, redacted)
    redacted = _AUTH_HEADER_RE.sub(_mask_prefix, redacted)
    redacted = _X_API_KEY_RE.sub(_mask_prefix, redacted)
    redacted = _API_KEY_HEADER_RE.sub(_mask_prefix, redacted)
    redacted = _COOKIE_RE.sub(_mask_cookie, redacted)
    redacted = _URL_USERINFO_RE.sub(_mask_url_userinfo, redacted)
    redacted = _BEARER_RE.sub(f"Bearer {REDACTED}", redacted)
    redacted = _SK_RE.sub(REDACTED, redacted)
    redacted = _JSON_ESC_SECRET_RE.sub(_mask_escaped_json_secret, redacted)
    redacted = _JSON_SECRET_RE.sub(_mask_json_secret, redacted)
    redacted = _ASSIGN_SECRET_RE.sub(_mask_assign_secret, redacted)
    redacted = _LONG_KEY_RE.sub(_mask_long_key, redacted)
    return _truncate_safely(redacted, limit)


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
    except Exception as exc:
        # Без exc_info: сцепленный InternalServerError хранит сырое тело апстрима.
        logger.error(
            "Не удалось записать структурный лог ошибки апстрима "
            "(%s, request_id=%s, upstream_status=%s)",
            type(exc).__name__,
            request_id,
            upstream_status,
        )
