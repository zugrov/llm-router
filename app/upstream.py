"""
Вызов RouterAI через AsyncOpenAI + retry/fallback state machine.

Политика (см. план llm_router_через_routerai):
- НЕ ретраим и НЕ переключаем модель на 400/401/402/403/404/422 — это ошибки клиентского
  запроса, смена модели их не исправит. Отдаём NonRetryableUpstreamError сразу.
- Fallback на другую модель разрешён только для 408/429/500/502/503/504 и сетевых ошибок
  (APITimeoutError, APIConnectionError, RateLimitError, APIStatusError с одним из этих статусов).
- APIStatusError означает, что RouterAI уже завершил свой внутренний provider fallback и всё
  равно вернул финальную ошибку -> сразу переключаем модель, без повтора той же модели.
- APITimeoutError/APIConnectionError означает, что неясно, дошёл ли запрос до RouterAI вообще ->
  даём ОДНУ повторную попытку той же модели, и только затем переключаем модель.
- Лимиты на один request_id: максимум 2 разные модели, максимум 3 внешних запроса суммарно.
- Reasoning-модели (напр. deepseek-v4-pro-0813) могут потратить весь max_tokens на reasoning
  и вернуть пустой content с finish_reason="length" при HTTP 200 — это техническая ошибка,
  приравниваем к сбою, требующему переключения модели.

Стриминг (stream_complete) следует той же политике с одним отличием: fallback/retry
возможен только пока клиенту не отдано ни одного chunk. После первого chunk откат
модели невозможен (клиент уже увидел частичный ответ) — при сбое поток завершается
событием ошибки.

Каждая попытка с 5xx или сетевой ошибкой пишет WARNING (см. app/log.py),
даже если следующая попытка успешна. Когда попытки исчерпаны, дополнительно
пишется итоговая запись: POST /v1/complete отвечает 502, стрим — MODEL_UNAVAILABLE.
"""
from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from enum import Enum

import openai
from openai import AsyncOpenAI

from app.config import get_settings
from app.log import log_upstream_error
from app.routing import resolve_models

settings = get_settings()
logger = logging.getLogger("llm_router")

_client = AsyncOpenAI(api_key=settings.routerai_api_key, base_url=settings.routerai_base_url)

# HTTP-статусы, на которые fallback ЗАПРЕЩЁН — ошибка клиентского запроса/авторизации/оплаты.
_NON_RETRYABLE_STATUS = {400, 401, 402, 403, 404, 422}

# HTTP-статусы, на которые fallback РАЗРЕШЁН — технический сбой на стороне апстрима.
_RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


class ErrorAction(str, Enum):
    NON_RETRYABLE = "non_retryable"
    RETRY_SAME = "retry_same"
    SWITCH_MODEL = "switch_model"


class EmptyReasoningOutputError(Exception):
    """RouterAI вернул 200, но content пуст — reasoning-модель исчерпала max_tokens на рассуждения."""


class NonRetryableUpstreamError(Exception):
    """Ошибка апстрима, на которую fallback запрещён политикой (см. модуль)."""

    def __init__(self, status_code: int | None, message: str):
        self.status_code = status_code
        super().__init__(message)


class UpstreamExhaustedError(Exception):
    """Все разрешённые попытки (primary + fallback) исчерпаны технической ошибкой."""

    def __init__(self, status_code: int | None, message: str):
        self.status_code = status_code
        super().__init__(message)


@dataclass
class CompletionResult:
    content: str
    model_requested: str
    model_actual: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_cost_rub: float | None
    cost_source: str


def _is_reasoning_model(model: str) -> bool:
    return model in settings.reasoning_models_set


def _sent_max_tokens(model: str, max_tokens: int) -> int:
    """Лимит, который реально уходит в вызов. Для reasoning-модели больше клиентского."""
    if _is_reasoning_model(model):
        return max_tokens + settings.reasoning_token_buffer
    return max_tokens


def classify_exception(exc: Exception) -> tuple[ErrorAction, int | None]:
    """Классифицирует исключение OpenAI SDK по политике retry/fallback."""
    if isinstance(exc, EmptyReasoningOutputError):
        return ErrorAction.SWITCH_MODEL, 200
    if isinstance(exc, openai.BadRequestError):
        return ErrorAction.NON_RETRYABLE, exc.status_code
    if isinstance(exc, (openai.APITimeoutError, openai.APIConnectionError)):
        return ErrorAction.RETRY_SAME, None
    if isinstance(exc, openai.RateLimitError):
        return ErrorAction.SWITCH_MODEL, 429
    if isinstance(exc, openai.APIStatusError):
        status_code = exc.status_code
        if status_code in _NON_RETRYABLE_STATUS:
            return ErrorAction.NON_RETRYABLE, status_code
        if status_code in _RETRYABLE_STATUS:
            return ErrorAction.SWITCH_MODEL, status_code
        # Неизвестный статус апстрима — консервативно не ретраим.
        return ErrorAction.NON_RETRYABLE, status_code
    # Непредвиденное исключение — не ретраим, чтобы не зациклиться на баге вместо реальной ошибки.
    return ErrorAction.NON_RETRYABLE, None


def _extract_cost(usage: object) -> float | None:
    if usage is None:
        return None
    cost = getattr(usage, "cost", None)
    if cost is None:
        extra = getattr(usage, "model_extra", None)
        if extra:
            cost = extra.get("cost")
    return float(cost) if isinstance(cost, (int, float)) else None


async def _call_model(model: str, messages: list[dict[str, str]], max_tokens: int) -> CompletionResult:
    """Один внешний HTTP-вызов к RouterAI под конкретной моделью, без ретраев внутри."""
    request_max_tokens = _sent_max_tokens(model, max_tokens)

    response = await _client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=request_max_tokens,
    )

    choice = response.choices[0]
    content = (choice.message.content or "").strip()

    if choice.finish_reason == "length" and not content:
        raise EmptyReasoningOutputError(
            f"model={model}: пустой content при finish_reason=length "
            f"(не хватило max_tokens={request_max_tokens} на reasoning)"
        )

    usage = response.usage
    return CompletionResult(
        content=content,
        model_requested=model,
        model_actual=model,
        input_tokens=(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0,
        output_tokens=(getattr(usage, "completion_tokens", 0) or 0) if usage else 0,
        total_tokens=(getattr(usage, "total_tokens", 0) or 0) if usage else 0,
        estimated_cost_rub=_extract_cost(usage),
        cost_source="routerai_response" if _extract_cost(usage) is not None else "unavailable",
    )


# Заголовки, в которых провайдеры OpenAI-совместимых шлюзов отдают свой request id.
_PROVIDER_REQUEST_ID_HEADERS = (
    "x-request-id",
    "request-id",
    "x-requestid",
    "openai-request-id",
    "x-openai-request-id",
)


@dataclass
class _AttemptFailure:
    """Последняя ошибка апстрима на исчерпанном запросе."""

    upstream_status: int | str
    error_body: str
    model: str
    upstream_latency_ms: int
    provider_request_id: str | None


def _provider_request_id(exc: Exception) -> str | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if headers is not None:
        for name in _PROVIDER_REQUEST_ID_HEADERS:
            value = headers.get(name)
            if isinstance(value, str) and value.strip():
                return value.strip()
    request_id = getattr(exc, "request_id", None)
    if isinstance(request_id, str) and request_id.strip():
        return request_id.strip()
    return None


def _error_body(exc: Exception) -> str:
    response = getattr(exc, "response", None)
    if response is not None:
        try:
            text = response.text
        except Exception:
            text = ""
        if text:
            return text
    body = getattr(exc, "body", None)
    if isinstance(body, str) and body:
        return body
    if isinstance(body, (dict, list)):
        try:
            return json.dumps(body, ensure_ascii=False)
        except (TypeError, ValueError):
            return str(body)
    return str(exc)


def _upstream_status(exc: Exception, status_code: int | None) -> int | str:
    if status_code is not None:
        return status_code
    return type(exc).__name__


def _capture_failure(
    exc: Exception,
    model: str,
    started: float,
    status_code: int | None,
) -> _AttemptFailure:
    return _AttemptFailure(
        upstream_status=_upstream_status(exc, status_code),
        error_body=_error_body(exc),
        model=model,
        upstream_latency_ms=int((time.monotonic() - started) * 1000),
        provider_request_id=_provider_request_id(exc),
    )


def _is_attempt_failure(exc: Exception, status_code: int | None) -> bool:
    """5xx или обрыв сети. 4xx сюда не входит: это не причина 502 провайдера."""
    if isinstance(exc, openai.APIConnectionError):
        return True
    return status_code is not None and 500 <= status_code <= 599


def _log_attempt(
    *,
    request_id: str | None,
    task_type: str,
    max_tokens: int,
    attempt: int,
    upstream_max_tokens: int,
    failure: _AttemptFailure,
) -> None:
    log_upstream_error(
        level=logging.WARNING,
        event="upstream_attempt",
        request_id=request_id,
        task_type=task_type,
        model=failure.model,
        max_tokens=max_tokens,
        upstream_max_tokens=upstream_max_tokens,
        attempt=attempt,
        upstream_status=failure.upstream_status,
        error_body=failure.error_body,
        upstream_latency_ms=failure.upstream_latency_ms,
        provider_request_id=failure.provider_request_id,
    )


def _remember_failure(
    exc: Exception,
    *,
    model: str,
    started: float,
    status_code: int | None,
    request_id: str | None,
    task_type: str,
    max_tokens: int,
    attempt: int,
    upstream_max_tokens: int,
) -> _AttemptFailure | None:
    """Сбор и запись лога не должны превращать 502 для клиента в 500."""
    try:
        failure = _capture_failure(exc, model, started, status_code)
    except Exception as log_exc:
        # Без exc_info и без str: иначе в traceback попадает тело апстрима.
        logger.error(
            "Не удалось подготовить запись об ошибке апстрима "
            "(%s, request_id=%s, upstream_status=%s)",
            type(log_exc).__name__,
            request_id,
            status_code,
        )
        return None
    if _is_attempt_failure(exc, status_code):
        try:
            _log_attempt(
                request_id=request_id,
                task_type=task_type,
                max_tokens=max_tokens,
                attempt=attempt,
                upstream_max_tokens=upstream_max_tokens,
                failure=failure,
            )
        except Exception as log_exc:
            logger.error(
                "Не удалось записать лог попытки апстрима "
                "(%s, request_id=%s, upstream_status=%s)",
                type(log_exc).__name__,
                request_id,
                status_code,
            )
    return failure


def _log_exhausted(
    request_id: str | None,
    task_type: str,
    max_tokens: int,
    failure: _AttemptFailure | None,
) -> None:
    # Итог для клиента: модель, тело и статус — от последней попытки.
    # max_tokens — клиентский, до reasoning buffer, чтобы было видно «16 vs 256».
    if failure is None:
        return
    try:
        log_upstream_error(
            request_id=request_id,
            task_type=task_type,
            model=failure.model,
            max_tokens=max_tokens,
            upstream_status=failure.upstream_status,
            error_body=failure.error_body,
            upstream_latency_ms=failure.upstream_latency_ms,
            provider_request_id=failure.provider_request_id,
        )
    except Exception as log_exc:
        logger.error(
            "Не удалось записать итоговый лог ошибки апстрима "
            "(%s, request_id=%s, upstream_status=%s)",
            type(log_exc).__name__,
            request_id,
            None if failure is None else failure.upstream_status,
        )


async def complete(
    task_type: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    *,
    request_id: str | None = None,
) -> CompletionResult:
    """
    Оркестрирует вызов RouterAI с retry/fallback по политике модуля:
    максимум 2 модели (primary, fallback), максимум 3 внешних запроса суммарно.
    """
    pair = resolve_models(task_type)
    if pair is None:
        raise NonRetryableUpstreamError(None, f"неизвестный или нереализованный task_type: {task_type}")

    last_status: int | None = None
    last_message = "unknown error"
    last_failure: _AttemptFailure | None = None
    attempt_no = 0

    # (модель, максимум попыток именно этой модели): primary — до 2 (1 + 1 retry на network error),
    # fallback — 1 (переключение уже финальное, без повторной ретраи RouterAI provider fallback).
    for model, max_attempts in ((pair.primary, 2), (pair.fallback, 1)):
        for attempt in range(max_attempts):
            attempt_no += 1
            sent_max_tokens = _sent_max_tokens(model, max_tokens)
            started = time.monotonic()
            try:
                result = await _call_model(model, messages, max_tokens)
                result.model_requested = pair.primary
                return result
            except Exception as exc:  # классифицируем ниже по типу исключения OpenAI SDK
                action, status_code = classify_exception(exc)
                last_status = status_code
                # В сообщении только тип и статус: str(exc) содержит сырое тело.
                last_message = f"{type(exc).__name__}:{status_code}"
                failure = _remember_failure(
                    exc,
                    model=model,
                    started=started,
                    status_code=status_code,
                    request_id=request_id,
                    task_type=task_type,
                    max_tokens=max_tokens,
                    attempt=attempt_no,
                    upstream_max_tokens=sent_max_tokens,
                )
                if failure is not None:
                    last_failure = failure
                if action == ErrorAction.NON_RETRYABLE:
                    raise NonRetryableUpstreamError(status_code, last_message) from exc
                if action == ErrorAction.RETRY_SAME and attempt == 0:
                    continue  # ещё одна попытка той же модели (только сетевые ошибки)
                break  # переходим к следующей модели (primary -> fallback)

    _log_exhausted(request_id, task_type, max_tokens, last_failure)
    raise UpstreamExhaustedError(last_status, last_message)


@dataclass
class StreamChunk:
    """Событие потока: либо текстовая дельта, либо финальный результат, либо ошибка."""

    delta: str | None = None
    done: bool = False
    error: Exception | None = None
    result: CompletionResult | None = None


async def stream_complete(
    task_type: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    *,
    request_id: str | None = None,
) -> AsyncIterator[StreamChunk]:
    """
    Стриминговый аналог complete(). Retry/fallback работает только до первого
    отданного клиенту chunk'а — после этого при сбое поток завершается StreamChunk(error=...).
    """
    pair = resolve_models(task_type)
    if pair is None:
        yield StreamChunk(error=NonRetryableUpstreamError(None, f"неизвестный или нереализованный task_type: {task_type}"))
        return

    last_status: int | None = None
    last_message = "unknown error"
    last_failure: _AttemptFailure | None = None
    chunks_emitted = 0
    attempt_no = 0

    for model, max_attempts in ((pair.primary, 2), (pair.fallback, 1)):
        for attempt in range(max_attempts):
            attempt_no += 1
            request_max_tokens = _sent_max_tokens(model, max_tokens)

            content_parts: list[str] = []
            usage = None
            started = time.monotonic()
            try:
                stream = await _client.chat.completions.create(
                    model=model,
                    messages=messages,
                    max_tokens=request_max_tokens,
                    stream=True,
                    stream_options={"include_usage": True},
                )
                async for event in stream:
                    if event.usage is not None:
                        usage = event.usage
                    if not event.choices:
                        continue
                    delta = event.choices[0].delta.content or ""
                    if delta:
                        content_parts.append(delta)
                        chunks_emitted += 1
                        yield StreamChunk(delta=delta)

                content = "".join(content_parts).strip()
                if not content:
                    raise EmptyReasoningOutputError(
                        f"model={model}: пустой content в потоке "
                        f"(не хватило max_tokens={request_max_tokens} на reasoning)"
                    )

                yield StreamChunk(
                    done=True,
                    result=CompletionResult(
                        content=content,
                        model_requested=pair.primary,
                        model_actual=model,
                        input_tokens=(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0,
                        output_tokens=(getattr(usage, "completion_tokens", 0) or 0) if usage else 0,
                        total_tokens=(getattr(usage, "total_tokens", 0) or 0) if usage else 0,
                        estimated_cost_rub=_extract_cost(usage),
                        cost_source="routerai_response" if _extract_cost(usage) is not None else "unavailable",
                    ),
                )
                return
            except Exception as exc:
                action, status_code = classify_exception(exc)
                failure = _remember_failure(
                    exc,
                    model=model,
                    started=started,
                    status_code=status_code,
                    request_id=request_id,
                    task_type=task_type,
                    max_tokens=max_tokens,
                    attempt=attempt_no,
                    upstream_max_tokens=request_max_tokens,
                )
                if failure is not None:
                    last_failure = failure
                if chunks_emitted > 0:
                    # Клиент уже получил часть ответа — сменить модель нельзя, поток завершаем ошибкой.
                    yield StreamChunk(error=exc)
                    return
                last_status = status_code
                last_message = f"{type(exc).__name__}:{status_code}"
                if action == ErrorAction.NON_RETRYABLE:
                    yield StreamChunk(error=NonRetryableUpstreamError(status_code, last_message))
                    return
                if action == ErrorAction.RETRY_SAME and attempt == 0:
                    continue
                break

    _log_exhausted(request_id, task_type, max_tokens, last_failure)
    yield StreamChunk(error=UpstreamExhaustedError(last_status, last_message))
