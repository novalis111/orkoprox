# AUDITED-2026-12-29 (orkoprox-befund-buendel-1228-2): Tiefen-Audit, Datei vollstaendig gelesen.
from __future__ import annotations

import json
import math
import time
from typing import Any, AsyncIterator
from uuid import uuid4

import httpx

from app.providers.base import ProviderCapabilities, ProviderError, ProviderRequestContext
from app.providers.openai_compatible import RETRYABLE_STATUS, OpenAICompatibleProvider

# Default context size of the permanently loaded local model (gemma4:12b, 8k).
# Must match the loaded Ollama model, otherwise Ollama evicts it and reloads it
# with the server default (e.g. 32k), causing minutes of disk IO pressure.
DEFAULT_OLLAMA_NUM_CTX = 8192

# Conservative prompt token estimation for pre-flight context-window protection.
# Ollama silently truncates prompts that exceed ``options.num_ctx`` instead of
# failing; rejecting oversized prompts up front (plus verifying
# ``prompt_eval_count`` on the response) prevents answers to cut-off prompts.
_ESTIMATE_BYTES_PER_TOKEN = 3.5
_MESSAGE_OVERHEAD_TOKENS = 4
_REPLY_PRIMING_TOKENS = 2


def _estimate_text_tokens(text: str) -> int:
    """Conservative dependency-free token estimate for multilingual/code/JSON text."""
    if not text:
        return 0
    byte_est = math.ceil(len(text.encode("utf-8")) / _ESTIMATE_BYTES_PER_TOKEN)
    word_est = len(text.split())
    return max(byte_est, word_est)


def estimate_ollama_prompt_tokens(ollama_payload: dict[str, Any]) -> int:
    """Estimate prompt tokens of an outbound Ollama ``/api/chat`` payload.

    Accounts for all messages (content, tool calls, tool names, per-message
    chat-template framing), tool definitions, and structured-output schemas.
    """
    tokens = _REPLY_PRIMING_TOKENS
    for msg in ollama_payload.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        tokens += _MESSAGE_OVERHEAD_TOKENS
        content = msg.get("content")
        if isinstance(content, str) and content:
            tokens += _estimate_text_tokens(content)
        tool_calls = msg.get("tool_calls")
        if tool_calls:
            tokens += _estimate_text_tokens(json.dumps(tool_calls, ensure_ascii=False))
        tool_name = msg.get("tool_name")
        if isinstance(tool_name, str) and tool_name:
            tokens += _estimate_text_tokens(tool_name)

    tools = ollama_payload.get("tools")
    if isinstance(tools, list) and tools:
        tokens += _estimate_text_tokens(json.dumps(tools, ensure_ascii=False))

    fmt = ollama_payload.get("format")
    if isinstance(fmt, dict):
        tokens += _estimate_text_tokens(json.dumps(fmt, ensure_ascii=False))

    return tokens


def _normalize_ollama_base_url(base_url: str) -> str:
    """Normalize Ollama base URL to its root (strip trailing slashes and legacy ``/v1``).

    Existing deployments may still set ``OLLAMA_BASE_URL=http://127.0.0.1:11434/v1``
    from the OpenAI-compat surface. Native ``/api/chat`` lives at the server root,
    so a trailing ``/v1`` is stripped defensively instead of producing ``/v1/api/chat``.
    """
    normalized = (base_url or "").strip().rstrip("/")
    if normalized.lower().endswith("/v1"):
        normalized = normalized[:-3].rstrip("/")
    return normalized


def _flatten_message_content(content: Any) -> str:
    """Collapse OpenAI message content (str, None, or text content-block list) to a str."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                if block:
                    parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                if isinstance(text, str) and text:
                    parts.append(text)
        return "\n".join(parts)
    return str(content)


def _convert_ollama_tool_calls(
    raw_tool_calls: Any,
    *,
    include_index: bool = False,
) -> list[dict[str, Any]]:
    """Translate Ollama ``message.tool_calls`` (dict arguments) to OpenAI tool_calls."""
    if not isinstance(raw_tool_calls, list):
        return []
    converted: list[dict[str, Any]] = []
    for idx, tc in enumerate(raw_tool_calls):
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function")
        if not isinstance(fn, dict):
            continue
        name = fn.get("name")
        if not name:
            continue
        raw_args = fn.get("arguments")
        if isinstance(raw_args, dict):
            args_str = json.dumps(raw_args, ensure_ascii=False)
        elif isinstance(raw_args, str) and raw_args.strip():
            args_str = raw_args
        else:
            args_str = "{}"
        tc_id = tc.get("id")
        entry: dict[str, Any] = {
            "id": str(tc_id) if tc_id else f"call_{uuid4().hex[:12]}",
            "type": "function",
            "function": {
                "name": str(name),
                "arguments": args_str,
            },
        }
        if include_index:
            entry["index"] = int(fn.get("index", idx))
        converted.append(entry)
    return converted


def _ollama_response_to_openai(
    data: dict[str, Any],
    fallback_model: str,
) -> dict[str, Any]:
    """Translate a non-streaming Ollama ``/api/chat`` response to OpenAI shape."""
    raw_msg = data.get("message")
    msg: dict[str, Any] = raw_msg if isinstance(raw_msg, dict) else {}
    role = str(msg.get("role") or "assistant")
    raw_content = msg.get("content")
    content = "" if raw_content is None else str(raw_content)

    message_out: dict[str, Any] = {
        "role": role,
        "content": content,
    }

    thinking = msg.get("thinking")
    if isinstance(thinking, str) and thinking:
        message_out["reasoning"] = thinking

    tool_calls = _convert_ollama_tool_calls(msg.get("tool_calls"))
    if tool_calls:
        message_out["tool_calls"] = tool_calls
        finish_reason = "tool_calls"
    else:
        done_reason = data.get("done_reason")
        finish_reason = (
            str(done_reason) if isinstance(done_reason, str) and done_reason else "stop"
        )

    prompt_tokens = int(data.get("prompt_eval_count") or 0)
    completion_tokens = int(data.get("eval_count") or 0)

    return {
        "id": f"chatcmpl-{uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": str(data.get("model") or fallback_model),
        "choices": [
            {
                "index": 0,
                "message": message_out,
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def _sse_frame(payload: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")


class OllamaProvider(OpenAICompatibleProvider):
    """Local Ollama backend (127.0.0.1:11434).

    Speaks Ollama's native ``/api/chat`` endpoint instead of ``/v1/chat/completions``
    so every request pins ``options.num_ctx`` to the configured context window
    (default 8192, matching a preloaded ``gemma4:12b`` instance). Calling ``/v1``
    omits ``num_ctx``, which makes Ollama evict and reload the model with its server
    default (e.g. 32k) under heavy disk IO.

    This module exists — instead of a plain ``CUSTOM_PROVIDERS`` entry — because
    Ollama differs from a cloud provider in four ways:

    1. **Native ``/api/chat`` with pinned ``num_ctx``.** OpenAI chat requests
       (streaming and non-streaming) are translated to ``/api/chat`` and the
       responses back to the OpenAI wire shape.
    2. **No API key.** ``requires_api_key`` is forced ``False`` so a missing key is
       never a misconfiguration error.
    3. **Never embeds.** Embeddings go to the upstream provider so the vector space
       stays consistent; this provider refuses them outright, on top of the router
       never selecting Ollama for the embed route.
    4. **Conservative capabilities.** Local models are text only; vision is disabled
       so the capability filter never routes an image request here.
    """

    # Ollama models served for the pipeline are text-only under live load.
    # supports_vision stays False so the router's capability filter skips
    # Ollama for any image payload (local vision is far too slow for the
    # classify/draft hot path — kept off on purpose).
    capabilities = ProviderCapabilities(
        supports_stream=True,
        supports_tools=True,
        supports_parallel_tool_calls=True,
        supports_response_format=True,
        supports_vision=False,
    )
    # No hedging: a second request would load the one local GPU twice; hangs are
    # covered by the short time budget plus provider fallback.
    hedgeable = False

    def __init__(
        self,
        name: str,
        base_url: str,
        default_model: str,
        timeout_s: int,
        num_ctx: int = DEFAULT_OLLAMA_NUM_CTX,
    ):
        num_ctx_int = int(num_ctx)
        if num_ctx_int <= 0:
            raise ValueError(f"{name}: num_ctx must be positive, got {num_ctx!r}")
        self.num_ctx = num_ctx_int
        # A local Ollama needs no bearer token — requires_api_key=False means
        # _headers() will not raise "API key missing" for the empty key.
        super().__init__(
            name=name,
            base_url=_normalize_ollama_base_url(base_url),
            api_key="",
            default_model=default_model,
            timeout_s=timeout_s,
            requires_api_key=False,
        )

    def _extract_error_message(self, details: dict[str, Any], status: int) -> str:
        """Handle Ollama native ``{"error": "model '...' not found"}`` strings too."""
        error_obj = details.get("error")
        if isinstance(error_obj, str) and error_obj.strip():
            return error_obj.strip()[:500]
        return super()._extract_error_message(details, status)

    def _build_ollama_chat_payload(
        self,
        payload: dict[str, Any],
        *,
        stream: bool,
    ) -> dict[str, Any]:
        """Translate an OpenAI chat-completions payload to Ollama ``/api/chat``."""
        sanitized = self._sanitize_payload(payload)
        model = str(sanitized.get("model") or self.default_model)

        ollama_messages: list[dict[str, Any]] = []
        for msg in sanitized.get("messages") or []:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "user")
            out_msg: dict[str, Any] = {
                "role": role,
                "content": _flatten_message_content(msg.get("content")),
            }
            raw_tcs = msg.get("tool_calls")
            if isinstance(raw_tcs, list) and raw_tcs:
                ollama_tcs: list[dict[str, Any]] = []
                for tc in raw_tcs:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function")
                    if not isinstance(fn, dict):
                        continue
                    fn_name = fn.get("name")
                    if not fn_name:
                        continue
                    raw_args = fn.get("arguments")
                    parsed_args: dict[str, Any]
                    if isinstance(raw_args, dict):
                        parsed_args = raw_args
                    elif isinstance(raw_args, str) and raw_args.strip():
                        try:
                            loaded = json.loads(raw_args)
                            parsed_args = loaded if isinstance(loaded, dict) else {}
                        except (json.JSONDecodeError, TypeError):
                            parsed_args = {}
                    else:
                        parsed_args = {}
                    ollama_tcs.append(
                        {"function": {"name": str(fn_name), "arguments": parsed_args}}
                    )
                if ollama_tcs:
                    out_msg["tool_calls"] = ollama_tcs
            if role == "tool" and msg.get("name"):
                out_msg["tool_name"] = str(msg["name"])
            ollama_messages.append(out_msg)

        # num_ctx always comes from the configuration — this prevents a model reload with
        # the server default (e.g. 32k) when gemma4:12b is loaded with 8k.
        options: dict[str, Any] = {"num_ctx": self.num_ctx}
        max_tokens = sanitized.get("max_completion_tokens")
        if max_tokens is None:
            max_tokens = sanitized.get("max_tokens")
        if max_tokens is not None:
            options["num_predict"] = int(max_tokens)
        if sanitized.get("temperature") is not None:
            options["temperature"] = float(sanitized["temperature"])
        if sanitized.get("top_p") is not None:
            options["top_p"] = float(sanitized["top_p"])
        if sanitized.get("seed") is not None:
            options["seed"] = int(sanitized["seed"])
        if sanitized.get("presence_penalty") is not None:
            options["presence_penalty"] = float(sanitized["presence_penalty"])
        if sanitized.get("frequency_penalty") is not None:
            options["frequency_penalty"] = float(sanitized["frequency_penalty"])
        stop = sanitized.get("stop")
        if isinstance(stop, str) and stop:
            options["stop"] = [stop]
        elif isinstance(stop, list) and stop:
            stop_list = [str(s) for s in stop if s is not None]
            if stop_list:
                options["stop"] = stop_list

        ollama_payload: dict[str, Any] = {
            "model": model,
            "messages": ollama_messages,
            "stream": stream,
            "options": options,
        }

        rf = sanitized.get("response_format")
        if isinstance(rf, dict):
            rf_type = rf.get("type")
            if rf_type == "json_object":
                ollama_payload["format"] = "json"
            elif rf_type == "json_schema":
                js = rf.get("json_schema")
                if isinstance(js, dict) and isinstance(js.get("schema"), dict):
                    ollama_payload["format"] = js["schema"]
                elif isinstance(rf.get("schema"), dict):
                    ollama_payload["format"] = rf["schema"]

        tools = sanitized.get("tools")
        if isinstance(tools, list) and tools:
            ollama_payload["tools"] = tools

        return ollama_payload

    def _ensure_prompt_fits_num_ctx(self, ollama_payload: dict[str, Any]) -> int:
        """Fail loudly with HTTP 400 instead of letting Ollama silently truncate."""
        estimated = estimate_ollama_prompt_tokens(ollama_payload)
        if estimated >= self.num_ctx:
            raise ProviderError(
                f"{self.name} prompt exceeds context window "
                f"(estimated ~{estimated} tokens >= num_ctx={self.num_ctx}); "
                "shorten the prompt, raise OLLAMA_NUM_CTX, or use a larger-context model",
                status_code=400,
                code="context_length_exceeded",
                retryable=False,
                details={
                    "provider_status": 400,
                    "num_ctx": self.num_ctx,
                    "estimated_prompt_tokens": estimated,
                },
            )
        return estimated

    def _ensure_prompt_eval_not_truncated(self, data: dict[str, Any]) -> None:
        """Defense in depth: reject if Ollama reports prompt_eval_count >= num_ctx."""
        prompt_eval_count = int(data.get("prompt_eval_count") or 0)
        if prompt_eval_count >= self.num_ctx:
            raise ProviderError(
                f"{self.name} prompt reached/exceeded context window "
                f"(prompt_eval_count={prompt_eval_count} >= num_ctx={self.num_ctx}); "
                "refusing silently truncated response",
                status_code=400,
                code="context_length_exceeded",
                retryable=False,
                details={
                    "provider_status": 400,
                    "num_ctx": self.num_ctx,
                    "prompt_eval_count": prompt_eval_count,
                },
            )

    async def chat_completions(
        self, payload: dict[str, Any], ctx: ProviderRequestContext
    ) -> dict[str, Any]:
        ollama_payload = self._build_ollama_chat_payload(payload, stream=False)
        self._ensure_prompt_fits_num_ctx(ollama_payload)
        url = f"{self.base_url}/api/chat"
        timeout = httpx.Timeout(self._effective_timeout_s(ctx))

        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(
                    url, headers=self._headers(ctx), json=ollama_payload
                )
        except httpx.TimeoutException as exc:
            raise ProviderError(
                f"{self.name} timeout",
                status_code=504,
                code="upstream_timeout",
                retryable=True,
            ) from exc
        except httpx.TransportError as exc:
            raise ProviderError(
                f"{self.name} network error",
                status_code=502,
                code="upstream_network_error",
                retryable=True,
            ) from exc

        if resp.status_code >= 400:
            details = self._parse_error_payload(resp.content)
            message = self._extract_error_message(details, resp.status_code)
            raise ProviderError(
                message,
                status_code=502,
                code="upstream_error",
                retryable=resp.status_code in RETRYABLE_STATUS,
                details={
                    "provider_status": resp.status_code,
                    "provider_response": details,
                },
            )

        data = resp.json()
        if isinstance(data, dict) and data.get("error"):
            message = self._extract_error_message(data, resp.status_code)
            raise ProviderError(
                message,
                status_code=502,
                code="upstream_error",
                retryable=False,
                details={"provider_status": resp.status_code, "provider_response": data},
            )

        if isinstance(data, dict):
            self._ensure_prompt_eval_not_truncated(data)

        return _ollama_response_to_openai(
            data if isinstance(data, dict) else {},
            fallback_model=str(ollama_payload["model"]),
        )

    async def chat_completions_stream(
        self,
        payload: dict[str, Any],
        ctx: ProviderRequestContext,
    ) -> AsyncIterator[bytes]:
        ollama_payload = self._build_ollama_chat_payload(payload, stream=True)
        self._ensure_prompt_fits_num_ctx(ollama_payload)
        url = f"{self.base_url}/api/chat"
        timeout = httpx.Timeout(self.timeout_s, connect=self._effective_timeout_s(ctx))
        client = httpx.AsyncClient(timeout=timeout)

        stream_id = f"chatcmpl-{uuid4().hex}"
        created = int(time.time())
        fallback_model = str(ollama_payload["model"])
        sent_role = False
        saw_tool_calls = False
        done_sent = False

        try:
            async with client.stream(
                "POST", url, headers=self._headers(ctx), json=ollama_payload
            ) as resp:
                if resp.status_code >= 400:
                    body = await resp.aread()
                    details = self._parse_error_payload(body)
                    message = self._extract_error_message(details, resp.status_code)
                    raise ProviderError(
                        message,
                        status_code=502,
                        code="upstream_error",
                        retryable=resp.status_code in RETRYABLE_STATUS,
                        details={
                            "provider_status": resp.status_code,
                            "provider_response": details,
                        },
                    )
                async for raw_line in resp.aiter_lines():
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ProviderError(
                            f"{self.name} invalid stream chunk",
                            status_code=502,
                            code="upstream_error",
                            retryable=False,
                        ) from exc
                    if not isinstance(item, dict):
                        continue
                    if item.get("error"):
                        message = self._extract_error_message(item, resp.status_code)
                        raise ProviderError(
                            message,
                            status_code=502,
                            code="upstream_error",
                            retryable=False,
                            details={
                                "provider_status": resp.status_code,
                                "provider_response": item,
                            },
                        )

                    model_name = str(item.get("model") or fallback_model)
                    raw_msg = item.get("message")
                    msg: dict[str, Any] = raw_msg if isinstance(raw_msg, dict) else {}
                    delta: dict[str, Any] = {}
                    if not sent_role:
                        delta["role"] = str(msg.get("role") or "assistant")
                        sent_role = True
                    content = msg.get("content")
                    if isinstance(content, str) and content:
                        delta["content"] = content
                    thinking = msg.get("thinking")
                    if isinstance(thinking, str) and thinking:
                        delta["reasoning"] = thinking
                    tool_calls = _convert_ollama_tool_calls(
                        msg.get("tool_calls"), include_index=True
                    )
                    if tool_calls:
                        delta["tool_calls"] = tool_calls
                        saw_tool_calls = True

                    done = bool(item.get("done"))
                    has_payload = any(
                        k in delta for k in ("content", "reasoning", "tool_calls")
                    )
                    if delta and (not done or has_payload):
                        yield _sse_frame(
                            {
                                "id": stream_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": delta,
                                        "finish_reason": None,
                                    }
                                ],
                            }
                        )

                    if done:
                        self._ensure_prompt_eval_not_truncated(item)
                        done_reason = item.get("done_reason")
                        finish_reason = (
                            "tool_calls"
                            if saw_tool_calls
                            else (
                                str(done_reason)
                                if isinstance(done_reason, str) and done_reason
                                else "stop"
                            )
                        )
                        final_chunk: dict[str, Any] = {
                            "id": stream_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {},
                                    "finish_reason": finish_reason,
                                }
                            ],
                        }
                        if "prompt_eval_count" in item or "eval_count" in item:
                            pt = int(item.get("prompt_eval_count") or 0)
                            ct = int(item.get("eval_count") or 0)
                            final_chunk["usage"] = {
                                "prompt_tokens": pt,
                                "completion_tokens": ct,
                                "total_tokens": pt + ct,
                            }
                        yield _sse_frame(final_chunk)
                        yield b"data: [DONE]\n\n"
                        done_sent = True
                        break

                if not done_sent:
                    yield b"data: [DONE]\n\n"
        except httpx.TimeoutException as exc:
            raise ProviderError(
                f"{self.name} timeout",
                status_code=504,
                code="upstream_timeout",
                retryable=True,
            ) from exc
        except httpx.TransportError as exc:
            raise ProviderError(
                f"{self.name} network error",
                status_code=502,
                code="upstream_network_error",
                retryable=True,
            ) from exc
        finally:
            await client.aclose()

    async def embeddings(
        self,
        payload: dict[str, Any],
        ctx: ProviderRequestContext,
    ) -> dict[str, Any]:
        """Refuse embeddings unconditionally.

        Embeddings run on the upstream provider so the vector space stays consistent,
        never on a local model. The router already keeps Ollama out of the embedding
        fallback chain; this override makes the guarantee explicit: an embed request
        reaching Ollama fails loudly instead of silently producing a different vector.
        """
        raise ProviderError(
            f"{self.name} does not serve embeddings (embeddings "
            "always route to OVH upstream, never to a local model)",
            status_code=501,
            code="embeddings_unsupported_local",
            retryable=False,
        )
