"""Two-step local Ollama `/api/chat` client for `qwen3.5:4b` (strict tool-calling vs. structured JSON separation).

Design guarantees:
- Zero external cloud LLM APIs; uses `httpx` directly against local Ollama.
- Always sends `"think": False`, `"stream": False`, and `"options": {"temperature": 0.1, "num_predict": 512}`
  so `qwen3.5:4b` never stalls emitting long `<think>` traces.
- Strict mutual exclusion between Step 1 (`tools=...`, no `format`) and Step 2 (`format=schema`, no `tools`).
- Typed `OllamaUnavailableError` on connection/timeout/non-200 failures so callers degrade cleanly offline.
"""

from __future__ import annotations

import json
import re
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)


class OllamaUnavailableError(RuntimeError):
    """Raised when local Ollama is unreachable, times out, or returns a non-200 response."""


class OllamaStructuredOutputError(ValueError):
    """Raised when Ollama returns text that cannot be validated against the target Pydantic schema."""


def _strip_markdown_fences(text: str) -> str:
    """Strip surrounding ```json ... ``` fences if present."""
    stripped = text.strip()
    match = _CODE_FENCE_RE.search(stripped)
    if match:
        return match.group(1).strip()
    return stripped


def _extract_json_block(text: str) -> str:
    """Extract the outermost JSON object or array substring from raw LLM text."""
    cleaned = _strip_markdown_fences(text)
    if not cleaned:
        return ""
    if (cleaned.startswith("{") and cleaned.endswith("}")) or (
        cleaned.startswith("[") and cleaned.endswith("]")
    ):
        return cleaned

    obj_start = cleaned.find("{")
    obj_end = cleaned.rfind("}")
    if obj_start != -1 and obj_end > obj_start:
        return cleaned[obj_start : obj_end + 1].strip()

    arr_start = cleaned.find("[")
    arr_end = cleaned.rfind("]")
    if arr_start != -1 and arr_end > arr_start:
        return cleaned[arr_start : arr_end + 1].strip()

    return cleaned


def _coerce_arguments(raw_args: Any) -> dict[str, Any]:
    """Safely normalize tool call arguments (dict or JSON string) into a dict."""
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        text = raw_args.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def _normalize_tool_call_item(item: Any) -> dict[str, Any] | None:
    """Convert an Ollama or fallback tool-call dict into `{"name": str, "arguments": dict}`."""
    if not isinstance(item, dict):
        return None
    fn = item.get("function")
    if isinstance(fn, dict):
        name = str(fn.get("name", "")).strip()
        if not name:
            return None
        return {"name": name, "arguments": _coerce_arguments(fn.get("arguments"))}
    name = str(item.get("name") or item.get("tool_name") or "").strip()
    if not name:
        return None
    raw_args = item.get("arguments") if "arguments" in item else item.get("args", {})
    return {"name": name, "arguments": _coerce_arguments(raw_args)}


def _extract_fallback_tool_calls(content: str) -> list[dict[str, Any]]:
    """Best-effort extraction of JSON tool-call objects embedded in assistant text; never raises."""
    if not content or not content.strip():
        return []

    candidates: list[str] = []
    for match in _TOOL_CALL_TAG_RE.finditer(content):
        candidates.append(match.group(1).strip())
    if not candidates:
        candidates.append(_extract_json_block(content))

    parsed_calls: list[dict[str, Any]] = []
    for blob in candidates:
        if not blob:
            continue
        try:
            obj = json.loads(blob)
        except json.JSONDecodeError:
            continue

        if isinstance(obj, dict):
            if isinstance(obj.get("tool_calls"), list):
                for item in obj["tool_calls"]:
                    norm = _normalize_tool_call_item(item)
                    if norm is not None:
                        parsed_calls.append(norm)
            else:
                norm = _normalize_tool_call_item(obj)
                if norm is not None:
                    parsed_calls.append(norm)
        elif isinstance(obj, list):
            for item in obj:
                norm = _normalize_tool_call_item(item)
                if norm is not None:
                    parsed_calls.append(norm)
    return parsed_calls


def _cleanup_structured_dict(raw: dict[str, Any], response_model: type[BaseModel]) -> dict[str, Any]:
    """1-shot dict cleanup for minor key aliases or scalar/list formatting quirks from small models."""
    fields = response_model.model_fields
    cleaned: dict[str, Any] = {}

    alias_map: dict[str, tuple[str, ...]] = {
        "observed_facts": ("facts", "observations", "verified_facts"),
        "hypotheses": ("hypothesis", "inferences", "theories"),
        "evidence_ids": ("evidence", "citations", "cited_evidence_ids", "log_ids"),
        "limitations": ("caveats", "data_limitations", "gaps"),
        "handoff_note": ("handoff", "next_agent_note", "note"),
        "summary": ("executive_summary", "overview", "conclusion"),
    }

    for field_name in fields:
        if field_name in raw and raw[field_name] is not None:
            val = raw[field_name]
        else:
            val = None
            for alt in alias_map.get(field_name, ()):
                if alt in raw and raw[alt] is not None:
                    val = raw[alt]
                    break
        if val is not None:
            cleaned[field_name] = val

    list_str_fields = {"observed_facts", "hypotheses", "evidence_ids", "limitations"}
    for key in list_str_fields:
        if key in fields and key in cleaned:
            val = cleaned[key]
            if isinstance(val, str):
                cleaned[key] = [val.strip()] if val.strip() else []
            elif isinstance(val, list):
                cleaned[key] = [str(item).strip() for item in val if item is not None and str(item).strip()]
            else:
                cleaned[key] = [str(val)]

    for str_key in ("summary", "handoff_note"):
        if str_key in fields:
            val = cleaned.get(str_key)
            if isinstance(val, list):
                cleaned[str_key] = " ".join(str(x).strip() for x in val if x is not None).strip()
            elif val is not None and not isinstance(val, str):
                cleaned[str_key] = str(val).strip()
            elif not cleaned.get(str_key):
                cleaned[str_key] = "See observed facts and verified evidence."

    if "confidence" in fields:
        raw_conf = cleaned.get("confidence", 0.5)
        try:
            conf = float(raw_conf)
            if conf > 1.0 and conf <= 100.0:
                conf = conf / 100.0
            cleaned["confidence"] = round(max(0.0, min(1.0, conf)), 3)
        except (TypeError, ValueError):
            cleaned["confidence"] = 0.5

    return cleaned


class OllamaClient:
    """Two-step local Ollama client enforcing mutual exclusion between tools and structured format."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "qwen3.5:4b",
        timeout_seconds: float = 25.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = float(timeout_seconds)

    def _base_payload(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        return {
            "model": self.model,
            "think": False,
            "stream": False,
            "options": {"temperature": 0.1, "num_predict": 512},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }

    def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}/api/chat"
        try:
            resp = httpx.post(url, json=payload, timeout=self.timeout_seconds)
        except httpx.HTTPError as exc:
            raise OllamaUnavailableError(f"Local Ollama request failed ({url}): {exc}") from exc

        if resp.status_code != 200:
            body_preview = resp.text[:240].replace("\n", " ")
            raise OllamaUnavailableError(
                f"Local Ollama returned HTTP {resp.status_code}: {body_preview}"
            )

        try:
            data = resp.json()
        except ValueError as exc:
            raise OllamaUnavailableError(f"Local Ollama returned invalid JSON: {exc}") from exc

        if not isinstance(data, dict):
            raise OllamaUnavailableError("Local Ollama response root was not a JSON object.")
        return data

    def generate_with_tools(
        self,
        system_prompt: str,
        user_prompt: str,
        tools: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], str | None]:
        """Step 1: Call Ollama with OpenAI-style function tool schemas (NO `format` parameter)."""
        payload = self._base_payload(system_prompt, user_prompt)
        payload["tools"] = tools

        data = self._post_chat(payload)
        message = data.get("message") if isinstance(data.get("message"), dict) else {}
        content_raw = str(message.get("content") or "").strip()
        content = content_raw if content_raw else None

        parsed_calls: list[dict[str, Any]] = []
        raw_tool_calls = message.get("tool_calls")
        if isinstance(raw_tool_calls, list):
            for item in raw_tool_calls:
                norm = _normalize_tool_call_item(item)
                if norm is not None:
                    parsed_calls.append(norm)

        if not parsed_calls and content:
            parsed_calls = _extract_fallback_tool_calls(content)

        return parsed_calls, content

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> T:
        """Step 2: Call Ollama with `format=response_model.model_json_schema()` (NO `tools` parameter)."""
        payload = self._base_payload(system_prompt, user_prompt)
        payload["options"] = {"temperature": 0.1, "num_predict": 768}
        payload["format"] = response_model.model_json_schema()

        data = self._post_chat(payload)
        message = data.get("message") if isinstance(data.get("message"), dict) else {}
        content = str(message.get("content") or "").strip()
        if not content:
            raise OllamaStructuredOutputError("Local Ollama returned empty structured content.")

        cleaned_json = _extract_json_block(content)
        try:
            return response_model.model_validate_json(cleaned_json)
        except (ValidationError, ValueError) as first_exc:
            # 1-shot dict cleanup fallback for minor key/type formatting quirks
            try:
                raw_obj = json.loads(cleaned_json)
            except json.JSONDecodeError as json_exc:
                raise OllamaStructuredOutputError(
                    f"Failed to parse Ollama structured JSON: {json_exc}"
                ) from first_exc

            if not isinstance(raw_obj, dict):
                raise OllamaStructuredOutputError(
                    "Ollama structured response did not decode to a JSON object."
                ) from first_exc

            cleaned_dict = _cleanup_structured_dict(raw_obj, response_model)
            try:
                return response_model.model_validate(cleaned_dict)
            except ValidationError as second_exc:
                raise OllamaStructuredOutputError(
                    f"Ollama structured JSON failed Pydantic validation after cleanup: {second_exc}"
                ) from second_exc
