"""Provider-agnostic LLM API and transport error mapping."""

import re
from typing import Optional

STATUS_ALIASES: dict[str, str] = {
    # Bad Request / Validation (400 / 422)
    "invalid_argument": "BAD_REQUEST",
    "invalid_request_error": "BAD_REQUEST",
    "bad_request": "BAD_REQUEST",
    "parameter_unknown": "BAD_REQUEST",
    "failed_precondition": "PRECONDITION_FAILED",
    "unprocessable_entity": "UNPROCESSABLE_ENTITY",
    # Auth & Billing (401 / 402 / 403)
    "unauthenticated": "UNAUTHORIZED",
    "authentication_error": "UNAUTHORIZED",
    "invalid_api_key": "UNAUTHORIZED",
    "payment_required": "PAYMENT_REQUIRED",
    "insufficient_quota": "QUOTA_EXCEEDED",
    "permission_denied": "FORBIDDEN",
    "permission_error": "FORBIDDEN",
    # Not Found / Conflict / Payload (404 / 409 / 413 / 416)
    "not_found": "NOT_FOUND",
    "not_found_error": "NOT_FOUND",
    "model_not_found": "NOT_FOUND",
    "aborted": "CONFLICT",
    "conflict": "CONFLICT",
    "payload_too_large": "PAYLOAD_TOO_LARGE",
    "context_length_exceeded": "PAYLOAD_TOO_LARGE",
    "out_of_range": "OUT_OF_RANGE",
    # Rate Limits & Timeouts (408 / 429 / 499)
    "request_timeout": "TIMEOUT",
    "deadline_exceeded": "TIMEOUT",
    "resource_exhausted": "RATE_LIMIT",
    "rate_limit_exceeded": "RATE_LIMIT",
    "rate_limit_error": "RATE_LIMIT",
    "cancelled": "CANCELLED",
    # Server & Overload (500 / 501 / 502 / 503 / 504 / 529)
    "internal": "INTERNAL_ERROR",
    "internal_server_error": "INTERNAL_ERROR",
    "api_error": "INTERNAL_ERROR",
    "unimplemented": "NOT_IMPLEMENTED",
    "not_implemented": "NOT_IMPLEMENTED",
    "bad_gateway": "BAD_GATEWAY",
    "unavailable": "SERVICE_UNAVAILABLE",
    "service_unavailable": "SERVICE_UNAVAILABLE",
    "overloaded_error": "OVERLOADED",
    "overloaded": "OVERLOADED",
}

LLM_ERROR_MAP: dict[tuple[int, str], dict] = {
    (400, "BAD_REQUEST"): {
        "retryable": False,
        "cause": "Malformed request, invalid parameter, or prompt exceeds model limits.",
        "action": "Validate request payload, parameters, and context window size.",
    },
    (400, "PRECONDITION_FAILED"): {
        "retryable": False,
        "cause": "Feature unavailable in your region or billing/tier requirement not met.",
        "action": "Check provider region availability and account billing settings.",
    },
    (401, "UNAUTHORIZED"): {
        "retryable": False,
        "cause": "Missing, invalid, or expired API key.",
        "action": "Verify your API key environment variable and provider credentials.",
    },
    (402, "PAYMENT_REQUIRED"): {
        "retryable": False,
        "cause": "Insufficient credits, unpaid balance, or billing limit reached.",
        "action": "Add credits or update billing settings in your provider dashboard.",
    },
    (403, "FORBIDDEN"): {
        "retryable": False,
        "cause": "API key does not have permission to access this model or endpoint.",
        "action": "Check API key scopes, organization permissions, and IP restrictions.",
    },
    (404, "NOT_FOUND"): {
        "retryable": False,
        "cause": "Invalid or deprecated model ID, or missing file/resource.",
        "action": "Verify the exact model name supported by your provider.",
    },
    (408, "TIMEOUT"): {
        "retryable": True,
        "cause": "The request timed out before the server finished processing.",
        "action": "Retry the request, enable streaming, or increase client timeout.",
    },
    (409, "CONFLICT"): {
        "retryable": True,
        "cause": "Resource state conflict caused by a concurrent update.",
        "action": "Refresh the resource state and retry the request.",
    },
    (413, "PAYLOAD_TOO_LARGE"): {
        "retryable": False,
        "cause": "Input prompt, attachments, or context length exceeded maximum size.",
        "action": "Reduce prompt size, truncate history, or switch to a larger-context model.",
    },
    (416, "OUT_OF_RANGE"): {
        "retryable": False,
        "cause": "Numeric parameter (e.g., temperature, max_tokens, top_p) is out of bounds.",
        "action": "Clamp parameter values within the provider's documented range.",
    },
    (422, "UNPROCESSABLE_ENTITY"): {
        "retryable": False,
        "cause": "Request syntax is valid, but semantic validation failed on input fields.",
        "action": "Inspect message roles, tool schemas, and structured output definitions.",
    },
    (429, "RATE_LIMIT"): {
        "retryable": True,
        "cause": "Rate limit (RPM/TPM) exceeded.",
        "action": "Retry with exponential backoff or throttle outgoing requests.",
    },
    (429, "QUOTA_EXCEEDED"): {
        "retryable": False,
        "cause": "Monthly/daily spending quota or account credit limit exhausted.",
        "action": "Check your usage quota and billing limits in the provider dashboard.",
    },
    (499, "CANCELLED"): {
        "retryable": False,
        "cause": "Client closed the connection or aborted the request before completion.",
        "action": "Check client-side cancellation logic or local network stability.",
    },
    (500, "INTERNAL_ERROR"): {
        "retryable": True,
        "cause": "Unexpected internal server error on the provider's backend.",
        "action": "Retry with exponential backoff; shorten prompt if the issue persists.",
    },
    (501, "NOT_IMPLEMENTED"): {
        "retryable": False,
        "cause": "Requested feature (e.g., tool calling, structured output) is unsupported.",
        "action": "Remove the unsupported feature or switch to a compatible model.",
    },
    (502, "BAD_GATEWAY"): {
        "retryable": True,
        "cause": "Upstream gateway or proxy error between routing servers.",
        "action": "Wait briefly and retry the request with backoff.",
    },
    (503, "SERVICE_UNAVAILABLE"): {
        "retryable": True,
        "cause": "Service is temporarily unavailable or undergoing maintenance.",
        "action": "Retry with exponential backoff or fail over to a backup model.",
    },
    (504, "TIMEOUT"): {
        "retryable": True,
        "cause": "Gateway or server timed out waiting for model generation.",
        "action": "Use streaming, reduce output token count, or retry with backoff.",
    },
    (529, "OVERLOADED"): {
        "retryable": True,
        "cause": "Provider servers are temporarily overloaded with high traffic.",
        "action": "Retry with exponential backoff or switch to a fallback model.",
    },
}


class LLMErrors:
    """Resolve provider API and network exceptions into standardized messages."""

    def __init__(self) -> None:
        """Initialize the LLM error mapper."""
        self.error_map = LLM_ERROR_MAP
        self.aliases = STATUS_ALIASES

    @staticmethod
    def _extract_code(exc: Exception, raw: str) -> Optional[int]:
        code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        if code is None and hasattr(exc, "response"):
            code = getattr(exc.response, "status_code", None)

        if code is not None:
            try:
                return int(code)
            except (TypeError, ValueError):
                pass

        match = re.search(r"\b(4\d{2}|5\d{2})\b", raw)
        return int(match.group(1)) if match else None

    def _resolve_canonical_status(self, exc: Exception, raw: str) -> Optional[str]:
        raw_status = getattr(exc, "status", None) or getattr(exc, "type", None)
        candidates = [str(raw_status).lower()] if raw_status else []
        lowered_raw = raw.lower()

        for alias, canonical in self.aliases.items():
            if alias in candidates or alias in lowered_raw:
                return canonical
        return None

    def format_error(self, exc: Exception) -> str:
        """Resolve an exception against LLM_ERROR_MAP and return a readable message."""
        raw = str(exc).strip()
        exc_type = type(exc).__name__.lower()

        if isinstance(exc, TimeoutError) or "timeout" in exc_type:
            return (
                "[TIMEOUT] retryable=True | "
                "cause=Connection or read timeout before receiving a response. | "
                "action=Increase client timeout, enable streaming, or retry."
            )
        if isinstance(exc, ConnectionError) or "connection" in exc_type:
            return (
                "[CONNECTION_ERROR] retryable=True | "
                "cause=Failed to establish a network connection to the LLM endpoint. | "
                "action=Check internet connectivity, DNS, proxy, or local server status."
            )

        code = self._extract_code(exc, raw)
        canonical = self._resolve_canonical_status(exc, raw)

        if code is not None and canonical is not None:
            info = self.error_map.get((code, canonical))
            if info:
                return (
                    f"[{code} {canonical}] "
                    f"retryable={info['retryable']} | "
                    f"cause={info['cause']} | "
                    f"action={info['action']}"
                )

        if code is not None:
            for (map_code, map_status), info in self.error_map.items():
                if map_code == code:
                    return (
                        f"[{map_code} {map_status}] "
                        f"retryable={info['retryable']} | "
                        f"cause={info['cause']} | "
                        f"action={info['action']}"
                    )

        return f"[UNEXPECTED_ERROR] retryable=False | cause={raw}"
