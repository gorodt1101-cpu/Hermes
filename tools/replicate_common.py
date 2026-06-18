#!/usr/bin/env python3
"""
Replicate REST helper
=====================

Shared client used by the Replicate image-gen and video-gen plugins
(``plugins/image_gen/replicate/`` and ``plugins/video_gen/replicate/``).

Replicate hosts many third-party models behind one API, so a single thin
client serves both surfaces. We talk to the public REST API directly with
``requests`` (already a hard dependency via the xAI plugins) instead of
pulling in the optional ``replicate`` SDK — that keeps CLI cold-start fast
and avoids a new dependency.

Flow for an "official" model (``owner/name`` with no version hash):

    POST /v1/models/{owner}/{name}/predictions   {"input": {...}}
        with header ``Prefer: wait`` so Replicate blocks up to ~60s and
        often returns a terminal prediction in one round-trip.
    → if still running, poll ``urls.get`` until status is terminal.

Output for both nano-banana-2 (image) and veo-3.1 (video) is a single URI
string; ``first_output_url()`` also tolerates the list / dict shapes other
Replicate models return so the helper stays reusable.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, Optional

import requests

logger = logging.getLogger(__name__)

REPLICATE_API_BASE = "https://api.replicate.com/v1"

# veo-3.1 routinely takes a few minutes; nano-banana-2 is seconds. A single
# generous ceiling covers both — the per-request HTTP timeouts below keep a
# hung socket from blocking the whole budget.
DEFAULT_TIMEOUT_SECONDS = 600
DEFAULT_POLL_INTERVAL_SECONDS = 3

# Terminal Replicate prediction states.
_TERMINAL_STATES = {"succeeded", "failed", "canceled"}


class ReplicateError(RuntimeError):
    """Raised on any Replicate failure; carries a machine-readable type."""

    def __init__(self, message: str, *, error_type: str = "api_error", status: Optional[int] = None):
        super().__init__(message)
        self.error_type = error_type
        self.status = status


def resolve_replicate_token() -> str:
    """Return the Replicate API token from the environment, or ``""``.

    Accepts ``REPLICATE_API_TOKEN`` (the name Replicate's own SDK uses) and
    the ``REPLICATE_API_KEY`` alias for symmetry with other Hermes providers.
    """
    for key in ("REPLICATE_API_TOKEN", "REPLICATE_API_KEY"):
        value = (os.getenv(key) or "").strip()
        if value:
            return value
    return ""


def has_replicate_token() -> bool:
    """True when a Replicate API token is configured."""
    return bool(resolve_replicate_token())


def _headers(token: str) -> Dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "User-Agent": "hermes-agent/replicate",
    }


def _extract_error_detail(response: requests.Response) -> str:
    try:
        body = response.json()
        if isinstance(body, dict):
            return str(body.get("detail") or body.get("title") or body)[:400]
    except Exception:
        pass
    return (response.text or "")[:400]


def _poll_until_complete(
    prediction: Dict[str, Any],
    token: str,
    *,
    timeout: float,
    poll_interval: float,
) -> Dict[str, Any]:
    """Poll ``urls.get`` until the prediction reaches a terminal state."""
    status = (prediction.get("status") or "").lower()
    if status in _TERMINAL_STATES:
        return prediction

    poll_url = (prediction.get("urls") or {}).get("get")
    if not poll_url:
        raise ReplicateError(
            "Replicate prediction did not include a polling URL",
            error_type="invalid_response",
        )

    deadline = time.monotonic() + timeout
    headers = _headers(token)
    while time.monotonic() < deadline:
        time.sleep(poll_interval)
        try:
            resp = requests.get(poll_url, headers=headers, timeout=30)
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise ReplicateError(
                f"Replicate polling request failed: {exc}",
                error_type="connection_error",
            ) from exc
        prediction = resp.json()
        status = (prediction.get("status") or "").lower()
        if status in _TERMINAL_STATES:
            return prediction

    raise ReplicateError(
        f"Timed out after {int(timeout)}s waiting for Replicate prediction",
        error_type="timeout",
    )


def run_model(
    model: str,
    input_payload: Dict[str, Any],
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    poll_interval: float = DEFAULT_POLL_INTERVAL_SECONDS,
) -> Any:
    """Run an official Replicate model and return its raw ``output``.

    ``model`` is an ``owner/name`` slug (no version hash). Raises
    :class:`ReplicateError` on any failure; otherwise returns the prediction
    ``output`` (commonly a URI string, sometimes a list/dict).
    """
    token = resolve_replicate_token()
    if not token:
        raise ReplicateError(
            "REPLICATE_API_TOKEN is not set. Add it to your .env or run "
            "`hermes setup`. Get a token at https://replicate.com/account/api-tokens",
            error_type="missing_api_key",
        )

    url = f"{REPLICATE_API_BASE}/models/{model}/predictions"
    # ``Prefer: wait`` makes Replicate hold the connection open until the
    # prediction finishes or ~60s elapses — fast models return in one call.
    headers = {**_headers(token), "Prefer": "wait"}

    # Drop None values so the model sees clean defaults.
    clean_input = {k: v for k, v in input_payload.items() if v is not None}

    try:
        resp = requests.post(
            url, headers=headers, json={"input": clean_input}, timeout=120
        )
    except requests.Timeout as exc:
        raise ReplicateError(
            "Replicate request timed out while submitting the prediction",
            error_type="timeout",
        ) from exc
    except requests.ConnectionError as exc:
        raise ReplicateError(
            f"Could not reach Replicate: {exc}", error_type="connection_error"
        ) from exc

    if resp.status_code not in (200, 201):
        detail = _extract_error_detail(resp)
        etype = "missing_api_key" if resp.status_code in (401, 403) else "api_error"
        raise ReplicateError(
            f"Replicate prediction failed (HTTP {resp.status_code}): {detail}",
            error_type=etype,
            status=resp.status_code,
        )

    prediction = resp.json()
    prediction = _poll_until_complete(
        prediction, token, timeout=timeout, poll_interval=poll_interval
    )

    status = (prediction.get("status") or "").lower()
    if status != "succeeded":
        err = prediction.get("error") or f"prediction ended with status '{status}'"
        raise ReplicateError(str(err), error_type=f"replicate_{status or 'unknown'}")

    return prediction.get("output")


def first_output_url(output: Any) -> Optional[str]:
    """Extract the first deliverable URL from a Replicate ``output`` value.

    Handles the three shapes Replicate models return: a bare URI string, a
    list of URIs (image batches), and the occasional ``{"url": ...}`` dict.
    """
    if output is None:
        return None
    if isinstance(output, str):
        return output or None
    if isinstance(output, list):
        for item in output:
            if isinstance(item, str) and item:
                return item
            if isinstance(item, dict):
                candidate = item.get("url") or item.get("video") or item.get("image")
                if candidate:
                    return str(candidate)
        return None
    if isinstance(output, dict):
        candidate = output.get("url") or output.get("video") or output.get("image")
        return str(candidate) if candidate else None
    return None
