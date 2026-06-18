"""Replicate video generation backend.

Exposes Replicate-hosted video models as a :class:`VideoGenProvider`. The
default — and the model the user is steered toward — is Google's
**Veo 3.1** (``google/veo-3.1``): the leading 2026 video model with native,
synchronized audio. Covers text-to-video and image-to-video (pass
``image_url`` to animate a still).

Auth: ``REPLICATE_API_TOKEN`` (or ``REPLICATE_API_KEY``) in the environment.
Veo 3.1 returns an HTTPS delivery URL; the gateway downloads and delivers it.
"""

from __future__ import annotations

import base64
import logging
import mimetypes
from pathlib import Path
from typing import Any, Dict, List, Optional

from agent.video_gen_provider import (
    DEFAULT_ASPECT_RATIO,
    DEFAULT_RESOLUTION,
    VideoGenProvider,
    error_response,
    success_response,
)
from tools.replicate_common import (
    ReplicateError,
    first_output_url,
    has_replicate_token,
    run_model,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Model catalog
# ---------------------------------------------------------------------------

_MODELS: Dict[str, Dict[str, Any]] = {
    "google/veo-3.1": {
        "display": "Google Veo 3.1",
        "speed": "~1-3 min",
        "strengths": "Best-in-class 2026 video with native synchronized audio; "
                     "text-to-video and image-to-video.",
        "price": "see https://replicate.com/google/veo-3.1",
        "modalities": ["text", "image"],
    },
}

DEFAULT_MODEL = "google/veo-3.1"

# Veo 3.1 surface (from the Replicate model schema).
VALID_ASPECT_RATIOS = {"16:9", "9:16"}
VALID_RESOLUTIONS = {"720p", "1080p"}
VALID_DURATIONS = (4, 6, 8)
DEFAULT_DURATION = 8
MAX_REFERENCE_IMAGES = 3


def _clamp_aspect_ratio(value: str) -> str:
    v = (value or "").strip()
    if v in VALID_ASPECT_RATIOS:
        return v
    # Map the wider common set down to Veo's two options by orientation.
    if v in {"9:16", "3:4", "2:3"}:
        return "9:16"
    return "16:9"


def _clamp_resolution(value: str) -> str:
    v = (value or "").strip().lower()
    return v if v in VALID_RESOLUTIONS else "1080p"


def _clamp_duration(value: Optional[int]) -> int:
    if value is None:
        return DEFAULT_DURATION
    # Snap to the nearest supported duration.
    return min(VALID_DURATIONS, key=lambda d: abs(d - value))


def _image_ref_to_replicate_input(value: str) -> str:
    """Return a URL or data URI accepted by Replicate for image inputs."""
    ref = (value or "").strip()
    if not ref:
        return ""
    lower = ref.lower()
    if lower.startswith(("http://", "https://", "data:image/")):
        return ref

    path = Path(ref).expanduser()
    if not path.is_file():
        return ref

    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    if not mime.startswith("image/"):
        return ref
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


# ---------------------------------------------------------------------------
# Provider
# ---------------------------------------------------------------------------


class ReplicateVideoGenProvider(VideoGenProvider):
    """Replicate-hosted video backend (defaults to Google Veo 3.1)."""

    @property
    def name(self) -> str:
        return "replicate"

    @property
    def display_name(self) -> str:
        return "Replicate"

    def is_available(self) -> bool:
        return has_replicate_token()

    def list_models(self) -> List[Dict[str, Any]]:
        return [{"id": mid, **meta} for mid, meta in _MODELS.items()]

    def default_model(self) -> Optional[str]:
        return DEFAULT_MODEL

    def get_setup_schema(self) -> Dict[str, Any]:
        return {
            "name": "Replicate (Veo 3.1)",
            "badge": "paid",
            "tag": "Google Veo 3.1 — text/image-to-video with native audio",
            "env_vars": [
                {
                    "key": "REPLICATE_API_TOKEN",
                    "prompt": "Replicate API token",
                    "url": "https://replicate.com/account/api-tokens",
                },
            ],
        }

    def capabilities(self) -> Dict[str, Any]:
        return {
            "modalities": ["text", "image"],
            "aspect_ratios": sorted(VALID_ASPECT_RATIOS),
            "resolutions": sorted(VALID_RESOLUTIONS),
            "max_duration": 8,
            "min_duration": 4,
            "supports_audio": True,
            "supports_negative_prompt": True,
            "max_reference_images": MAX_REFERENCE_IMAGES,
        }

    def generate(
        self,
        prompt: str,
        *,
        model: Optional[str] = None,
        image_url: Optional[str] = None,
        reference_image_urls: Optional[List[str]] = None,
        duration: Optional[int] = None,
        aspect_ratio: str = DEFAULT_ASPECT_RATIO,
        resolution: str = DEFAULT_RESOLUTION,
        negative_prompt: Optional[str] = None,
        audio: Optional[bool] = None,
        seed: Optional[int] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        if not has_replicate_token():
            return error_response(
                error="REPLICATE_API_TOKEN is not set. Add it via `hermes setup` "
                      "or your .env (https://replicate.com/account/api-tokens).",
                error_type="missing_api_key",
                provider="replicate",
                prompt=prompt,
            )

        prompt = (prompt or "").strip()
        if not prompt:
            return error_response(
                error="prompt is required for Replicate video generation",
                error_type="missing_prompt",
                provider="replicate",
                prompt=prompt,
            )

        model_id = (model or "").strip() or DEFAULT_MODEL
        clamped_ar = _clamp_aspect_ratio(aspect_ratio)
        clamped_res = _clamp_resolution(resolution)
        clamped_dur = _clamp_duration(duration)

        image_input = _image_ref_to_replicate_input(image_url or "") or None
        modality_used = "image" if image_input else "text"

        refs: List[str] = []
        for ref in (reference_image_urls or []):
            normalized = _image_ref_to_replicate_input(ref)
            if normalized:
                refs.append(normalized)
        refs = refs[:MAX_REFERENCE_IMAGES]

        payload: Dict[str, Any] = {
            "prompt": prompt,
            "aspect_ratio": clamped_ar,
            "resolution": clamped_res,
            "duration": clamped_dur,
            # Veo's native audio is its headline feature — default it on.
            "generate_audio": True if audio is None else bool(audio),
            "image": image_input,
            "negative_prompt": (negative_prompt or "").strip() or None,
            "seed": seed,
            "reference_images": refs or None,
        }

        try:
            output = run_model(model_id, payload)
        except ReplicateError as exc:
            logger.error("Replicate video gen failed (%s): %s", exc.error_type, exc)
            return error_response(
                error=f"Replicate video generation failed: {exc}",
                error_type=exc.error_type,
                provider="replicate",
                model=model_id,
                prompt=prompt,
                aspect_ratio=clamped_ar,
            )

        video_url = first_output_url(output)
        if not video_url:
            return error_response(
                error="Replicate returned no video URL",
                error_type="empty_response",
                provider="replicate",
                model=model_id,
                prompt=prompt,
                aspect_ratio=clamped_ar,
            )

        return success_response(
            video=video_url,
            model=model_id,
            prompt=prompt,
            modality=modality_used,
            aspect_ratio=clamped_ar,
            duration=clamped_dur,
            provider="replicate",
            extra={"resolution": clamped_res},
        )


# ---------------------------------------------------------------------------
# Plugin entry point
# ---------------------------------------------------------------------------


def register(ctx: Any) -> None:
    """Plugin entry point — wire ``ReplicateVideoGenProvider`` into the registry."""
    ctx.register_video_gen_provider(ReplicateVideoGenProvider())
