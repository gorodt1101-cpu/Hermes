"""Replicate image generation backend.

Exposes Replicate-hosted image models as an :class:`ImageGenProvider`. The
default — and the model the user is steered toward — is Google's
**Nano Banana 2** (``google/nano-banana-2``), Google's flagship image
generation/editing model (Gemini 3.1 Flash Image), announced as their best
image model in early 2026.

Selection precedence (first hit wins):
1. explicit ``model=`` passed by the tool layer (``image_gen.model`` config)
2. :data:`DEFAULT_MODEL`

Auth: ``REPLICATE_API_TOKEN`` (or ``REPLICATE_API_KEY``) in the environment.
Replicate returns a persistent delivery URL; we download it into the Hermes
image cache so the messaging gateway always has a stable file to upload.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from agent.image_gen_provider import (
    DEFAULT_ASPECT_RATIO,
    ImageGenProvider,
    error_response,
    resolve_aspect_ratio,
    save_url_image,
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
    "google/nano-banana-2": {
        "display": "Nano Banana 2 (Gemini 3.1 Flash Image)",
        "speed": "~10-20s",
        "strengths": "Google's flagship image model — top-tier prompt "
                     "adherence, text rendering, and editing; up to 4K.",
        "price": "see https://replicate.com/google/nano-banana-2",
    },
    "black-forest-labs/flux-2-pro": {
        "display": "FLUX 2 Pro",
        "speed": "~6-10s",
        "strengths": "Studio photorealism, the open-weight reference family.",
        "price": "see https://replicate.com/black-forest-labs/flux-2-pro",
    },
}

DEFAULT_MODEL = "google/nano-banana-2"

# Our three abstract ratios → Replicate's native aspect_ratio strings (both
# nano-banana-2 and flux accept these).
_ASPECT_RATIOS = {
    "landscape": "16:9",
    "square": "1:1",
    "portrait": "9:16",
}


# ---------------------------------------------------------------------------
# Provider
# ---------------------------------------------------------------------------


class ReplicateImageGenProvider(ImageGenProvider):
    """Replicate-hosted image backend (defaults to Nano Banana 2)."""

    @property
    def name(self) -> str:
        return "replicate"

    @property
    def display_name(self) -> str:
        return "Replicate"

    def is_available(self) -> bool:
        return has_replicate_token()

    def list_models(self) -> List[Dict[str, Any]]:
        return [
            {
                "id": model_id,
                "display": meta.get("display", model_id),
                "speed": meta.get("speed", ""),
                "strengths": meta.get("strengths", ""),
                "price": meta.get("price", ""),
            }
            for model_id, meta in _MODELS.items()
        ]

    def default_model(self) -> Optional[str]:
        return DEFAULT_MODEL

    def get_setup_schema(self) -> Dict[str, Any]:
        return {
            "name": "Replicate",
            "badge": "paid",
            "tag": "Nano Banana 2 / FLUX 2 Pro — text-to-image via Replicate",
            "env_vars": [
                {
                    "key": "REPLICATE_API_TOKEN",
                    "prompt": "Replicate API token",
                    "url": "https://replicate.com/account/api-tokens",
                },
            ],
        }

    def generate(
        self,
        prompt: str,
        aspect_ratio: str = DEFAULT_ASPECT_RATIO,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        if not has_replicate_token():
            return error_response(
                error="REPLICATE_API_TOKEN is not set. Add it via `hermes setup` "
                      "or your .env (https://replicate.com/account/api-tokens).",
                error_type="missing_api_key",
                provider="replicate",
                aspect_ratio=aspect_ratio,
            )

        requested_model = (kwargs.get("model") or "").strip()
        model_id = requested_model or DEFAULT_MODEL
        aspect = resolve_aspect_ratio(aspect_ratio)

        payload: Dict[str, Any] = {
            "prompt": (prompt or "").strip(),
            "aspect_ratio": _ASPECT_RATIOS.get(aspect, "16:9"),
            "output_format": "png",
        }

        try:
            output = run_model(model_id, payload)
        except ReplicateError as exc:
            logger.error("Replicate image gen failed (%s): %s", exc.error_type, exc)
            return error_response(
                error=f"Replicate image generation failed: {exc}",
                error_type=exc.error_type,
                provider="replicate",
                model=model_id,
                prompt=prompt,
                aspect_ratio=aspect,
            )

        image_url = first_output_url(output)
        if not image_url:
            return error_response(
                error="Replicate returned no image URL",
                error_type="empty_response",
                provider="replicate",
                model=model_id,
                prompt=prompt,
                aspect_ratio=aspect,
            )

        # Materialise the bytes locally so the gateway has a stable file path.
        # Falls back to the bare URL if the download fails.
        image_ref = image_url
        try:
            saved_path = save_url_image(image_url, prefix="replicate")
            image_ref = str(saved_path)
        except Exception as exc:
            logger.warning(
                "Replicate image URL %s could not be cached (%s); using URL.",
                image_url, exc,
            )

        return success_response(
            image=image_ref,
            model=model_id,
            prompt=prompt,
            aspect_ratio=aspect,
            provider="replicate",
        )


# ---------------------------------------------------------------------------
# Plugin registration
# ---------------------------------------------------------------------------


def register(ctx: Any) -> None:
    """Register this provider with the image gen registry."""
    ctx.register_image_gen_provider(ReplicateImageGenProvider())
