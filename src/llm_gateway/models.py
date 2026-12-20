"""The shared model catalogue: identity, provider and price.

This is the single place where a model's identity and pricing metadata are
updated. One versioned table beats several copies drifting apart, and a
model's price is a fact about the *provider*, not about any product — which is
exactly the test for what belongs in this package.

What stays out: **which model a feature should use**. That is a product
decision, and putting it here would make one repository's choice everybody's.

Prices are declared in USD per million tokens; :mod:`llm_gateway.catalogs`
turns this table into the price catalogues the gateways use.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from types import MappingProxyType
from typing import Literal

from llm_gateway.contracts import ReasoningEffort
from llm_gateway.pricing import AudioRate, ImageRate, ModelRate, VideoRate

CATALOG_VERSION = "2026-12-20.1"
"""Bump on every price change. Recorded alongside every amount."""

Provider = str
PricingUnit = Literal["tokens", "audio_minutes", "images", "video_seconds"]
Modality = Literal["text", "audio", "image", "video", "realtime"]
"""What a model does, which is not how it is billed: Gemini's image models are
billed in tokens and still cannot answer a text call. Routing reads this,
pricing reads ``pricing_unit``. ``realtime`` marks a model served only over a
live session API that no adapter here speaks: catalogued for identity and
price, refused by every call."""
OPENAI_REASONING_EFFORTS: tuple[ReasoningEffort, ...] = (
    "none",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)
GEMINI_3_FLASH_REASONING_EFFORTS: tuple[ReasoningEffort, ...] = (
    "minimal",
    "low",
    "medium",
    "high",
)
GEMINI_3_PRO_REASONING_EFFORTS: tuple[ReasoningEffort, ...] = (
    "low",
    "medium",
    "high",
)
GEMINI_HELIUM_REASONING_EFFORTS: tuple[ReasoningEffort, ...] = (
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
)
GEMINI_4_HYDROGEN_REASONING_EFFORTS: tuple[ReasoningEffort, ...] = (
    "low",
    "medium",
    "high",
    "xhigh",
)
GEMINI_4_CARBON_REASONING_EFFORTS: tuple[ReasoningEffort, ...] = (
    "low",
    "medium",
    "high",
)
GROQ_GPT_OSS_REASONING_EFFORTS: tuple[ReasoningEffort, ...] = (
    "low",
    "medium",
    "high",
)


@dataclass(frozen=True, slots=True)
class ModelInfo:
    """One model: provider, pricing metadata, and supported request options."""

    id: str
    provider: Provider
    input_usd_per_mtok: Decimal
    output_usd_per_mtok: Decimal
    deprecated: bool = False
    notes: str = ""
    reasoning_efforts: tuple[ReasoningEffort, ...] = ()
    supports_temperature: bool = True
    """False for models whose API rejects the option outright.

    Declared rather than inferred, and defaulting to the permissive answer:
    an entry that says nothing keeps sending what the caller asked for.
    """
    pricing_unit: PricingUnit = "tokens"
    audio_usd_per_minute: Decimal | None = None
    """Audio rate for models billed by duration instead of tokens."""
    audio_minimum_seconds: int = 0
    modality: Modality = "text"
    image_usd_per_image: Decimal | None = None
    """Per-image rate, or ``None`` where the provider publishes none — Replicate
    bills community models by GPU time, so a fixed number would be a guess."""
    image_output_usd_per_mtok: Decimal | None = None
    """Image-output token rate when it differs from the model's text output rate."""
    image_input_usd_per_mtok: Decimal | None = None
    """Image-input token rate when it differs from the model's text input rate.

    OpenAI's image models publish both; Google's publish one rate covering
    text and image alike, and leave this ``None``."""
    video_usd_per_second: Decimal | None = None
    video_usd_per_second_by_resolution: Mapping[str, Decimal] = field(
        default_factory=lambda: MappingProxyType({})
    )
    """Per-second video rates. Resolution changes the rate on every video
    provider seen so far, so the table is keyed by it when the provider
    publishes more than one."""

    context_tiers: tuple[tuple[int, Decimal, Decimal], ...] = ()
    """Inclusive input-token thresholds and whole-request token rates."""
    input_modalities: tuple[Literal["text", "image", "video", "audio", "file"], ...] | None = None
    """Published input types where verified; ``None`` means not catalogued.

    Separate from ``modality``, which describes the output API. A video
    understanding model still produces text and uses token accounting.
    """

    @property
    def rate(self) -> ModelRate:
        """USD per million tokens read as microUSD per token — same number."""
        if self.pricing_unit != "tokens":
            raise ValueError(f"{self.id!r} is priced in {self.pricing_unit}, not tokens")
        return ModelRate(
            input_microusd_per_token=self.input_usd_per_mtok,
            output_microusd_per_token=self.output_usd_per_mtok,
            context_tiers=self.context_tiers,
        )

    @property
    def audio_rate(self) -> AudioRate:
        if self.pricing_unit != "audio_minutes" or self.audio_usd_per_minute is None:
            raise ValueError(f"{self.id!r} does not have an audio-minute rate")
        return AudioRate(
            usd_per_minute=self.audio_usd_per_minute,
            minimum_billable_seconds=self.audio_minimum_seconds,
        )

    @property
    def video_rate(self) -> VideoRate | None:
        """How a second of video is priced, or ``None`` when nothing prices it."""
        if self.modality != "video":
            raise ValueError(f"{self.id!r} does not generate video")
        if self.video_usd_per_second is None and not self.video_usd_per_second_by_resolution:
            return None
        return VideoRate(
            usd_per_second=self.video_usd_per_second,
            usd_per_second_by_resolution=self.video_usd_per_second_by_resolution,
        )

    @property
    def image_rate(self) -> ImageRate | None:
        """How one generated image is priced, or ``None`` when nothing prices it."""
        if self.modality != "image":
            raise ValueError(f"{self.id!r} does not generate images")
        if self.pricing_unit == "tokens":
            output_rate = (
                self.output_usd_per_mtok
                if self.image_output_usd_per_mtok is None
                else self.image_output_usd_per_mtok
            )
            return ImageRate(
                token_rate=ModelRate(
                    input_microusd_per_token=self.input_usd_per_mtok,
                    output_microusd_per_token=output_rate,
                ),
                input_image_microusd_per_token=self.image_input_usd_per_mtok,
            )
        if self.image_usd_per_image is None:
            return None
        return ImageRate(usd_per_image=self.image_usd_per_image)


def _m(
    model_id: str,
    provider: Provider,
    input_price: str,
    output_price: str,
    *,
    deprecated: bool = False,
    notes: str = "",
    reasoning_efforts: tuple[ReasoningEffort, ...] = (),
    supports_temperature: bool = True,
    pricing_unit: PricingUnit = "tokens",
    audio_price_per_minute: str | None = None,
    audio_minimum_seconds: int = 0,
    modality: Modality = "text",
    image_price: str | None = None,
    image_output_price_per_mtok: str | None = None,
    image_input_price_per_mtok: str | None = None,
    input_modalities: tuple[Literal["text", "image", "video", "audio", "file"], ...] | None = None,
    context_prices: tuple[tuple[int, str, str], ...] = (),
    video_price_per_second: str | None = None,
    video_prices_by_resolution: dict[str, str] | None = None,
) -> ModelInfo:
    return ModelInfo(
        id=model_id,
        input_modalities=input_modalities,
        context_tiers=tuple(
            (threshold, Decimal(input_rate), Decimal(output_rate))
            for threshold, input_rate, output_rate in context_prices
        ),
        provider=provider,
        input_usd_per_mtok=Decimal(input_price),
        output_usd_per_mtok=Decimal(output_price),
        deprecated=deprecated,
        notes=notes,
        reasoning_efforts=reasoning_efforts,
        supports_temperature=supports_temperature,
        pricing_unit=pricing_unit,
        audio_usd_per_minute=(
            Decimal(audio_price_per_minute) if audio_price_per_minute is not None else None
        ),
        audio_minimum_seconds=audio_minimum_seconds,
        modality=modality,
        image_usd_per_image=(Decimal(image_price) if image_price is not None else None),
        image_output_usd_per_mtok=(
            Decimal(image_output_price_per_mtok)
            if image_output_price_per_mtok is not None
            else None
        ),
        image_input_usd_per_mtok=(
            Decimal(image_input_price_per_mtok) if image_input_price_per_mtok is not None else None
        ),
        video_usd_per_second=(
            Decimal(video_price_per_second) if video_price_per_second is not None else None
        ),
        video_usd_per_second_by_resolution=MappingProxyType(
            {
                resolution: Decimal(price)
                for resolution, price in (video_prices_by_resolution or {}).items()
            }
        ),
    )


_ENTRIES: tuple[ModelInfo, ...] = (
    # ---- OpenAI ---------------------------------------------------------
    _m("gpt-5.1-2025-11-13", "openai", "1.25", "10.00", deprecated=True),
    _m("gpt-5.2-2025-12-11", "openai", "1.75", "14.00", deprecated=True),
    # These OpenAI reasoning models reject `temperature`: reasoning replaces it,
    # and sending it fails the whole call. A fallback onto one of these must not
    # inherit it.
    #
    # Earlier Sol versions stay resolvable for pinned callers and historical costs.
    _m(
        "gpt-6-sol",
        "openai",
        "2.00",
        "10.00",
        deprecated=True,
        reasoning_efforts=OPENAI_REASONING_EFFORTS,
        supports_temperature=False,
    ),
    _m(
        "gpt-6.1-sol",
        "openai",
        "2.00",
        "10.00",
        deprecated=True,
        reasoning_efforts=OPENAI_REASONING_EFFORTS,
        supports_temperature=False,
    ),
    _m(
        "gpt-6.2-sol",
        "openai",
        "2.00",
        "10.00",
        reasoning_efforts=("low", "medium", "high", "xhigh", "max"),
        supports_temperature=False,
        context_prices=((272_001, "4.00", "15.00"),),
    ),
    _m(
        "gpt-6-luna",
        "openai",
        "0.10",
        "0.50",
        reasoning_efforts=OPENAI_REASONING_EFFORTS,
        supports_temperature=False,
    ),
    # Superseded by the gpt-6 pair above, which is cheaper at every effort.
    # Kept resolvable so a pinned caller still routes, and deprecated so no
    # fallback chain derives its way back onto the dearer generation.
    _m(
        "gpt-5.6-sol",
        "openai",
        "5.00",
        "30.00",
        deprecated=True,
        reasoning_efforts=OPENAI_REASONING_EFFORTS,
        supports_temperature=False,
    ),
    _m(
        "gpt-6-astra",
        "openai",
        "10.00",
        "50.00",
        reasoning_efforts=OPENAI_REASONING_EFFORTS,
        supports_temperature=False,
    ),
    _m(
        "gpt-5.6-terra",
        "openai",
        "2.00",
        "12.00",
        notes="max output 128K tokens",
        reasoning_efforts=OPENAI_REASONING_EFFORTS,
        supports_temperature=False,
    ),
    _m(
        "gpt-5.6-luna",
        "openai",
        "0.20",
        "1.20",
        deprecated=True,
        reasoning_efforts=OPENAI_REASONING_EFFORTS,
        supports_temperature=False,
    ),
    # Served only on OpenAI's Realtime API (`v1/realtime`), never on Responses,
    # so `generate()` refuses them. The rates are the audio-token ones; text
    # tokens are cheaper, and `TokenUsage` cannot tell the two apart.
    _m("gpt-realtime-2.1", "openai", "32.00", "64.00", modality="realtime"),
    _m("gpt-realtime-2.1-mini", "openai", "10.00", "20.00", modality="realtime"),
    _m("gpt-realtime-2025-08-28", "openai", "32.00", "64.00", modality="realtime", deprecated=True),
    _m(
        "gpt-realtime-mini-2025-10-06",
        "openai",
        "10.00",
        "20.00",
        modality="realtime",
        deprecated=True,
    ),
    _m(
        "gpt-realtime-mini-2025-12-15",
        "openai",
        "10.00",
        "20.00",
        modality="realtime",
        deprecated=True,
    ),
    _m(
        "gpt-realtime-1.5-2026-02-25",
        "openai",
        "32.00",
        "64.00",
        modality="realtime",
        deprecated=True,
    ),
    _m(
        "gpt-transcribe",
        "openai",
        "0",
        "0",
        notes="speech-to-text; billed at USD 0.0045 per audio minute",
        supports_temperature=False,
        pricing_unit="audio_minutes",
        audio_price_per_minute="0.0045",
    ),
    # ---- OpenAI image generation ----------------------------------------
    # Billed as tokens like Gemini's image models, but at three rates rather
    # than two: prompt text at 5.00, a reference image at 8.00, and the
    # generated picture at 30.00. ``ImageUsage.input_image_tokens`` is what
    # separates the first two; without it an edit is priced as if its
    # reference photos had been prose.
    _m(
        "gpt-image-2.5-flare",
        "openai",
        "5.00",
        "30.00",
        notes="image generation and editing; quality tier multiplies output tokens "
        "(a 768x1376 image is ~239 at medium and ~991 at high)",
        supports_temperature=False,
        modality="image",
        image_input_price_per_mtok="8.00",
        # The only output these models produce is the picture, so the two
        # rates coincide. Declared anyway: the catalogue guard exists
        # because an image priced at a text rate is off by twentyfold.
        image_output_price_per_mtok="30.00",
    ),
    _m(
        "gpt-image-2.5-sunburst",
        "openai",
        "5.00",
        "30.00",
        notes="same rates as flare, tuned for editing precision rather than speed",
        supports_temperature=False,
        modality="image",
        image_input_price_per_mtok="8.00",
        image_output_price_per_mtok="30.00",
    ),
    # ---- Groq (OpenAI-compatible ids, served by Groq) -------------------
    _m(
        "whisper-large-v3-turbo",
        "groq",
        "0",
        "0",
        notes="Whisper speech-to-text; billed at USD 0.04 per audio hour",
        supports_temperature=False,
        pricing_unit="audio_minutes",
        audio_price_per_minute="0.0006666666666666666666666667",
        audio_minimum_seconds=10,
    ),
    _m(
        "whisper-large-v3",
        "groq",
        "0",
        "0",
        notes="Whisper speech-to-text; billed at USD 0.111 per audio hour",
        supports_temperature=False,
        pricing_unit="audio_minutes",
        audio_price_per_minute="0.00185",
        audio_minimum_seconds=10,
    ),
    _m(
        "distil-whisper-large-v3-en",
        "groq",
        "0",
        "0",
        notes="English-only Whisper speech-to-text; billed at USD 0.02 per audio hour",
        deprecated=True,
        supports_temperature=False,
        pricing_unit="audio_minutes",
        audio_price_per_minute="0.0003333333333333333333333333",
        audio_minimum_seconds=10,
    ),
    _m(
        "openai/gpt-oss-120b",
        "groq",
        "0.15",
        "0.60",
        notes="the openai/ prefix is not OpenAI",
        reasoning_efforts=GROQ_GPT_OSS_REASONING_EFFORTS,
    ),
    _m(
        "openai/gpt-oss-20b",
        "groq",
        "0.075",
        "0.30",
        notes="the openai/ prefix is not OpenAI",
        reasoning_efforts=GROQ_GPT_OSS_REASONING_EFFORTS,
    ),
    _m("meta-llama/llama-4-scout-17b-16e-instruct", "groq", "0.11", "0.34", deprecated=True),
    _m("meta-llama/llama-4-maverick-17b-128e-instruct", "groq", "0.50", "0.77", deprecated=True),
    # ---- AssemblyAI ------------------------------------------------------
    _m(
        "assemblyai-stt-3-7",
        "assemblyai",
        "0",
        "0",
        notes="pre-recorded speech-to-text; base rate of USD 0.21 per audio hour",
        supports_temperature=False,
        pricing_unit="audio_minutes",
        audio_price_per_minute="0.0035",
    ),
    _m(
        "assemblyai-universal-3-pro",
        "assemblyai",
        "0",
        "0",
        notes="speech-to-text; billed at USD 0.21 per audio hour",
        supports_temperature=False,
        pricing_unit="audio_minutes",
        audio_price_per_minute="0.0035",
        deprecated=True,
    ),
    _m(
        "assemblyai-universal-2",
        "assemblyai",
        "0",
        "0",
        notes="speech-to-text; billed at USD 0.15 per audio hour",
        supports_temperature=False,
        pricing_unit="audio_minutes",
        audio_price_per_minute="0.0025",
    ),
    # ---- Google Gemini --------------------------------------------------
    _m(
        "gemini-3-flash-preview",
        "gemini",
        "0.50",
        "3.00",
        deprecated=True,
        reasoning_efforts=GEMINI_3_FLASH_REASONING_EFFORTS,
    ),
    _m(
        "gemini-3-pro-preview",
        "gemini",
        "2.00",
        "12.00",
        deprecated=True,
        reasoning_efforts=GEMINI_3_PRO_REASONING_EFFORTS,
    ),
    _m(
        "gemini-3-pro-image",
        "gemini",
        "2.00",
        "12.00",
        modality="image",
        image_output_price_per_mtok="120.00",
    ),
    _m(
        "gemini-3.1-flash-lite-preview",
        "gemini",
        "0.25",
        "1.50",
        notes="text/image/video share",
        reasoning_efforts=GEMINI_3_FLASH_REASONING_EFFORTS,
    ),
    _m(
        "gemini-3.1-flash-lite-image",
        "gemini",
        "0.25",
        "1.50",
        modality="image",
        image_output_price_per_mtok="30.00",
    ),
    _m(
        "gemini-3.1-flash-image",
        "gemini",
        "0.50",
        "3.00",
        modality="image",
        image_output_price_per_mtok="60.00",
    ),
    _m(
        "gemini-3.1-flash-image-preview",
        "gemini",
        "0.50",
        "3.00",
        deprecated=True,
        modality="image",
        image_output_price_per_mtok="60.00",
    ),
    _m(
        "gemini-3.1-pro-preview",
        "gemini",
        "2.00",
        "12.00",
        reasoning_efforts=GEMINI_3_PRO_REASONING_EFFORTS,
    ),
    _m(
        "gemini-3.5-flash",
        "gemini",
        "1.50",
        "9.00",
        reasoning_efforts=GEMINI_3_FLASH_REASONING_EFFORTS,
    ),
    _m(
        "gemini-3.5-flash-lite",
        "gemini",
        "0.30",
        "2.50",
        reasoning_efforts=GEMINI_3_FLASH_REASONING_EFFORTS,
    ),
    _m(
        "gemini-3.6-flash",
        "gemini",
        "1.50",
        "7.50",
        deprecated=True,
        reasoning_efforts=GEMINI_3_FLASH_REASONING_EFFORTS,
    ),
    _m(
        "gemini-3.8-flash",
        "gemini",
        "0.75",
        "3.75",
        reasoning_efforts=GEMINI_3_FLASH_REASONING_EFFORTS,
    ),
    _m(
        "gemini-helium",
        "gemini",
        "1.50",
        "7.50",
        notes="Gemini Helium, successor to Gemini 4 Hydrogen; ignores sampling parameters",
        reasoning_efforts=GEMINI_HELIUM_REASONING_EFFORTS,
        supports_temperature=False,
    ),
    _m(
        "gemini-4-hydrogen",
        "gemini",
        "1.50",
        "7.50",
        notes="Gemini 4 Hydrogen; ignores sampling parameters",
        reasoning_efforts=GEMINI_4_HYDROGEN_REASONING_EFFORTS,
        supports_temperature=False,
    ),
    _m(
        "gemini-4-carbon",
        "gemini",
        "4.00",
        "20.00",
        notes=(
            "Gemini 4 Carbon standard rate since 2026-12-01 (USD 4/20 per MTok); "
            "it was USD 2/10 through 2026-11-30"
        ),
        reasoning_efforts=GEMINI_4_CARBON_REASONING_EFFORTS,
        supports_temperature=False,
    ),
    _m(
        "gemini-pro-latest",
        "gemini",
        "2.00",
        "12.00",
        notes="floating alias; prefer a pinned id",
        reasoning_efforts=GEMINI_3_PRO_REASONING_EFFORTS,
    ),
    _m(
        "gemini-flash-latest",
        "gemini",
        "1.50",
        "9.00",
        notes="floating alias; prefer a pinned id",
        reasoning_efforts=GEMINI_3_FLASH_REASONING_EFFORTS,
    ),
    _m(
        "gemini-flash-lite-latest",
        "gemini",
        "0.25",
        "1.50",
        notes="floating alias; prefer a pinned id",
        reasoning_efforts=GEMINI_3_FLASH_REASONING_EFFORTS,
    ),
    # ---- OpenRouter -----------------------------------------------------
    _m("google/gemini-3-flash-preview", "openrouter", "0.50", "3.00", deprecated=True),
    _m("google/gemini-3-pro-preview", "openrouter", "2.00", "12.00", deprecated=True),
    _m("google/gemini-3.1-flash-lite-preview", "openrouter", "0.25", "1.50"),
    # OpenRouter resells Google's own rates, image tokens included: its
    # `image_output` is 60.00/Mtok, while the 3.00 above is the text one.
    _m(
        "google/gemini-3.1-flash-image",
        "openrouter",
        "0.50",
        "3.00",
        modality="image",
        image_output_price_per_mtok="60.00",
    ),
    _m("google/gemini-3.1-pro-preview", "openrouter", "2.00", "12.00"),
    _m("google/gemini-3.5-flash", "openrouter", "1.50", "9.00"),
    _m("google/gemini-3.5-flash-lite", "openrouter", "0.30", "2.50"),
    _m("google/gemini-3.6-flash", "openrouter", "1.50", "7.50", deprecated=True),
    _m("google/gemini-3.8-flash", "openrouter", "0.75", "3.75"),
    _m(
        "google/gemini-helium",
        "openrouter",
        "1.50",
        "7.50",
        input_modalities=("text", "image", "audio", "video", "file"),
        notes="Gemini Helium; reasoning effort forwarded to the model",
        reasoning_efforts=GEMINI_HELIUM_REASONING_EFFORTS,
        supports_temperature=False,
    ),
    _m(
        "google/gemini-4-hydrogen",
        "openrouter",
        "1.50",
        "7.50",
        input_modalities=("text", "image", "audio", "video", "file"),
        notes="Gemini 4 Hydrogen; reasoning effort forwarded to the model",
        reasoning_efforts=GEMINI_4_HYDROGEN_REASONING_EFFORTS,
        supports_temperature=False,
    ),
    _m(
        "google/gemini-4-carbon",
        "openrouter",
        "4.00",
        "20.00",
        input_modalities=("text", "image", "audio", "video", "file"),
        notes=(
            "OpenRouter lists USD 4/20 per MTok (verified 2026-12-14), "
            "matching Google's standard rate since 2026-12-01"
        ),
        reasoning_efforts=GEMINI_4_CARBON_REASONING_EFFORTS,
        supports_temperature=False,
    ),
    _m("anthropic/claude-sonnet-4.6", "openrouter", "3.00", "15.00", deprecated=True),
    # Claude 5.5 rejects a non-default temperature/top_p with HTTP 400.
    _m(
        "anthropic/claude-sonnet-5.5",
        "openrouter",
        "2.00",
        "10.00",
        supports_temperature=False,
    ),
    _m(
        "anthropic/claude-opus-5.5",
        "openrouter",
        "4.00",
        "20.00",
        supports_temperature=False,
    ),
    _m("x-ai/grok-4.5", "openrouter", "2.00", "6.00"),
    _m(
        "~anthropic/claude-sonnet-latest",
        "openrouter",
        "2.00",
        "10.00",
        notes="floating alias; prefer a pinned id",
        supports_temperature=False,
    ),
    _m(
        "~anthropic/claude-opus-latest",
        "openrouter",
        "4.00",
        "20.00",
        notes="floating alias; prefer a pinned id",
        supports_temperature=False,
    ),
    _m(
        "~deepseek/deepseek-v4-flash-latest",
        "openrouter",
        "0.09",
        "0.18",
        notes="floating alias; prefer a pinned id",
    ),
    _m(
        "~moonshotai/kimi-latest",
        "openrouter",
        "2.90",
        "14.00",
        notes="floating alias; prefer a pinned id",
    ),
    _m(
        "bytedance-seed/seed-2-1-turbo",
        "openrouter",
        "0.50",
        "2.50",
        input_modalities=("text", "image", "video"),
        notes="262144 context; reasoning uses provider defaults (no published effort levels)",
    ),
    _m(
        "bytedance-seed/seed-2.0-lite",
        "openrouter",
        "0.25",
        "2.00",
        input_modalities=("text", "image", "video"),
        reasoning_efforts=("none", "minimal", "low", "medium", "high"),
        context_prices=((128000, "0.50", "4.00"),),
        notes="262144 context; both rates double at 128000 input tokens",
    ),
    _m(
        "bytedance-seed/seed-2.0-mini",
        "openrouter",
        "0.10",
        "0.40",
        input_modalities=("text", "image", "video"),
        reasoning_efforts=("none", "minimal", "low", "medium", "high"),
        context_prices=((128000, "0.20", "0.80"),),
        notes="262144 context; both rates double at 128000 input tokens",
    ),
    _m(
        "qwen/qwen3.8-omni-flash",
        "openrouter",
        "0.15",
        "0.47",
        input_modalities=("text", "image", "audio", "video"),
        notes="1M context; reasoning uses provider defaults (token budget, not effort levels)",
    ),
    _m("qwen/qwen3.8-max", "openrouter", "2.00", "6.00"),
    _m(
        "qwen/qwen4-max",
        "openrouter",
        "1.425",
        "4.275",
        reasoning_efforts=("none", "low", "high", "xhigh"),
        input_modalities=("text", "image", "video"),
        notes="1M context; OpenRouter API rates verified 2026-11-17; upstream rates vary",
    ),
    _m("deepseek/deepseek-chat-v3.1", "openrouter", "0.28", "0.42", deprecated=True),
    _m(
        "deepseek/deepseek-r1-distill-qwen-7b",
        "openrouter",
        "0.55",
        "2.19",
        deprecated=True,
    ),
    _m("deepseek/deepseek-v4-flash", "openrouter", "0.14", "0.28"),
    _m("deepseek/deepseek-v4-pro", "openrouter", "0.435", "0.87"),
    _m("moonshotai/kimi-k2-thinking", "openrouter", "0.50", "1.50", deprecated=True),
    _m("moonshotai/kimi-k2.6", "openrouter", "0.74", "3.49", deprecated=True),
    # ---- Replicate (image generation, billed per image or per GPU second) --
    _m(
        "black-forest-labs/flux-kontext-pro",
        "replicate",
        "0",
        "0",
        notes="image editing; USD 0.04 per output image",
        supports_temperature=False,
        pricing_unit="images",
        modality="image",
        image_price="0.04",
    ),
    _m(
        "prunaai/p-image",
        "replicate",
        "0",
        "0",
        notes="image generation; USD 5 per thousand output images, so 0.005 each. "
        "Replicate used to bill this one by GPU time and published no rate at all",
        supports_temperature=False,
        pricing_unit="images",
        modality="image",
        image_price="0.005",
    ),
    _m(
        "prunaai/z-image-turbo",
        "replicate",
        "0",
        "0",
        notes="image generation, no safety checker of its own. Billed per output "
        "megapixel and not per image — 0.005 per megapixel at the 1MP tier, "
        "rising to 0.02 at 4MP — and ImageUsage counts images, not pixels, so no "
        "rate is catalogued and cost reports UNAVAILABLE. The adapter sends no "
        "dimensions, so Replicate's 1024x1024 default applies: about USD 0.0052 "
        "an image, which an ImagePriceCatalog can state as fact once measured",
        supports_temperature=False,
        pricing_unit="images",
        modality="image",
    ),
    _m(
        "bytedance/seedream-4",
        "replicate",
        "0",
        "0",
        notes="no per-image rate verified; supply an ImagePriceCatalog to price it",
        supports_temperature=False,
        pricing_unit="images",
        modality="image",
    ),
    _m(
        "wan-video/wan-2.2-5b-fast",
        "replicate",
        "0",
        "0",
        notes="text-to-video and image-to-video, billed by GPU time, so no "
        "per-second rate exists to publish; supply a VideoPriceCatalog to price it",
        supports_temperature=False,
        pricing_unit="video_seconds",
        modality="video",
    ),
    _m(
        "kwaivgi/kling-v3-video",
        "replicate",
        "0",
        "0",
        notes="3-15s clips; 'mode' selects 720p/1080p/4K. No per-second rate "
        "verified against the API, so cost reports UNAVAILABLE rather than a guess",
        supports_temperature=False,
        pricing_unit="video_seconds",
        modality="video",
    ),
    _m(
        "bytedance/seedance-2.5",
        "replicate",
        "0",
        "0",
        notes="clips up to 30s at 480p or 720p; USD 0.1028 per second at 480p, "
        "0.2312 at 720p. Those are the rates for the variant this package can "
        "reach: sending a reference video costs about four times as much, and "
        "VideoRequest has no field that would send one",
        supports_temperature=False,
        pricing_unit="video_seconds",
        modality="video",
        video_prices_by_resolution={"480p": "0.1028", "720p": "0.2312"},
    ),
    # ---- WaveSpeed ------------------------------------------------------
    _m(
        "wavespeed-ai/minimax-h3/image-to-video",
        "wavespeed",
        "0",
        "0",
        notes="MiniMax H3 open weights; USD 0.04 per second at 480p, 0.08 at 768p",
        supports_temperature=False,
        pricing_unit="video_seconds",
        modality="video",
        video_prices_by_resolution={"480p": "0.04", "768p": "0.08"},
    ),
    _m(
        "wavespeed-ai/hidream-i1-dev",
        "wavespeed",
        "0",
        "0",
        notes="image generation; USD 0.012 per image, rising with output size",
        supports_temperature=False,
        pricing_unit="images",
        modality="image",
        image_price="0.012",
    ),
    _m(
        "wavespeed-ai/chroma",
        "wavespeed",
        "0",
        "0",
        notes="image generation; USD 0.015 per image, flat. Unfiltered by "
        "design, which is a property of the weights and not a licence: the "
        "provider's own safety checker and terms still apply",
        supports_temperature=False,
        pricing_unit="images",
        modality="image",
        image_price="0.015",
    ),
    # ---- Venice -----------------------------------------------------------
    # Rates read from Venice's `/models` on 2026-11-21. Uncensored weights are
    # a property of the model, not a licence: Venice's terms still apply.
    _m(
        "deepseek-v4-1-flash-1017-uncensored",
        "venice",
        "0.33",
        "1.32",
        notes="DeepSeek V4.1 Flash with refusals edited out of the weights. Thinks "
        "at Venice's default effort, which this package does not set; reasoning "
        "is reported inside completion_tokens. Cache reads are USD 0.00825/M, "
        "priced here at the full input rate",
    ),
    _m(
        "venice-uncensored-1-2",
        "venice",
        "0.20",
        "0.90",
        notes="Dolphin Mistral 24B Venice Edition, uncensored; no reasoning",
    ),
    _m(
        "venice-uncensored-role-play",
        "venice",
        "0.50",
        "2.00",
        notes="dphnAI 24B 3.2 RP, uncensored and tuned for role play; no reasoning",
    ),
    _m(
        "minimax-h3-chili-text-to-video",
        "venice",
        "0",
        "0",
        notes="uncensored MiniMax H3, text-to-video only: 4-15s at 768p, audio "
        "always on. Billed per clip and not linearly per second — Venice quotes "
        "USD 0.12 for 4s, 0.15 for 5s, 0.35 for 10s and 0.60 for 15s — so no "
        "per-second rate is catalogued and cost reports UNAVAILABLE",
        supports_temperature=False,
        pricing_unit="video_seconds",
        modality="video",
    ),
    _m(
        "minimax-h3-chili-image-to-video",
        "venice",
        "0",
        "0",
        notes="uncensored MiniMax H3 animating a first frame, URL or bytes: 4-15s "
        "at 768p, shaped by the frame, audio always on. Billed per clip — Venice "
        "quotes USD 0.13 for 4s, 0.17 for 5s, 0.40 for 10s and 0.69 for 15s — so "
        "no per-second rate is catalogued and cost reports UNAVAILABLE",
        supports_temperature=False,
        pricing_unit="video_seconds",
        modality="video",
    ),
)

MODEL_CATALOG: Mapping[str, ModelInfo] = MappingProxyType({entry.id: entry for entry in _ENTRIES})
"""Read-only: a consumer repricing an entry in place would reprice it for every
gateway in the process. Negotiated rates go through ``builtin_price_catalog``."""


def lookup_model(model_id: str) -> ModelInfo | None:
    """Catalogue entry for a model, or ``None`` when it is not catalogued."""
    return MODEL_CATALOG.get(model_id)


def models_by_provider(provider: Provider) -> tuple[ModelInfo, ...]:
    return tuple(m for m in MODEL_CATALOG.values() if m.provider == provider)


# Only this provider-owned namespace is routable without a catalogue entry.
# Model families and vendor namespaces are deliberately not inferred: Groq's
# official list includes namespaced ids that also exist on OpenRouter.
_EXPLICIT_PROVIDER_PREFIXES: tuple[tuple[str, Provider], ...] = (("openrouter/", "openrouter"),)


def resolve_provider(model_id: str) -> Provider | None:
    """Which provider serves this model.

    The catalogue is authoritative. An id that is not catalogued is only
    accepted for the explicit ``openrouter/`` router namespace; every other
    unknown id returns ``None`` rather than being guessed into the wrong
    provider.
    """
    if is_retired_gemini_model(model_id):
        return None

    catalogued = MODEL_CATALOG.get(model_id)
    if catalogued is not None:
        return catalogued.provider

    for prefix, provider in _EXPLICIT_PROVIDER_PREFIXES:
        if model_id.startswith(prefix):
            return provider
    return None


def is_retired_gemini_model(model_id: str) -> bool:
    """Keep removed Gemini generations out of both direct and namespaced routes."""
    for component in model_id.lower().split("/"):
        if not component.startswith("gemini-"):
            continue
        version_prefix = component.removeprefix("gemini-")
        major = version_prefix[0] if version_prefix else ""
        if major == "4" and component in {"gemini-4-hydrogen", "gemini-4-carbon"}:
            continue
        if major.isdigit() and major != "3":
            return True
    return False
