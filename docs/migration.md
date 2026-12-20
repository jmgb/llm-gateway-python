# Migrating a consumer

The rule that makes this safe: **do not migrate call sites and implementation in
the same change.** Keep the public name, replace what is behind it.

## 1. Keep the existing entry point

A consumer's `gpt_request` (or equivalent) keeps its name, its signature and its
return shape. It stops *performing* the call and starts *translating* it. The
16+ callers of a large consumer should not need to change at all.

```python
async def gpt_request(ai_model, system_prompt, user_message, ..., tenant_id=None):
    """Same signature as always. Now a facade."""
    result = await _gateway.generate(LLMRequest(
        model=ai_model,
        system_prompt=system_prompt,
        messages=_build_messages(user_message, ...),
        temperature=temperature,
        request_id=current_request_id(),
        source=source,
    ))

    _record_in_ledger(tenant_id, result.usage, result.cost)   # your effect
    if result.execution.fallback_used:
        _alert(...)                                            # your effect

    return _flatten_as_before(result)   # the keys your callers expect
```

## 2. Wire your effects through ports

| Application concern | Port |
|---|---|
| Usage ledger per company/user/org | `UsageSink` |
| Telegram / Sentry / business alerts | `AlertSink` |
| Structured logging, metrics | `EventSink` |
| Model prices | `PriceCatalog` |

Sinks receive metadata only. If you need to log prompts, do it in your
application, where your redaction policy lives.

## 3. Build the gateway once, at startup

Credentials belong to the application. Construct clients from your own settings
and hand them in:

```python
gateway = LLMGateway(
    registry=build_registry(
        openai_client=create_openai_client(api_key=settings.OPENAI_API_KEY),
        gemini_client=create_gemini_client(api_key=settings.GEMINI_API_KEY),
    ),
    price_catalog=MyPriceCatalog(),  # yours, versioned, reconcilable
    usage_sink=MyLedger(),
)
```

Do not construct it at import time, and do not read keys inside the gateway.

## 4. Prove parity before deleting anything

Before removing the old implementation, confirm on the same inputs:

- same model actually used;
- same token counts;
- same cost, or a documented explanation of the difference;
- same output;
- same fallback behaviour;
- ledger entries and tenant attribution unchanged.

Delete the local implementation **only** for the paths you have verified.

## 5. Migrate callers later, per feature

Once the facade is stable, individual features can move from the flattened dict
to the typed result:

```python
respuesta["tokens_in"]  # legacy
result.usage.input_tokens  # typed — and None means "not reported"
```

That migration is optional and incremental. It is not part of adopting the
package.

## Rollback

Each consumer pins an immutable tag, so rolling back is a lock change. During
`0.x`, keep the legacy implementation reachable behind a flag for at least one
release: pinning protects you from a bad upgrade, not from a design you have
not exercised in production yet.

## Notes for specific shapes

- **A second layer over the facade** (e.g. a runner module) must migrate too;
  migrating the service alone leaves the real callers uncovered.
- **A facade inside a very large module** should be extracted to its own module
  before its callers are touched, so the diff stays reviewable.
- **Comparison experiments** must pin the same model on both sides and fail
  loudly if the two diverge, or the comparison silently stops being one.

## Upgrading from 0.6 to 0.7

Two changes need a look before the pin moves.

### Unusable output no longer raises its own error

A response that could not be parsed, or that violated the schema, used to reach
the caller as `OutputParsingError` or `SchemaValidationError`. It is now a
failed billable attempt: the fallback gets a turn, and a call that never
produces a usable answer raises `AllAttemptsFailed` like any other exhausted
call, carrying every attempt.

```python
except SchemaValidationError:      # 0.6 — no longer reached
except AllAttemptsFailed as error: # 0.7
    error.__cause__                # the OutputParsingError / SchemaValidationError
    error.attempts                 # what it cost, including the rejected answer
```

Catching `OutputError` still works for the attempt-level type through
`__cause__`, but not as the exception the call raises. A consumer that catches
`(AllAttemptsFailed, OutputError)` together already keeps working.

Expect the totals to move: the tokens that produced a rejected answer are now
inside `result.usage` and `result.cost`, where before they were absent. That is
the correction, not a regression — the provider had already invoiced them.

### A local override of the same behaviour must be deleted, not adapted

Some consumers worked around the 0.6 behaviour by subclassing `LLMGateway` and
reimplementing `_run`, importing `_interpret`, `_aggregate`,
`_request_for_model` or `_attempt_model` from `llm_gateway.gateway`.

Those are private, and 0.7 changed all of them: `_attempt_model` now returns a
completion or the failure that ended the model's turn, never `None`, because
validation moved inside it. **Delete the override.** Adapting it means running
the fallback plan twice — once in the subclass and once in the gateway — which
double-counts nothing but attempts every model twice as often as intended.

If you need behaviour the package does not offer, the supported seams are the
ports and the policies. An underscore-prefixed symbol is not one, and nothing
in `0.x` promises it will survive a minor.

## Upgrading to 0.14.1

Nothing to change. `0.14.1` only adds fields; every call site, port
implementation and stored payload from before keeps working unmodified.

Before this release, the `llm_fallback_used` alert told you *that* the gateway
degraded from one model to another, not *why*. An operator reading "degraded
from A to B" had to go reconstruct the reason from provider logs a deploy may
already have rotated away. The alert now carries `error_type`,
`error_message` and `failure_phase` for the failure that ended the requested
model's turn, plus a `failures` list with every attempt the call made. The
full payload shape is documented under "Reading a failure" in the README;
this section only covers what changes for an existing consumer.

If your `AlertSink.alert` implementation already forwards `fields` wholesale —
to Sentry, to a Telegram message, to a log line — the new keys arrive with no
code change. If it destructures specific keys instead, add the ones you want;
the old two (`requested_model`, `model_used`) are untouched.

The gap that matters is upstream of any of this: if your gateway was built
without an `AlertSink` (the default is a no-op sink that drops the alert),
none of this reaches you regardless of version. Registering one is the actual
migration step; everything else follows from it for free.

```python
class SentryFallbackAlerts:
    """Minimal AlertSink that reports why a fallback fired."""

    def alert(self, message: str, fields: dict[str, object]) -> None:
        if message != "llm_fallback_used":
            return
        sentry_sdk.capture_message(
            f"Fallback {fields['requested_model']} -> {fields['model_used']}: "
            f"{fields.get('error_type')}: {fields.get('error_message')}",
            level="warning",
        )
```

Reading the cause from typed code, instead of the alert payload, uses the same
three properties the README describes:

```python
result = await gateway.generate(request)
if result.execution.fallback_used:
    cause = result.execution.fallback_cause  # last failed attempt on the
    # requested model — not simply the last failure. With three models in
    # the plan, the last failure can belong to the second model, and
    # blaming it for why the first was abandoned would be wrong.
    log.warning(
        "fallback",
        cause=cause.error_message if cause else None,
        all_failures=[a.error_message for a in result.execution.failures],
    )
```

```python
try:
    result = await gateway.generate(request)
except AllAttemptsFailed as error:
    log.error("no model answered", reason=error.last_error_message)
```

## Upgrading to 0.15.0

**Breaking for callers that name `gemini-3.7-flash` or
`google/gemini-3.7-flash`.** Both entries are renamed to `gemini-3.8-flash` and
`google/gemini-3.8-flash`. No `3.7` entry is left behind, so `lookup_model` on
the old id returns `None` — and a `None` here is quiet: the request still goes
out, but without the catalogue there is no `reasoning_efforts` to send and no
rate to price the usage with. Grep for the old ids in code, environment
variables and stored configuration before upgrading.

Rates are unchanged (`0.75` input / `3.75` output USD per MTok). What moved is
the identity that carries them, and `CATALOG_VERSION` moves with it to
`2026-09-03.1`, so an amount recorded under `2026-08-15.1` still points at the
table that produced it.

## Upgrading to 0.15.1

Nothing to change, and prefer it over `0.15.0`. That release carried an
unreleased bump of the `openai` floor to `>=3.3`, which no consumer pinned to
`openai<3` could resolve; `0.15.1` restores `>=2.54,<4`. The catalogue and the
rename from `Upgrading to 0.15.0` are identical in both.

## Upgrading past 0.20

Six behaviours change, each toward refusing or recording what used to pass
silently:

- **Reasoning effort adapts to the nearest supported level**, not to `medium`.
  A caller sending `none` to Gemini 3 Pro now gets `low` (cheaper than before);
  one sending `max` to Groq GPT-OSS now gets `high` (dearer than before).
- **`MODEL_CATALOG` is read-only.** Code that assigned into it to reprice a
  model must pass `builtin_price_catalog(overrides=..., version=...)` instead.
- **A catalogued model without its provider's client raises
  `UnknownModelError`** rather than routing by another provider's prefix. A
  registry built with only a Groq client no longer sends OpenRouter's
  `qwen/...` ids to Groq; register the OpenRouter client to keep calling them.
  An adapter of your own that serves catalogued ids — an Azure wrapper over
  `gpt-*`, say — must be registered under the catalogue's provider name
  (`openai`), not a name of its own.
- **Store the `VideoJob` each poll returns.** A job passed to `poll_video()`
  already terminal is read back without being recorded again, so a worker and
  a webhook handler polling the same row bill the clip once. Writing a status
  into the row yourself — from a webhook payload, say — makes the gateway take
  the job as already billed.
- **`gpt-realtime` models are refused by `generate()`** with
  `ConfigurationError`, before anything is sent. They only ever worked on
  OpenAI's Realtime API, so a call naming one was already failing — after
  reaching the provider. Remove them from text plans and fallback chains.
- **`ResponseFormat.JSON_OBJECT` requires an object.** A reply that parses to a
  number, a boolean or a list is now an output-parsing failure, billed and
  handed to the fallback like any other unusable answer.


## Upgrading to 0.22.0

Gemini 4 Hydrogen and Carbon are available through Google and OpenRouter.
Applications migrating from a general-purpose Flash text model should select
`gemini-4-hydrogen` or `google/gemini-4-hydrogen` explicitly; the library does
not change application defaults or rewrite historical model IDs. Flash Lite,
image generation, speech and video models remain separate choices.

Hydrogen accepts `low`, `medium`, `high` and `xhigh`; Carbon accepts `low`,
`medium` and `high`. The gateway adapts unsupported efforts to the nearest
supported level, omits temperature for these models, and sends the effort
through Google's `thinking_level` or OpenRouter's `reasoning.effort`.

The Gemini extra now requires `google-genai>=2.34,<3`. The package requires
Python 3.13 or newer. See [pricing](pricing.md) for current rates and the
announced end of Carbon's introductory Google rate.

## Upgrading to 0.26.0

Gemini Helium succeeds Gemini 4 Hydrogen at the same price. Replace
`gemini-4-hydrogen` with `gemini-helium`, and `google/gemini-4-hydrogen` with
`google/gemini-helium`. The id carries no generation number, so review any
application check that matches `gemini-4`. Hydrogen stays in the catalogue:
pinned callers keep routing, and past usage keeps its price.

Helium accepts `minimal` besides Hydrogen's levels. A caller that sends `none`
or `minimal` reached Hydrogen as `low` and reaches Helium as `minimal`, with
less thinking. State `low` to keep the previous level. Temperature is omitted,
as it is for Hydrogen.

## Adding video to a consumer facade (0.23.0)

Updating a dependency makes `VideoInput` available; it does not add a video
parameter to your application's `gpt_request` or equivalent. The complete
[OpenRouter example](../README.md#image-and-video-understanding) shows client
construction, local file reading and a request without an application facade.
For an existing integration:

1. Pin `neutral-llm-gateway[openrouter]==0.23.0`, preserving the other extras you
   use, and regenerate the lockfile. The runtime requires Python 3.13 or later.
2. Build and register an OpenRouter client using the application's credential.
   A registered Google client does not serve `google/gemini-helium`.
3. Add an optional keyword-only `videos: tuple[VideoInput, ...] = ()` parameter
   to the facade and forward it through every intermediate runner/message
   builder. Keep existing positional arguments, text defaults, tenant accounting
   and return shape intact.
4. Put the sources on the user turn they belong to as `Message.videos`.
   `LLMRequest.attachments` references uploaded provider file IDs and is not the
   video-input channel. Preserve these fields when rebuilding history; never
   turn sources into strings or URLs embedded only in prompt text.
5. Call `LLMGateway.generate()` with an OpenRouter model that accepts video.
   `google/gemini-helium` (catalogued since 0.26.0) is the example model; the application's video
   default belongs to its own configuration. `generate_video()` creates new
   footage and does not analyse a supplied clip.

This minimal typed facade illustrates the forwarding step; keep the existing
request options and result mapping in your real facade:

```python
from llm_gateway import LLMGateway, LLMRequest, LLMResult, Message, VideoInput


async def gpt_request(
    gateway: LLMGateway,
    user_message: str,
    *,
    model: str,
    videos: tuple[VideoInput, ...] = (),
) -> LLMResult:
    return await gateway.generate(
        LLMRequest(
            model=model,
            messages=(Message("user", user_message, videos=videos),),
        )
    )
```

Use `VideoInput(data=clip_bytes, mime_type="video/mp4")` or
`VideoInput(url=provider_accessible_url)`. Supply exactly one source. The package
encodes bytes for OpenRouter without uploading a file separately or downloading
a URL. File acquisition and provider-specific size/duration limits remain the
application's responsibility.

Keep fallbacks explicit and video-capable: `cheaper_than()` compares base rates
without filtering media support, and the other adapters currently reject visual
inputs before dispatch. Before deploying a consumer, check its actual facade
against an injected client: the outgoing user message must contain a
`video_url` content part, existing text-only calls must still work, and media
content must stay out of usage/event sinks. Reinstall the pinned package and
deploy the consumer for its production workers to use the new version.
