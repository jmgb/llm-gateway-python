# Changelog

All notable changes to this package are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[SemVer](https://semver.org/).

While the version is `0.x` the public API may still break between minors. Each
consumer pins an immutable tag and upgrades through its own pull request.

## [Unreleased]

## [0.26.0] — 2026-12-20

### Added

- Catalogue and route Gemini Helium through Google (`gemini-helium`) and
  OpenRouter (`google/gemini-helium`) at `$1.50` / `$7.50` per 1M tokens, the
  rate of Gemini 4 Hydrogen, which it succeeds and which stays catalogued. It
  accepts `minimal`, `low`, `medium`, `high` and `xhigh` reasoning, so `none`
  and `minimal` reach it as `minimal` where Hydrogen received `low`.
  Temperature is omitted. Catalogue version `2026-12-20.1`.

## [0.25.1] — 2026-12-14

### Changed

- **Cost-affecting:** `gemini-4-carbon` and `google/gemini-4-carbon` move from
  `$2.00` / `$10.00` to `$4.00` / `$20.00` per 1M tokens, Google's standard rate
  since 2026-12-01, also listed by OpenRouter. Catalogue version
  `2026-12-14.1`.

## [0.25.0] — 2026-11-21

### Added

- `minimax-h3-chili-image-to-video` on Venice animates a first frame, sent as
  the URL given or as a data URI from bytes, so Venice now declares
  `video_from_image=True`. It takes the frame's shape and refuses an
  `aspect_ratio`, and shares the text variant's 768P tier and 4-second floor.
- Catalogue `venice-uncensored-role-play` at `$0.50` / `$2.00`.

### Changed

- **Cost-affecting:** catalogue version `2026-11-21.1` adds the role-play
  rate. The image-to-video model is priced per clip, from USD 0.13 for 4s to
  0.69 for 15s, so like its text sibling it carries no rate and reports
  `UNAVAILABLE`.

## [0.24.0] — 2026-11-21

### Added

- **Venice is a provider**, behind the `venice` extra, `create_venice_client()`
  and `build_registry(venice_client=...)`. Chat Completions go over a small
  REST client with Venice's strict `json_schema` enforcement. The adapter
  switches off the system prompt Venice prepends by default, which adds about
  1500 unrequested tokens to every call, and strips `uniqueItems`, which
  Venice's grammar rejects. Tools and visual inputs are refused. Video
  queues on `/video/queue` and polls `/video/retrieve` until the MP4 arrives,
  usually as bytes.
- Catalogue `deepseek-v4-1-flash-1017-uncensored` (`$0.33` / `$1.32`),
  `venice-uncensored-1-2` (`$0.20` / `$0.90`) and the uncensored
  `minimax-h3-chili-text-to-video`. The video model sends its only tier,
  `768P`, and the 4-second floor when no duration is stated.
- `VideoRequest.aspect_ratio` sets a clip's shape. Venice sends it after
  checking it against the model's listed ratios, which share one price. Unset,
  the provider decides. WaveSpeed and Replicate refuse it before submitting,
  since no video schema of theirs was verified for the field.
- Support `assemblyai-stt-3-7` for pre-recorded audio with contextual prompts
  and speaker diarization. The adapter requests formatted text and removes
  disfluencies.

### Changed

- **Cost-affecting:** catalogue version `2026-11-19` adds the model's base
  rate of USD 0.21 per audio hour. Universal-3 Pro is marked deprecated and
  remains callable.
- **Cost-affecting:** catalogue version `2026-11-21` adds the Venice rates
  above. MiniMax H3 Chili is priced per clip and not linearly per second, so it
  carries no rate and its cost reports `UNAVAILABLE`.

## [0.23.0] — 2026-11-17

### Added

- Current OpenRouter video-understanding routes for
  `bytedance-seed/seed-2-1-turbo`, `bytedance-seed/seed-2.0-mini`,
  `bytedance-seed/seed-2.0-lite` and `qwen/qwen3.8-omni-flash`.
  Record verified input modalities for the existing OpenRouter Gemini 4
  Hydrogen and Carbon routes. Gemini 2.5 and Seed 1.6 are not added.
- Generic whole-request context price bands in `ModelRate.context_tiers` and
  `ModelInfo.context_tiers`. Missing input usage keeps output pricing an
  explicit lower bound; custom flat overrides replace the built-in bands.
- Catalogue `qwen/qwen4-max` through OpenRouter with text, image and video
  inputs, and `none`, `low`, `high` and `xhigh` reasoning efforts.
- Generic per-user-message `images` and `videos`, reusing `ImageInput` and
  exporting `VideoInput`. OpenRouter sends URL or inline-byte sources on their
  original turn; other text adapters refuse visual inputs before dispatch.
- Optional `ModelInfo.input_modalities` for verified model input types,
  separate from output modality and pricing units.

### Changed

- **Cost-affecting:** catalogue version `2026-11-17.1` adds the new model
  rates and includes context bands in the pricing fingerprint. Seed 2.0 Mini
  and Lite use doubled input **and output** rates from 128,000 input tokens.
  Qwen4 Max uses OpenRouter's November 17 API rates of `$1.425` input /
  `$4.275` output per 1M tokens; upstream rates may differ. Video understanding
  uses token accounting, with reasoning included in billed output tokens.

## [0.22.0] — 2026-11-13

### Added

- Catalogue and route Gemini 4 Hydrogen and Carbon through Google and
  OpenRouter, with provider-specific reasoning-level validation and pricing.

### Changed

- Raise the optional `gemini` extra's minimum `google-genai` version to 2.34,
  the minimum required by Google's Gemini 4 guides. Gemini 4 Carbon uses an
  introductory rate: review Google's rate and OpenRouter's catalog on
  December 1, 2026, then update them and `CATALOG_VERSION` as needed.

- **Breaking:** Python 3.13 is now the only supported interpreter
  (`requires-python = ">=3.13"`). 3.11, 3.12 and 3.14 are no longer tested,
  locally or in CI, and ruff and mypy target 3.13.

## [0.21.0] — 2026-10-04

### Added

- `NullAudioPriceCatalog` is exported, like the other three `Null*PriceCatalog`
  classes.

### Changed

- **Cost-affecting:** a reasoning effort the target model does not support now
  becomes the nearest one it does, the cheaper of two equally near, instead of
  always `medium`. `none` on Gemini 3 Pro used to be billed as `medium` and is
  now `low`; `max` on Groq GPT-OSS is now `high`.
- The `gpt-realtime` models are catalogued with `modality="realtime"`, and
  `generate()` refuses them with `ConfigurationError` before anything is sent.
  OpenAI serves them only on its Realtime API, which no adapter here speaks, so
  every call used to reach the provider and be rejected there. They stay
  catalogued, at their audio-token rates, for identity and pricing.
- `MODEL_CATALOG` is a read-only mapping. Repricing an entry in place changed it
  for every gateway in the process; negotiated rates go through
  `builtin_price_catalog(overrides=..., version=...)`.
- `create_openai_client`, `create_openrouter_client` and `create_groq_client`
  build their SDK clients with `max_retries=0`. Those SDKs retried twice inside
  one gateway attempt, so the retries were invisible to `execution.attempts` and
  to the cost while spending the attempt's timeout. `RetryPolicy` is now the
  only retry layer; the README asks the same of a client built by hand.
- Schemas described in the prompt (Groq, OpenRouter) keep their declared field
  order instead of being sorted alphabetically.
- The OpenAI adapter sends function tools with an explicit `"strict": false`, so
  their parameters reach the model exactly as declared.
- Image, video and transcription fallback alerts carry `error_type`,
  `error_message`, `failure_phase` and `failures`, like the text alert, so an
  operator sees why the requested model was left.
- A transcription plan naming a model that is not audio-priced raises
  `ConfigurationError` before anything is sent, as image and video plans
  already did, instead of failing after the first model was paid for.
- The package declares and is tested against Python 3.14.
- **Breaking for custom registrations:** a catalogued model whose provider has
  no adapter registered under that exact name raises `UnknownModelError`
  instead of falling through to another provider's prefix. Groq's `qwen`
  caught OpenRouter's `qwen/qwen3.8-max` and sent it to the wrong API at the
  wrong price; an adapter of your own serving catalogued ids must register
  under the catalogue's provider name. A Gemini generation other than 3 is
  refused however the prefixes are set.

### Fixed

- An attempt still in flight when `timeout_policy.total_seconds` runs out is
  now recorded as a billable `ProviderTimeoutError` attempt. The provider
  already had the request, yet the call used to report `0 attempt(s)` and
  account for nothing it may have been invoiced for. The failure's usage
  record also states the real latency instead of `0`.
- A backoff pause longer than what is left of the total budget is no longer
  slept into the deadline: the model's turn ends there, the fallback still gets
  its own, and an exhausted call reports the error that stopped it — the rate
  limit, say — instead of a bare budget timeout.
- A `TimeoutError` raised by an application's own sink after a successful call
  is no longer mistaken for the budget expiring, which recorded the call a
  second time as failed — in text, image, video and transcription calls alike.
  Usage is recorded before the fallback alert, so an alert hook that fails
  cannot leave a paid call unrecorded.
- Every adapter keeps the SDK's exception as `__cause__` of the typed error it
  raises, as documented; it was being discarded, leaving nothing to debug with.
- An exception an adapter failed to map is classified like any provider error
  and recorded as a failed, billable attempt — an unknown charge is not a known
  zero — so the fallback still gets its turn instead of the call crashing with
  earlier billable attempts unrecorded.
- `ResponseFormat.JSON_OBJECT` refuses a reply that parses to anything but an
  object (`42`, `true`, a list) as an output-parsing failure, so the fallback
  gets its turn.
- Two tool calls sharing one correlation id fail the attempt, rather than
  surfacing later as a continuation the request contract refuses.
- JSON recovery tries both the outermost `{...}` and `[...]` spans of a reply
  padded with prose, so `[{"a": 1}, {"b": 2}]` is no longer misread as two
  sibling objects and rejected.
- Adapters no longer raise a bare `ValueError` on an inconsistent usage payload:
  a negative count is recorded as unreported and a reasoning breakdown larger
  than the output is dropped, so the billed attempt is still accounted for.
- Gemini derives a missing `candidates_token_count` from `total_token_count`, so
  thinking that consumed `max_output_tokens` is no longer lost from the cost.
  Its `-latest` aliases now receive the requested reasoning effort, its finish
  reason reads `STOP` rather than `FinishReason.STOP`, and a schema it cannot
  render fails locally instead of as a billable provider error.
- Groq reports cached prompt tokens, as OpenRouter already did.
- OpenAI requests no longer fail with HTTP 400 for a generic Pydantic schema
  name such as `Page[Item]`, a discriminated union (`oneOf` is sent as `anyOf`),
  or a function tool with optional parameters. A recursive model whose
  self-reference carries a description no longer overflows the stack.
- Connection failures (`APIConnectionError`, `ConnectError`,
  `RemoteProtocolError`) are classified as transient `ServiceUnavailableError`,
  so `RetryPolicy.transient()` retries them.
- `TimeoutPolicy` and `RetryPolicy` reject NaN and infinite durations, which
  failed every call or slept the whole budget away, and
  `FallbackPolicy.cheaper_than` rejects a `limit` below one.
- `builtin_price_catalog(overrides=...)` rejects a blank `version`, which used to
  label custom rates with `CATALOG_VERSION`.
- A video submission that succeeds only after a failed attempt records that
  attempt: a timed-out `predictions.create` may have started a paid prediction
  that nothing would ever poll. A failure raised after a Replicate prediction
  was created now counts as billable, and an unrecognised status at creation is
  read as queued rather than retried into a second paid prediction.
- Polling a video job that is already terminal no longer records its usage
  again, so a worker and a webhook handler polling the same stored job bill it
  once; store the job each poll returns. A submission never hands back a
  terminal job, so one that finished instantly is still billed by its first
  poll. A job reported as succeeded with no video is recorded as a billable
  failure before raising.
- Seedance 2.5 clips polled through Replicate are priced: with no
  `model_variant` reported, the resolution comes from the prediction's input.
  Merging video usage keeps a resolution only one side knows.
- Replicate's `aborted` status (deadline passed before the prediction started)
  maps to `CANCELLED` instead of failing every poll. WaveSpeed treats its
  documented `deleted` status as terminal.
- WaveSpeed refuses `VideoRequest.webhook_url` instead of silently dropping it.
  WaveSpeed and AssemblyAI ride out two consecutive transient errors on a
  status read instead of abandoning a running, billed job — whose retry would
  then pay for a second one.
- Image, video and transcription calls cut off by the total budget report
  their real latency, and empty image or video replies keep the usage the
  provider reported on the failed attempt.

## [0.20.0] — 2026-09-30

### Changed

- `~anthropic/claude-opus-latest` now resolves to Claude Opus 5.5 on OpenRouter:
  priced at `$4` input / `$20` output per 1M tokens (was `$5` / `$25`) and
  declares `supports_temperature=False`. `CATALOG_VERSION` moves to
  `2026-09-30.1`.

### Deprecated

- `gpt-6-sol` is superseded by `gpt-6.1-sol` at the same rates. It stays
  routable for pinned callers but no fallback chain derives its way back to it.

## [0.19.0] — 2026-09-30

### Added

- OpenRouter's `anthropic/claude-sonnet-5.5` (`$2` input / `$10` output per 1M
  tokens) and `anthropic/claude-opus-5.5` (`$4` / `$20`). Both declare
  `supports_temperature=False`, since Claude 5.5 answers a non-default
  `temperature` with HTTP 400. `CATALOG_VERSION` moves to `2026-09-30`.
- OpenAI's `gpt-6.1-sol` (`$2` input / `$10` output per 1M tokens), the latest
  Sol generation, with the same reasoning efforts as `gpt-6-sol` and
  `supports_temperature=False`.

### Deprecated

- `anthropic/claude-sonnet-4.6` is marked deprecated; it stays routable.

## [0.18.0] — 2026-09-24

### Added

- OpenAI's `gpt-6-sol` (`$2` input / `$10` output per 1M tokens) and
  `gpt-6-luna` (`$0.10` / `$0.50`), which halve the rates of the `gpt-5.6` pair
  they replace. Both declare the same request options as `gpt-6-astra`: the six
  reasoning efforts, no `temperature`, and `verbosity` forwarded. The adapter's
  verbosity gate widens from the single `gpt-6-astra` id to the `gpt-6` family,
  since every model in it publishes the dial. `CATALOG_VERSION` moves to
  `2026-09-24`.

- OpenAI image generation. The existing OpenAI adapter now serves the Images
  API alongside Responses and Audio, declares `image_generation=True` and
  `image_editing=True`, and reaches `gpt-image-2.5-flare` and
  `gpt-image-2.5-sunburst`, both added to the catalogue. A prompt alone goes to
  `images.generate`; an `ImageInput` carrying bytes goes to `images.edit`, and
  one carrying only a URL raises rather than being fetched on the caller's
  behalf. `CATALOG_VERSION` moves to `2026-09-09`.
- `ImageRequest.size` and `ImageRequest.quality`. A provider that publishes
  neither field raises `ConfigurationError` instead of dropping the option:
  a dropped size returns the wrong shape and a dropped quality tier can cost
  four times what the caller budgeted. Gemini, Replicate and WaveSpeed refuse
  both; OpenAI sends both.
- `ImageUsage.input_image_tokens` and `ImageRate.input_image_microusd_per_token`,
  for providers that bill a reference image above prompt text. OpenAI charges
  `$8` per 1M image-input tokens against `$5` for text, and a reference photo is
  around twice a prompt in tokens, so pricing an edit at the text rate alone
  understates it by roughly a sixth. A model declaring both rates whose reply
  reports no split now costs `UNAVAILABLE` rather than the cheaper of the two.

### Changed

- `gpt-5.6-sol` and `gpt-5.6-luna` are now `deprecated`. They stay in the
  catalogue — a caller pinned to either id keeps routing and keeps being
  priced — but `FallbackPolicy.cheaper_than` no longer derives a chain onto
  them, which it otherwise would, and at two to three times the rate of the
  `gpt-6` model that supersedes each.
- `OPENAI_56_REASONING_EFFORTS` is now `OPENAI_REASONING_EFFORTS`. The tuple was
  never 5.6-specific and `gpt-6` publishes the same six values; the old name
  would have read as a legacy list the new models merely borrowed.

## [0.17.0] — 2026-09-21

### Changed

- Share local pre-push checks with CI across Python 3.11 and 3.13, including artifact auditing.
- Provider errors now name the provider's short error code after the status:
  `provider returned HTTP 400 (json_validate_failed)`. One status covers
  failures with nothing in common — Groq answers 400 both for a bad parameter
  and for output that failed its JSON check — and the code was the only part
  of the body that told them apart, yet it was dropped with the rest. Only a
  bare identifier (`code`, else `type`, else Google's `status` name) is
  copied; free text still is not, so no payload or credential can travel.

## [0.16.0] — 2026-09-03

### Added

- Added OpenAI's `gpt-6-astra` to the shared model catalogue at `$10` input /
  `$50` output USD per million tokens. It uses the OpenAI provider and the same
  reasoning efforts and request-option handling as `gpt-5.6-sol`; `CATALOG_VERSION`
  moves to `2026-09-03.2`.

## [0.15.1] — 2026-09-03

### Fixed

- The `openai` and `openrouter` extras accept `openai>=2.54,<4` again. `0.15.0`
  shipped a floor of `>=3.3` that had been raised in the working tree as
  routine maintenance and never released; arriving inside a catalogue release,
  it made the package unresolvable for every consumer pinned to `openai<3` —
  five of the six in this account — and the failure surfaced as an
  unsatisfiable lock, not as anything about the id that was actually being
  changed.

  The floor was never earned: the package's whole OpenAI surface is
  `AsyncOpenAI(api_key=..., base_url=...)`, and the suite passes unchanged
  against `openai==2.54.0`. A dependency floor states what the code needs, not
  what happened to be installed the day it was written.

## [0.15.0] — 2026-09-03

### Changed

- Dependency floors move up: `pydantic>=2.13`, `google-genai>=2.20`,
  `groq>=1.7` and `httpx2>=2.12` (and `openai>=3.3`, walked back in `0.15.1`).
  These were raised in the working tree on 2026-08-26 as routine maintenance
  and rode along with this release; none of them is required by a change in
  this package's code.


- The Gemini and OpenRouter entries `gemini-3.7-flash` and
  `google/gemini-3.7-flash` are renamed to `gemini-3.8-flash` and
  `google/gemini-3.8-flash`. Rates are unchanged (`0.75` input / `3.75` output
  USD per MTok), but the ids that carry them are not, so `CATALOG_VERSION`
  moves to `2026-09-03.1`. **This is breaking for callers that pin the old
  ids**: no `3.7` entry remains, and `lookup_model("gemini-3.7-flash")` now
  returns `None`.

## [0.14.1] — 2026-08-26

### Added

- Every recorded attempt now carries `error_message` next to `error_type`, and
  the `llm_fallback_used` alert carries `error_type`, `error_message` and
  `failure_phase` for the failure that ended the requested model's turn. The
  alert used to report only the pair of model names, so an operator reading
  "degraded from A to B" had to reconstruct the reason from provider logs that
  a deploy may already have rotated away.

  The cause is exposed as `Execution.fallback_cause` — the last *failed*
  attempt on the requested model, not simply the last failure, so a three-model
  plan does not blame the middle model's problem for leaving the first.

  Alongside it, `Execution.failures` lists **every** failed attempt in order,
  and the alert carries the same list under `failures` (one entry per attempt,
  so a retry appears twice). The cause is the headline, not the whole story: a
  plan with a retry and two models can fail three times for three reasons, and
  the same message repeated across two models is a request nothing will accept
  while three different ones are three providers having a bad minute.

  Both properties are available on `AudioExecution`, `ImageExecution` and
  `VideoExecution`. The payload is documented in full under "Reading a failure"
  in the README.

  The `All*Failed` errors gain `last_error_message`, so a call that no fallback
  rescued also says what went wrong rather than only which class it was.

  Messages are truncated to `MAX_ERROR_MESSAGE_CHARS` (500) and never empty: an
  exception with no text records its class name, because `""` reads in a log as
  "there was no error". The no-content rule is unchanged — adapters keep
  prompts and response bodies out of the errors they raise, and this only
  passes along the reason they built.

## [0.14.0] — 2026-08-15

### Added

- Gemini and OpenRouter catalogue entries for `gemini-3.7-flash` and
  `google/gemini-3.7-flash`, priced at `0.75` input / `3.75` output USD per
  MTok. The corresponding `3.6` entries remain available but are deprecated,
  and `CATALOG_VERSION` moves to `2026-08-15.1`.

### Changed

- The `assemblyai` and `wavespeed` extras now install `httpx2` instead of
  `httpx`. Upstream `httpx` has published nothing since `0.28.1` (December
  2024); Pydantic maintains the fork under the `httpx2` name, and that is where
  security fixes for a library on the request path now land. `httpx2 2.0` is
  `httpx 0.28.1` with the package renamed and no other public API change, so
  the adapters are identical bar the import.

  **This is breaking for consumers that install those extras.** A consumer with
  `httpx` pinned for its own reasons keeps it — the two packages coexist — but
  the extra no longer pulls it in, and `create_assemblyai_client` /
  `create_wavespeed_client` now raise `ProviderNotInstalled` when only `httpx`
  is present. Reinstall the extra rather than adding `httpx2` by hand.

## [0.13.0] — 2026-08-12

### Added

- `prunaai/z-image-turbo` is catalogued as a Replicate image model, and
  deliberately without a rate. Replicate bills it per **output megapixel** —
  `$0.005` at the 1MP tier, `$0.02` at 4MP — while `ImageUsage` counts images,
  so any per-image figure would be an assumption about output size that could
  be four times wrong. Routing needs no price: the model is reachable, and its
  cost reports `UNAVAILABLE` until a consumer supplies its own measured
  `ImagePriceCatalog`. For reference, the adapter sends no dimensions, so the
  model's 1024×1024 default applies — about `$0.0052` a run.

- `wavespeed-ai/chroma` is catalogued as an image model at `$0.015` per image,
  flat — unlike HiDream, the amount does not move with output size. It is the
  unfiltered model of the catalogue, which is a property of the weights and
  changes nothing about the request this package builds: WaveSpeed's own
  safety checker is an input the adapter does not send, so it stays at
  whatever the provider defaults to. A live test covers it end to end, at
  1.5 cents a run.

### Fixed

- `prunaai/p-image` is priced at last: `$5` per thousand output images, so
  `$0.005` each. It entered the catalogue while Replicate billed it by GPU
  time, when no request-shaped figure existed, and every image it generated
  has reported `UNAVAILABLE` since. Replicate now publishes a flat per-image
  rate, and the catalogue carries it.

- `google/gemini-3.1-flash-image` on OpenRouter priced its images at the text
  output rate. OpenRouter publishes both figures side by side — `completion`
  at `$3.00` per Mtok and `image_output` at `$60.00` — and the entry carried
  the first, so every image it valued came out at a twentieth of its cost.
  Nothing in the result said so: an amount twenty times too low reads exactly
  like an amount. The Gemini entry for the same model had `$60.00` all along,
  which is what makes this an omission rather than a difference between the
  two routes — OpenRouter resells Google's rates, image tokens included.

  Amounts already recorded for that model under an earlier `CATALOG_VERSION`
  stay wrong; this corrects what is priced from now on.
  `TestCatalogueHygiene` now fails for any token-billed image model that
  declares no image token rate, so the omission cannot recur silently.

### Changed

- **Breaking:** `bytedance/seedance-2.0` is replaced by
  `bytedance/seedance-2.5`. The old id is no longer catalogued and raises
  `UnknownModelError`; callers move to the new one. Read from 2.5's published
  input schema, three things differ: a clip may now run to 30 seconds instead
  of 15, the `1080p` and `4k` tiers are gone — the model offers `480p` and
  `720p` only, so asking for either of the dropped tiers now raises rather
  than silently downgrading — and Replicate publishes a per-second rate, so
  cost is computed instead of reported `UNAVAILABLE`: `$0.1028` at 480p and
  `$0.2312` at 720p. Unset resolution still buys `480p`, the cheapest tier.

  Only the rate card for the variant this package can reach is catalogued.
  Sending a reference video costs roughly four times as much, and no field on
  `VideoRequest` sends one; the day one does, the dearer card comes with it.

  `CATALOG_VERSION` moves to `2026-08-12.1`.

- The `openai`, `openrouter` and `all` extras now accept `openai>=2.51,<4`
  instead of capping below 3. The cap was resolver policy, not a compatibility
  finding: this package touches `AsyncOpenAI(api_key=..., base_url=...)` and
  the Responses and transcription calls, and nothing that a major bump is
  likely to move. Holding the ceiling one major behind was what forced eight
  consumers to wait on a release here before they could take an unrelated
  upgrade of their own.

## [0.12.1] — 2026-08-12

### Fixed

- `json_object` no longer depends on the caller's prompt happening to say
  "json" when the provider is OpenAI. The Responses API answers HTTP 400 —
  *"Response input messages must contain the word 'json' in some form"* — and
  the OpenAI adapter was the only one that did not settle that debt, though it
  already carried the system prompt as a message so the check could see it.
  Groq and OpenRouter have called `system_prompt_for` since it existed; OpenAI
  now does too.

  The failure was expensive precisely because it did not look like one. Every
  such call was rejected, the fallback answered instead, and the caller got a
  correct result from the second model at the second model's price plus the
  latency of the rejected attempt. Nothing in the result said so.

### Changed

- `system_prompt_for` takes a keyword-only `structured_outputs` flag. An
  adapter that binds the shape through an API field passes `True` and no longer
  gets the schema repeated in the conversation; the `json_object` sentence is
  still added, because that precondition is about the word being present, not
  about enforcement. Default is `False`, so Groq and OpenRouter are unchanged.

## [0.12.0] — 2026-08-06

### Added

- Provider-neutral function tool calling for OpenAI and Groq through
  `FunctionTool`, `ToolChoice`, `RequiredTool`, `ToolCall`, `ToolResult` and
  `LLMResult.tool_calls`. Calls are translated and correlated but never
  executed, and malformed or undeclared calls remain billed failures.
- Submitted video jobs through `LLMGateway.submit_video()` and
  `LLMGateway.poll_video()`, including Replicate text/image-to-video support,
  webhook registration and catalogue entries for Wan 2.2, Kling v3 and
  Seedance 2.0.
- `LLMRequest.verbosity` for supported OpenAI GPT-5 models and typed
  `LLMRequest.routing` preferences for OpenRouter.

### Changed

- An unstated video resolution now selects the cheapest verified tier for the
  model instead of accepting a more expensive provider default. Unsupported
  resolutions are rejected rather than silently ignored.
- `CATALOG_VERSION` is now `2026-08-06.1` after adding the Replicate video
  models to the modality and price fingerprints.

### Fixed

- **Replicate reports the length of the clip it produced, and the new job path
  discarded it.** A finished prediction carries `metrics.video_output_duration_seconds`,
  measured on the video that was generated, plus `model_variant` — the tier
  that actually ran. The adapter now reads both, so `VideoUsage.seconds` is
  real usage rather than `None` and `VideoUsage.resolution` comes back in the
  package's own spelling. Anyone supplying a `VideoPriceCatalog` gets a
  computed amount where the answer used to be `UNAVAILABLE`. A prediction that
  reports no metrics still leaves the length unknown, never zero.
- **A video job's cost remains attributable.** `VideoJob` gained `request_id`
  and `source`, copied from the `VideoRequest` at submission, and the terminal
  poll now records them. Previously both reached the usage sink as `None`, so
  the one operation billed minutes later from another process was also the one
  whose spend could not be reconciled with the call that caused it. Stamped by
  the gateway rather than by each adapter, so no provider can omit it.
- **`poll_video()` is bounded.** It takes a `timeout_seconds` (default `30.0`)
  and raises `ProviderTimeoutError` when the status call exceeds it. It had no
  budget at all — a poll takes no `VideoRequest` and so inherited no
  `TimeoutPolicy` — which let a provider that stopped answering block the
  worker that polled it indefinitely. The bound is on the status call, never on
  the job, which is expected to run for minutes.
- `submit_video()` now enforces the total `TimeoutPolicy` budget across provider
  attempts and retry delays, not only each per-attempt timeout. Interrupted
  submissions are retained as potentially billable attempts because a remote
  provider may have accepted the job before the local timeout fired.
- Polling rejects non-positive and non-finite timeout values before dispatch,
  terminal job events retain the original `request_id` and `source`, and
  submission lifecycle events now use their job-specific name and report the
  successful attempt in their attempt count.
- Replicate treats non-finite duration metrics as unknown instead of allowing
  them to escape as invalid usage.
- OpenAI and Groq no longer invent tool-call correlation ids. A provider reply
  without its real id is a billed output-parsing failure, because a synthetic
  id cannot be used for a valid continuation. Manually constructed tool calls
  also reject blank ids and function names.
- OpenRouter provider-routing preferences now travel through the OpenAI SDK's
  `extra_body` passthrough instead of being supplied as an unsupported SDK
  keyword argument.

## [0.11.0] — 2026-08-06

### Added

- Provider-neutral **image generation and editing**: `ImageRequest`,
  `ImageInput`, `GeneratedImage`, `ImageResult` and `LLMGateway.generate_image()`,
  with the same retry, fallback and attempt accounting as the token and audio
  paths. Images are billed through a separate `ImagePriceCatalog`, `ImageUsage`
  and `ImageCost`, recorded through `ImageUsageSink`.
- Image adapters for **Gemini** (inline bytes, billed as tokens), **Replicate**
  (`[replicate]` extra, answers with a URL, edits from a URL) and **WaveSpeed**
  (`[wavespeed]` extra, REST submit/poll, text-to-image only). Capabilities are
  declared per adapter: `image_generation` and `image_editing`.
- Provider-neutral **video generation**: `VideoRequest`, `GeneratedVideo`,
  `VideoResult` and `LLMGateway.generate_video()`, with per-second usage and
  cost (`VideoUsage`, `VideoCost`, `VideoPriceCatalog`, `VideoUsageSink`). The
  rate depends on the resolution, and a resolution the table does not know
  reports `UNAVAILABLE` rather than the cheaper one. The WaveSpeed adapter
  implements it for `wavespeed-ai/minimax-h3/image-to-video` (USD 0.04 per
  second at 480p, 0.08 at 768p), accepting the first frame as a URL or as
  bytes it sends as a data URI — which is what lets an image generated by one
  provider be animated by another.
- Catalogue entries for `black-forest-labs/flux-kontext-pro` (USD 0.04 per
  image), `wavespeed-ai/hidream-i1-dev` (USD 0.012 per image), `prunaai/p-image` and
  `bytedance/seedream-4` (no published per-image rate, so their cost reports
  `UNAVAILABLE` rather than zero), plus a `modality` field on `ModelInfo`.
- Live tests for real image and video generation (`tests/live/test_media_live.py`),
  deselected by default like every other live test.

### Changed

- `CATALOG_VERSION` is now `2026-08-05.2`. The catalogue gained image models,
  and Gemini image output now uses its published image-token rates (`$30`,
  `$60` or `$120` per million) instead of the cheaper text-output rates. Both
  per-image and image-output-token rates are covered by the price fingerprint.
- The price-catalogue builders moved to `llm_gateway.catalogs`
  (`builtin_price_catalog`, `builtin_audio_price_catalog`,
  `builtin_image_price_catalog`). They are re-exported from `llm_gateway`, so
  only imports that reached into `llm_gateway.models` for them need updating.

### Fixed

- The per-module size budget is now 2000 lines, matching the repository's
  general rule instead of the stricter 500-line one.
- `generate()` refuses an image or video model instead of returning an empty
  success.
  Gemini's image reply carries inline image parts and no text, so the previous
  behaviour silently dropped the generated picture.
- `FallbackPolicy.cheaper_than()` and `builtin_price_catalog()` no longer treat
  a token-billed image model as a cheaper text model.
- WaveSpeed polling now uses the documented `/api/v3/predictions/...` endpoint,
  stops on every terminal task state, and rejects non-success API body codes.
- The current `gemini-3-pro-image` is no longer marked deprecated; the retired
  `gemini-3.1-flash-image-preview` is.
- Generated media, usage and resolution-price contracts reject empty, negative,
  non-finite or mutable values that could otherwise corrupt cost accounting.

## [0.10.1] — 2026-08-04

### Fixed

- CI now keeps each matrix job on its requested Python version and verifies the
  interpreter before running checks. The AssemblyAI factory test also supplies
  its own fake optional transport, so the no-extras job is deterministic.

## [0.10.0] — 2026-08-04

### Changed

- Updated the model catalogue and marked the requested legacy Gemini, DeepSeek,
  Groq Llama and GPT-5.1/5.2 identifiers as deprecated. They remain routable so
  existing consumers do not break during an upgrade.
- Added `gpt-realtime-2.1` and `gpt-realtime-2.1-mini`, and marked the older
  realtime identifiers as deprecated.
- Marked the obsolete OpenRouter entries for Gemini 3 preview and Kimi K2 as
  deprecated instead of deleting them.
- Removed provider-family and namespace guesses from fallback routing. Unknown
  models now require an explicit catalogue entry or consumer-supplied prefix.

### Added

- Added OpenAI's `gpt-transcribe` identity with its `$0.0045` per audio-minute
  rate. It is routed as an OpenAI model but remains outside token-based cost
  estimation.
- Added the independent transcription contract: `TranscriptionRequest`,
  `AudioInput`, `AudioUsage`, `AudioCost` and `LLMGateway.transcribe()`.
  OpenAI, Groq Whisper and AssemblyAI adapters support provider-specific audio
  transports, explicit fallback and duration-based accounting.
- Added OpenAI remote-file attachments for Responses analysis. Unsupported
  providers reject attachments instead of silently dropping them.
- Added `assemblyai` as an optional extra and catalogued AssemblyAI Universal,
  Groq Whisper and OpenAI transcription models outside token pricing.
- Added seven current OpenRouter entries: Claude Sonnet 4.6, Grok 4.5, the
  Sonnet and Opus latest aliases, the DeepSeek V4 Flash and MoonshotAI Kimi
  latest aliases, and Qwen3.8 Max.

### Fixed

- OpenAI `gpt-transcribe` now sends its language hint through the required
  plural `languages` field and reads provider duration from `usage.seconds`.
  Caller-supplied duration remains usable as an explicit estimate, never an
  actual provider measurement.
- AssemblyAI now uses the published `universal-3-pro` model identifier, sends
  its supported prompt, and maps HTTP, polling and malformed-response failures
  to typed gateway errors so retry and fallback remain available.
- OpenAI and Groq reject unsupported speaker labels instead of silently
  dropping them, and uploaded audio preserves its MIME type.
- A total timeout now records the provider attempt it interrupted, keeping a
  potentially billable call visible in failure accounting.
- Optional-extra tests now simulate missing SDKs explicitly and pass whether
  or not another development dependency installed the same transport.

## [0.9.0] — 2026-07-31

### Fixed

- **A requested schema now reaches providers that cannot enforce one.** The
  Groq and OpenRouter adapters declare `structured_outputs=False` and asked for
  `{"type": "json_object"}`, which discarded the caller's `response_schema`
  entirely. The model was told to answer JSON and never told which JSON, so it
  answered valid JSON under keys of its own invention, the gateway correctly
  rejected it, and the attempt was billed. Every structured call was therefore
  served by the fallback, at the fallback's price, plus the discarded attempt.

  Nothing about this looked like a failure — the caller received a correct
  result and a fallback notice — so it was visible on the invoice and nowhere
  else. Two applications hit it against Groq's `openai/gpt-oss-120b`.

  Both adapters now append what the requested format needs to the system
  prompt: the JSON Schema for `JSON_SCHEMA`, and one sentence asking for JSON
  for `JSON_OBJECT`.

  This changes cost accounting for anyone calling those providers with a
  schema: the fallback stops running on every call, so the model that answers,
  the amount billed and the attempt count all change — to what they should have
  been.

- **`ResponseFormat.JSON_OBJECT` no longer fails outright on Groq.** Groq
  rejects `json_object` with HTTP 400 unless the word "json" appears in the
  messages, and OpenAI documents the same rule. The adapter set that mode
  without guaranteeing the word, so a plain JSON request was a 400 whenever the
  caller's prompt did not happen to mention it — for a mode the caller asked
  for through the neutral contract, not through a provider quirk they could
  have known about.

  Whoever sets `response_format` now satisfies its precondition. A caller whose
  system prompt already says "json" is left untouched, so nothing is appended
  to a prompt that does not need it.

### Added

- **A `live` test suite that calls real providers.** Both fixes above are for
  failures a fake client cannot produce: it accepts any payload, so it never
  answers HTTP 400, and it returns queued text, so it never invents field
  names. `tests/live/` covers exactly that gap and is deselected by default —
  `uv run pytest` stays offline and free; `uv run pytest -m live` with the
  provider keys spends real tokens. A provider whose key is absent skips.

## [0.8.0] — 2026-07-31

### Fixed

- Release artifact selection now ignores signatures, partial downloads, files
  for similar version numbers, and stale distributions from earlier releases.
  The local uploader and the standalone audit now share the same selection;
  GitHub runs that audit immediately before its publishing action.
- Local publishing reads only publishing credentials from `.env`, rather than
  exposing unrelated values to the publishing subprocesses.
- `SchemaValidationError` now reports each Pydantic violation's location and
  type without copying dynamic keys or other response content into the error.
- `FallbackPolicy.cheaper_than()` now returns the cheapest candidates first,
  matching its documented contract.
- `Execution.model_used` now honours the model id reported by the provider.
  `fallback_used` continues to mean that the gateway used its fallback plan,
  so a provider alias or an `openrouter/auto` resolution does not trigger it.

### Changed

- Static type checking now includes the release and artifact-audit scripts.
- `ProviderRegistry.register()` rejects a second adapter with the same provider
  name instead of leaving name and prefix routing pointed at different clients.

### Removed

- Removed the unused `ModelInfo.aliases` field. It was never populated or read.

## [0.7.0] — 2026-07-31

### Fixed

- **The sdist declares what it ships.** With no `[tool.hatch.build.targets.sdist]`
  section, hatchling packages the whole project directory minus whatever the
  VCS ignored *at build time*, so files that were never part of the
  distribution — CI workflows, a local environment file — travelled to PyPI in
  the 0.6.0 sdist. Packaging is now an explicit allowlist, and the wheel is
  unaffected.

  The local release runner audits every built artifact before uploading it and
  refuses to publish one containing an unexpected dotfile or a credential-shaped
  name. An upload cannot be undone: the file is mirrored within minutes, so the
  only moment this can be stopped is between the build and the upload.

- **Output validation happens inside the attempt loop.** An answer that cannot
  be parsed as JSON, or that does not satisfy the requested schema, was
  previously validated *after* the attempt had already been accepted as the
  result. Two things followed, both invisible from the result: the fallback
  never ran, and the tokens that produced the rejected answer were left out of
  `usage`, `cost`, `execution.attempts` and every sink.

  Such an answer is now a failed **billable** attempt, recorded with the exact
  usage and cost the provider reported, and the next model in the plan is
  tried. The same model is not retried: the same prompt and the same model
  reproduce the same malformed answer, so a retry would buy a second invoice
  for one failure. `RetryPolicy` continues to govern provider failures.

- **OpenAI structured output is normalised to the strict subset.** Pydantic's
  schema was sent to the Responses API unchanged with `strict: true`, which
  rejects it: a field with a default is omitted from `required`, and no object
  declares `additionalProperties: false`. `providers/strict_schema.py` now
  rewrites the schema recursively — root, `$defs`, nested objects and union
  branches — removing nullable defaults and expanding a `$ref` only when
  sibling metadata has to be preserved. A construct strict mode cannot
  express, such as a free-form `dict[str, str]`, raises `ConfigurationError`
  naming the field instead of buying a provider 400 on every attempt.

- **Request options are adapted to the target model, not only reasoning
  effort.** A fallback onto a model of the OpenAI 5.6 family inherited the
  caller's `temperature`, which that API rejects outright — turning the
  fallback into a second, guaranteed failure. `ModelInfo.supports_temperature`
  declares the refusal and the option is dropped before the attempt.

### Changed

- **A call that never produces a usable answer raises `AllAttemptsFailed`**,
  carrying every attempt, with the `OutputParsingError` or
  `SchemaValidationError` as its `__cause__`. It previously raised the output
  error directly, which lost the attempts — and therefore the money spent.

- `function_calling`, `inline_files` and `remote_files` are declared `False` on
  every adapter. The providers support them; `LLMRequest` has no field that
  asks for any of them, so the declaration promised a capability no caller
  could exercise. `tests/contract/test_capability_honesty.py` is written
  against `LLMRequest`, so the declarations may return the day the contract
  grows the fields.

### Added

- `Attempt.failure_phase`, a typed `FailurePhase` — `configuration`,
  `provider`, `timeout`, `output_parsing` or `schema_validation`. `error_type`
  alone forced a consumer to rebuild the context from a class name to tell
  "the request never left the process" from "the provider answered, was paid,
  and the answer was unusable".

- `tests/contract/test_structured_fallback.py`: every adapter is driven through
  the gateway with a fake client and held to the same behaviour — invalid JSON,
  a schema violation, a successful fallback, total exhaustion, and the exact
  sum of tokens and cost across attempts.

## [0.6.0] — 2026-07-31

### Changed

- Updated `gpt-5.6-luna` pricing to USD 0.20 per input MTok and USD 1.20 per
  output MTok.
- Updated `gpt-5.6-terra` pricing to USD 2.00 per input MTok and USD 12.00 per
  output MTok; recorded its 128K-token maximum output.
- Made reasoning efforts model-specific: OpenAI 5.6 keeps `none`, `low`,
  `medium`, `high`, `xhigh`, and `max`; Gemini 3 Flash supports `minimal`,
  `low`, `medium`, and `high`; Gemini 3 Pro supports `low`, `medium`, and
  `high`; and Groq GPT-OSS supports `low`, `medium`, and `high`.
- Reasoning is adapted before every attempt. An unsupported effort becomes
  `medium` when the target model supports it; otherwise the reasoning option is
  omitted so a fallback cannot receive an invalid provider parameter.
- Removed legacy Gemini model entries from the direct and OpenRouter catalogues.

## [0.5.0] — 2026-07-30

### Added

- **OpenRouter is a provider, not a `base_url`.** `OpenRouterAdapter`,
  `create_openrouter_client`, an `[openrouter]` extra and an
  `openrouter_client` argument to `build_registry`.

  It was previously described as the OpenAI adapter pointed elsewhere, which
  was wrong in three ways. OpenRouter's stable surface is Chat Completions, not
  the Responses API. It is an aggregator, so it cannot promise the OpenAI
  adapter's capabilities: it declares the floor every route honours
  (`structured_outputs=False`, `json_mode=True`) and the gateway validates the
  payload afterwards, as it already did for Groq. And the model that answers is
  not always the model requested — `openrouter/auto` chooses one — so the
  reply's own model id is reported as `model_used`.

  The adapter maps `prompt_tokens_details.cached_tokens` and
  `completion_tokens_details.reasoning_tokens`, so cached input and reasoning
  are accounted for on this route too.

### Fixed

- **Reasoning tokens are no longer billed twice.** `billable_output_tokens`
  added `reasoning_tokens` on top of `output_tokens`, but the Responses API
  already counts reasoning inside `output_tokens` — input plus output
  reconciles to the reported total. With a thinking effort where reasoning
  dominates the visible answer, the estimate came out roughly 1.5–2× the real
  amount, which is exactly the kind of figure that stops reconciling against a
  provider invoice.

  `output_tokens` now means the same thing in every adapter — everything
  billed at the output rate — and `reasoning_tokens` is a breakdown of it,
  never an addition to it. Normalisation happens at the boundary, so the
  Gemini adapter folds `thoughts_token_count` into `output_tokens`, since
  `candidates_token_count` genuinely excludes it. `visible_output_tokens`
  reports the part the caller actually received.

  Cost figures produced by earlier versions for reasoning models are
  overstated and cannot be corrected in place: recompute them from the stored
  token counts.

  A contract test now holds every adapter to this: each one is handed its own
  provider's native shape for the same call and must arrive at the same three
  numbers. A new adapter fails it until it declares where its provider counts
  thinking.

- **The Groq adapter reports the reasoning breakdown.** It read only
  `prompt_tokens` and `completion_tokens`, so a thinking model looked like it
  had returned every token it was billed for. No amount changes — Chat
  Completions already counts reasoning inside `completion_tokens` — but
  `visible_output_tokens` was wrong, which is the number you compare against
  what the model actually said.

- **The OpenAI adapter sends the system prompt as a message.** It travelled as
  `instructions`, which is not part of the input — and `json_object` mode is
  rejected unless the word "json" appears in the input. A system prompt asking
  for JSON was invisible to that check, so a call whose user content did not
  happen to say "json" failed. The prompt is now the first input message, which
  is also the arrangement Chat Completions used.

- **The catalogue's OpenRouter models are reachable.** Sixteen models declared
  `provider="openrouter"`, but no adapter could register under that name, so
  `registry.resolve("deepseek/deepseek-chat-v3.1")` raised `UnknownModelError`
  unless the caller passed `build_registry(extra_openai_prefixes=...)` — an
  argument documented nowhere. Registering `openrouter_client` is now enough,
  and the namespace rule means uncatalogued `vendor/model` ids route too.

- **Two OpenAI-shaped clients no longer collide.** Registering one for OpenAI
  and one for OpenRouter left a single entry under the name `openai`, because
  both adapters reported that name. The second silently won: `gpt-5.6-luna`
  resolved to the OpenRouter client, sending OpenAI traffic through an
  aggregator with no error and no log line. The names are now distinct.

  `extra_openai_prefixes` remains, for what it is actually good at: widening
  the OpenAI adapter to an Azure deployment name or a self-hosted id.

## [0.4.1] — 2026-07-30

### Fixed

- **The wheel now ships a `py.typed` marker (PEP 561).** The code was always
  fully typed and checked under `mypy --strict`, but without the marker a
  consumer's type checker silently treated every import from `llm_gateway` as
  `Any` — annotations that look like a guarantee but aren't is exactly what
  this package is against. Types are now part of the public contract.

### Added

- Package metadata: classifiers (including `Typing :: Typed`), keywords and
  repository URLs in `pyproject.toml`.

## [0.4.0] — 2026-07-30

### Fixed

- **`TimeoutPolicy.total_seconds` is now a total.** It was only ever applied
  per attempt, so a 200s "total" with two retries allowed roughly 400s plus
  backoff. The whole call — every attempt, every retry, every backoff pause —
  is now bounded by it, and exceeding it raises `AllAttemptsFailed` carrying
  the attempts already made. `per_attempt_seconds_override` still bounds each
  individual try.

  This is a behaviour change: calls that previously ran past their declared
  budget will now be cut off at it. That is the point.

  Found in code review. A value that names itself a total and is not one is
  exactly the class of bug this package exists to prevent.

## [0.3.1] — 2026-07-30

### Fixed

- The "provider extra not installed" error no longer assumes pip. Telling a
  uv-managed project to run `pip install` would install outside its lockfile,
  so the hint now offers `uv add` and `pip install` and names the extra itself.

### Added

- Install instructions for uv, including the `[tool.uv.sources]` form and the
  portable PEP 508 alternative for projects that do not use uv.

## [0.3.0] — 2026-07-30

Prepared for public release.

### Changed

- **Renamed the distribution** to `neutral-llm-gateway`. The import stays
  `llm_gateway`. Update your dependency name; nothing else changes.

### Added

- `CONTRIBUTING.md` (what belongs here, the two-consumer rule, the
  non-negotiables), `SECURITY.md` (private reporting, and the properties a
  report can be measured against) and `docs/pricing.md`.
- A README that explains what this is for, and when you should use something
  else instead.

## [0.2.0] — 2026-07-30

The shared model catalogue. Prices now live here, so they are updated once
instead of once per consumer.

### Added

- `llm_gateway.models`: **46 models** with provider and price, merged from the
  two catalogues this package was extracted from. `CATALOG_VERSION` identifies it,
  and every recorded amount carries it.
- `builtin_price_catalog()` — used by `LLMGateway` **by default**, so a consumer
  that says nothing about prices gets real, versioned ones instead of
  `UNAVAILABLE`. An explicit catalogue still wins.
- `builtin_price_catalog(overrides=..., version=...)` for negotiated rates.
  Supplying overrides without a version is rejected: an amount must never be
  attributed to a catalogue version that did not produce it.
- `resolve_provider()` and catalogue-first routing in `ProviderRegistry`. Model
  ids can lie about their provider — `openai/gpt-oss-120b` is served by Groq —
  so the declared provider wins over any prefix rule.
- `FallbackPolicy.cheaper_than(model, limit=...)` — derives a same-provider,
  cheapest-first chain from the catalogue, skipping deprecated models. Whether
  degrading is acceptable remains the caller's decision.
- Test forbidding duplicate model ids. A duplicate key silently discards one of
  the two declared prices, which is a defect this extraction actually found.

### Notes

- Prices are declared in USD per million tokens and consumed as microUSD per
  token. Those are the same number; a test asserts the conversion is the
  identity.
- Audio/STT pricing (billed per hour, with a provider minimum) is **not**
  included: it is a different cost model, no gateway capability produces it,
  and only one consumer has it today. It moves here when that consumer migrates.

## [0.1.0] — 2026-07-30

First extraction. Nothing is migrated yet: this release exists so a first
consumer can be integrated behind a facade and compared for parity.

### Added

- Typed contracts: `LLMRequest`, `LLMResult`, `TokenUsage`, `Cost`,
  `Execution`, `Attempt`, `Message`, `ResponseFormat`.
- `LLMGateway.generate()` — orchestration of attempts, retries and fallback,
  with per-attempt usage and cost recorded whether the attempt succeeded or not.
- Policies as explicit values: `RetryPolicy`, `FallbackPolicy` (disabled by
  default), `TimeoutPolicy`.
- Typed error hierarchy rooted at `LLMGatewayError`, with transient/permanent
  classification, and `AllAttemptsFailed` carrying the attempts already billed.
- Provider adapters: OpenAI (Responses API, also serving OpenRouter via
  `base_url`), Google Gemini (`google-genai`), Groq (Chat Completions).
- Structural SDK error mapping that requires no SDK import, so an error can be
  classified without the corresponding extra installed.
- Cost accounting in whole microdollars with `ACTUAL` / `ESTIMATED` /
  `UNAVAILABLE`, injected through the `PriceCatalog` port.
- Optional no-op ports: `UsageSink`, `EventSink`, `AlertSink`.
- Declared, non-uniform `ProviderCapabilities` per provider.
- JSON payload recovery from fenced or prose-padded replies — location only,
  never semantic repair.
- Provider SDKs as optional extras: `[openai]`, `[gemini]`, `[groq]`, `[all]`.

### Deliberately not included

- **Tools / function calling.** Needs a bounded execution model and a story for
  tool-call accounting; no first consumer requires it.
- **File attachments.** Requires MIME, size and path validation before anything
  is sent, and capability differences between providers are large.
- **Gemini File Search / Interactions.** A separate capability with its own cost
  model: retrieved documents are billed as input context, and folding it into a
  plain `generate` call would hide that.
- **Streaming.** No first consumer needs it, and it changes the shape of both
  usage reporting and error handling.
- **A built-in price catalogue.** Prices age, and the authority on them is the
  application that reconciles the invoice.

### Notes

- `requires-python = ">=3.11"`, chosen to support still-common runtimes.
- `pydantic>=2.10,<3`; every target consumer is already on Pydantic v2.
- The test suite makes no network calls and costs nothing to run.
