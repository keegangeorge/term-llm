# Hand over to another model when a provider refuses a request

Status: implemented

All three phases are implemented. `appruntime.NewEngine` installs configured routes; the engine
carries the one-hop limit in `core.Request` through reload and multi-pass runs. Web uses its
ordered switch writer, while local hosts use `session.PersistRefusalHandover`. The existing web
boundary now loads on demand, including the details panel. The switch uses strategy `refusal`
(not the summary-producing `handover`). Parent receipts omit the provider’s detailed message.
A new run on a saved session still passes normal model admission. See the [configuration guide](../../docs-site/content/reference/providers-and-models.md#hand-over-after-a-provider-refusal).

## Problem

A provider's safety system can refuse a request, which ends the run. In the local session
database, OpenAI's `cyber_policy` did this 7 times between 2026-10-23 and 2026-12-31. Six were
subagents, two were in the middle of a tool loop, and no session continued afterwards. One more
run ended with `invalid_prompt` ("flagged as potentially violating our usage policy").

## Config

```yaml
providers:
  chatgpt:
    on_refusal:
      cyber: claude-bin:opus-max
      default: grok:grok-4.7-high   # any other refusal; optional
    models:
      - id: gpt-6.3-astra
        on_refusal: off             # replaces the provider's whole block
```

- `on_refusal: provider:model` is short for `default` only. `provider` alone uses its default model.
- Keys are `cyber`, `policy` and `default`. An unknown key is a config error. `off` disables a key
  or the whole block.
- Without a matching key or `default`, a refusal ends the run as it does today.
- Validate at load: the target parses, its provider exists and is enabled, the model passes that
  provider's `allowed_models`, and the target is not the model it is configured on. What a proxy
  advertises is not checked at load, because it can change and must not stop term-llm from starting.
- An agent's own `allowed_models` limits which model may be chosen for it. It does not block this
  handover, which the operator configured.

## Behaviour

1. Only a provider block counts. A model that writes "I can't help with that" has answered.
2. Completed tool results are kept. Only the refused request is sent again.
3. Text or reasoning already streamed by the refused request is discarded (`EventAttemptDiscard`,
   as for a retried stream). If that request already made a tool call, there is no handover and
   the error is shown.
4. The target receives the transcript, not a summary. A summary would come from the model that
   just refused the same content.
5. The session stays on the target until the user changes model.
6. At most one handover per run. If the target refuses too, the run ends with that error and the
   session stays on the target.
7. If the target cannot be started, nothing switches. The error gives the refusal and the reason
   the handover failed.
8. Subagents, jobs and Telegram behave the same way, including when their model was chosen explicitly.

## What the user sees

One durable row holds the refusal and the switch, so neither can be stored without the other.
It is written before the target is called. Live and reloaded views render from the same data.

Web, amber rather than error red, with the provider's full message behind "Details":

```
 ⚠  chatgpt:gpt-6.2-sol-medium refused this request · cyber             Details ▾
    This content was flagged for possible cybersecurity risk.
 ─────── chatgpt:gpt-6.2-sol-medium → claude-bin:opus-max · after refusal ───────
```

TUI, live and in scrollback:

```
⚠ chatgpt:gpt-6.2-sol-medium refused this request (cyber): This content was flagged for…
↔ Model switch: chatgpt:gpt-6.2-sol-medium → claude-bin:opus-max (after refusal)
```

| Place | Shown |
|---|---|
| Model picker, session header, stats | The target, from the moment of the switch |
| Subagent card and activity view | "refused (cyber) → claude-bin:opus-max" |
| `spawn_agent` / `wait_agent` result | A `model_handover` field, so the parent knows which model answered |
| `ask` | One line on stderr; one event with `--json` |
| Telegram | One short message |
| Refusal without a handover | The existing red error |

## Design

### Classification

Extend `core.RefusalError` with `Type` (`cyber`, `policy` or empty) and `Code`. Keep `Error()` text
for Responses unchanged so existing transcripts and tests still match.

| Source | Type |
|---|---|
| Responses `cyber_policy` | `cyber` |
| Responses `invalid_prompt`, only when the message says it was flagged | `policy` |
| Anthropic `stop_reason: refusal`, category `cyber` | `cyber` |
| Anthropic refusal, any other or no category | empty, handled by `default` |

Responses errors arrive as SSE/WebSocket events and as HTTP bodies. HTTP needs
`StatusError.ProtocolBody()` because the message drops the code; follow `model_rejection.go`.
`isRetryable` already refuses to retry `RefusalError`.

### Engine

The swap happens inside the engine, at the point where a failed uncommitted request would be
retried. Every surface then gets it without its own rerun logic.

- `Engine.SetRefusalHandover(func(ctx, provider, model, *core.RefusalError) (*Target, error))`.
  `appruntime.NewEngine` installs it from config (phase 3), as it does for the stall guard. The
  TUI's `replaceEngine` must copy it.
- `e.provider` is read in about 50 places, some from other goroutines. Replace direct reads with
  a locked accessor. Move the tool executor wiring out of `NewEngine` so the target gets it too.
- On a refusal in `runLoop` or `runSimpleScratchpad`: build the target, discard the attempt, call
  the runtime-switch callback, install the provider, emit `EventModelSwitch`, run the turn again.
- After the swap, recompute what was derived from the old provider: capabilities, search and tool
  specs, tool-discovery planner (`EndRun`, then `BeginRun`), context limits and compaction,
  indirect vision, service tier, reasoning options and per-turn cleanup.
- In the request copy, drop opaque `ProviderReplay` parts and encrypted reasoning, which only the
  old provider accepts. Stored rows keep them.
- `usagelog.Wrap` fixes provider and model at stream start. It must flush at the switch, or the
  target's tokens are billed to the old model.
- `RuntimeSwitch` and `EventModelSwitch` gain provider, previous provider and refusal.

### Persistence and presentation

- `core.ModelSwapMarker` gains `refusal {type, code, message}`. It is JSON in an event row, so
  there is no migration, and event rows are never sent to a model.
- Web, API, jobs and subagents use `persistRuntimeSwitch`, which must also save the provider and
  update the runtime's provider fields. The TUI, `ask` and Telegram install no such callback today
  and need one.
- Frontend: extend the existing `ModelSwapBoundary`; do not add a second row type.

## Not in this version

Gemini classification, refused compaction requests, persistent turns, a `/swarm` launch, live
voice, and one-shot helpers (titles, Guardian, memory).

## Phases

1. **Classification and config.** Types, parsing, validation.
2. **Engine handover.** The swap, plus the function that builds a target from config. It is not
   installed in `appruntime.NewEngine` yet: sessions would record the switch with the wrong
   provider until phase 3.
3. **Persistence and UI.** Web, TUI, subagents, `ask`, Telegram. Install the handover and add the
   user documentation.

Phase 3 builds on the durable model-switch history (`internal/session/model_switch.go`,
`serve_model_switch_record.go`, `modelswap/switch.go`).

Size limits: `internal/app/serve` has 47 lines left, so new code goes in smaller packages. If that
does not fit, move a cohesive existing part out of the package first.

## Tests that must exist

- Refusal on the first request, and after tool results: tools run once, the target sees the results.
- SSE, WebSocket and HTTP `cyber_policy`; flagged and unflagged `invalid_prompt`; Anthropic refusal
  after partial text.
- Target refuses, target cannot start, no matching key, `off`, per-model override.
- Responses to `claude-bin`-style inline-tool provider, and Responses to a different Responses
  provider with replay items in history.
- Steering, stop and reload (SIGUSR2) around the switch, with `-race`.
- The row is identical live and after reload; the next turn uses the target; usage is split by model.
- A subagent's parent receives `model_handover`.
