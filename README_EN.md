# dsh-sglang-monitor-xg

[简体中文](README.md) · **English**

DSH (DeepSeek Harness) SGLang backend monitoring plugin: polls the inference
server's `/v1/loads` and `/metrics`, and renders the **engine-side (scheduler)
state** in real time — queued/running/retracted requests, KV running usage
and evictions (the pool-full pressure signal; pool occupancy / free headroom
in the hover breakdown), prefix-cache hit rate, TTFT / inter-token latency,
generation throughput, speculative-decoding acceptance — with an automatic
health badge (offline / retracting / memory pressure / evicting / queued / ok).

It complements `dsh-system-monitor-xg` (the GPU-hardware side: SM compute /
memory bandwidth / power / temperature): this plugin answers "what is
happening inside the engine" — how deep the queue is, whether the KV pool is
nearly full, whether the prefix cache is hitting, and how much of the
speculative draft the verifier accepts. Together they answer "is the delay
queuing or compute?" and "where does the memory pressure come from?".

It also provides **prefill session attribution** (approximate): a
time-window join between engine-side prefill events (TTFT counter growth)
and the DSH session call timeline answers "which exact session is SGLang
currently prefilling" — with an exact / ambiguous / external-client
confidence level.

## What problem it solves

When SGLang serves a local model (e.g. XGLLMEval's Qwen3.8-27B on WSL, port
30000), the three most common "stuck" states during concurrent eval each have
a clear signal that is hard to catch by tailing terminal logs:

| Symptom | Signal in this plugin |
|---|---|
| Requests queuing (minute-level TTFT) | `queue N` segment + queued badge + queue-wait latency |
| Long cold prefill in progress (large context, 20–90 s) | `phase: prefill (~N tok uncached pending)` segment |
| KV pool under pressure (retractions, degraded throughput) | `memory pressure` (KV ≥90%) → `retracting` (retracted > 0) |
| Speculative decoding under-accepting (slow decode) | `spec x.xx` accept-length / accept-rate segment |

The prefix-cache hit rate (cached prefill ~0.1s vs uncached 20–90s) is
directly visible as well.

## Features

- **Web bottom bar, live** (2s poll): model name, phase (idle / prefill /
  decode, tooltip shows the criterion + pending uncached tokens),
  `queue · running/cap`, KV running usage + a persistent per-tick eviction
  number (0K when idle; tooltip breaks running / evictable cache / free down
  in tokens via the identity) + Mamba state, cache hit rate (cumulative
  primary; the last-batch engine gauge is available on hover), window-mean
  TTFT + generation throughput, spec accept length, and the health badge
  (ok=green / queued=amber / memory pressure & evicting=orange /
  retract|offline=red)
- **Click to expand**: engine config profile (version / model path / context /
  KV dtype / attention backend / spec algorithm / max concurrent / memory
  fraction), 60-point window stats, and a table of the last 20 samples
- **Agent tool `sglang_metrics`**: query backend state + window stats in any
  session (eval reports and performance attribution can cite it directly; the
  `window` param controls the stats window); the output also carries a
  prefill-attribution section
- **Prefill session attribution** (bottom of the expanded panel + tool
  output): each prefill event is labeled exact→session / N candidates /
  external client, plus the currently in-flight DSH calls; the panel
  re-polls every 2s while open
- **Multiple backends**: `servers` accepts several base URLs (e.g. router
  front/back setups), each rendered as its own row
- **Sample JSONL persistence**: `~/.dsh/dsh-sglang-monitor/sglang-<date>.jsonl`
- **Zero runtime dependencies**: Node built-in fetch; the Prometheus text
  parser is a pure function

## Data sources

| Endpoint / event | Used for |
|---|---|
| `GET /v1/loads` | primary scheduler state (running/waiting/retracted requests, token usage, cache hit rate, throughput, memory layout, spec stats; aggregated across dp-ranks; also `num_waiting_uncached_tokens` — the key signal for phase inference, see "Phase inference"; `total_prefill_uncached_tokens` is informational only — the engine accumulates it only on steps preceded by another prefill, so single-chunk prefills undercount it, and it is NOT an attribution data source) |
| `GET /metrics` | `sglang:*` gauge supplements (e.g. `mamba_usage` only exists here) + latency histogram `_sum/_count` deltas → window means (TTFT / ITL / E2E / queue) + `prefill_effective_tokens_total` counter deltas → cumulative prefix-cache hit rate (summed across ranks; re-anchored on counter regression) + `time_to_first_token_seconds` count deltas → prefill events (completions) + `uncached_prompt_tokens_histogram` `_sum/_count` deltas → exact uncached token sum + request count (observed per request at completion) + `kv_evictable_tokens` (evictable cache in the pool) → KV pool occupancy and free headroom (pool − running − evictable) + `evicted_tokens_total` counter delta → per-tick evictions (the "evicting" badge) |
| `GET /get_model_info` + `GET /get_server_info` | static config profile (refreshed only on (re)connect — low-churn data) |
| DSH session event stream (`session/created` + `session/event`) | the DSH-side timeline for prefill attribution: `step/start` (call open) → `assistant/message` (its embedded `stream` supplies the first-token time; closes the call + usage + route), plus `request/context` (route) and `session/title` (display title) |

The backend needs `--enable-metrics` for `/metrics` (XGLLMEval's
`Scripts/sglang/server_args.sh` enables it); without it the plugin still
works — `/v1/loads` provides the scheduler state, latency segments show —.

## Installation (deploying to the DSH web profile)

```powershell
# 1. Build (in the plugin dir; borrows tsc/tsdown from the DSH checkout — no npm install)
cd plugins\dsh-sglang-monitor-xg
npm run build

# 2. No copy needed: the web profile declares this plugin as a `link:`
#    dependency (migrated 2026-10-12; node_modules/dsh-sglang-monitor-xg is
#    a symlink into this repo's plugins/dsh-sglang-monitor-xg) — a passing
#    build is the deployment. Make sure cordis.patch.yml contains the insert
#    entry (see Config below; the default server http://127.0.0.1:30000 is
#    XGLLMEval's local SGLang)

# 3. Restart DSH Web; on any session page the SGL row appears under the
#    composer:
#    SGL ● qwen3.8-27b │ 队列 0 · 运行 0/4 │ KV 6% 状态 8% │ 命中 0% │ TTFT 545ms · 77t/s │ 投机 3.86 ●正常
```

## Usage

- The bar refreshes every 2s; hover for details (token counts / accept rate /
  health evidence)
- Click to expand: engine config + window stats + recent sample table +
  Prefill session attribution (recent prefill events labeled exact /
  candidates / external, plus in-flight DSH calls; live 2s refresh while
  open)
- In an agent session, call the tool directly (example):
  ```
  Use the sglang_metrics tool to query the current SGLang backend state, window=30
  ```

## REST API (host side, for scripts / bar polling)

| Endpoint | Description |
|---|---|
| `GET /sglang-monitor/api/snapshot` | latest sample point `{ now: { ts, servers } }` |
| `GET /sglang-monitor/api/history?window=120` | history window (ring buffer) |
| `GET /sglang-monitor/api/profile` | static config profiles per backend |
| `GET /sglang-monitor/api/summary?window=60` | window stats (means/peaks) per backend |
| `GET /sglang-monitor/api/prefills?window=30` | prefill session attribution: `{ events: [{event, candidates, session, confidence}], inFlight }` |

## Config (cordis.patch.yml insert `config`)

```yaml
- insert:
    - id: dsh-sglang-monitor-xg
      name: 'dsh-sglang-monitor-xg'
      config:
        servers:            # backend base URL(s); default http://127.0.0.1:30000
          - 'http://127.0.0.1:30000'
        intervalMs: 2000    # poll interval (500–60000ms)
        historySize: 1800   # in-memory ring buffer size (60–86400; ≈1h at 2s)
        persist: true       # JSONL persistence toggle (dir ~/.dsh/dsh-sglang-monitor/)
        timeoutMs: 3000     # per-request timeout (500–30000ms)
```

## Health semantics

The badge takes the first hit in severity order (pure function
`assessHealth`):

1. **offline**: both `/v1/loads` and `/metrics` fail (with the failure reason:
   timeout / connection refused / HTTP status)
2. **retracting**: `num_retracted_reqs > 0` — KV-capacity retraction,
   throughput already degraded
3. **memory pressure**: `token_usage ≥ 90%` or `mamba_usage ≥ 90%`
   (running requests alone nearly fill the pool)
4. **evicting**: `evicted_tokens_total` grew in this tick — the pool is
   effectively full and cached prefixes are being dropped
5. **queued**: `num_waiting_reqs > 0`
6. **ok**: everything else

## Two hit-rate semantics

SGLang's `cache_hit_rate` gauge (served identically by `/v1/loads` and
`/metrics`) records the hit rate of the **last logged scheduler batch**: a
prefill batch writes its own prefix hit (cached / (cached + new)), while a
decode batch unconditionally writes 0. Agent sessions spend most of their
time in decode, so the value ping-pongs 0% ↔ ~100% (a fresh session's
prefill has no cached prefix → 0%; a continuing session's prefill is almost
fully cached → ~100%) and **must not be read as the cache's overall
health**.

The plugin therefore computes a separate **cumulative hit rate**: it sums
the `sglang:prefill_effective_tokens_total` counter
(mode: input / device_hit / host_hit / storage_hit) across ranks and takes
deltas, accumulating hit / (hit + input) since the counter anchor; a
backend restart (counter regression) resets and re-anchors it. The bar's
hit segment shows the cumulative value (falling back to the last-batch
value until prefill traffic accrues after the anchor); the tooltip and the
recent-samples table show both, and the `sglang_metrics` tool reports
both.

## Phase inference (idle / prefill / decode)

Every sample infers the engine's operating phase (pure function
`computePhase`), shown as its own bar segment (tooltip carries the
criterion):

| Phase | Criterion |
|---|---|
| prefill | `num_waiting_uncached_tokens > 0` (uncached prompt tokens awaiting prefill compute) or `num_waiting_reqs > 0` (queued requests, e.g. fully cached prompts whose uncached estimate is 0) |
| decode | no prefill work pending and `num_running_reqs > 0` |
| idle | all zero |

**The key signal is `num_waiting_uncached_tokens`**: SGLang's chunked
prefill (`--chunked-prefill-size`, e.g. 2048) computes large prompts in
chunks, and the request currently being chunked (engine-internal
`chunked_req`) belongs to **neither the running batch nor the waiting
queue** — throughout a long cold prefill (large context, 20–90 s) both
`running` and `waiting` are 0, so judging on those two counters alone
reports the whole prefill as "idle". The field equals waiting-queue
uncached tokens + the remaining uncached tokens of the in-flight chunked
request, and decreases chunk by chunk as the prefill progresses — it is the
only precise "prefill in progress" signal.

`cache_hit_rate` is **not** used for phase: it is the LAST logged batch's
rate, 0 on every decode batch and 0 on a cold prefill (no cached prefix) —
indistinguishable from decode (see "Two hit-rate semantics").

The `sglang_metrics` tool's prefill phase appends "uncached pending ~N tok"
(a 90K-token cold prefill shows ~88K tok, decreasing per chunk), so the
amount of work in flight is directly readable.

## Three numbers for KV occupancy

SGLang reports "how much KV capacity is left" in three different ways, and
the plugin shows all three:

| Caliber | Formula | Meaning |
|---|---|---|
| running `token_usage` | `num_used_tokens / max_total_num_tokens` (served identically by `/v1/loads` and `/metrics`) | Share of tokens held by **currently running requests only**; prefixes resident in the radix cache (evictable part) are not counted, so a ~99%-full pool can show only 10–25% |
| pool occupancy | `(num_used_tokens + kv_evictable_tokens) / max_total_num_tokens`, clamped at 1 (the two gauges can overshoot the pool slightly under the engine's accounting) | Physical occupancy of the pool; pinned near 100% while the cache is alive |
| free headroom | `max_total_num_tokens − num_used_tokens − kv_evictable_tokens`, floored at 0 | How much new prefill can still be absorbed without evicting any cached prefix |

**But in steady state all three "levels" are constants**: SGLang fills the
pool with cached prefixes by design (the radix cache is resident, no TTL),
so once the cache is alive, pool occupancy pins at ~100% and free pins at
~0 — the three are the identity `running + evictable + free = pool`, and the
level carries no information, just like free RAM on a modern OS is always
≈0 (well-managed memory is not idle; pressure shows in the swap rate).

**The variable with information is the rate: how fast prefixes are being
evicted** (the `evicted_tokens_total` counter delta) — it determines "how
fast other sessions' prefixes are being dropped", which is the predictor for
"will the next turns of ongoing sessions / a new session full-prefill". The
display is therefore layered:

- Bar KV segment: running % + state % (levels that move with load) +
  **a persistent eviction number** (0K when idle, — when `/metrics` is
  disabled; the magnitude itself is information: 2K vs 200K are different
  things), plus the "evicting" orange badge when evictions > 0
- Tooltip: the identity breakdown running / evictable cache / free in
  tokens (free only has level-meaning during transitions — restart warm-up,
  large eviction cascades)
- Window stats: in-window eviction total (the rate caliber); the
  recent-samples table has a per-sample eviction column; the
  `sglang_metrics` tool prints all three levels + the eviction caliber

**How to read it**:

- free ≈ 0 + zero evictions = healthy steady state (the cache has filled the
  pool, and prefixes are being reused, not displaced)
- sustained evictions > 0 → pool-full thrashing: LRU is dropping other
  sessions' prefixes, so later turns / new sessions may full-prefill
  (hit rate suffers, prefill cost goes up)
- retracted > 0 → hard capacity failure (retraction, see the "retracting"
  badge)
- large free headroom (100K–1M+ tokens) → the pool has room (usually right
  after a restart, or right after a large eviction cascade, before the cache
  refills)
- For a deep dive, also check the `eviction_duration_seconds` pass count and
  the TTFT of small requests

## Prefill session attribution (which session is prefilling)

SGLang exposes no per-request identity (no request id in `/v1/loads` or
`/metrics`), so attribution is an **approximate time-window join**. The two
sides are:

- **Engine side (when a prefill happened)**: the
  `time_to_first_token_seconds` count growing by Δ within one poll interval
  → a prefill event for that tick (Δ completed prefills). The event's
  uncached size comes from the `_sum/_count` delta of
  `uncached_prompt_tokens_histogram` in the same tick — Δsum is the exact
  uncached prompt token sum of the requests that COMPLETED in the window,
  Δcount their number (summed across label variants; note the histogram is
  observed per request at COMPLETION, so long decodes push a prefill's size
  into a later tick).
- **DSH side (which session was in flight)**: the session event stream keeps
  a call ledger — `step/start` opens a call (turn/step key), the DSH-side
  first-token time is taken from the first token record of the compact stream
  embedded in `assistant/message` (the current event vocabulary has no
  `assistant/chunk`: live increments travel over the cordis event
  `agent/assistant-stream`, and the durable form is the `stream` of
  `assistant/message`), and that same event closes the call with usage +
  route; `session/title` supplies the display title.

Attribution rule (pure function `attributePrefills`): a candidate is a DSH
call started within `[event time − 3 min, event time + 3 s]` that was still
open at the event time (or closed within a 5 s grace). The 3-minute backward
window covers long cold prefills (large-context first calls can take
20–90 s); the 3-second forward window covers the pipeline latency where the
TTFT sample is only visible on the next poll.

- **exact**: a single candidate → attributed to that session
- **ambiguous**: ≥2 candidates (≥2 DSH sessions prefilling concurrently in
  the same tick) → all candidates listed
- **external**: no candidate → traffic from outside DSH (e.g. XGLLMEval eval
  jobs hitting the backend directly)

Entry points: the "Prefill session attribution" block at the bottom of the
expanded panel (2s poll of `/sglang-monitor/api/prefills` while open), the
attribution section of the `sglang_metrics` tool, and each sample carries
`prefillEvent` (persisted in the JSONL for offline post-hoc attribution).

**Attribution limits (read results accordingly):**

1. It is a time-window join, not an exact join: SGLang has no per-request
   identity, so calls outside the candidate window are invisible
2. ≥2 DSH sessions prefilling concurrently within one tick → ambiguous
   (cannot be split further; candidate uncached size vs the DSH-side
   inputTokens can be matched by hand)
3. No candidate = external client — if a DSH session's model route does not
   point at the monitored backend (multi-backend / multi-provider setups),
   its calls are still candidates and may be misattributed
4. Uncached sizes are observed at request COMPLETION (not at prefill
   completion): a long decode pushes that prefill's size into a later tick,
   so an event's size need not correspond to the attributed call; the
   DSH-side inputTokens is a tokenizer estimate — the two need not match
   exactly
5. After a DSH/plugin restart the ledger is empty: prefill events until the
   next new call show as external (`session/created` replay on session
   restore only back-fills historical calls, not live ones)
6. A more exact alternative (option B): SGLang `--log-requests` + a request
   id proxy pass-through + log tailing — it would also cover external
   clients, but logs contain user content and require a backend restart, so
   it is not the default

## Development

```powershell
npm run build   # tsc host + tsdown client bundle + typecheck
npm test        # node --test (31 pure-logic cases: Prometheus parse/deltas/cumulative hit rate/phase inference/KV pool + free headroom + eviction/prefill events/session attribution/aggregation/health/window stats)
```

- Layout: `src/` host (`logic.ts` pure layer / `sampler.ts` poller /
  `prefill-trace.ts` attribution store / `ledger.ts` persistence /
  `index.ts` entry: REST + tool + session event listeners),
  `src/client/` browser side (`SglangBar.tsx` bar + attribution block,
  `fetch.ts` sync XHR polling)
- All judgment logic is pure functions in `logic.ts`; changing criteria /
  thresholds must update `tests/logic.spec.mjs` accordingly
- Build scripts junction type deps from the DSH checkout (default
  `D:\deepseek-harness`, overridable via `$env:DSH_CHECKOUT`) and borrow its
  tsc/tsdown — the plugin dir needs no `npm install`
- The web profile deploys this plugin as a `link:` symlink (the
  node_modules entry is this repo's directory): after code changes, rebuild
  and restart DSH — do not copy `lib/` into `node_modules/`

### Key technical decisions

- **Data channel**: the bar polls the host REST API every 2s via synchronous
  XHR — DSH web randomly stalls async fetch (same conclusion as
  dsh-system-monitor-xg)
- **Cross-rank aggregation**: request counters / memory pools are summed
  across dp-rank schedulers (independent); usage/hit rates take the worst
  (max) reading; in TP deployments gauges take the canonical rank
  (tp/pp/ep = 0, all ranks report identical state)
- **Latency windows**: mean from Prometheus histogram `_sum/_count` deltas
  (Δsum/Δcount); a counter regression (server restart) yields a null window
  and re-anchors the baseline
- **KV pool occupancy / free / evictions**: `num_used_tokens` (running,
  /v1/loads preferred) + `kv_evictable_tokens` (evictable cache, /metrics
  only) over pool capacity gives pool occupancy, clamped at 1; free headroom
  = pool − running − evictable (floored at 0). The three are an identity, so
  their levels pin in steady state (pool≈100%, free≈0) and carry no
  information — **the decision variable is the eviction rate**: evictions
  come from the `evicted_tokens_total` counter delta (summed across
  cache_type, re-anchored on regression), shown persistently in the bar
  segment (0K when idle) + the evicting badge, while free/pool occupancy
  sink to the hover breakdown
- **Profile refresh**: `/get_server_info` is a large, low-churn payload —
  refetched only on the offline→online transition (covers "restarted with
  new flags")
- **Prefill events**: `time_to_first_token_seconds` count deltas (summed
  across `is_streaming` variants) mark prefill completions; a counter
  regression (backend restart) re-anchors and produces no events meanwhile.
  Uncached sizes come from the `_sum/_count` delta of
  `uncached_prompt_tokens_histogram` (Δsum is the exact token sum), NOT from
  `/v1/loads`' `total_prefill_uncached_tokens` — the latter only accumulates
  on consecutive-prefill steps and undercounts single-chunk prefills
  (verified live: a cold 473-token prefill added 0)
- **Phase inference**: `num_waiting_uncached_tokens > 0` is the primary
  prefill criterion (it includes the in-flight chunked request's remaining
  uncached tokens — `chunked_req` counts toward neither the running nor the
  waiting counters, making this the only precise signal during a long cold
  prefill); `cache_hit_rate` is NOT used as a criterion (0 on every decode
  batch and 0 on cold prefills — indistinguishable, see "Phase inference")
- **Session attribution**: the DSH-side timeline (session event stream) is
  joined with engine-side prefill events by a time window (see "Prefill
  session attribution"); the ledger is in-memory only — cleared on restart,
  and replayed from `ownEvents()` on `session/created`

## Known limitations

- When no request completes within a poll window, latency segments show —
  (no samples in the window; not a backend fault)
- Cross-dp-rank spec stats are averaged; a single-GPU single-engine setup
  (XGLLMEval's current state) has no such ambiguity
- The bar lives on session pages (composer.dock); it is hidden without a
  session (same as the built-in stats line)
- Without `/metrics` (no `--enable-metrics`), latency, Mamba, and KV free
  headroom segments are unavailable (free headroom needs the
  `kv_evictable_tokens` gauge)
- The cumulative hit rate is counted from the counter anchor: it re-anchors
  after a backend/DSH restart (counter regression is auto-detected) and is
  not the process-lifetime total
- Prefill session attribution is a time-window join, not per-request exact:
  see the six-point limits list under "Prefill session attribution"
  (concurrent ambiguity / external clients / post-restart blank period, etc.)

## License

MIT
