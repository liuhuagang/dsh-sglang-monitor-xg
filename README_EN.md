# dsh-engine-monitor-xg

[简体中文](README.md) · **English**

DSH (DeepSeek Harness) multi-engine backend monitoring plugin: polls local
inference backends and shows the **engine scheduling side** live — queued/
running requests, KV usage and eviction (SGLang caliber), cache hit rate,
TTFT/inter-token latency, generation throughput, speculative-decoding
acceptance, plus an automatic health badge. The NInfer line's caliber
differences (no latency histograms, KV pool occupancy includes retained
cache, throughput from counter deltas) are covered in "Engine support matrix"
and "Known limitations".

**Engine auto-detection + in-use backend auto-follow**: SGLang / Strata /
Basalt / NInfer are supported (and any panel engine exposing the same metric
families — see "Extending with a new engine"). The local engines are time-shared on
one card (switching = stop old, start new; at most one is online at a time),
so the plugin probes every candidate backend every 2s and identifies the
engine type — **the online candidate IS the in-use backend**: switching lines
(e.g. Strata → Basalt) needs no config change, the bar follows automatically.

Complementary to `dsh-system-monitor-xg` (GPU hardware side: compute/bandwidth/
power/temperature): this plugin watches "what happens inside the engine" — how
deep the request queue is, whether KV capacity suffices, whether the prefix
cache is hitting, how much speculation lands. Together they answer "is it slow
because of queuing or compute" and "who causes the VRAM pressure".

Also included: **Prefill session attribution** (approximate) — a time-window
join between engine-side prefill events (TTFT count growth) and the DSH
session model-call timeline, answering "which exact session is the engine
prefilling right now" with three confidence levels: exact / N candidates /
external client.

## Engine support matrix

| Engine | Identify signal | Data sources | Available calibers | Unreported calibers (shown as —) |
|---|---|---|---|---|
| **SGLang** (qwen4 main line, :30000) | `GET /v1/loads` answers with a `loads` array | `/v1/loads` + `/metrics` (Prometheus text `sglang:*`) + `/get_model_info` + `/get_server_info` | everything: queued/running/retracted, the three KV pool calibers (running / pool occupancy / free headroom) + eviction, Mamba state, both hit-rate calibers, TTFT/ITL/E2E/queue latency, spec accept length + rate, prefill events (exact uncached sum) | — |
| **Strata** (Flash-Next line, :8081) | `GET /health` returns `service: "strata"` | `/metrics` (`Accept: text/plain` → Prometheus text `vllm:*` + `strata:*`, incl. TTFT/ITL/E2E histograms; JSON fallback) + `/health` profile | queued/running, phase (reading→prefill / generating→decode), live decode/prefill throughput, cumulative prefix-cache hit, spec accept rate, TTFT/ITL/E2E latency, prefill events (uncached ≈ Δprompt − Δhits) | KV token-pool calibers, retraction counter, Mamba, last-batch hit, queue-time histogram, accept length (no step counter), max_running |
| **Basalt** (experiment line, :8083) | `GET /health` returns `service: "basalt"` | `/metrics` (`Accept: text/plain` → Prometheus text `basalt_*`, incl. TTFT/E2E/TPOT histograms and the GPU memory breakdown; JSON fallback) + `/health` profile | same as Strata, plus: spec **accept length** (position-1 offers = verify steps, length ≈ 1 + Δaccepted/Δsteps), GPU memory breakdown (KV cache / resident weights in GB), loading phase | KV token-pool caliber (replaced by the memory breakdown), retraction counter, Mamba, last-batch hit, queue-time histogram |
| **NInfer** (Qwen4-35B-A3B NVFP4 line, :8082; stats served on the same port) | `GET /v1/models` returns `owned_by: "ninfer"` (fallback: the `ninfer:` prefix in `/metrics`) | `/stats` (JSON: requests breakdown / capacity / KV occupancy) + `/metrics` (Prometheus text `llamacpp:*` + `ninfer:*`) + `/v1/models` + `/health` + `/v1/load` profile | queued/running (incl. the prefilling breakdown), phase (prefilling/waiting→prefill), KV pool occupancy + free headroom (retained cache included), window throughput (counter deltas, activity-gated), cumulative prefix-cache hit, spec accept rate, parked→retraction field | running-only KV caliber (tokenUsage), TTFT/ITL/E2E latency (no histograms), prefill events (no TTFT-count source), accept length (no step counter), weights/VRAM breakdown, Mamba, last-batch hit, eviction amount |

Identify order: `/health` (`service` field) → `/v1/loads` (`loads` array) →
`/v1/models` (`owned_by: "ninfer"`) → `/metrics` text prefix sniffing
(`sglang:` / `vllm:`+`strata:` / `basalt_` / `ninfer:`, line-anchored). A candidate that swaps engines on a known port (signature
gone) is marked unknown and re-identified on the next tick; offline candidates
are re-probed every tick — **a freshly started engine is picked up with no
action at all**.

> The four local engines enforce no auth (`/metrics`, `/health` are open). If
> an engine ever enables an API key, authenticated probing is not supported
> yet (it shows HTTP 401 → offline).

## What problem it solves

When local engines serve large models, the three most common "stalls" in
multi-way concurrent evaluation each have a clear signal that terminal logs
alone do not show:

| Symptom | This plugin's signal |
|---|---|
| Requests queuing (minute-scale TTFT) | `queue N` segment + queued badge + queue-wait latency (SGLang) |
| Long cold prefill in progress (large context 20–90s) | `phase: prefill` segment (SGLang appends pending uncached ~N tok; Strata/Basalt/NInfer append ~N tok/s read rate) |
| KV capacity tight (retraction / throughput loss) | `memory pressure` (KV ≥90%) → `retracting` (retracted > 0) — SGLang caliber; NInfer maps the parked (KV-lease suspensions) count onto the retraction field |
| Speculation not landing (decode slows) | `spec x.xx` accept length / `spec xx%` accept rate segment |
| Monitoring a dead port after a line switch | auto-detection + auto-follow (online = in use), no config change |

The prefix-cache hit rate (hit-state prefill at 0.1s scale vs miss at 20–90s)
is directly visible too.

## Features

- **Live web bar** (2s polling, renders online backends only): engine label
  (SGLang / Strata / Basalt / NInfer), model name, phase (idle/prefill/decode/loading,
  hover shows the criterion and the workload signal), `queue · run/limit`, the
  KV segment (SGLang: running usage + always-visible eviction + Mamba state,
  hover identity breakdown; NInfer: pool occupancy (retained cache included) +
  free headroom; Basalt: KV cache/weights VRAM breakdown; Strata:
  — without a pool caliber), cache hit (cumulative primary), window TTFT mean
  + generation throughput, spec segment, health badge (ok=green / queued=amber
  / memory pressure·evicting=orange / retracting·offline=red)
- **Click to expand**: every candidate (including offline ones with reasons),
  each sectioned — engine profile (engine/version/model/context/status +
  engine-specific rows), 60-point window stats, last 20 samples table
- **Agent tool `engine_metrics`** (+ `sglang_metrics` compatibility alias,
  same implementation): query backend state + window stats in any session
  (evaluation reports and performance attribution can quote it directly;
  parameter `window` controls the stats window); output also contains the
  Prefill attribution section; offline candidates collapse into one line
- **Prefill session attribution** (bottom of the expanded panel + tool
  output): every prefill event labeled exact→session / N candidates / external
  client, plus in-flight DSH calls; polled live every 2s while the panel is
  open
- **Multi-backend**: `servers` accepts multiple base URLs (e.g. router
  front/back separation); default = auto-probe the four local engines
  (30000 / 8081 / 8083 / 8082)
- **Sample JSONL persistence**: `~/.dsh/dsh-engine-monitor/engine-<date>.jsonl`
  (before 2026-12-06 this was dsh-sglang-monitor-xg; the old directory
  `~/.dsh/dsh-sglang-monitor/sglang-*.jsonl` is kept, not migrated)
- **Zero runtime dependencies**: Node built-in fetch polling; the Prometheus
  text parser is a pure function (label values with spaces/escaped quotes
  parse correctly — Basalt model ids contain spaces)

## Data sources

| Endpoint / event | Purpose |
|---|---|
| `GET /v1/loads` (SGLang) | primary scheduler state (running/waiting/retracted requests, token usage, cache hit, throughput, memory split, spec stats; summed/max across dp-ranks; also `num_waiting_uncached_tokens` — the key phase signal, see "Phase inference"; `total_prefill_uncached_tokens` is reference-only — the engine accumulates it only on steps following another prefill step, single-chunk prefills are missed, so it is not an attribution source) |
| `GET /metrics` (SGLang, Prometheus text) | `sglang:*` gauge supplements (e.g. `mamba_usage` exists only here) + latency histogram `_sum/_count` deltas → window means (TTFT / ITL / E2E / queue) + `prefill_effective_tokens_total` counter deltas → cumulative prefix-cache hit rate (summed across ranks; re-anchored on counter regression) + `time_to_first_token_seconds` count deltas → prefill events (completions) + `uncached_prompt_tokens_histogram` `_sum/_count` deltas → exact uncached token sum + `kv_evictable_tokens` (evictable cache in the pool) → KV pool occupancy and free headroom + `evicted_tokens_total` counter deltas → per-tick evictions (the evicting badge) |
| `GET /metrics` (Strata/Basalt, `Accept: text/plain`) | Prometheus text (Strata: `vllm:*` + `strata:*`; Basalt: `basalt_*`): running/waiting requests, state one-hot (`strata:live_state` / `basalt_model_state`), live decode/prefill throughput, prefix-cache queries/hits counters (cumulative hit rate + prefill-event uncached estimate), speculative draft counters (Basalt also per-position offers = verify steps), latency histogram `_sum/_count` deltas → window means, Basalt GPU memory breakdown (`basalt_gpu_memory_part_bytes` part=experts/kv/other). If the engine ignores the Accept header, fall back to the JSON `/metrics` (degraded: no latency window / prefill events; counters still work) |
| `GET /stats` + `GET /metrics` (NInfer) | `/stats` (JSON, `object: "ninfer.stats"`) is the primary live source: the requests breakdown (running/waiting/prefilling/admitted), capacity (max_concurrency / kv_capacity_tokens / max_context), occupancy.device_main_kv_tokens (device KV occupancy, **retained cache images included** — the engine does not split live from cached). `/metrics` (Prometheus text `llamacpp:*` + `ninfer:*`) adds what /stats lacks: speculative draft counters (`ninfer:draft_tokens_total` / `draft_accepted_tokens_total` → window accept rate), the prefix-cache hit counter (`ninfer:prefix_cache_hit_tokens_total`), the uncached prefill / decode token counters (`llamacpp:prompt_tokens_total` / `tokens_predicted_total` → window-throughput deltas), and the parked gauge (→ the retraction field). When /stats does not answer but the metrics signature is present, a degraded live shape is built from the llamacpp gauges. NInfer has no latency histograms → no latency window and no prefill events |
| `GET /v1/models` + `GET /health` + `GET /v1/load` (NInfer profile) | static config profile: served model / context window / status + **the full launch args** (`status.args` → extra rows: max_concurrency / kv_dtype / disk_kv_path / host_kv_mib etc.) + capacity rows (kv_capacity_tokens / host_kv_budget_gib / host_kv_used_gib); refreshed on (re)connect only |
| `GET /health` (identify + profile) | the Strata/Basalt `service` field identifies the engine; profile rows (model / max_context / images / loaded / family) refresh on (re)connect only |
| `GET /get_model_info` + `GET /get_server_info` (SGLang) | static config profile (version / model path / context / KV dtype / attention backend / spec algorithm / max running / VRAM reservation; refreshed on (re)connect only — low-churn data) |
| DSH session event stream (`session/created` + `session/event`) | the DSH-side timeline for prefill attribution: `step/start` (call start) → `assistant/message` (embedded `stream` gives the first-token time; closes the call + usage + route), supplemented by `request/context` (route) and `session/title` (title) |

The SGLang backend needs `--enable-metrics` to serve `/metrics` (enabled in
XGLLMEval's `Scripts/sglang-qwen4/serve.sh`); without it the plugin still
works (`/v1/loads` provides the scheduler state alone, latency segments show
—). Strata/Basalt serve `/metrics` by default.

## Installation (deploy to the DSH web profile)

```powershell
# 1. Build (in the plugin directory; borrows tsc/tsdown from the DSH
#    checkout, no npm install needed)
cd plugins\dsh-engine-monitor-xg
npm run build

# 2. No copying: the web profile declares this plugin as a link: dependency
#    (node_modules/dsh-engine-monitor-xg is a symlink into this repo's
#    plugins/dsh-engine-monitor-xg), so a passing build IS the deployment;
#    confirm cordis.patch.yml carries the insert entry (see the config below;
#    default servers = auto-probe the four local engines)

# 3. Restart DSH Web, open any session page — the engine bar appears below
#    the composer (the online candidate is the in-use one):
#    SGLang ● qwen4-35b-a3b-nvfp4 │ idle │ queue 0 · run 0 │ KV run 0% evict 0K │ hit 0% │ TTFT — · 255t/s ●ok
#    (with Strata/Basalt/NInfer online, the same row shows their labels and calibers)
```

## Usage

- The bar refreshes every 2s and renders online backends only (time-shared
  card → online = in use); hover for details (token counts / accept rate /
  health evidence / engine criteria)
- Click to expand **all candidates** (including offline ones with reasons):
  engine config + window stats + recent samples table + Prefill session
  attribution (exact/candidate/external labels on recent prefill events +
  in-flight DSH calls, live 2s refresh)
- Call the tool directly in an agent session (example):
  ```
  Use the engine_metrics tool to query the current in-use inference backend, window=30
  ```
  (`sglang_metrics` is the compatibility alias — same implementation)

## REST API (host side, for scripts / bar polling)

| Endpoint | Description |
|---|---|
| `GET /engine-monitor/api/snapshot` | latest sample point `{ now: { ts, servers } }` (servers carries every candidate, each with an `engine` field) |
| `GET /engine-monitor/api/history?window=120` | history window (ring buffer) |
| `GET /engine-monitor/api/profile` | static config profiles per candidate |
| `GET /engine-monitor/api/summary?window=60` | window stats (means/peaks) per candidate |
| `GET /engine-monitor/api/prefills?window=30` | prefill session attribution: `{ events: [{event, candidates, session, confidence}], inFlight }` |

## Configuration (config of the cordis.patch.yml insert)

```yaml
- insert:
    - id: dsh-engine-monitor-xg
      name: 'dsh-engine-monitor-xg'
      config:
        # default servers = auto-probe the four local engines:
        #   http://127.0.0.1:30000 (SGLang) / :8081 (Strata) / :8083 (Basalt)
        #   / :8082 (NInfer; stats served on the same port as the main API)
        # an explicit list overrides the default (single or multiple base URLs)
        # servers:
        #   - 'http://127.0.0.1:30000'
        intervalMs: 2000    # poll interval (500–60000ms)
        historySize: 1800   # ring buffer size (60–86400; ≈1 hour at 2s)
        persist: true       # JSONL persistence toggle (dir ~/.dsh/dsh-engine-monitor/)
        timeoutMs: 3000     # per-request timeout (500–30000ms)
```

## Health assessment semantics

The badge takes the first hit by severity (pure function `assessHealth`,
engine-agnostic — fields an engine does not report are null and simply do not
trigger their check):

1. **offline**: every data source failed (with the reason: timeout /
   connection refused (backend not started?) / HTTP status / unrecognized
   engine)
2. **retracting**: `num_retracted_reqs > 0` — KV capacity shortage triggered
   retraction, throughput already lost (SGLang caliber; NInfer maps
   `ninfer:parked_requests` — requests suspended because their device-KV
   lease could not grow — onto this field; Strata/Basalt do not
   report retraction → never triggers)
3. **memory pressure**: `token_usage ≥ 90%` or `mamba_usage ≥ 90%` (SGLang
   caliber; NInfer has no running-only caliber → never triggers — a full
   pool with an active cache is NInfer's normal state; the pressure signals
   are the parked count and the free headroom)
4. **evicting**: `evicted_tokens_total` grew this tick — the pool is
   effectively full and the prefix cache is being dropped (SGLang caliber)
5. **queued**: requests waiting for scheduling > 0 (all engines)
6. **ok**: otherwise

## Cache hit rate: SGLang's two calibers and the family's cumulative caliber

SGLang's `cache_hit_rate` gauge (served identically by `/v1/loads` and
`/metrics`) records the **scheduler's last logged batch hit rate**: a prefill
batch writes that batch's prefix hits (cached / (cached + new)), a decode
batch unconditionally writes 0. Agent sessions spend most of their time
decoding, so the value ping-pongs between 0% ↔ ~100% and **must not be read
as overall cache health**. The plugin therefore also computes a **cumulative
hit rate**: deltas of the `/metrics` `sglang:prefill_effective_tokens_total`
counters (modes: input / device_hit / host_hit / storage_hit), summed across
ranks, hit / (hit + input) accumulated since the counter anchor; a backend
restart (counter regression) resets and re-anchors automatically. The bar's
"hit" segment shows the cumulative value (falling back to the last-batch
value until prefill traffic accrues after the anchor); hover and the "recent
samples" table give both calibers.

**Strata/Basalt** have no last-batch caliber, only cumulative counters: the
prefix-cache queries/hits (Strata `vllm:prefix_cache_queries_total` /
`vllm:prefix_cache_hits_total`; Basalt
`basalt_prefix_cache_query_tokens_total` /
`basalt_prefix_cache_hit_tokens_total`) are delta-accumulated, hit /
(hit + uncached) since the anchor (regression re-anchor as above). The bar's
"hit" segment shows the cumulative value. Note this differs semantically from
SGLang's last-batch gauge — the family engines have no such concept, and the
hover text says so.

**NInfer** likewise has only a cumulative caliber:
`ninfer:prefix_cache_hit_tokens_total` (hits) and
`llamacpp:prompt_tokens_total` (uncached — reused prefix tokens are excluded)
form a (hit, uncached + hit) counter pair, hit / (hit + uncached)
accumulated since the anchor (regression re-anchor as above). The bar's "hit"
segment shows the cumulative value.

## Phase inference (idle / prefill / decode / loading)

Every sample point infers the engine's operating phase, shown as a dedicated
bar segment (hover shows the criterion):

| Engine | prefill | decode | loading | idle |
|---|---|---|---|---|
| SGLang | `num_waiting_uncached_tokens > 0` (uncached prompt tokens await prefill compute) or `num_waiting_reqs > 0` | no pending prefill work and `num_running_reqs > 0` | — (the engine answers only when ready) | all zero |
| Strata/Basalt | `live.state = reading` | `live.state = generating` | `live.state = loading` (Basalt) | `idle` / `unloaded` / `asleep` |
| NInfer | `requests.prefilling > 0` or `requests.waiting > 0` | `requests.running > 0` | — (answers only once ready) | all zero |

**The key SGLang signal is `num_waiting_uncached_tokens`**: SGLang's chunked
prefill (`--chunked-prefill-size`, e.g. 8192) computes large prompts in
chunks, and the request being chunked (engine-internal `chunked_req`) belongs
to **neither the running batch nor the waiting queue** — a long cold prefill
(large context 20–90s) shows `run 0 · queue 0` the whole time, and watching
only those two counters would misreport the entire prefill period as "idle".
The field = waiting-queue uncached tokens + the remaining uncached tokens of
the in-flight chunked request, decreasing chunk by chunk as the prefill
progresses — the only precise "prefill in progress" signal. `cache_hit_rate`
is **not** used as a phase criterion (always 0 on decode, also 0 on a cold
prefill — indistinguishable).

**Strata/Basalt** report the engine state machine directly (`live.state`);
reading means a prefill is in progress; the bar appends the live prefill
throughput (`strata:live_prefill_tok_s_mean` /
`basalt_prefill_tokens_per_second`, valid while reading/generating).

**NInfer** reports the requests breakdown (`/stats`): prefilling/waiting mean
prefill, running means decode. Note NInfer's running count **also covers
requests that are prefilling** (measured: prefilling and running co-exist for
the whole life of a large-prompt request), so the prefill verdict takes
priority. The bar appends the window prefill throughput (counter deltas,
activity-gated).

## KV calibers: SGLang's three levels vs the family's

**SGLang** reports three calibers of "how much KV capacity is left", shown
together:

| Caliber | Computation | Meaning |
|---|---|---|
| running `token_usage` | `num_used_tokens / max_total_num_tokens` | the **currently running requests'** token share only; radix-cache resident prefixes (evictable) are not counted |
| pool occupancy | `(num_used + kv_evictable) / max_total`, clamped at 1 | the pool's physical occupancy; pinned at ~100% while the cache is active |
| free headroom | `max_total − num_used − kv_evictable`, floored at 0 | new prefill absorbable without evicting any cached prefix |

In steady state all three "levels" are constants (SGLang's design fills the
pool with cached prefixes); **the informative quantity is the rate of change:
how fast prefixes are evicted** (`evicted_tokens_total` counter deltas) — the
bar's "KV" segment shows the eviction amount persistently (0K when none), and
eviction > 0 lights the orange "evicting" badge; hover gives the running/
cache/free identity breakdown. How to read: free ≈ 0 + zero eviction = normal
steady state; persistent eviction > 0 = pool-full churn (other sessions'
prefixes are being dropped); retracted > 0 = hard capacity failure (retraction).

**Strata/Basalt** do not report a KV token pool (no corresponding gauge): the
bar's KV segment shows — for Strata (total VRAM/utilization live on the system
monitor bar) and the GPU memory breakdown for Basalt (`KV cache XG weights YG`
from the kv/experts parts of `basalt_gpu_memory_part_bytes` — the elastic-KV
resident shape). Speculative KV pressure on the family engines shows up as
decode gaps / throughput changes, not pool numbers.

**NInfer** reports the device KV pool (`/stats`): occupancy =
`occupancy.device_main_kv_tokens / capacity.kv_capacity_tokens` (the pool is
pre-allocated at startup as N × max-context), free headroom = capacity −
occupancy (the headroom before LRU eviction / KV-lease parking); the bar's KV
segment shows `KV pool X% free YK`. Note NInfer's occupancy **includes
retained cache images** (the engine does not split live sequences from cache),
so there is no running-only caliber (tokenUsage stays — and the memory-pressure
badge never triggers — a full pool with an active cache is its normal state);
cache-eviction pressure is additionally visible in the queue segment's parked
count (suspensions from KV-lease shortage, mapped onto the retraction field)
and in how fast the free headroom is consumed.

## Prefill session attribution (which session is prefilling)

No supported engine exposes per-request identity (request ids appear in
neither the scheduling API nor the metrics), so attribution is an **approximate
time-window join**; the two sides' signals:

- **Engine side (when a prefill happened)**: the TTFT histogram count grows
  by Δ within one sampling interval → that tick produces a prefill event
  (Δ prefills completed). Uncached sizes are engine-specific: SGLang = the
  same tick's `uncached_prompt_tokens_histogram` Δsum (exact sum, observed at
  **request completion**, so long decodes can push a prefill's size into a
  later tick); Strata/Basalt = the same window's prefix-cache counters
  Δprompt − Δhits (an estimate; no per-request histogram exists there).
  **NInfer has no latency histograms and no prefill-completion counter → it
  produces no prefill events** (attribution is unavailable for NInfer; the
  live "prefilling right now" state is still observable via the phase segment
  and the prefill throughput, and the in-flight DSH call list is unaffected)
- **DSH side (which session was in flight then)**: the session event stream
  maintains a call ledger — `step/start` opens a call (turn/step key), the
  DSH-side first-token time comes from the first token record in the
  `assistant/message` embedded compressed stream, the same event closes the
  call and records usage and route; `session/title` provides the display
  title

Attribution criterion (pure function `attributePrefills`): a candidate is a
call that started within `[event.ts − 3 min, event.ts + 3 s]` and was still
open at event time (or closed within a 5s grace) — the 3-minute backward
window covers long cold prefills (first-call-of-the-day on large contexts can
take 20–90s), the 3-second forward window covers the "TTFT sample visible
only on the next poll" pipeline latency.

- **exact**: a single candidate → attributed to that session
- **ambiguous**: ≥2 candidates (≥2 concurrent DSH session prefills in the
  same tick) → all candidates listed
- **external**: no candidate → traffic from outside DSH (e.g. XGLLMEval eval
  jobs hitting the backend directly)

Entry points: the "Prefill session attribution" block at the bottom of the
expanded panel (polls `/engine-monitor/api/prefills` every 2s while open), the
attribution section of the `engine_metrics` tool, and every sample point
carries `prefillEvent` (persisted to JSONL for offline attribution).

**Attribution limits (read the results honestly)**:

1. time-window join, not an exact join: engines expose no per-request
   identity; calls outside the candidate window are invisible
2. ≥2 concurrent DSH session prefills in one tick → ambiguous (cannot be
   subdivided further)
3. no candidate = external client — if a DSH session's model route does not
   point at the monitored backend (multi-backend / multi-provider setups),
   its calls are still candidates and may be mis-attributed
4. uncached sizes: SGLang observes at **request completion** (not prefill
   completion); Strata/Basalt are window estimates (Δprompt − Δhit) and need
   not correspond to the same call as the attributed session; the DSH-side
   inputTokens is a tokenizer estimate — the two need not be equal
5. after a DSH/plugin restart the ledger is empty: prefill events between the
   restart and the first new call show as external (session restore's
   `session/created` replay backfills historical calls only, not live ones)
6. a more exact alternative: engine `--log-requests` + a request-id proxy
   layer + log tail — covers external clients too, but logs contain user
   content and require a backend restart, so it is not the default

## Known limitations

- with no request completing inside the sampling interval, latency segments
  show — (no window samples, not a backend failure)
- Strata/Basalt do not report: the three KV token-pool calibers, retraction
  counts, Mamba state, last-batch hit, queue-time histogram, max_running
  (Strata's accept length — no verify-step counter; Basalt's accept length is
  an approximation derived from position-1 offers)
- NInfer does not report / lacks: latency histograms (TTFT/ITL/E2E → window
  latency and prefill session attribution are unavailable for NInfer), the
  running-only KV caliber (tokenUsage), weights/VRAM breakdown, Mamba,
  last-batch hit, eviction counters, spec accept length (no verify-step
  counter — accept rate only); the engine's own `throughput_tokens_per_second`
  is a slow-moving smoothed average (measured to barely react to current
  activity), so throughput uses cumulative token-counter deltas ÷ tick
  interval with activity gating; the host/disk cache-tier occupancy appears
  only as a connect-time profile snapshot (host_kv_used_gib), not per tick
- if Strata/Basalt `/metrics` ignores `Accept: text/plain` and falls back to
  JSON: latency windows and prefill events are unavailable (counters / hit
  rate / phase still work) — both current engine versions (Strata 0.2.23 /
  Basalt 0.7.0) serve the Prometheus text correctly
- engines with API-key auth are not supported yet (probe 401 → offline); the
  four local engines enforce no auth
- cross-dp-rank spec stats aggregate by mean; single-card single-engine
  (XGLLMEval's current shape) has no such issue
- the bar lives on the session page (composer.dock) and is hidden without a
  session (like the built-in stats row)
- SGLang `/metrics` not enabled (no `--enable-metrics`): latency, mamba and
  KV free-headroom segments unavailable
- the cumulative hit rate counts from the counter anchor: a backend / DSH
  restart re-anchors (counter regression detected automatically) — it is not
  the whole process lifetime
- prefill session attribution is an approximate time-window join (not
  per-request exact): see the 6 limits above
- an unknown service occupying a candidate port shows "unrecognized engine"
  and is re-probed every tick (never mis-reported as a known engine)

## Development

```powershell
npm run build   # tsc host + tsdown client bundle + typecheck
npm test        # node --test (58 pure-logic cases: Prometheus parsing (incl. spaced labels) / deltas / cumulative hit rate (both mechanisms + the NInfer counter pair) / phase inference / KV pool occupancy + headroom + eviction / prefill events / session attribution / aggregation / health / window stats / engine identify + extract (incl. NInfer /stats + /metrics) / NInfer window throughput + assembly / family spec + uncached estimate)
```

- structure: `src/` host (`engines.ts` engine adapter layer / `logic.ts` pure
  function layer / `sampler.ts` poller / `prefill-trace.ts` attribution store /
  `ledger.ts` persistence / `index.ts` entry: REST + tools + session event
  listeners), `src/client/` browser side (`EngineBar.tsx` bar + attribution
  block, `fetch.ts` synchronous XHR polling, `locales.ts` bilingual
  dictionaries)
- **fixed-width bar segments**: every segment (host / engine / model / phase /
  queue / KV / hit / latency / spec / health badge) has a fixed width (sized
  for the worst case across zh/en) + `flex:none` + overflow ellipsis — polling
  digit-count changes and engine switches (model names vary in length) never
  change segment or total bar width: the centered bar no longer shifts left/
  right, and the `flex-wrap` line count depends only on container width, not
  on content (bar height stays stable). Extreme values (very long model names /
  TTFT etc.) are truncated with an ellipsis; the hover title shows the full
  value. Segment widths live in `src/client/index.ts` STYLES; re-estimate the
  zh/en worst case when adjusting them
- all decision logic lives in `logic.ts` / `engines.ts` pure functions;
  changing a criterion/threshold requires updating `tests/logic.spec.mjs`
- the build script junctions type dependencies from the DSH checkout (default
  `D:\deepseek-harness`, overridable with `$env:DSH_CHECKOUT`) and borrows its
  tsc/tsdown — this plugin directory needs no `npm install`
- the web profile deploys via a link: symlink (the plugin directory inside
  node_modules IS this repo's directory): rebuild + restart DSH after code
  changes; never copy `lib/` into `node_modules/`

### Extending with a new engine (the generalized interface)

`engines.ts` is the only place engine knowledge lives; adding an engine takes
three things:

1. **identify rule**: add a branch to `identifyFrom*` (the engine's
   self-reported signal, e.g. a /health service field, a /v1/models owned_by
   value, or a unique metric prefix) and a member to `EngineKind`
2. **extract function**: `extract<Engine>Text(parsed)` maps the engine's
   /metrics payload onto the unified `FamilyLive` (or, like SGLang, goes
   through `/v1/loads` + gauge extraction, or, like NInfer, through a `/stats`
   JSON + `/metrics` counter extraction); fields the engine does not report
   stay null (bar/tool degrade to — automatically)
3. **latency histogram name map**: a `LatencyNames` constant (ttft/itl/e2e/
   queue metric base names; queue = null for engines without a queue-time
   histogram; engines without any histograms return null overall)

The sampler's identify→sample→re-identify-on-signature-loss, counter
anchoring/regression re-anchoring, prefill events, cumulative hit rate and
health assessment are all engine-agnostic — a new engine gets them for free.

### Key technical decisions

- **data channel**: the bar polls the host REST API every 2s (synchronous
  XHR — the DSH web environment randomly stalls async fetch, the same
  conclusion as dsh-system-monitor-xg)
- **engine adapter layer**: engine knowledge is concentrated in `engines.ts`
  (identify + extract + metric-name maps, all pure functions); the sampler
  only orchestrates I/O and anchor state. Strata/Basalt prefer the
  `Accept: text/plain` Prometheus text (it carries latency histograms,
  reusing the `_sum/_count` window pipeline from the SGLang era), with the
  JSON /metrics as fallback
- **auto-switch**: candidate set = configured `servers` or the default three
  engines; every tick probes all of them, the online one produces data
  (time-shared card → online = in use); signature gone (engine swapped on the
  same port) → marked unknown, re-identified next tick; static profiles are
  refetched on the offline→online transition
- **cross-rank aggregation** (SGLang): request counters / memory pools summed
  across dp-ranks (independent schedulers); usage / hit rates take the worst
  (max) reading; under TP deployments gauges take the canonical rank
  (tp/pp/ep=0, all ranks report the same scheduler state)
- **latency windows**: Prometheus histogram `_sum/_count` deltas → window
  means (Δsum/Δcount); counter regression (backend restart) → null window and
  baseline re-anchor
- **two cumulative-hit mechanisms**: SGLang uses mode counters (input/hit
  split by mode), the family uses a (hit, total) counter pair — identical
  anchoring semantics (first observation anchors / regression re-anchors /
  absent carries through)
- **family spec stats**: cumulative draft-counter deltas → window accept
  rate; Basalt's position-1 offers = verify steps → accept length ≈
  1 + Δaccepted/Δsteps (approximate, documented); Strata has no step counter
  → rate only; NInfer behaves like Strata (rate only)
- **NInfer throughput and KV pool**: the engine's own
  `throughput_tokens_per_second` is a slow-moving smoothed average (measured
  to barely react to current activity), so window throughput = cumulative
  token-counter deltas (committed decode / computed prefill) ÷ tick interval,
  activity-gated (reported only while running/prefilling/waiting or when the
  delta > 0); the hit rate uses the shared (hit, total) counter pair
  (total = uncached + hit); the KV pool occupancy includes the retained cache
  (the engine reports no split), hence no tokenUsage, no memory-pressure
  badge, and the parked count mapped onto the retraction field
- **KV pool occupancy / free / eviction** (SGLang): `num_used_tokens`
  (running) + `kv_evictable_tokens` (evictable cache) over pool capacity →
  occupancy clamped at 1; free headroom = pool − running − evictable (floored
  at 0). Steady-state levels are pinned and uninformative; **the decision
  variable is the eviction rate** (`evicted_tokens_total` counter deltas),
  shown persistently in the bar segment + the evicting badge
- **profile refresh**: static profiles are low-churn large payloads,
  refetched only on the offline→online transition (covers "restarted with new
  flags / another engine")
- **prefill events**: TTFT histogram count deltas (summed across label
  variants) mark prefill completions; counter regression re-anchors, no
  events during that period. Uncached sizes are engine-specific (see above)
- **session attribution**: the DSH-side timeline (session event stream) joins
  engine-side prefill events by time window; the ledger is pure memory,
  cleared on restart, backfilled by `session/created`'s `ownEvents()`
- **Prometheus parsing**: the label block is scanned quote-aware (values may
  contain spaces and escaped quotes — Basalt's model id
  `Qwen3.8-Flash-Next NVIDIA-NVFP4` contains spaces; the old first-space
  split dropped such lines entirely)

## History

2026-12-21 v0.6.0: adapted to the **NInfer** line (Qwen4-35B-A3B NVFP4,
:8082; a `/stats` + `/metrics` adapter layer, default candidates extended to
four engines). 2026-12-06: generalized and renamed from
**dsh-sglang-monitor-xg** v0.4.4 (SGLang-only observation →
SGLang/Strata/Basalt multi-engine observation + auto-detection/switching).
The old persistence directory `~/.dsh/dsh-sglang-monitor/` is kept; the
GitHub snapshot repository is pending creation (dsh-engine-monitor-xg).

## License

MIT
