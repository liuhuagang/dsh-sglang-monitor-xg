/**
 * Shared wire types for dsh-engine-monitor-xg.
 *
 * A sample point is the host-side unit of observation: one sampler tick over
 * all configured backend candidates. Every server contributes a ServerSample
 * built by its engine adapter (see engines.ts): SGLang from `/v1/loads` +
 * `/metrics` (Prometheus text), Strata/Basalt from their `/metrics` (JSON
 * family, Prometheus text preferred), NInfer from `/stats` (JSON) +
 * `/metrics` (Prometheus text `llamacpp:*` + `ninfer:*`). Everything served
 * over REST or the tool is plain JSON of these shapes. Types are `type`
 * aliases (not interfaces) so they satisfy DSH's JsonValue structural
 * constraint (implicit index signature).
 *
 * @module dsh-engine-monitor-xg/types
 */

/**
 * Supported engine backends. `unknown` = a candidate answered but carried no
 * known engine signature (the sampler re-identifies it on the next tick).
 */
export type EngineKind = 'sglang' | 'strata' | 'basalt' | 'ninfer' | 'unknown'

/** Liveness of one backend. */
export type ServerStatus = 'online' | 'offline'

/**
 * Latency window stats, derived from Prometheus histogram _sum/_count deltas
 * between two consecutive polls (mean over the requests that completed in
 * the window). Null fields mean "no new request in this window" (or the
 * metric does not exist on this engine version).
 */
export type LatencyStats = {
  /** time to first token, ms (window mean) */
  ttftMs: number | null
  /** inter-token latency, ms (window mean) */
  itlMs: number | null
  /** end-to-end request latency, ms (window mean) */
  e2eMs: number | null
  /** queue (scheduling wait) time, ms (window mean; null = engine has no such histogram) */
  queueMs: number | null
  /** number of new requests completed within the window (0 = none) */
  samples: number
}

/** Speculative-decoding stats (null when the server runs without spec). */
export type SpecStats = {
  /** accepted tokens per verify step (avg; null when the engine reports no step counter — Strata) */
  acceptLength: number | null
  /** accept rate (0..1) */
  acceptRate: number | null
}

/**
 * A prefill event detected by the sampler: the TTFT histogram count grew in
 * one tick, i.e. `completions` prefills finished (event time = prefill
 * completion). No supported engine exposes per-request identity, so the tie
 * to a DSH session is an approximate time-window join (see
 * logic.attributePrefills) — the raw event carries only what the engine
 * itself reports. The uncached sizes are engine-specific: SGLang from the
 * `uncached_prompt_tokens_histogram` Δsum (observed per request at request
 * COMPLETION, so long decodes can shift a prefill's size into a later
 * tick); Strata/Basalt estimated as Δ(prompt tokens) − Δ(cache hits) over
 * the same window (no per-request histogram exists there).
 */
export type PrefillEvent = {
  /** detection time, ms (the sampler tick that saw the TTFT count grow) */
  ts: number
  /** number of prefills completed in this tick (TTFT count delta) */
  completions: number
  /**
   * uncached prompt tokens of the requests that completed in the tick; null
   * when unknown (no histogram / re-anchored / no request completed)
   */
  uncachedTokens: number | null
  /** number of requests contributing to uncachedTokens; null = unknown */
  uncachedRequests: number | null
  /** same-tick `num_waiting_uncached_tokens` from /v1/loads (SGLang only; null elsewhere) */
  waitingUncached: number | null
}

/**
 * One poll of one backend. Field availability is engine-dependent — the bar
 * and the tool degrade to — for fields an engine does not report (Strata/
 * Basalt have no KV token-pool gauge, no retraction counter, no last-batch
 * cache gauge). Request counters are summed across dp-rank schedulers for
 * SGLang (independent); usage/hit-rate gauges take the worst (max) reading
 * across ranks; see logic.ts for the exact rules.
 */
export type ServerSample = {
  ts: number
  baseUrl: string
  /** engine adapter that produced this sample (identified on first contact) */
  engine: EngineKind
  status: ServerStatus
  /** fetch failure reason when offline (null when online) */
  error: string | null
  /** served model name (from profile / engine payload; null until known) */
  model: string | null
  runningReqs: number | null
  waitingReqs: number | null
  /**
   * uncached prompt tokens awaiting prefill compute (summed across dp
   * ranks): waiting-queue requests + the REMAINING uncached tokens of the
   * in-flight chunked request (/v1/loads `num_waiting_uncached_tokens`).
   * SGLang only — null for Strata/Basalt/NInfer. A request being
   * chunked-prefilled sits in neither the running batch nor the waiting
   * queue (SGLang tracks it as `chunked_req`), so this field > 0 is the
   * only precise "prefill in progress" signal for SGLang — see
   * logic.computePhase.
   */
  waitingUncachedTokens: number | null
  /**
   * preempted/suspended requests: SGLang `num_retracted_reqs` (KV-capacity
   * retraction); NInfer `ninfer:parked_requests` (requests suspended because
   * their device-KV lease could not grow — the closest analog, same
   * "capacity stall" health semantics); Strata/Basalt null.
   */
  retractedReqs: number | null
  maxRunningRequests: number | null
  /**
   * KV/token pool usage of RUNNING requests only (0..1) — SGLang's
   * `token_usage` / `full_token_usage`: num_used_tokens / max_total. Does
   * NOT include evictable radix-cached tokens, so a full pool with an idle
   * cache shows low; see kvPoolUsage for the occupancy that drives
   * eviction. Null for Strata/Basalt/NInfer (no running-only gauge — NInfer's
   * device KV occupancy cannot be split between live and cached sequences).
   */
  tokenUsage: number | null
  /** mamba radix state pool usage (0..1; SGLang hybrid models only) */
  mambaUsage: number | null
  /**
   * tokens held in the KV pool: SGLang = running-only (`num_used_tokens`,
   * evictable cache separate); NInfer = `occupancy.device_main_kv_tokens` —
   * device KV occupancy INCLUDING retained cache images (live + cached
   * together, the engine reports no split).
   */
  numUsedTokens: number | null
  /** KV pool capacity (tokens): SGLang `max_total_num_tokens`; NInfer `capacity.kv_capacity_tokens` (pre-allocated at startup, N × max-context). */
  maxTotalTokens: number | null
  /**
   * evictable (radix-cached) token slots still holding the KV pool
   * (`sglang:kv_evictable_tokens`; null when /metrics is off or the engine
   * is not SGLang)
   */
  kvEvictableTokens: number | null
  /**
   * actual KV pool occupancy (0..1) = (numUsed + kvEvictable) / maxTotal,
   * clamped at 1. NOTE: pinned near 100% whenever enough cached prefixes
   * exist to fill the pool — the normal "cache is alive" state. It is
   * context, NOT a pressure gauge; use kvFreeTokens for usable headroom.
   * NInfer: occupancy/capacity directly (the occupancy already includes the
   * retained cache — equals `llamacpp:kv_cache_usage_ratio`).
   */
  kvPoolUsage: number | null
  /**
   * usable KV headroom (tokens) = max(0, maxTotal − numUsed − kvEvictable):
   * how much new prefill can be absorbed WITHOUT evicting any cached prefix.
   * NInfer: capacity − occupancy (the headroom before LRU eviction / KV-lease
   * parking of retained cache images).
   */
  kvFreeTokens: number | null
  /**
   * device KV token slots evicted in this tick (Δsglang:evicted_tokens_total;
   * SGLang only); null when the counter is absent / re-anchored / another
   * engine
   */
  evictedTokensWindow: number | null
  /** weight memory, GB (SGLang: /v1/loads memory split; Basalt: experts GPU part) */
  weightGb: number | null
  /** KV cache memory, GB (SGLang: /v1/loads; Basalt: kv GPU part) */
  kvCacheGb: number | null
  /** cuda-graph captured memory, GB (SGLang only) */
  graphGb: number | null
  /**
   * prefix-cache hit rate (0..1) — SGLang engine gauge = rate of the LAST
   * logged batch (ping-pongs 0↔~100% in agent loops). Null for
   * Strata/Basalt/NInfer (no last-batch gauge; the cumulative rate is the signal).
   */
  cacheHitRate: number | null
  /**
   * cumulative prefix-cache hit rate (0..1) since the last counter anchor
   * (process start / restart / counter reset). SGLang: from
   * prefill_effective_tokens_total mode deltas; Strata/Basalt: from the
   * prefix-cache queries/hits counter pair; NInfer: from
   * ninfer:prefix_cache_hit_tokens_total over (llamacpp:prompt_tokens_total
   * + hits) — uncached + cache-served prompt tokens. Null until traffic accrues.
   */
  cacheHitRateCum: number | null
  /** prefill event detected in this tick (TTFT count grew); null = none */
  prefillEvent: PrefillEvent | null
  /**
   * generation throughput, tokens/s (SGLang: scheduler gauge; Strata/Basalt:
   * live tok_s, gated on generating; NInfer: window mean of the committed-decode
   * token-counter delta, gated on observed decode activity — the engine's own
   * throughput gauges are slow-moving smoothed averages and are not used).
   */
  genThroughput: number | null
  /** prompt-read throughput, tokens/s (Strata/Basalt live prefill rate; NInfer: window mean of the computed-prefill token-counter delta; SGLang: null) */
  prefillThroughput: number | null
  spec: SpecStats | null
  latency: LatencyStats
  /** health assessment, derived at build time (see logic.assessHealth) */
  health: Health
  /**
   * engine operating phase: prefill = 有 prefill 计算待做（排队请求或
   * chunked prefill 进行中；Strata/Basalt: live.state=reading；NInfer:
   * requests.prefilling 或 requests.waiting > 0），decode = 仅运行中请求在
   * 解码（live.state=generating；NInfer: requests.running > 0——NInfer 的
   * running 计数涵盖 prefill 中的请求，故 prefill 判定优先），loading =
   * 模型加载中（Strata/Basalt live.state=loading；NInfer 就绪前不响应，
   * 不可达），idle = 空闲
   */
  phase: EnginePhase
}

/** Health kinds, ordered by severity (assessHealth picks the first hit). */
export type HealthKind = 'ok' | 'queued' | 'evicting' | 'memory' | 'retract' | 'offline'

/** Engine operating phase, normalized across engines. */
export type EnginePhase = 'idle' | 'prefill' | 'decode' | 'loading'

export type Health = {
  kind: HealthKind
  /** short label (zh, for the bar badge) */
  label: string
  /** evidence (zh, for the tool / expanded panel) */
  detail: string
}

/** One sampler tick: all backend candidates. */
export type SamplePoint = {
  ts: number
  servers: ServerSample[]
}

/** Aggregated stats over the last N samples of one backend. */
export type WindowStats = {
  /** requested window size (samples) */
  window: number
  /** number of samples actually available */
  samples: number
  avgRunning: number | null
  maxRunning: number | null
  avgWaiting: number | null
  maxWaiting: number | null
  avgTokenUsage: number | null
  maxTokenUsage: number | null
  /** KV pool occupancy (running + evictable) — avg / max over the window */
  avgPoolUsage: number | null
  maxPoolUsage: number | null
  /** tightest usable KV headroom (tokens) seen in the window (min of kvFreeTokens) */
  minFreeTokens: number | null
  /** device KV slots evicted in total across the window (sum of tick deltas) */
  evictedTokensTotal: number | null
  avgMambaUsage: number | null
  avgCacheHitRate: number | null
  avgGenThroughput: number | null
  avgSpecAcceptLength: number | null
  avgTtftMs: number | null
  avgE2eMs: number | null
  avgItlMs: number | null
  /** how many samples in the window carried latency data */
  latencySamples: number
}

/**
 * Static backend profile (low-churn data, refetched on (re)connect):
 * engine identity, served model, context window, key serving flags.
 * SGLang sources: /get_model_info + /get_server_info (+ /v1/loads
 * accelerator/version). Strata/Basalt source: /health (+ engine version
 * when the JSON /metrics fallback carries one). NInfer sources: /v1/models
 * (served model, context window, launch args via status.args) + /health
 * (version) + /v1/load (capacity rows). Engine-specific rows live
 * in `extra` (technical key → display value, insertion order preserved).
 */
export type EngineProfile = {
  baseUrl: string
  engine: EngineKind
  /** epoch ms of the last successful profile fetch (null = never) */
  fetchedAt: number | null
  version: string | null
  servedModelName: string | null
  contextLength: number | null
  /** engine status field (sglang: 'ready'; strata/basalt: 'loaded'/'loading'/'unloaded') */
  status: string | null
  /** engine-specific static rows (technical key → display value) */
  extra: Record<string, string>
}

export type SnapshotResponse = {
  now: SamplePoint | null
}

export type Config = {
  /**
   * normalized to non-empty array. Default (unset): the known local engine
   * lineup of XGLLMEval — SGLang 30000 / Strata 8081 / Basalt 8083 /
   * NInfer 8082. The engines are time-shared on one card (切换 = 停旧起新),
   * so the online candidate IS the in-use backend: monitoring auto-switches
   * without any config change. An explicit list overrides the default.
   */
  servers: string[]
  /** poll interval, ms (500–60000, default 2000) */
  intervalMs: number
  /** in-memory ring buffer size (60–86400, default 1800 = 1h @2s) */
  historySize: number
  /** JSONL persistence toggle */
  persist: boolean
  /** per-request fetch timeout, ms (500–30000, default 3000) */
  timeoutMs: number
}
