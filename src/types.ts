/**
 * Shared wire types for dsh-sglang-monitor-xg.
 *
 * A sample point is the host-side unit of observation: one sampler tick over
 * all configured SGLang backends. Every server contributes a ServerSample
 * built from `/v1/loads` (scheduler state, primary) and `/metrics`
 * (Prometheus gauges + latency histograms, fallback/supplement). Everything
 * served over REST or the tool is plain JSON of these shapes. Types are
 * `type` aliases (not interfaces) so they satisfy DSH's JsonValue structural
 * constraint (implicit index signature).
 *
 * @module dsh-sglang-monitor-xg/types
 */

/** Liveness of one SGLang backend. */
export type ServerStatus = 'online' | 'offline'

/**
 * Latency window stats, derived from Prometheus histogram _sum/_count deltas
 * between two consecutive polls (mean over the requests that completed in
 * the window). Null fields mean "no new request in this window" (or the
 * metric does not exist on this server version).
 */
export type LatencyStats = {
  /** time to first token, ms (window mean) */
  ttftMs: number | null
  /** inter-token latency, ms (window mean) */
  itlMs: number | null
  /** end-to-end request latency, ms (window mean) */
  e2eMs: number | null
  /** queue (scheduling wait) time, ms (window mean) */
  queueMs: number | null
  /** number of new requests completed within the window (0 = none) */
  samples: number
}

/** Speculative-decoding stats (null when the server runs without spec). */
export type SpecStats = {
  /** accepted tokens per verify step (avg) */
  acceptLength: number | null
  /** accept rate (0..1) */
  acceptRate: number | null
}

/**
 * A prefill event detected by the sampler: the TTFT histogram count grew in
 * one tick, i.e. `completions` prefills finished (event time = prefill
 * completion). SGLang exposes no per-request identity, so the tie to a DSH
 * session is an approximate time-window join (see
 * logic.attributePrefills) — the raw event carries only what the engine
 * itself reports. The uncached sizes come from the
 * `uncached_prompt_tokens_histogram` Δsum, which is observed per request at
 * request COMPLETION, so long decodes can shift a prefill's size into a
 * later tick.
 */
export type PrefillEvent = {
  /** detection time, ms (the sampler tick that saw the TTFT count grow) */
  ts: number
  /** number of prefills completed in this tick (TTFT count delta) */
  completions: number
  /**
   * exact sum of uncached prompt tokens of the requests that completed in
   * the tick (Δsum of uncached_prompt_tokens_histogram); null when the
   * histogram is absent / re-anchored / no request completed in the tick
   */
  uncachedTokens: number | null
  /** number of requests contributing to uncachedTokens (Δcount); null = unknown */
  uncachedRequests: number | null
  /** same-tick `num_waiting_uncached_tokens` from /v1/loads (queue backlog, raw) */
  waitingUncached: number | null
}

/**
 * One poll of one SGLang backend. Request counters are summed across
 * dp-rank schedulers (independent); usage/hit-rate gauges take the worst
 * (max) reading across ranks; see logic.ts for the exact rules.
 */
export type ServerSample = {
  ts: number
  baseUrl: string
  status: ServerStatus
  /** fetch failure reason when offline (null when online) */
  error: string | null
  /** served model name (from profile; null until first profile fetch) */
  model: string | null
  runningReqs: number | null
  waitingReqs: number | null
  /**
   * uncached prompt tokens awaiting prefill compute (summed across dp ranks):
   * waiting-queue requests + the REMAINING uncached tokens of the in-flight
   * chunked request (/v1/loads `num_waiting_uncached_tokens`). A request
   * being chunked-prefilled sits in neither the running batch nor the waiting
   * queue (SGLang tracks it as `chunked_req`), so this field > 0 is the only
   * precise "prefill in progress" signal — see logic.computePhase. null when
   * /v1/loads is unavailable.
   */
  waitingUncachedTokens: number | null
  retractedReqs: number | null
  maxRunningRequests: number | null
  /**
   * KV/token pool usage of RUNNING requests only (0..1) — SGLang's
   * `token_usage` / `full_token_usage`: num_used_tokens / max_total. Does NOT
   * include evictable radix-cached tokens, so a full pool with an idle cache
   * shows low; see kvPoolUsage for the occupancy that drives eviction.
   */
  tokenUsage: number | null
  /** mamba radix state pool usage (0..1; null when not a hybrid model) */
  mambaUsage: number | null
  numUsedTokens: number | null
  maxTotalTokens: number | null
  /**
   * evictable (radix-cached) token slots still holding the KV pool
   * (`sglang:kv_evictable_tokens`, metrics-only; null when /metrics is off)
   */
  kvEvictableTokens: number | null
  /**
   * actual KV pool occupancy (0..1) = (numUsed + kvEvictable) / maxTotal,
   * clamped at 1 (the two gauges can overshoot slightly under accounting).
   * NOTE: pinned near 100% whenever enough cached prefixes exist to fill the
   * pool — the normal "cache is alive" state. It is context, NOT a pressure
   * gauge; use kvFreeTokens for usable headroom.
   */
  kvPoolUsage: number | null
  /**
   * usable KV headroom (tokens) = max(0, maxTotal − numUsed − kvEvictable):
   * how much new prefill can be absorbed WITHOUT evicting any cached prefix.
   * ~0 while several large sessions keep the pool full (expected); new
   * sessions arriving at low free force LRU evictions → other sessions'
   * prefixes are dropped → later full prefills. null when /metrics is off.
   */
  kvFreeTokens: number | null
  /**
   * device KV token slots evicted in this tick (Δsglang:evicted_tokens_total);
   * null when the counter is absent / re-anchored after a backend restart
   */
  evictedTokensWindow: number | null
  /** weight memory, GB */
  weightGb: number | null
  /** KV cache memory, GB */
  kvCacheGb: number | null
  /** cuda-graph captured memory, GB */
  graphGb: number | null
  /**
   * prefix-cache hit rate (0..1) — engine gauge = rate of the LAST logged
   * batch: real value on prefill batches, 0.0 on decode batches (SGLang
   * resets it), so it ping-pongs 0↔~100% in agent loops
   */
  cacheHitRate: number | null
  /**
   * cumulative prefix-cache hit rate (0..1) since the last counter anchor
   * (process start / restart / counter reset), from
   * sglang:prefill_effective_tokens_total deltas; null until prefill
   * traffic accrues after the anchor
   */
  cacheHitRateCum: number | null
  /** prefill event detected in this tick (TTFT count grew); null = none */
  prefillEvent: PrefillEvent | null
  /** generation throughput, tokens/s */
  genThroughput: number | null
  spec: SpecStats | null
  latency: LatencyStats
  /** health assessment, derived at build time (see logic.assessHealth) */
  health: Health
  /**
   * engine operating phase: prefill = 有 prefill 计算待做（排队请求或
   * chunked prefill 进行中），decode = 仅运行中请求在解码，idle = 空闲
   */
  phase: SglangPhase
}

/** Health kinds, ordered by severity (assessHealth picks the first hit). */
export type HealthKind = 'ok' | 'queued' | 'evicting' | 'memory' | 'retract' | 'offline'

/** SGLang engine operating phase, derived from request counters. */
export type SglangPhase = 'idle' | 'prefill' | 'decode'

export type Health = {
  kind: HealthKind
  /** short label (zh, for the bar badge) */
  label: string
  /** evidence (zh, for the tool / expanded panel) */
  detail: string
}

/** One sampler tick: all configured backends. */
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
 * engine version, model identity, key serving flags. Sourced from
 * /get_model_info + /get_server_info.
 */
export type SglangProfile = {
  baseUrl: string
  /** epoch ms of the last successful profile fetch (null = never) */
  fetchedAt: number | null
  version: string | null
  accelerator: string | null
  modelPath: string | null
  servedModelName: string | null
  /** engine status field (typically 'ready') */
  status: string | null
  contextLength: number | null
  kvCacheDtype: string | null
  attentionBackend: string | null
  speculativeAlgorithm: string | null
  maxRunningRequests: number | null
  memFractionStatic: number | null
  chunkedPrefillSize: number | null
}

export type SnapshotResponse = {
  now: SamplePoint | null
}

export type Config = {
  /** normalized to non-empty array (default: local XGLLMEval backend) */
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
