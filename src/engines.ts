/**
 * Engine adapter layer for dsh-engine-monitor-xg — the generalized interface.
 *
 * Every supported local inference backend contributes one adapter's worth of
 * knowledge, and nothing else:
 *
 *  1. **identify** — which engine sits behind a base URL. Strata/Basalt
 *     stamp `service: "strata"|"basalt"` into GET /health; SGLang answers
 *     GET /v1/loads with a `loads` array; NInfer stamps `owned_by: "ninfer"`
 *     into GET /v1/models. As a last resort the /metrics text is sniffed by
 *     metric-name prefix (`sglang:` / `vllm:`+`strata:` / `basalt_` /
 *     `ninfer:`), which also covers engines whose /health is unusual.
 *  2. **extract** — map the engine's payloads onto the normalized live
 *     shapes. Strata and Basalt (the Blackwell fork of Strata) share the
 *     JSON /metrics family; their Prometheus text forms (Accept:
 *     text/plain) are the primary source because they carry the latency
 *     histograms the sampler's window pipeline needs — Strata renders
 *     `vllm:*` + `strata:*` names, Basalt renders `basalt_*` names.
 *     A JSON fallback ({@link parseFamilyJson}) covers engines that ignore
 *     the Accept header (degraded: no latency window / prefill events).
 *     NInfer is different: its observables are split between the /stats
 *     JSON (requests breakdown, capacity, KV occupancy — the primary live
 *     source, {@link parseNinferStats}) and the /metrics Prometheus text
 *     (`llamacpp:*` + `ninfer:*` names — the speculative-draft / cache /
 *     token counters and the parked gauge, {@link extractNinferMetrics}).
 *     NInfer exposes no latency histograms, so its latency window and
 *     prefill events stay empty (documented limitation).
 *  3. **latency names** — per-engine histogram base names for the shared
 *     `_sum/_count` window pipeline (logic.latencyFromWindows); NInfer has
 *     none (`latencyNamesFor` returns null).
 *
 * Everything here is pure (no fetch, no state): the sampler owns I/O and
 * anchor state, this module owns engine knowledge. Adding another engine =
 * one identify rule + one extract function + one latency-name map.
 *
 * @module dsh-engine-monitor-xg/engines
 */

import { computePhase } from './logic.ts'
import type { LatencyNames, ParsedMetrics } from './logic.ts'
import type { EngineKind, EnginePhase } from './types.ts'

/** Human-readable engine labels (bar segment / tool output). */
export const ENGINE_LABELS: Record<EngineKind, string> = {
  sglang: 'SGLang',
  strata: 'Strata',
  basalt: 'Basalt',
  ninfer: 'NInfer',
  unknown: '未知引擎',
}

// ---------------------------------------------------------------------------
// identify
// ---------------------------------------------------------------------------

/** Identify from GET /health: Strata/Basalt stamp `service` into it. */
export function identifyFromHealth(json: unknown): EngineKind | null {
  if (typeof json !== 'object' || json === null) return null
  const service = (json as Record<string, unknown>)['service']
  if (service === 'strata') return 'strata'
  if (service === 'basalt') return 'basalt'
  return null
}

/** Identify from GET /v1/loads: SGLang answers with a `loads` array. */
export function identifyFromLoads(json: unknown): EngineKind | null {
  if (typeof json !== 'object' || json === null) return null
  return Array.isArray((json as Record<string, unknown>)['loads']) ? 'sglang' : null
}

/**
 * Identify from GET /v1/models: NInfer stamps `owned_by: "ninfer"` into
 * every model entry. The other OpenAI-compatible engines in the lineup
 * report their own vendor strings (vllm / sglang / …), so the strict
 * equality can never misfire on them.
 */
export function identifyFromModels(json: unknown): EngineKind | null {
  const root = asObj(json)
  if (root === null) return null
  const data = root['data']
  if (!Array.isArray(data)) return null
  for (const item of data) {
    const entry = asObj(item)
    if (entry !== null && entry['owned_by'] === 'ninfer') return 'ninfer'
  }
  return null
}

/**
 * Identify from /metrics text by metric-name prefixes (the engines'
 * prefixes are mutually exclusive: `sglang:` vs `vllm:`/`strata:` vs
 * `basalt_` vs `ninfer:`). Line-anchored so label values can never fake a
 * match. `llamacpp:` alone is deliberately NOT checked — a plain llama.cpp
 * server emits those names too; the `ninfer:` namespace is NInfer's own.
 */
export function identifyFromMetricsText(text: string): EngineKind | null {
  if (/(?:^|\n)\s*sglang:/.test(text)) return 'sglang'
  if (/(?:^|\n)\s*(?:vllm:|strata:)/.test(text)) return 'strata'
  if (/(?:^|\n)\s*basalt_/.test(text)) return 'basalt'
  if (/(?:^|\n)\s*ninfer:/.test(text)) return 'ninfer'
  return null
}

// ---------------------------------------------------------------------------
// latency histogram names (shared window pipeline; type lives in logic.ts)
// ---------------------------------------------------------------------------

/** SGLang's four latency histograms (sglang:* names). */
export const SGLANG_LATENCY: LatencyNames = {
  ttft: 'sglang:time_to_first_token_seconds',
  itl: 'sglang:inter_token_latency_seconds',
  e2e: 'sglang:e2e_request_latency_seconds',
  queue: 'sglang:queue_time_seconds',
}

/** Strata renders vLLM-compatible names (serve/prometheus.py); no queue histogram. */
export const STRATA_LATENCY: LatencyNames = {
  ttft: 'vllm:time_to_first_token_seconds',
  itl: 'vllm:inter_token_latency_seconds',
  e2e: 'vllm:e2e_request_latency_seconds',
  queue: null,
}

/** Basalt's own names (serve/prometheus.py); tpot ≈ inter-token, no queue histogram. */
export const BASALT_LATENCY: LatencyNames = {
  ttft: 'basalt_time_to_first_token_seconds',
  itl: 'basalt_time_per_output_token_seconds',
  e2e: 'basalt_request_duration_seconds',
  queue: null,
}

export function latencyNamesFor(engine: EngineKind): LatencyNames | null {
  if (engine === 'sglang') return SGLANG_LATENCY
  if (engine === 'strata') return STRATA_LATENCY
  if (engine === 'basalt') return BASALT_LATENCY
  return null // NInfer exposes no latency histograms
}

// ---------------------------------------------------------------------------
// Strata / Basalt normalized live shape
// ---------------------------------------------------------------------------

/**
 * Normalized live state of a Strata/Basalt-family engine (Basalt is the
 * Blackwell fork of Strata; both share the JSON /metrics shape). Nulls =
 * the engine did not report the field.
 */
export type FamilyLive = {
  /** raw engine state (strata: idle/reading/generating/unloaded; basalt adds loading/asleep) */
  state: string | null
  /** mapped operating phase */
  phase: EnginePhase
  running: number | null
  waiting: number | null
  /** instantaneous decode tok/s — meaningful while generating, else null */
  tokS: number | null
  /** prompt-read tok/s — meaningful while busy (reading/generating), else null */
  prefillTokS: number | null
  /** cumulative speculative-draft counters (null = no speculation reported) */
  drafts: { offered: number | null; accepted: number | null; offeredPos1: number | null } | null
  /** cumulative prefix-cache counters (queries = prompt tokens looked up, hits = cache-served) */
  cache: { queries: number | null; hits: number | null } | null
  /** engine context window (tokens) */
  maxContext: number | null
  /** served model id (model_name label / engine.model) */
  model: string | null
  /** engine version when the payload carries one (JSON engine info only) */
  version: string | null
  /** GPU memory breakdown in GB (Basalt reports experts/kv parts; Strata does not) */
  weightGb: number | null
  kvCacheGb: number | null
}

/** Map a raw engine state string onto the normalized phase. */
export function phaseFromState(state: string | null): EnginePhase {
  if (state === 'reading') return 'prefill'
  if (state === 'generating') return 'decode'
  if (state === 'loading') return 'loading'
  return 'idle' // idle / unloaded / asleep / unknown
}

// ---------------------------------------------------------------------------
// extraction helpers (pure over ParsedMetrics)
// ---------------------------------------------------------------------------

/** Sum a gauge family across all its series (single service → one series). */
function sumGauge(parsed: ParsedMetrics, name: string): number | null {
  const series = parsed.gauges[name]
  if (series === undefined || series.length === 0) return null
  return series.reduce((a, s) => a + s.value, 0)
}

/** Sum a gauge family restricted to one label value (e.g. position="1"). */
function sumGaugeLabeled(parsed: ParsedMetrics, name: string, labelKey: string, labelValue: string): number | null {
  const series = parsed.gauges[name]
  if (series === undefined) return null
  let total = 0
  let found = false
  for (const s of series) {
    if (s.labels[labelKey] === labelValue) {
      total += s.value
      found = true
    }
  }
  return found ? total : null
}

/** One-hot state gauge (`X_state{state="..."}` → the active state label). */
function oneHotState(parsed: ParsedMetrics, name: string): string | null {
  const series = parsed.gauges[name]
  if (series === undefined) return null
  for (const s of series) {
    if (s.value >= 1) return s.labels['state'] ?? null
  }
  return null
}

/** First model_name label seen across gauges/histograms. */
function modelLabel(parsed: ParsedMetrics): string | null {
  for (const series of Object.values(parsed.gauges)) {
    for (const s of series) {
      const m = s.labels['model_name']
      if (typeof m === 'string' && m !== '') return m
    }
  }
  for (const series of Object.values(parsed.histograms)) {
    for (const s of series) {
      const m = s.labels['model_name']
      if (typeof m === 'string' && m !== '') return m
    }
  }
  return null
}

function num(v: unknown): number | null {
  return typeof v === 'number' && Number.isFinite(v) ? v : null
}

function asObj(v: unknown): Record<string, unknown> | null {
  return typeof v === 'object' && v !== null && !Array.isArray(v) ? (v as Record<string, unknown>) : null
}

// ---------------------------------------------------------------------------
// Strata (Prometheus text: vllm:* + strata:* names)
// ---------------------------------------------------------------------------

/**
 * Extract the normalized live shape from Strata's /metrics Prometheus text.
 * Null when the text carries no Strata/vLLM metric — the sampler then
 * treats the backend as not-Strata and re-identifies on the next tick.
 */
export function extractStrataText(parsed: ParsedMetrics): FamilyLive | null {
  const state = oneHotState(parsed, 'strata:live_state')
  const running = sumGauge(parsed, 'vllm:num_requests_running')
  const waiting = sumGauge(parsed, 'vllm:num_requests_waiting')
  if (state === null && running === null && waiting === null) return null
  const busy = state === 'reading' || state === 'generating'
  const tokS = sumGauge(parsed, 'strata:live_tok_s')
  const prefill = sumGauge(parsed, 'strata:live_prefill_tok_s_mean')
  const offered = sumGauge(parsed, 'vllm:spec_decode_num_draft_tokens_total')
  const accepted = sumGauge(parsed, 'vllm:spec_decode_num_accepted_tokens_total')
  const queries = sumGauge(parsed, 'vllm:prefix_cache_queries_total')
  const hits = sumGauge(parsed, 'vllm:prefix_cache_hits_total')
  return {
    state,
    phase: phaseFromState(state),
    running,
    waiting,
    // the text form emits 0 while idle — gate on the state one-hot
    tokS: state === 'generating' && tokS !== null ? tokS : null,
    prefillTokS: busy && prefill !== null ? prefill : null,
    drafts: offered === null && accepted === null ? null : { offered, accepted, offeredPos1: null },
    cache: queries === null && hits === null ? null : { queries, hits },
    maxContext: sumGauge(parsed, 'strata:engine_max_context'),
    model: modelLabel(parsed),
    version: null,
    weightGb: null,
    kvCacheGb: null,
  }
}

// ---------------------------------------------------------------------------
// Basalt (Prometheus text: basalt_* names)
// ---------------------------------------------------------------------------

/**
 * Extract the normalized live shape from Basalt's /metrics Prometheus text
 * (basalt_* names, incl. the GPU memory part breakdown experts/kv/other).
 */
export function extractBasaltText(parsed: ParsedMetrics): FamilyLive | null {
  const state = oneHotState(parsed, 'basalt_model_state')
  const running = sumGauge(parsed, 'basalt_requests_running')
  const waiting = sumGauge(parsed, 'basalt_requests_waiting')
  if (state === null && running === null && waiting === null) return null
  const busy = state === 'reading' || state === 'generating'
  const tokS = sumGauge(parsed, 'basalt_decode_tokens_per_second')
  const prefill = sumGauge(parsed, 'basalt_prefill_tokens_per_second')
  const offered = sumGauge(parsed, 'basalt_draft_tokens_total')
  const accepted = sumGauge(parsed, 'basalt_draft_tokens_accepted_total')
  // position-1 offers = verify steps (each step drafts at position 1)
  const pos1 = sumGaugeLabeled(parsed, 'basalt_draft_position_offered_total', 'position', '1')
  const expertsBytes = sumGaugeLabeled(parsed, 'basalt_gpu_memory_part_bytes', 'part', 'experts')
  const kvBytes = sumGaugeLabeled(parsed, 'basalt_gpu_memory_part_bytes', 'part', 'kv')
  const queries = sumGauge(parsed, 'basalt_prefix_cache_query_tokens_total')
  const hits = sumGauge(parsed, 'basalt_prefix_cache_hit_tokens_total')
  return {
    state,
    phase: phaseFromState(state),
    running,
    waiting,
    tokS: state === 'generating' && tokS !== null ? tokS : null,
    prefillTokS: busy && prefill !== null ? prefill : null,
    drafts: offered === null && accepted === null && pos1 === null ? null : { offered, accepted, offeredPos1: pos1 },
    cache: queries === null && hits === null ? null : { queries, hits },
    maxContext: sumGauge(parsed, 'basalt_max_context_tokens'),
    model: modelLabel(parsed),
    version: null,
    weightGb: expertsBytes !== null ? expertsBytes / 1e9 : null,
    kvCacheGb: kvBytes !== null ? kvBytes / 1e9 : null,
  }
}

// ---------------------------------------------------------------------------
// JSON fallback (engines that ignore Accept: text/plain)
// ---------------------------------------------------------------------------

/**
 * Degraded fallback: parse a Strata/Basalt **JSON** /metrics payload (the
 * shape both engines serve by default). Carries live state, counters and
 * cumulative totals, but no latency histograms — the sample loses its
 * latency window and prefill-event detection until the text form answers.
 *
 * Key differences folded in here: Strata totals use `prompt_tokens` /
 * `output_tokens` / `drafts_offered` / `drafts_accepted`; Basalt totals use
 * `prompt` / `written` and keep drafts only in the Prometheus snapshot (not
 * in JSON). Basalt's running count lives in `live.slots.active` (an object,
 * unlike Strata's `live.running` and Strata's array-shaped `live.slots`).
 */
export function parseFamilyJson(json: unknown, engine: 'strata' | 'basalt'): FamilyLive | null {
  const root = asObj(json)
  if (root === null) return null
  const live = asObj(root['live'])
  if (live === null) return null
  const state = typeof live['state'] === 'string' ? (live['state'] as string) : null
  const busy = state === 'reading' || state === 'generating'
  let running = num(live['running'])
  if (running === null && engine === 'basalt') {
    running = num(asObj(live['slots'])?.['active'])
  }
  const eng = asObj(root['engine']) ?? {}
  const totals = asObj(root['totals']) ?? {}
  const queries = num(totals[engine === 'strata' ? 'prompt_tokens' : 'prompt'])
  const hits = num(totals['reused'])
  const offered = engine === 'strata' ? num(totals['drafts_offered']) : null
  const accepted = engine === 'strata' ? num(totals['drafts_accepted']) : null
  const tokS = num(live['tok_s'])
  const prefill = num(live['prefill_tok_s_mean'])
  return {
    state,
    phase: phaseFromState(state),
    running,
    waiting: num(live['queued']),
    tokS: state === 'generating' && tokS !== null ? tokS : null,
    prefillTokS: busy && prefill !== null ? prefill : null,
    drafts: offered === null && accepted === null ? null : { offered, accepted, offeredPos1: null },
    cache: queries === null && hits === null ? null : { queries, hits },
    maxContext: num(eng['max_context']),
    model: typeof eng['model'] === 'string' ? (eng['model'] as string) : null,
    version: typeof eng['version'] === 'string' ? (eng['version'] as string) : null,
    weightGb: null,
    kvCacheGb: null,
  }
}

// ---------------------------------------------------------------------------
// NInfer (/stats JSON primary + /metrics Prometheus text counters)
// ---------------------------------------------------------------------------

/**
 * Normalized live state of a NInfer backend. Primary tier: parsed from the
 * /stats JSON (`object: "ninfer.stats"`); degraded tier ({@link
 * ninferLiveFromMetrics}): built from the /metrics text when /stats did not
 * answer (no capacity breakdown → maxRunning/maxContext null). Nulls = the
 * engine did not report the field.
 */
export type NinferLive = {
  /** mapped operating phase */
  phase: EnginePhase
  /** requests.running — requests holding an execution lane (prefill OR decode) */
  running: number | null
  /** requests.waiting — waiting for admission */
  waiting: number | null
  /** requests.prefilling (null on the metrics-only tier) */
  prefilling: number | null
  /** capacity.max_concurrency (null on the metrics-only tier) */
  maxRunning: number | null
  /**
   * occupancy.device_main_kv_tokens — device KV tokens held, LIVE sequences
   * AND retained cache images together (the engine reports no running-only
   * split; unlike SGLang's num_used_tokens)
   */
  numUsedTokens: number | null
  /** capacity.kv_capacity_tokens — device KV pool, pre-allocated at startup (N × max-context) */
  maxTotalTokens: number | null
  /** capacity.max_context */
  maxContext: number | null
  /** stats.model — served model id */
  model: string | null
}

/**
 * Parse the NInfer /stats JSON into the normalized live shape (primary
 * tier). Null when the payload is not NInfer stats (no `ninfer.stats`
 * object and no requests+capacity pair) — the sampler then treats the
 * backend as not-NInfer and re-identifies on the next tick.
 *
 * Phase rule (verified against a live 39.6K-token request on
 * NInfer-all 2026-12-20.2): `prefilling` and `running` co-exist for the
 * whole life of a request with a large prompt, so the prefill verdict takes
 * priority — prefilling > 0 or waiting > 0 → 'prefill'; else running > 0 →
 * 'decode'; else 'idle'. (`materializing` / `decode_ready` are breakdown
 * details of the same admitted request; `running` already covers them in
 * the observed builds.)
 */
export function parseNinferStats(json: unknown): NinferLive | null {
  const root = asObj(json)
  if (root === null) return null
  const req = asObj(root['requests'])
  const cap = asObj(root['capacity'])
  if (root['object'] !== 'ninfer.stats' && (req === null || cap === null)) return null
  const occ = asObj(root['occupancy'])
  const running = num(req?.['running'])
  const waiting = num(req?.['waiting'])
  const prefilling = num(req?.['prefilling'])
  const phase: EnginePhase =
    (prefilling ?? 0) > 0 || (waiting ?? 0) > 0 ? 'prefill'
      : (running ?? 0) > 0 ? 'decode'
        : 'idle'
  return {
    phase,
    running,
    waiting,
    prefilling,
    maxRunning: num(cap?.['max_concurrency']),
    numUsedTokens: num(occ?.['device_main_kv_tokens']),
    maxTotalTokens: num(cap?.['kv_capacity_tokens']),
    maxContext: num(cap?.['max_context']),
    model: typeof root['model'] === 'string' ? root['model'] : null,
  }
}

/**
 * The NInfer /metrics counters and gauges the sampler needs (the /stats
 * JSON carries no speculative-draft or parked counters). Nulls = the metric
 * was not present in the text.
 */
export type NinferMetrics = {
  /** llamacpp:requests_processing — requests holding an execution lane */
  running: number | null
  /** llamacpp:requests_deferred — waiting for admission */
  waiting: number | null
  /** ninfer:parked_requests — suspended on a KV lease, waiting to resume (the retract analog) */
  parked: number | null
  /** ninfer:draft_tokens_total — speculative draft tokens proposed (completed requests) */
  offered: number | null
  /** ninfer:draft_accepted_tokens_total — speculative draft tokens accepted */
  accepted: number | null
  /** ninfer:prefix_cache_hit_tokens_total — prompt tokens served from a cached prefix */
  cacheHits: number | null
  /** llamacpp:prompt_tokens_total — UNCACHED prompt tokens evaluated by prefill (reused excluded) */
  prefillTokens: number | null
  /** llamacpp:tokens_predicted_total — tokens committed by decode rounds */
  decodeTokens: number | null
}

/**
 * Extract the NInfer counters/gauges from its /metrics Prometheus text.
 * Null when the text carries no known NInfer/llamacpp metric — the sampler
 * then treats the backend as not-NInfer and re-identifies on the next tick.
 */
export function extractNinferMetrics(parsed: ParsedMetrics): NinferMetrics | null {
  const running = sumGauge(parsed, 'llamacpp:requests_processing')
  const waiting = sumGauge(parsed, 'llamacpp:requests_deferred')
  const parked = sumGauge(parsed, 'ninfer:parked_requests')
  const offered = sumGauge(parsed, 'ninfer:draft_tokens_total')
  const accepted = sumGauge(parsed, 'ninfer:draft_accepted_tokens_total')
  const cacheHits = sumGauge(parsed, 'ninfer:prefix_cache_hit_tokens_total')
  const prefillTokens = sumGauge(parsed, 'llamacpp:prompt_tokens_total')
  const decodeTokens = sumGauge(parsed, 'llamacpp:tokens_predicted_total')
  if (
    running === null && waiting === null && parked === null && offered === null &&
    accepted === null && cacheHits === null && prefillTokens === null && decodeTokens === null
  ) return null
  return { running, waiting, parked, offered, accepted, cacheHits, prefillTokens, decodeTokens }
}

/**
 * Degraded live shape for a NInfer backend whose /stats did not answer (or
 * changed shape): running/waiting from the llamacpp gauges, phase via the
 * shared computePhase rule; no capacity breakdown (maxRunning / maxContext
 * null) and no prefilling counter. The /metrics token counters still feed
 * the sampler's window-throughput and cache-hit pipelines.
 */
export function ninferLiveFromMetrics(m: NinferMetrics): NinferLive {
  return {
    phase: computePhase(m.waiting, m.running, null),
    running: m.running,
    waiting: m.waiting,
    prefilling: null,
    maxRunning: null,
    numUsedTokens: null,
    maxTotalTokens: null,
    maxContext: null,
    model: null,
  }
}
