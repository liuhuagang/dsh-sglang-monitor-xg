/**
 * Pure logic layer for dsh-engine-monitor-xg.
 *
 * Everything the sampler decides is a pure function over strings / plain
 * JSON, so the whole observation semantics is unit-testable without any
 * cordis machinery:
 *
 * - Prometheus text parsing (gauge lines + histogram _sum/_count pairs;
 *   buckets/HELP/TYPE lines ignored)
 * - latency window stats from histogram counter deltas (mean = Δsum/Δcount,
 *   aggregated across all label series; counter reset → null window; the
 *   histogram names are engine-supplied — see engines.ts LatencyNames)
 * - cumulative prefix-cache hit rate from sglang:prefill_effective_tokens_total
 *   counter deltas (per-mode, all rank series summed; counter regression /
 *   server restart → accumulator reset and re-anchor)
 * - the same cumulative hit rate for the Strata/Basalt family via a generic
 *   (hit, total) counter-pair accumulator (pairStep/pairRate) + per-counter
 *   deltas (counterDelta) for speculative-draft windows
 * - NInfer window throughput: per-tick rates from the cumulative token
 *   counters (committed decode / computed prefill) — the engine's own
 *   throughput gauges are slow-moving smoothed averages, so the deltas are
 *   the honest window signal (tokenRatesSince)
 * - prefill event detection: TTFT histogram count deltas mark prefill
 *   completions (any engine); the uncached sizes are engine-specific (SGLang:
 *   uncached_prompt_tokens_histogram Δsum; Strata/Basalt: Δprompt − Δcache-hit)
 * - DSH session call ledger (session events) and approximate prefill →
 *   session attribution (time-window join; no supported engine exposes
 *   per-request identity)
 * - cross-rank gauge selection: canonical rank (tp/pp/ep = 0 or absent)
 *   for state counters, worst (max) reading for usage/rate gauges
 * - /v1/loads aggregation across dp-rank schedulers (sum counters, max
 *   usage, average spec stats)
 * - KV pool occupancy (running + evictable cache), usable KV headroom
 *   (free tokens) and per-tick eviction counter deltas
 *   (sglang:evicted_tokens_total)
 * - health assessment (offline > retract > memory pressure > evicting
 *   > queued > ok) — engine-agnostic: fields an engine does not report
 *   stay null and do not trigger their badge
 * - sample assembly: SGLang (buildServerSample), Strata/Basalt family
 *   (buildFamilySample), NInfer (buildNinferSample) and offline candidates
 *   (buildOfflineSample)
 * - window stats over the ring buffer
 *
 * @module dsh-engine-monitor-xg/logic
 */

import type {
  EngineKind,
  EnginePhase,
  Health,
  HealthKind,
  LatencyStats,
  PrefillEvent,
  ServerSample,
  SpecStats,
  WindowStats,
} from './types.ts'

// ---------------------------------------------------------------------------
// Prometheus text
// ---------------------------------------------------------------------------

export type Series = {
  labels: Record<string, string>
  value: number
}

export type HistogramSeries = {
  labels: Record<string, string>
  sum: number
  count: number
}

export type ParsedMetrics = {
  /** gauge-family metric name -> its series */
  gauges: Record<string, Series[]>
  /** histogram base name (without _sum/_count) -> merged series */
  histograms: Record<string, HistogramSeries[]>
}

/**
 * Parse one metric line: name + labels (quote-aware) + value. Null when the
 * line is malformed. Label values may contain spaces and escaped quotes —
 * Basalt model ids do (`Qwen3.8-Flash-Next NVIDIA-NVFP4`) — so the closing
 * brace is the first `}` OUTSIDE a quoted value, not the line's last char.
 */
function splitMetricLine(line: string, labelRe: RegExp): { name: string; labels: Record<string, string>; value: number } | null {
  const brace = line.indexOf('{')
  if (brace < 0) {
    const head = line.indexOf(' ')
    if (head < 0) return null
    const value = Number(line.slice(head + 1))
    if (!Number.isFinite(value)) return null
    return { name: line.slice(0, head), labels: {}, value }
  }
  let inQuotes = false
  let close = -1
  for (let i = brace + 1; i < line.length; i++) {
    const ch = line[i]
    if (inQuotes && ch === '\\') { i++; continue } // skip escaped char
    if (ch === '"') { inQuotes = !inQuotes; continue }
    if (ch === '}' && !inQuotes) { close = i; break }
  }
  if (close < 0) return null
  const value = Number(line.slice(close + 1).trim())
  if (!Number.isFinite(value)) return null
  const name = line.slice(0, brace)
  const labelStr = line.slice(brace + 1, close)
  const labels: Record<string, string> = {}
  labelRe.lastIndex = 0
  let m: RegExpExecArray | null
  while ((m = labelRe.exec(labelStr)) !== null) labels[m[1]] = m[2]
  return { name, labels, value }
}

/** Parse a Prometheus text exposition into gauges + histogram sum/count. */
export function parsePrometheus(text: string): ParsedMetrics {
  const out: ParsedMetrics = { gauges: {}, histograms: {} }
  const labelRe = /([a-zA-Z_][a-zA-Z0-9_]*)="([^"]*)"/g
  for (const rawLine of text.split('\n')) {
    const line = rawLine.trim()
    if (line === '' || line.startsWith('#')) continue
    const parsedLine = splitMetricLine(line, labelRe)
    if (parsedLine === null) continue
    const { name, labels, value } = parsedLine
    if (name.endsWith('_count')) {
      const base = name.slice(0, -6)
      const arr = (out.histograms[base] ??= [])
      const existing = arr.find(s => sameLabels(s.labels, labels))
      if (existing) existing.count = value
      else arr.push({ labels, sum: 0, count: value })
    } else if (name.endsWith('_sum')) {
      const base = name.slice(0, -4)
      const arr = (out.histograms[base] ??= [])
      const existing = arr.find(s => sameLabels(s.labels, labels))
      if (existing) existing.sum = value
      else arr.push({ labels, sum: value, count: 0 })
    } else if (name.endsWith('_bucket')) {
      continue // quantiles not needed; means come from _sum/_count
    } else {
      const arr = (out.gauges[name] ??= [])
      arr.push({ labels, value })
    }
  }
  return out
}

function sameLabels(a: Record<string, string>, b: Record<string, string>): boolean {
  const ka = Object.keys(a)
  const kb = Object.keys(b)
  if (ka.length !== kb.length) return false
  for (const k of ka) if (a[k] !== b[k]) return false
  return true
}

// ---------------------------------------------------------------------------
// Histogram windows (latency)
// ---------------------------------------------------------------------------

/** Per-histogram-baseline totals across all label series. */
export type HistBaseline = Record<string, { sum: number; count: number }>

export type HistWindow = {
  /** window mean in seconds, null when no new samples (or no baseline) */
  mean: number | null
  /** new samples completed in the window */
  count: number
}

/**
 * Window means from counter deltas. All series of a histogram are summed
 * into one baseline before delta-ing, so a counter reset (server restart)
 * shows up as Δcount <= 0 → null window, and the baseline re-anchors.
 */
export function histogramWindows(
  prev: HistBaseline | null,
  parsed: ParsedMetrics,
): { windows: Record<string, HistWindow>; baseline: HistBaseline } {
  const baseline: HistBaseline = {}
  for (const [base, series] of Object.entries(parsed.histograms)) {
    let sum = 0
    let count = 0
    for (const s of series) { sum += s.sum; count += s.count }
    baseline[base] = { sum, count }
  }
  const windows: Record<string, HistWindow> = {}
  if (prev !== null) {
    for (const [base, curr] of Object.entries(baseline)) {
      const old = prev[base]
      if (old === undefined) { windows[base] = { mean: null, count: 0 }; continue }
      const dCount = curr.count - old.count
      if (dCount > 0) {
        windows[base] = { mean: (curr.sum - old.sum) / dCount, count: dCount }
      } else {
        // no new sample, or counter reset — anchor baseline, no window
        windows[base] = { mean: null, count: 0 }
      }
    }
  }
  return { windows, baseline }
}

/** Histogram base names for the latency pipeline (per-engine constants live in engines.ts). */
export type LatencyNames = {
  ttft: string
  itl: string
  e2e: string
  /** null = the engine exposes no queue-time histogram */
  queue: string | null
}

function toMs(base: string, windows: Record<string, HistWindow>): { ms: number | null; count: number } {
  const w = windows[base]
  if (w === undefined || w.mean === null) return { ms: null, count: 0 }
  return { ms: Math.max(0, w.mean * 1000), count: w.count }
}

/** Latency window stats from the engine's latency histograms (name-mapped per engine). */
export function latencyFromWindows(windows: Record<string, HistWindow>, names: LatencyNames): LatencyStats {
  const ttft = toMs(names.ttft, windows)
  const itl = toMs(names.itl, windows)
  const e2e = toMs(names.e2e, windows)
  const queue = names.queue === null ? { ms: null, count: 0 } : toMs(names.queue, windows)
  return {
    ttftMs: ttft.ms,
    itlMs: itl.ms,
    e2eMs: e2e.ms,
    queueMs: queue.ms,
    samples: Math.max(ttft.count, e2e.count),
  }
}

// ---------------------------------------------------------------------------
// Cumulative prefix-cache hit rate (prefill_effective_tokens_total)
// ---------------------------------------------------------------------------

/** Per-mode totals of one poll (mode → tokens, all rank series summed). */
export type PrefillCounters = Record<string, number>

/**
 * Cumulative hit-rate accumulator. `input`/`hit` are token totals since the
 * last (re)anchor; `baseline` is null until the counter has been observed.
 * A regression on any mode (server restart) resets the accumulator and
 * re-anchors on the fresh values.
 */
export type PrefillHitState = {
  /** uncached prefill tokens (mode=input) since anchor */
  input: number
  /** cache-served prefill tokens (device/host/storage_hit) since anchor */
  hit: number
  /** per-mode counter values at the last poll (null = not observed yet) */
  baseline: PrefillCounters | null
}

/**
 * Sum the `sglang:prefill_effective_tokens_total` series into per-mode
 * totals (tp/pp/ep rank labels folded away). Null when the counter does not
 * exist on this engine version.
 */
export function prefillCounters(parsed: ParsedMetrics): PrefillCounters | null {
  const series = parsed.gauges['sglang:prefill_effective_tokens_total']
  if (series === undefined || series.length === 0) return null
  const out: PrefillCounters = {}
  for (const s of series) {
    const mode = s.labels.mode
    if (mode === undefined) continue
    out[mode] = (out[mode] ?? 0) + s.value
  }
  return out
}

/**
 * Advance the cumulative hit-rate accumulator by one poll (pure).
 * Semantics:
 * - counter absent (older engine) → previous state carried through
 * - first observation → baseline anchored, totals still 0 (no data yet)
 * - any mode regressed vs baseline (server restart) → reset + re-anchor
 */
export function prefillHitCumulative(prev: PrefillHitState | null, parsed: ParsedMetrics): PrefillHitState {
  const current = prefillCounters(parsed)
  if (current === null) return prev ?? { input: 0, hit: 0, baseline: null }
  const base = prev?.baseline ?? null
  if (base === null) return { input: 0, hit: 0, baseline: current }
  for (const mode of new Set([...Object.keys(base), ...Object.keys(current)])) {
    if ((current[mode] ?? 0) < (base[mode] ?? 0)) return { input: 0, hit: 0, baseline: current }
  }
  let input = 0
  let hit = 0
  for (const mode of Object.keys(current)) {
    const delta = current[mode] - (base[mode] ?? 0)
    if (delta <= 0) continue
    if (mode === 'input') input += delta
    else hit += delta
  }
  return { input: (prev?.input ?? 0) + input, hit: (prev?.hit ?? 0) + hit, baseline: current }
}

/** Cumulative prefix-cache hit rate (0..1); null until prefill traffic accrues. */
export function prefillHitRate(state: PrefillHitState | null): number | null {
  if (state === null || state.baseline === null) return null
  const total = state.input + state.hit
  return total > 0 ? state.hit / total : null
}

// ---------------------------------------------------------------------------
// Cumulative prefix-cache hit rate — counter pair (Strata/Basalt family)
// ---------------------------------------------------------------------------

/**
 * Cumulative accumulator over a (hit, total) counter pair — Strata/Basalt
 * prefix-cache semantics: `total` = prompt tokens looked up in the prompt
 * cache, `hit` = tokens the cache already served. Anchoring mirrors
 * prefillHitCumulative: first observation anchors (no delta); any
 * regression (server restart) resets and re-anchors; an absent counter
 * carries the previous state through.
 */
export type PairState = {
  /** uncached (compute-read) tokens accumulated since the anchor */
  uncached: number
  /** cache-served tokens accumulated since the anchor */
  hit: number
  /** counter values at the last poll (null = not observed yet) */
  baseline: { hit: number; total: number } | null
}

/** Per-tick growth of the (hit, total) pair. */
export type PairDelta = { hit: number; total: number }

export type PairStep = { state: PairState; delta: PairDelta | null }

/**
 * Advance the pair accumulator by one poll (pure). `delta` (null on anchor /
 * regression / absent counters) is the per-tick (hit, total) growth — for
 * the family engines the window's uncached tokens ≈ total − hit.
 */
export function pairStep(prev: PairState | null, hit: number | null, total: number | null): PairStep {
  if (hit === null || total === null) {
    return { state: prev ?? { uncached: 0, hit: 0, baseline: null }, delta: null }
  }
  const base = prev?.baseline ?? null
  if (base === null || hit < base.hit || total < base.total) {
    // first observation, or counter regression (server restart) → anchor
    return { state: { uncached: 0, hit: 0, baseline: { hit, total } }, delta: null }
  }
  const dHit = hit - base.hit
  const dTotal = total - base.total
  return {
    state: {
      uncached: (prev?.uncached ?? 0) + (dTotal - dHit),
      hit: (prev?.hit ?? 0) + dHit,
      baseline: { hit, total },
    },
    delta: { hit: dHit, total: dTotal },
  }
}

/** Cumulative prefix-cache hit rate (0..1) from the pair accumulator; null until traffic accrues. */
export function pairRate(state: PairState | null): number | null {
  if (state === null || state.baseline === null) return null
  const total = state.uncached + state.hit
  return total > 0 ? state.hit / total : null
}

/**
 * Counter delta for one poll (pure): null when either side is unknown or the
 * counter regressed (restart — the caller re-anchors by storing the fresh
 * value as the new baseline). Non-negative otherwise (0 = idle).
 */
export function counterDelta(prev: number | null, now: number | null): number | null {
  if (prev === null || now === null) return null
  const d = now - prev
  return d < 0 ? null : d
}

// ---------------------------------------------------------------------------
// Family-engine spec stats (cumulative draft counters → window stats)
// ---------------------------------------------------------------------------

/** Speculative-draft counter anchor (cumulative counters; null = not observed). */
export type SpecAnchorState = { offered: number | null; accepted: number | null; pos1: number | null }

export type SpecStep = { spec: SpecStats | null; anchor: SpecAnchorState | null }

/**
 * One poll of the family engines' speculative-draft counters (pure):
 * window accept rate = Δaccepted/Δoffered; Basalt additionally reports
 * per-position offers — position-1 offers = verify steps, so accept length
 * ≈ 1 + Δaccepted/Δpos1 (the verified token itself + accepted drafts).
 * Strata has no step counter → length stays null. Regression (restart)
 * re-anchors with no delta; all counters absent → null/null.
 */
export function specStepFrom(
  prev: SpecAnchorState | null,
  offered: number | null,
  accepted: number | null,
  pos1: number | null,
): SpecStep {
  if (offered === null && accepted === null && pos1 === null) return { spec: null, anchor: null }
  const dOff = counterDelta(prev?.offered ?? null, offered)
  const dAcc = counterDelta(prev?.accepted ?? null, accepted)
  const dPos = counterDelta(prev?.pos1 ?? null, pos1)
  const anchor: SpecAnchorState = { offered, accepted, pos1 }
  const acceptRate = dOff !== null && dOff > 0 && dAcc !== null ? dAcc / dOff : null
  const acceptLength = dPos !== null && dPos > 0 && dAcc !== null ? 1 + dAcc / dPos : null
  if (acceptRate === null && acceptLength === null) return { spec: null, anchor }
  return { spec: { acceptLength, acceptRate }, anchor }
}

/**
 * Uncached-token estimate for a family-engine prefill window (pure):
 * Δtotal − Δhit of the prefix-cache counter pair, floored at 0; null when
 * the pair did not advance this tick.
 */
export function familyUncachedDelta(delta: PairDelta | null): { tokens: number | null; requests: number | null } | null {
  if (delta === null || delta.total <= 0) return null
  return { tokens: Math.max(0, Math.round(delta.total - delta.hit)), requests: null }
}

// ---------------------------------------------------------------------------
// NInfer window throughput (token-counter deltas)
// ---------------------------------------------------------------------------

/**
 * Anchor for the NInfer window-throughput pipeline: the cumulative token
 * counters (committed decode / computed prefill) plus the poll time. The
 * engine's own throughput gauges (/stats `throughput_tokens_per_second`)
 * are slow-moving smoothed averages that barely react to current activity,
 * so per-tick rates are derived from counter deltas instead.
 */
export type TokenRateAnchor = { decode: number; prefill: number; ts: number }

export type TokenRateStep = {
  /** decode tokens/s over the tick interval; null on anchor / regression / missing counters */
  decode: number | null
  /** prefill (computed) tokens/s over the tick interval; same null rules */
  prefill: number | null
  /** the new anchor (null when the counters were missing this poll) */
  anchor: TokenRateAnchor | null
}

/**
 * Advance the token-counter window by one poll (pure):
 * - counters missing this poll (e.g. /metrics down) → previous anchor
 *   carried through, no rates
 * - first observation → anchor, no rates
 * - counter regression (engine restart) → re-anchor, no rates
 * - otherwise rates = Δcounter / Δt (0 = idle tick, which is exact)
 */
export function tokenRatesSince(
  prev: TokenRateAnchor | null,
  decode: number | null,
  prefill: number | null,
  nowMs: number,
): TokenRateStep {
  if (decode === null || prefill === null) {
    return { decode: null, prefill: null, anchor: prev }
  }
  if (prev === null) {
    return { decode: null, prefill: null, anchor: { decode, prefill, ts: nowMs } }
  }
  if (decode < prev.decode || prefill < prev.prefill) {
    // counter regression (engine restart) → re-anchor, no window
    return { decode: null, prefill: null, anchor: { decode, prefill, ts: nowMs } }
  }
  const dtSec = (nowMs - prev.ts) / 1000
  if (dtSec <= 0) {
    return { decode: null, prefill: null, anchor: { decode, prefill, ts: nowMs } }
  }
  return {
    decode: (decode - prev.decode) / dtSec,
    prefill: (prefill - prev.prefill) / dtSec,
    anchor: { decode, prefill, ts: nowMs },
  }
}

// ---------------------------------------------------------------------------
// Prefill events (TTFT count deltas) + session attribution
// ---------------------------------------------------------------------------

/**
 * Poll-to-poll anchor state for prefill event detection. `ttftCount` is the
 * summed TTFT histogram count (all label series) of the engine's first-token
 * latency histogram — the engine-agnostic "prefills completed" signal. The
 * uncached sizes need no anchor of their own: the caller supplies the
 * window's values (SGLang: uncached_prompt_tokens_histogram Δsum/Δcount;
 * Strata/Basalt: Δprompt − Δcache-hit).
 */
export type PrefillEventState = {
  ttftCount: number | null
}

export type PrefillEventResult = {
  state: PrefillEventState
  /** new prefill event for this poll (TTFT count delta > 0); null otherwise */
  event: PrefillEvent | null
}

/**
 * Detect new prefill completions in one poll (pure):
 * - TTFT histogram count delta > 0 → a PrefillEvent with that many completed
 *   prefills, the caller-supplied uncached sizes (engine-specific source),
 *   and the same-tick `num_waiting_uncached_tokens` from /v1/loads (SGLang)
 * - first observation (or count regression = backend restart) → anchor
 *   state, no event
 * - ttft count absent this poll (transient parse miss) → previous state
 *   carried through, no event
 * - delta = 0 → no event, state refreshed from the fresh values
 */
export function prefillEventsSince(
  prev: PrefillEventState | null,
  ttftCount: number | null,
  uncached: { tokens: number | null; requests: number | null } | null,
  waitingUncached: number | null,
  nowMs: number,
): PrefillEventResult {
  const state = (): PrefillEventState => ({ ttftCount })
  if (prev === null || prev.ttftCount === null) {
    return { state: state(), event: null }
  }
  if (ttftCount === null) {
    return { state: prev, event: null }
  }
  const delta = ttftCount - prev.ttftCount
  if (delta <= 0) {
    // delta < 0: counter regression (restart) → re-anchor; delta = 0: idle
    return { state: state(), event: null }
  }
  return {
    state: state(),
    event: {
      ts: nowMs,
      completions: delta,
      uncachedTokens: uncached?.tokens ?? null,
      uncachedRequests: uncached?.requests ?? null,
      waitingUncached,
    },
  }
}

// ---------- DSH session call ledger ----------

/**
 * One DSH session model call (per turn/step) tracked for prefill
 * attribution. `closedAt === null` means still in flight.
 */
export type SessionCall = {
  key: string
  sessionId: string
  turn: number
  step: number
  provider: string | null
  model: string | null
  /** call start (step/start event, ms) */
  startedAt: number
  /** first token-delta chunk (DSH-side TTFT, ms; null = not arrived yet) */
  firstTokenAt: number | null
  /** call close (assistant/message, ms); null = in flight */
  closedAt: number | null
  /** input token count from the closing usage (null = unknown) */
  inputTokens: number | null
}

export type CallLedger = {
  calls: Map<string, SessionCall>
  /** sessionId -> latest session/title */
  titles: Map<string, string>
  /** sessionId -> latest request/context route (session-level fallback) */
  routes: Map<string, { provider: string; model: string }>
}

export function newCallLedger(): CallLedger {
  return { calls: new Map(), titles: new Map(), routes: new Map() }
}

function callKey(sessionId: string, turn: number, step: number): string {
  return `${sessionId}\u0000${turn}\u0000${step}`
}

/**
 * 内嵌压缩流（上游 `AssistantStreamRecord[]`）里首个 token 的时间。
 *
 * 现事件词表里没有 `assistant/chunk`（只有 `assistant/attempt` /
 * `assistant/message`）：直播增量走 cordis `agent/assistant-stream`，落盘形态是
 * `assistant/message` 携带的 `stream`。连续 delta 被打包成 runs（`text-chunks` /
 * `reasoning-chunks`：`time0` + 逐成员 `dt[]`），非 delta 类型保留为裸 `chunk`
 * 记录（`time` + `chunk`）。TTFT 因此从这条流读取。
 */
export function firstTokenTimeFromStream(stream: unknown): number | null {
  if (!Array.isArray(stream)) return null
  for (const record of stream) {
    if (typeof record !== 'object' || record === null) continue
    const r = record as Record<string, unknown>
    if (r['type'] === 'text-chunks' || r['type'] === 'reasoning-chunks') {
      const texts = r['texts']
      if (Array.isArray(texts) && texts.length > 0 && Number.isFinite(r['time0'])) return r['time0'] as number
      continue
    }
    if (r['type'] !== 'chunk' || !Number.isFinite(r['time'])) continue
    const chunk = r['chunk']
    if (typeof chunk !== 'object' || chunk === null) continue
    const type = (chunk as Record<string, unknown>)['type']
    if (type === 'text-delta' || type === 'reasoning-delta') return r['time'] as number
  }
  return null
}

/**
 * Feed one session event into the call ledger (bulk replay and live
 * increments share this path; unknown event types are ignored).
 * Recognized: session/title, request/context, step/start, assistant/chunk
 * (token-delta), assistant/message.
 */
export function ledgerApplyEvent(
  ledger: CallLedger,
  sessionId: string,
  event: { time: number; type: string; data: unknown },
): void {
  const data = (typeof event.data === 'object' && event.data !== null ? event.data : {}) as Record<string, unknown>
  switch (event.type) {
    case 'session/title': {
      const title = data['title']
      if (typeof title === 'string' && title.trim().length > 0) ledger.titles.set(sessionId, title.trim())
      break
    }
    case 'request/context': {
      const provider = data['provider']
      const model = data['model']
      if (typeof provider !== 'string' || provider === '' || typeof model !== 'string' || model === '') break
      ledger.routes.set(sessionId, { provider, model })
      for (const c of ledger.calls.values()) {
        if (c.sessionId === sessionId && c.closedAt === null && c.provider === null) {
          c.provider = provider
          c.model = model
        }
      }
      break
    }
    case 'step/start': {
      const turn = data['turn']
      const step = data['step']
      if (typeof turn !== 'number' || typeof step !== 'number' || !Number.isFinite(turn) || !Number.isFinite(step)) break
      const key = callKey(sessionId, turn, step)
      if (ledger.calls.has(key)) break
      const route = ledger.routes.get(sessionId)
      ledger.calls.set(key, {
        key,
        sessionId,
        turn,
        step,
        provider: route?.provider ?? null,
        model: route?.model ?? null,
        startedAt: event.time,
        firstTokenAt: null,
        closedAt: null,
        inputTokens: null,
      })
      break
    }
    case 'assistant/message': {
      const turn = data['turn']
      const step = data['step']
      if (typeof turn !== 'number' || typeof step !== 'number') break
      const call = ledger.calls.get(callKey(sessionId, turn, step))
      if (call === undefined || call.closedAt !== null) break
      call.closedAt = event.time
      // 首 token 时刻取自内嵌压缩流（词表里没有 assistant/chunk，见 firstTokenTimeFromStream）
      if (call.firstTokenAt === null) {
        const firstToken = firstTokenTimeFromStream(data['stream'])
        if (firstToken !== null) call.firstTokenAt = firstToken
      }
      const usage = data['usage']
      if (typeof usage === 'object' && usage !== null) {
        const inTok = (usage as Record<string, unknown>)['inputTokens']
        if (typeof inTok === 'number' && Number.isFinite(inTok) && inTok >= 0) call.inputTokens = inTok
      }
      const message = data['message']
      if (typeof message === 'object' && message !== null) {
        const source = (message as Record<string, unknown>)['source']
        if (typeof source === 'object' && source !== null) {
          const p = (source as Record<string, unknown>)['provider']
          const m = (source as Record<string, unknown>)['model']
          if (typeof p === 'string' && p !== '') call.provider = p
          if (typeof m === 'string' && m !== '') call.model = m
        }
      }
      break
    }
    default:
      break
  }
}

/** Close all still-open calls of one session at `ts` (bulk replay of a past session). */
export function ledgerFinalizeOpen(ledger: CallLedger, sessionId: string, ts: number): void {
  for (const c of ledger.calls.values()) {
    if (c.sessionId === sessionId && c.closedAt === null) c.closedAt = ts
  }
}

/**
 * Prune expired calls: closed older than `retainMs` (attribution of late
 * TTFT samples only needs a short grace) or in flight longer than
 * `openMaxMs` (a stuck/abandoned call is not a candidate forever).
 * Returns the number removed.
 */
export function ledgerPruneStale(ledger: CallLedger, nowMs: number, retainMs = 3_600_000, openMaxMs = 7_200_000): number {
  let removed = 0
  for (const [key, c] of ledger.calls) {
    const maxAge = c.closedAt !== null ? retainMs : openMaxMs
    if (nowMs - (c.closedAt ?? c.startedAt) > maxAge) {
      ledger.calls.delete(key)
      removed++
    }
  }
  return removed
}

// ---------- attribution ----------

export type AttributionOptions = {
  /**
   * Backward candidate window (ms): a call started earlier than
   * `event.ts - backWindowMs` cannot still be this prefill. Defaults to
   * 180000 — long cold prefills (large context, first call of the day)
   * can take minutes before their TTFT fires.
   */
  backWindowMs?: number
  /**
   * Forward candidate window (ms): a call started up to this far AFTER the
   * event is still a candidate (event-pipeline latency: the TTFT sample is
   * only visible on the next poll, up to one interval later). Default 3000.
   */
  forwardWindowMs?: number
  /**
   * Closed-call grace (ms): a call closed slightly before the event still
   * counts — a short call can close before the next poll sees its TTFT.
   * Default 5000.
   */
  closeGraceMs?: number
}

export type PrefillCandidate = {
  sessionId: string
  title: string | null
  provider: string | null
  model: string | null
  startedAt: number
  firstTokenAt: number | null
  closedAt: number | null
  inputTokens: number | null
}

export type PrefillAttribution = {
  event: PrefillEvent
  /** all candidate calls, oldest first */
  candidates: PrefillCandidate[]
  /** winning session (only when exactly one candidate) */
  session: { id: string; title: string | null } | null
  /** exact = single candidate; ambiguous = several; external = none (outside client) */
  confidence: 'exact' | 'ambiguous' | 'external'
}

/**
 * Attribute prefill events to DSH sessions. SGLang exposes no per-request
 * identity, so this is an approximate join: a candidate is a call with
 * `startedAt` in `[event.ts - backWindowMs, event.ts + forwardWindowMs]`
 * that was still in flight at the event time (or closed within
 * `closeGraceMs` afterwards). One candidate → exact, several → ambiguous,
 * none → external client (e.g. eval jobs hitting the backend directly).
 */
export function attributePrefills(
  events: PrefillEvent[],
  ledger: CallLedger,
  opts?: AttributionOptions,
): PrefillAttribution[] {
  const back = opts?.backWindowMs ?? 180_000
  const forward = opts?.forwardWindowMs ?? 3_000
  const grace = opts?.closeGraceMs ?? 5_000
  return events.map(event => {
    const cands: PrefillCandidate[] = []
    for (const c of ledger.calls.values()) {
      if (c.startedAt > event.ts + forward) continue
      if (c.startedAt < event.ts - back) continue
      if (c.closedAt !== null && c.closedAt < event.ts - grace) continue
      cands.push({
        sessionId: c.sessionId,
        title: ledger.titles.get(c.sessionId) ?? null,
        provider: c.provider,
        model: c.model,
        startedAt: c.startedAt,
        firstTokenAt: c.firstTokenAt,
        closedAt: c.closedAt,
        inputTokens: c.inputTokens,
      })
    }
    cands.sort((a, b) => a.startedAt - b.startedAt)
    if (cands.length === 1) {
      const c = cands[0]!
      return { event, candidates: cands, session: { id: c.sessionId, title: c.title }, confidence: 'exact' as const }
    }
    if (cands.length === 0) {
      return { event, candidates: cands, session: null, confidence: 'external' as const }
    }
    return { event, candidates: cands, session: null, confidence: 'ambiguous' as const }
  })
}

// ---------------------------------------------------------------------------
// Gauge extraction (cross-rank rules)
// ---------------------------------------------------------------------------

export type MetricGauges = {
  running: number | null
  queue: number | null
  retracted: number | null
  tokenUsage: number | null
  mambaUsage: number | null
  numUsedTokens: number | null
  maxTotalTokens: number | null
  /** evictable (radix-cached) KV slots in the pool (metrics-only) */
  kvEvictableTokens: number | null
  weightGb: number | null
  kvCacheGb: number | null
  cacheHitRate: number | null
  genThroughput: number | null
  specAcceptLength: number | null
  specAcceptRate: number | null
}

/**
 * Canonical-rank series: tp_rank / pp_rank / moe_ep_rank all '0' or absent.
 * In an TP deployment every rank reports the same scheduler state, so the
 * canonical rank is the value; the fallback (first series) keeps older or
 * unlabeled builds working.
 */
export function canonicalSeries(series: Series[]): Series | null {
  if (series.length === 0) return null
  const hit = series.find(s =>
    (s.labels.tp_rank === undefined || s.labels.tp_rank === '0')
    && (s.labels.pp_rank === undefined || s.labels.pp_rank === '0')
    && (s.labels.moe_ep_rank === undefined || s.labels.moe_ep_rank === '0'),
  )
  return hit ?? series[0]
}

function canonical(parsed: ParsedMetrics, name: string): number | null {
  const s = canonicalSeries(parsed.gauges[name] ?? [])
  return s === null ? null : s.value
}

/** Worst (max) reading across all rank series — for usage/rate gauges. */
function worst(parsed: ParsedMetrics, name: string): number | null {
  const series = parsed.gauges[name] ?? []
  if (series.length === 0) return null
  return Math.max(...series.map(s => s.value))
}

export function extractGauges(parsed: ParsedMetrics): MetricGauges {
  return {
    running: canonical(parsed, 'sglang:num_running_reqs'),
    queue: canonical(parsed, 'sglang:num_queue_reqs'),
    retracted: canonical(parsed, 'sglang:num_retracted_reqs'),
    tokenUsage: worst(parsed, 'sglang:token_usage'),
    mambaUsage: worst(parsed, 'sglang:mamba_usage'),
    numUsedTokens: canonical(parsed, 'sglang:num_used_tokens'),
    maxTotalTokens: canonical(parsed, 'sglang:max_total_num_tokens'),
    kvEvictableTokens: canonical(parsed, 'sglang:kv_evictable_tokens'),
    weightGb: canonical(parsed, 'sglang:weight_memory_usage_gb'),
    kvCacheGb: canonical(parsed, 'sglang:kv_cache_memory_usage_gb'),
    cacheHitRate: worst(parsed, 'sglang:cache_hit_rate'),
    genThroughput: worst(parsed, 'sglang:gen_throughput'),
    specAcceptLength: worst(parsed, 'sglang:spec_accept_length'),
    specAcceptRate: worst(parsed, 'sglang:spec_accept_rate'),
  }
}

// ---------------------------------------------------------------------------
// /v1/loads aggregation
// ---------------------------------------------------------------------------

export type LoadsAgg = {
  /** summed across dp-rank schedulers */
  running: number | null
  waiting: number | null
  retracted: number | null
  /** uncached prompt tokens in the waiting queue (raw, summed across ranks) */
  waitingUncachedTokens: number | null
  /**
   * engine-internal "prefill busy" accounting (summed across ranks): only
   * counts steps following another prefill step, so it undercounts
   * single-chunk prefills — informational, NOT the attribution source
   */
  totalPrefillUncachedTokens: number | null
  maxRunning: number | null
  numUsedTokens: number | null
  maxTotalTokens: number | null
  weightGb: number | null
  kvCacheGb: number | null
  graphGb: number | null
  /** worst (max) across ranks */
  tokenUsage: number | null
  cacheHitRate: number | null
  genThroughput: number | null
  /** averaged across ranks with the field present */
  specAcceptLength: number | null
  specAcceptRate: number | null
  version: string | null
  accelerator: string | null
}

type LoadsItem = Record<string, unknown>

function num(v: unknown): number | null {
  return typeof v === 'number' && Number.isFinite(v) ? v : null
}

function asObj(v: unknown): Record<string, unknown> | null {
  return typeof v === 'object' && v !== null && !Array.isArray(v) ? (v as Record<string, unknown>) : null
}

/**
 * Aggregate /v1/loads across dp ranks: request counters and memory pools
 * are independent per rank → summed; usage/hit rates → max; spec stats →
 * average. Returns null when the payload does not carry a loads array.
 */
export function aggregateLoads(json: unknown): LoadsAgg | null {
  const root = asObj(json)
  if (root === null || !Array.isArray(root.loads)) return null
  const items = root.loads as LoadsItem[]
  if (items.length === 0) return null
  const agg: LoadsAgg = {
    running: 0, waiting: 0, retracted: 0, waitingUncachedTokens: 0,
    totalPrefillUncachedTokens: 0, maxRunning: 0,
    numUsedTokens: 0, maxTotalTokens: 0, weightGb: 0, kvCacheGb: 0, graphGb: 0,
    tokenUsage: null, cacheHitRate: null, genThroughput: null,
    specAcceptLength: null, specAcceptRate: null,
    version: typeof root.version === 'string' ? root.version : null,
    accelerator: typeof root.accelerator === 'string' ? root.accelerator : null,
  }
  let running = 0, waiting = 0, retracted = 0, waitingUncached = 0, totalPrefillUncached = 0
  let maxRunning = 0
  let numUsed = 0, maxTotal = 0, weight = 0, kv = 0, graph = 0, throughput = 0
  const usages: number[] = []
  const hits: number[] = []
  const specLen: number[] = []
  const specRate: number[] = []
  for (const it of items) {
    running += num(it.num_running_reqs) ?? 0
    waiting += num(it.num_waiting_reqs) ?? 0
    retracted += num(asObj(it.queues)?.retracted) ?? 0
    waitingUncached += num(it.num_waiting_uncached_tokens) ?? 0
    totalPrefillUncached += num(it.total_prefill_uncached_tokens) ?? 0
    maxRunning += num(it.max_running_requests) ?? 0
    numUsed += num(it.num_used_tokens) ?? 0
    maxTotal += num(it.max_total_num_tokens) ?? 0
    throughput += num(it.gen_throughput) ?? 0
    const u = num(it.token_usage)
    if (u !== null) usages.push(u)
    const h = num(it.cache_hit_rate)
    if (h !== null) hits.push(h)
    weight += num(asObj(it.memory)?.weight_gb) ?? 0
    kv += num(asObj(it.memory)?.kv_cache_gb) ?? 0
    graph += num(asObj(it.memory)?.graph_gb) ?? 0
    const spec = asObj(it.speculative)
    if (spec !== null) {
      const l = num(spec.accept_length)
      const r = num(spec.accept_rate)
      if (l !== null) specLen.push(l)
      if (r !== null) specRate.push(r)
    }
  }
  const avg = (xs: number[]): number | null => xs.length === 0 ? null : xs.reduce((a, b) => a + b, 0) / xs.length
  const max = (xs: number[]): number | null => xs.length === 0 ? null : Math.max(...xs)
  agg.running = running
  agg.waiting = waiting
  agg.retracted = retracted
  agg.maxRunning = maxRunning
  agg.numUsedTokens = numUsed
  agg.maxTotalTokens = maxTotal
  agg.weightGb = weight
  agg.kvCacheGb = kv
  agg.graphGb = graph
  agg.tokenUsage = max(usages)
  agg.cacheHitRate = max(hits)
  agg.genThroughput = throughput
  agg.specAcceptLength = avg(specLen)
  agg.specAcceptRate = avg(specRate)
  agg.waitingUncachedTokens = waitingUncached
  agg.totalPrefillUncachedTokens = totalPrefillUncached
  return agg
}

// ---------------------------------------------------------------------------
// KV pool occupancy + eviction counter
// ---------------------------------------------------------------------------

/**
 * SGLang's `token_usage` counts RUNNING request tokens only; the radix-cached
 * (evictable) prefixes that still occupy the KV pool are a separate gauge
 * (`sglang:kv_evictable_tokens`). A pool can therefore be ~99% occupied while
 * the running-only usage shows 10-25% — the number that predicts eviction
 * pressure is (running + evictable) / capacity.
 *
 * Actual KV pool occupancy (0..1) from running + evictable tokens. Null when
 * any input is unknown (e.g. /metrics disabled → no evictable gauge).
 * Clamped at 1: under SGLang's accounting the two gauges can sum slightly
 * above the pool capacity.
 */
export function poolUsage(
  numUsedTokens: number | null,
  kvEvictableTokens: number | null,
  maxTotalTokens: number | null,
): number | null {
  if (numUsedTokens === null || kvEvictableTokens === null || maxTotalTokens === null) return null
  if (maxTotalTokens <= 0) return null
  return Math.min(1, (numUsedTokens + kvEvictableTokens) / maxTotalTokens)
}

/**
 * Usable KV headroom in tokens: maxTotal − running − evictable cache, floored
 * at 0 (the two gauges can overshoot the pool slightly under the engine's
 * accounting). This is the decision variable: while it is ~0, any new
 * uncached prefill forces LRU eviction of cached prefixes (watch
 * evictedTokensWindow for the actual churn); while it is large, incoming
 * requests of that size can be prefilled without touching the cache.
 */
export function kvFreeTokens(
  numUsedTokens: number | null,
  kvEvictableTokens: number | null,
  maxTotalTokens: number | null,
): number | null {
  if (numUsedTokens === null || kvEvictableTokens === null || maxTotalTokens === null) return null
  if (maxTotalTokens <= 0) return null
  return Math.max(0, maxTotalTokens - numUsedTokens - kvEvictableTokens)
}

/**
 * Anchor state for the `sglang:evicted_tokens_total` counter (all
 * cache_type label series summed). `total` is null until first observed.
 */
export type EvictionState = { total: number | null }

export type EvictionResult = {
  state: EvictionState
  /**
   * device KV slots evicted since the last poll; null on first observation,
   * on counter regression (backend restart), or when the counter is absent
   * this poll
   */
  evictedTokens: number | null
}

/**
 * Advance the eviction counter by one poll (pure): first observation
 * anchors (no delta); regression re-anchors; absent counter carries the
 * previous state through.
 */
export function evictionSince(prev: EvictionState | null, parsed: ParsedMetrics): EvictionResult {
  const series = parsed.gauges['sglang:evicted_tokens_total']
  const total = series !== undefined && series.length > 0
    ? series.reduce((a, s) => a + s.value, 0)
    : null
  if (prev === null || prev.total === null) {
    return { state: { total }, evictedTokens: null }
  }
  if (total === null) {
    return { state: prev, evictedTokens: null }
  }
  const delta = total - prev.total
  if (delta < 0) {
    // counter regression (backend restart) → re-anchor
    return { state: { total }, evictedTokens: null }
  }
  return { state: { total }, evictedTokens: delta }
}

// ---------------------------------------------------------------------------
// Health assessment
// ---------------------------------------------------------------------------

const HEALTH_LABELS: Record<HealthKind, string> = {
  ok: '正常',
  queued: '排队中',
  evicting: '缓存驱逐',
  memory: '显存压力',
  retract: '抢占中',
  offline: '离线',
}

function pct(x: number): string {
  return `${(x * 100).toFixed(0)}%`
}

/**
 * Health badge for one server sample. Severity order (first hit wins):
 * offline → retraction (KV 容量抢占，最严重) → memory pressure (running
 * ≥90%) → cache eviction (本 tick 有驱逐 = 池实质已满，缓存正在丢弃)
 * → queued (有请求等待调度) → ok.
 */
export function assessHealth(s: {
  status: 'online' | 'offline'
  error: string | null
  retractedReqs: number | null
  tokenUsage: number | null
  mambaUsage: number | null
  /** device KV slots evicted in the last tick (Δsglang:evicted_tokens_total) */
  evictedTokens: number | null
  /** actual pool occupancy (running + evictable) for the eviction detail */
  kvPoolUsage: number | null
  /** usable KV headroom in tokens (see kvFreeTokens) for the ok detail */
  kvFreeTokens: number | null
  waitingReqs: number | null
}): Health {
  if (s.status === 'offline') {
    return { kind: 'offline', label: HEALTH_LABELS.offline, detail: s.error ?? '无法连接后端' }
  }
  const retracted = s.retractedReqs ?? 0
  if (retracted > 0) {
    return {
      kind: 'retract',
      label: HEALTH_LABELS.retract,
      detail: `${retracted} 个请求被抢占（retract）——KV 容量不足触发抢占，吞吐受损`,
    }
  }
  const kv = s.tokenUsage
  const mamba = s.mambaUsage
  if ((kv !== null && kv >= 0.9) || (mamba !== null && mamba >= 0.9)) {
    return {
      kind: 'memory',
      label: HEALTH_LABELS.memory,
      detail: `KV 使用 ${kv !== null ? pct(kv) : '—'}${mamba !== null ? `，Mamba 状态 ${pct(mamba)}` : ''}（≥90% 容量压力）`,
    }
  }
  const evicted = s.evictedTokens
  const pool = s.kvPoolUsage !== null && s.kvPoolUsage !== undefined ? s.kvPoolUsage : null
  const free = s.kvFreeTokens !== null && s.kvFreeTokens !== undefined ? s.kvFreeTokens : null
  if (evicted !== null && evicted !== undefined && evicted > 0) {
    return {
      kind: 'evicting',
      label: HEALTH_LABELS.evicting,
      detail: `本 tick 内 KV 池驱逐 ${Math.round(evicted)} tok`
        + (free !== null ? `（可用 ${Math.round(free)}K）` : pool !== null ? `（池占用 ${pct(pool)}）` : '')
        + '——池实质已满，前缀缓存正在被丢弃，命中将受损',
    }
  }
  const waiting = s.waitingReqs ?? 0
  if (waiting > 0) {
    return {
      kind: 'queued',
      label: HEALTH_LABELS.queued,
      detail: `${waiting} 个请求排队等待调度（TTFT 将随队列加深而上升）`,
    }
  }
  const detail = kv !== null
    ? `无排队，KV 运行 ${pct(kv)}`
      + (free !== null
        ? `，可用 ${Math.round(free)}K`
        : pool !== null ? `，池占用 ${pct(pool)}` : '')
    : '无排队'
  return { kind: 'ok', label: HEALTH_LABELS.ok, detail }
}

// ---------------------------------------------------------------------------
// Phase inference (from request counters / engine state)
// ---------------------------------------------------------------------------

/**
 * Infer the SGLang engine operating phase from scheduler counters
 * (Strata/Basalt map their live.state instead — engines.phaseFromState).
 * Semantics:
 * - waitingUncachedTokens > 0 → 'prefill': uncached prompt tokens are
 *   awaiting prefill compute. This covers BOTH queued requests AND an
 *   in-flight chunked prefill — the latter is tracked by SGLang as
 *   `chunked_req` and shows up in neither num_running_reqs nor
 *   num_waiting_reqs, so without this signal a long chunked prefill
 *   (large cold prompt, `--chunked-prefill-size 2048`) looks 'idle'
 *   for its whole duration
 * - waiting requests > 0 → 'prefill' (queue holds prompts to prefill;
 *   e.g. fully-cached prompts whose uncached estimate is 0)
 * - running requests > 0 → 'decode'
 * - all zero → 'idle'
 *
 * NOTE: cache_hit_rate is NOT used here. It is the LAST logged batch's
 * ratio: 0.0 on every decode batch, and 0.0 on prefill batches with a
 * cold cache — a cold prefill (model switch / fresh server) is therefore
 * indistinguishable from decode via that gauge. The uncached-token count
 * is the exact signal.
 */
export function computePhase(
  waitingReqs: number | null,
  runningReqs: number | null,
  waitingUncachedTokens: number | null,
): EnginePhase {
  const uncached = waitingUncachedTokens ?? 0
  if (uncached > 0) return 'prefill'
  if ((waitingReqs ?? 0) > 0) return 'prefill'
  if ((runningReqs ?? 0) > 0) return 'decode'
  return 'idle'
}

// ---------------------------------------------------------------------------
// Sample assembly
// ---------------------------------------------------------------------------

/**
 * Merge one tick's observations into a ServerSample. Field priority:
 * /v1/loads (authoritative scheduler state) → /metrics gauges (fallback /
 * supplement, e.g. mamba_usage only exists in metrics) → null.
 * SGLang-specific; the Strata/Basalt family assembles via buildFamilySample.
 */
export function buildServerSample(args: {
  baseUrl: string
  now: number
  loads: LoadsAgg | null
  gauges: MetricGauges | null
  latency: LatencyStats
  error: string | null
  model: string | null
  /** cumulative prefix-cache hit rate (see prefillHitRate) */
  cacheHitRateCum?: number | null
  /** prefill event detected this tick (see prefillEventsSince) */
  prefillEvent?: PrefillEvent | null
  /** device KV slots evicted in this tick (see evictionSince) */
  evictedTokensWindow?: number | null
}): ServerSample {
  const { loads, gauges } = args
  const pick = <T>(a: T | null, b: T | null): T | null => (a !== null && a !== undefined ? a : b)
  const running = pick(loads?.running ?? null, gauges?.running ?? null)
  const waiting = pick(loads?.waiting ?? null, gauges?.queue ?? null)
  const retracted = pick(loads?.retracted ?? null, gauges?.retracted ?? null)
  const numUsed = pick(loads?.numUsedTokens ?? null, gauges?.numUsedTokens ?? null)
  const maxTotal = pick(loads?.maxTotalTokens ?? null, gauges?.maxTotalTokens ?? null)
  const kvEvictable = gauges?.kvEvictableTokens ?? null
  const pool = poolUsage(numUsed, kvEvictable, maxTotal)
  const free = kvFreeTokens(numUsed, kvEvictable, maxTotal)
  const spec: SpecStats = {
    acceptLength: pick(loads?.specAcceptLength ?? null, gauges?.specAcceptLength ?? null),
    acceptRate: pick(loads?.specAcceptRate ?? null, gauges?.specAcceptRate ?? null),
  }
  const sample: ServerSample = {
    ts: args.now,
    baseUrl: args.baseUrl,
    engine: 'sglang',
    status: loads !== null || gauges !== null ? 'online' : 'offline',
    error: args.error,
    model: args.model,
    runningReqs: running,
    waitingReqs: waiting,
    waitingUncachedTokens: loads?.waitingUncachedTokens ?? null,
    retractedReqs: retracted,
    maxRunningRequests: loads?.maxRunning ?? null,
    tokenUsage: pick(loads?.tokenUsage ?? null, gauges?.tokenUsage ?? null),
    mambaUsage: gauges?.mambaUsage ?? null,
    numUsedTokens: numUsed,
    maxTotalTokens: maxTotal,
    kvEvictableTokens: kvEvictable,
    kvPoolUsage: pool,
    kvFreeTokens: free,
    evictedTokensWindow: args.evictedTokensWindow ?? null,
    weightGb: pick(loads?.weightGb ?? null, gauges?.weightGb ?? null),
    kvCacheGb: pick(loads?.kvCacheGb ?? null, gauges?.kvCacheGb ?? null),
    graphGb: loads?.graphGb ?? null,
    cacheHitRate: pick(loads?.cacheHitRate ?? null, gauges?.cacheHitRate ?? null),
    cacheHitRateCum: args.cacheHitRateCum ?? null,
    prefillEvent: args.prefillEvent ?? null,
    genThroughput: pick(loads?.genThroughput ?? null, gauges?.genThroughput ?? null),
    prefillThroughput: null, // SGLang 无 prefill 吞吐 gauge（Strata/Basalt 才有）
    spec: spec.acceptLength === null && spec.acceptRate === null ? null : spec,
    latency: args.latency,
    health: assessHealth({
      status: loads !== null || gauges !== null ? 'online' : 'offline',
      error: args.error,
      retractedReqs: retracted,
      tokenUsage: pick(loads?.tokenUsage ?? null, gauges?.tokenUsage ?? null),
      mambaUsage: gauges?.mambaUsage ?? null,
      evictedTokens: args.evictedTokensWindow ?? null,
      kvPoolUsage: pool,
      kvFreeTokens: free,
      waitingReqs: waiting,
    }),
    phase: computePhase(waiting, running, loads?.waitingUncachedTokens ?? null),
  }
  return sample
}

/**
 * Merge one Strata/Basalt-family tick into a ServerSample. The engine's live
 * shape (engines.FamilyLive) maps onto the normalized fields; engine-absent
 * fields (KV token pool, retraction, mamba, last-batch hit rate) stay null
 * and the bar/tool degrade to — for them.
 */
/**
 * Merge one NInfer tick into a ServerSample. The live shape (engines.NinferLive,
 * from /stats or the degraded /metrics tier) plus the /metrics counters drive
 * the normalized fields. NInfer-specific mappings (all documented in the README):
 * - retractedReqs = `ninfer:parked_requests` — requests suspended because
 *   their device-KV lease could not grow (the closest analog to SGLang
 *   retraction: same "KV capacity stall" health semantics)
 * - numUsedTokens / maxTotalTokens = device KV occupancy / capacity; the
 *   occupancy INCLUDES retained cache images (no running-only split exists),
 *   so kvPoolUsage is plain pool occupancy and kvFreeTokens is the headroom
 *   before LRU eviction / parking — tokenUsage stays null (no
 *   memory-pressure badge: a full-but-cached pool is NInfer's normal state)
 * - genThroughput / prefillThroughput = window counter deltas, activity-gated
 *   by the caller (see sampler.sampleNinfer)
 * - no latency histograms → latency stays empty; no TTFT-count source → no
 *   prefill events (prefillEvent always null)
 */
export function buildNinferSample(args: {
  baseUrl: string
  now: number
  live: {
    phase: EnginePhase
    running: number | null
    waiting: number | null
    maxRunning: number | null
    numUsedTokens: number | null
    maxTotalTokens: number | null
  } | null
  error: string | null
  model: string | null
  /** cumulative prefix-cache hit rate (see pairRate) */
  cacheHitRateCum: number | null
  /** speculative stats from draft-counter window deltas */
  spec: SpecStats | null
  /** ninfer:parked_requests — KV-lease suspensions (the retract analog) */
  parked: number | null
  /** window counter-delta rates, activity-gated by the caller (tokens/s) */
  genThroughput: number | null
  prefillThroughput: number | null
}): ServerSample {
  const { live } = args
  const online = live !== null
  // NInfer's occupancy is the whole pool (live + retained cache): the
  // evictable term is folded in, so the shared pool helpers take 0 for it.
  const pool = poolUsage(live?.numUsedTokens ?? null, 0, live?.maxTotalTokens ?? null)
  const free = kvFreeTokens(live?.numUsedTokens ?? null, 0, live?.maxTotalTokens ?? null)
  return {
    ts: args.now,
    baseUrl: args.baseUrl,
    engine: 'ninfer',
    status: online ? 'online' : 'offline',
    error: args.error,
    model: args.model,
    runningReqs: live?.running ?? null,
    waitingReqs: live?.waiting ?? null,
    waitingUncachedTokens: null,
    retractedReqs: args.parked,
    maxRunningRequests: live?.maxRunning ?? null,
    tokenUsage: null,
    mambaUsage: null,
    numUsedTokens: live?.numUsedTokens ?? null,
    maxTotalTokens: live?.maxTotalTokens ?? null,
    kvEvictableTokens: null,
    kvPoolUsage: pool,
    kvFreeTokens: free,
    evictedTokensWindow: null,
    weightGb: null,
    kvCacheGb: null,
    graphGb: null,
    cacheHitRate: null,
    cacheHitRateCum: args.cacheHitRateCum,
    prefillEvent: null,
    genThroughput: args.genThroughput,
    prefillThroughput: args.prefillThroughput,
    spec: args.spec,
    latency: { ttftMs: null, itlMs: null, e2eMs: null, queueMs: null, samples: 0 },
    health: assessHealth({
      status: online ? 'online' : 'offline',
      error: args.error,
      retractedReqs: args.parked,
      tokenUsage: null, // no running-only gauge → no memory-pressure badge
      mambaUsage: null,
      evictedTokens: null, // no device-eviction counter on NInfer
      kvPoolUsage: pool,
      kvFreeTokens: free,
      waitingReqs: live?.waiting ?? null,
    }),
    phase: live?.phase ?? 'idle',
  }
}

export function buildFamilySample(args: {
  baseUrl: string
  engine: 'strata' | 'basalt'
  now: number
  live: {
    phase: EnginePhase
    running: number | null
    waiting: number | null
    tokS: number | null
    prefillTokS: number | null
    weightGb: number | null
    kvCacheGb: number | null
  }
  latency: LatencyStats
  error: string | null
  model: string | null
  /** cumulative prefix-cache hit rate (see pairRate) */
  cacheHitRateCum: number | null
  /** prefill event detected this tick (see prefillEventsSince) */
  prefillEvent: PrefillEvent | null
  /** speculative stats from draft-counter window deltas */
  spec: SpecStats | null
}): ServerSample {
  const { live } = args
  return {
    ts: args.now,
    baseUrl: args.baseUrl,
    engine: args.engine,
    status: 'online',
    error: args.error,
    model: args.model,
    runningReqs: live.running,
    waitingReqs: live.waiting,
    waitingUncachedTokens: null,
    retractedReqs: null,
    maxRunningRequests: null,
    tokenUsage: null,
    mambaUsage: null,
    numUsedTokens: null,
    maxTotalTokens: null,
    kvEvictableTokens: null,
    kvPoolUsage: null,
    kvFreeTokens: null,
    evictedTokensWindow: null,
    weightGb: live.weightGb,
    kvCacheGb: live.kvCacheGb,
    graphGb: null,
    cacheHitRate: null,
    cacheHitRateCum: args.cacheHitRateCum,
    prefillEvent: args.prefillEvent,
    genThroughput: live.tokS,
    prefillThroughput: live.prefillTokS,
    spec: args.spec,
    latency: args.latency,
    health: assessHealth({
      status: 'online',
      error: args.error,
      retractedReqs: null,
      tokenUsage: null,
      mambaUsage: null,
      evictedTokens: null,
      kvPoolUsage: null,
      kvFreeTokens: null,
      waitingReqs: live.waiting,
    }),
    phase: live.phase,
  }
}

/**
 * Offline sample for a candidate that could not be sampled: unknown engine
 * (no signature), a foreign engine answering on a known port, or a fetch
 * failure. Keeps the last known engine label when there is one.
 */
export function buildOfflineSample(args: {
  baseUrl: string
  engine: EngineKind
  now: number
  error: string
  model: string | null
}): ServerSample {
  return {
    ts: args.now,
    baseUrl: args.baseUrl,
    engine: args.engine,
    status: 'offline',
    error: args.error,
    model: args.model,
    runningReqs: null,
    waitingReqs: null,
    waitingUncachedTokens: null,
    retractedReqs: null,
    maxRunningRequests: null,
    tokenUsage: null,
    mambaUsage: null,
    numUsedTokens: null,
    maxTotalTokens: null,
    kvEvictableTokens: null,
    kvPoolUsage: null,
    kvFreeTokens: null,
    evictedTokensWindow: null,
    weightGb: null,
    kvCacheGb: null,
    graphGb: null,
    cacheHitRate: null,
    cacheHitRateCum: null,
    prefillEvent: null,
    genThroughput: null,
    prefillThroughput: null,
    spec: null,
    latency: { ttftMs: null, itlMs: null, e2eMs: null, queueMs: null, samples: 0 },
    health: assessHealth({
      status: 'offline',
      error: args.error,
      retractedReqs: null,
      tokenUsage: null,
      mambaUsage: null,
      evictedTokens: null,
      kvPoolUsage: null,
      kvFreeTokens: null,
      waitingReqs: null,
    }),
    phase: 'idle',
  }
}

// ---------------------------------------------------------------------------
// Window stats
// ---------------------------------------------------------------------------

function avgOf(xs: Array<number | null>): number | null {
  const present = xs.filter((x): x is number => x !== null)
  if (present.length === 0) return null
  return present.reduce((a, b) => a + b, 0) / present.length
}

function maxOf(xs: Array<number | null>): number | null {
  const present = xs.filter((x): x is number => x !== null)
  if (present.length === 0) return null
  return Math.max(...present)
}

function minOf(xs: Array<number | null>): number | null {
  const present = xs.filter((x): x is number => x !== null)
  if (present.length === 0) return null
  return Math.min(...present)
}

/**
 * Aggregate the last `window` samples of one backend. All averages ignore
 * nulls; latencySamples counts samples that carried latency data.
 */
export function windowStats(samples: ServerSample[], window: number): WindowStats {
  const slice = samples.slice(-Math.max(1, Math.min(window, samples.length)))
  return {
    window,
    samples: slice.length,
    avgRunning: avgOf(slice.map(s => s.runningReqs)),
    maxRunning: maxOf(slice.map(s => s.runningReqs)),
    avgWaiting: avgOf(slice.map(s => s.waitingReqs)),
    maxWaiting: maxOf(slice.map(s => s.waitingReqs)),
    avgTokenUsage: avgOf(slice.map(s => s.tokenUsage)),
    maxTokenUsage: maxOf(slice.map(s => s.tokenUsage)),
    avgPoolUsage: avgOf(slice.map(s => s.kvPoolUsage)),
    maxPoolUsage: maxOf(slice.map(s => s.kvPoolUsage)),
    minFreeTokens: minOf(slice.map(s => s.kvFreeTokens)),
    evictedTokensTotal: slice.some(s => s.evictedTokensWindow !== null)
      ? slice.reduce((a, s) => a + (s.evictedTokensWindow ?? 0), 0)
      : null,
    avgMambaUsage: avgOf(slice.map(s => s.mambaUsage)),
    avgCacheHitRate: avgOf(slice.map(s => s.cacheHitRate)),
    avgGenThroughput: avgOf(slice.map(s => s.genThroughput)),
    avgSpecAcceptLength: avgOf(slice.map(s => s.spec?.acceptLength ?? null)),
    avgTtftMs: avgOf(slice.map(s => s.latency.ttftMs)),
    avgE2eMs: avgOf(slice.map(s => s.latency.e2eMs)),
    avgItlMs: avgOf(slice.map(s => s.latency.itlMs)),
    latencySamples: slice.filter(s => s.latency.ttftMs !== null || s.latency.e2eMs !== null).length,
  }
}
