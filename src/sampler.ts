/**
 * SglangSampler: the heart of dsh-sglang-monitor-xg.
 *
 * Every tick (default 2s) each configured backend is polled in parallel:
 *
 * - `GET {base}/v1/loads`   — scheduler state (running/waiting/retracted,
 *   token usage, cache hit rate, throughput, memory pools, spec stats,
 *   waiting uncached tokens, cumulative prefill uncached counter)
 * - `GET {base}/metrics`    — Prometheus text (sglang: gauges + latency
 *   histograms; TTFT/ITL/E2E/queue means come from _sum/_count deltas, the
 *   evictable-KV gauge feeds pool occupancy, and the evicted_tokens counter
 *   delta flags active cache eviction)
 *
 * A tick also detects prefill events: the TTFT histogram count delta marks
 * how many prefills completed, and the uncached_prompt_tokens histogram
 * Δsum says how much prompt had to be recomputed (see
 * logic.prefillEventsSince). The detected event rides on the sample
 * (prefillEvent) for the ledger and the host-side session attribution
 * (prefill-trace.ts).
 *
 * A backend is online when at least one of the two endpoints answers; both
 * failing marks it offline (with the fetch error). The static profile
 * (/get_model_info + /get_server_info) is refetched on (re)connect only —
 * it is low-churn data, and the offline→online transition is exactly when
 * it can have changed (server restarted with new flags).
 *
 * Ticks are asynchronous (two HTTP fetches); a per-sampler tickId guards
 * against out-of-order completion — an expired tick is dropped so the ring
 * buffer only ever moves forward.
 *
 * @module dsh-sglang-monitor-xg/sampler
 */

import type { EvictionState, HistBaseline, PrefillEventState, PrefillHitState } from './logic.ts'
import { aggregateLoads, buildServerSample, evictionSince, extractGauges, histogramWindows, latencyFromWindows, parsePrometheus, prefillEventsSince, prefillHitCumulative, prefillHitRate } from './logic.ts'
import type { LatencyStats, SamplePoint, ServerSample, SglangProfile } from './types.ts'

export interface SamplerOptions {
  intervalMs: number
  historySize: number
  timeoutMs: number
  onPoint?: (point: SamplePoint) => void
}

type FetchResult<T> = { ok: true; data: T } | { ok: false; error: string }

/** Per-backend observation state (not part of the wire types). */
type ServerState = {
  baseUrl: string
  /** true once this backend has answered at least one poll */
  online: boolean
  /** last histogram baseline for latency deltas (null until first /metrics) */
  baseline: HistBaseline | null
  /** cumulative prefill hit-rate accumulator (null until first /metrics) */
  prefill: PrefillHitState | null
  /** prefill-event anchor state (TTFT count + bucket/counter baselines) */
  prefillEvents: PrefillEventState | null
  /** eviction counter anchor (Δsglang:evicted_tokens_total) */
  eviction: EvictionState | null
  profile: SglangProfile
  model: string | null
  lastError: string | null
}

function emptyProfile(baseUrl: string): SglangProfile {
  return {
    baseUrl,
    fetchedAt: null,
    version: null,
    accelerator: null,
    modelPath: null,
    servedModelName: null,
    status: null,
    contextLength: null,
    kvCacheDtype: null,
    attentionBackend: null,
    speculativeAlgorithm: null,
    maxRunningRequests: null,
    memFractionStatic: null,
    chunkedPrefillSize: null,
  }
}

export class SglangSampler {
  private readonly states: ServerState[]
  private readonly options: SamplerOptions
  private readonly history: SamplePoint[] = []
  private timer: NodeJS.Timeout | null = null
  private tickId = 0
  private disposed = false

  constructor(serverUrls: string[], options: SamplerOptions) {
    this.options = options
    this.states = serverUrls.map(baseUrl => ({
      baseUrl: baseUrl.replace(/\/+$/, ''),
      online: false,
      baseline: null,
      prefill: null,
      prefillEvents: null,
      eviction: null,
      profile: emptyProfile(baseUrl),
      model: null,
      lastError: null,
    }))
  }

  /** Start the poll loop; call dispose() on plugin fiber teardown. */
  start(): void {
    const tick = (): void => {
      if (this.disposed) return
      const id = ++this.tickId
      void this.runTick(id)
    }
    this.timer = setInterval(tick, this.options.intervalMs)
    tick() // immediate first sample
  }

  dispose(): void {
    this.disposed = true
    if (this.timer !== null) clearInterval(this.timer)
    this.timer = null
  }

  latest(): SamplePoint | null {
    return this.history.at(-1) ?? null
  }

  historySlice(window: number): SamplePoint[] {
    return this.history.slice(-Math.max(1, Math.min(window, this.options.historySize)))
  }

  /** Per-backend latest sample, most recent first (server order preserved). */
  latestServers(): ServerSample[] {
    const now = this.latest()
    return now === null ? [] : now.servers
  }

  profiles(): SglangProfile[] {
    return this.states.map(s => s.profile)
  }

  /** Last `window` samples of one backend (index into states order). */
  serverHistory(baseUrl: string, window: number): ServerSample[] {
    return this.historySlice(window).map(p => p.servers.find(s => s.baseUrl === baseUrl)).filter((s): s is ServerSample => s !== undefined)
  }

  // ------------------------------------------------------------------
  // internals
  // ------------------------------------------------------------------

  private async runTick(id: number): Promise<void> {
    const now = Date.now()
    const results = await Promise.all(this.states.map(s => this.sampleServer(s)))
    if (id !== this.tickId) return // a newer tick superseded this one
    const point: SamplePoint = { ts: now, servers: results }
    this.push(point)
  }

  private async sampleServer(state: ServerState): Promise<ServerSample> {
    const [loadsRes, metricsRes] = await Promise.all([
      this.fetchJson(`${state.baseUrl}/v1/loads`),
      this.fetchText(`${state.baseUrl}/metrics`),
    ])
    const loads = loadsRes.ok ? aggregateLoads(loadsRes.data) : null
    let gauges = null
    let latency: LatencyStats = { ttftMs: null, itlMs: null, e2eMs: null, queueMs: null, samples: 0 }
    let prefillEvent = null
    let evictedWindow = null
    if (metricsRes.ok) {
      const parsed = parsePrometheus(metricsRes.data)
      gauges = extractGauges(parsed)
      const { windows, baseline } = histogramWindows(state.baseline, parsed)
      state.baseline = baseline
      latency = latencyFromWindows(windows)
      state.prefill = prefillHitCumulative(state.prefill, parsed)
      const detected = prefillEventsSince(
        state.prefillEvents,
        parsed,
        windows['sglang:uncached_prompt_tokens_histogram'] ?? null,
        loads?.waitingUncachedTokens ?? null,
        Date.now(),
      )
      state.prefillEvents = detected.state
      prefillEvent = detected.event
      const ev = evictionSince(state.eviction, parsed)
      state.eviction = ev.state
      evictedWindow = ev.evictedTokens
    }
    const online = loads !== null || gauges !== null
    if (online && !state.online) {
      // offline → online (startup or backend (re)start): refresh the
      // static profile so stale config is not displayed.
      void this.refreshProfile(state)
    }
    const error = !online
      ? [loadsRes.ok ? null : loadsRes.error, metricsRes.ok ? null : metricsRes.error].filter(e => e !== null).join('；') ?? '无法连接后端'
      : null
    if (!online) state.lastError = error
    const sample = buildServerSample({
      baseUrl: state.baseUrl,
      now: Date.now(),
      loads,
      gauges,
      latency,
      error,
      model: state.model,
      cacheHitRateCum: prefillHitRate(state.prefill),
      prefillEvent,
      evictedTokensWindow: evictedWindow,
    })
    if (loads !== null) {
      if (loads.accelerator !== null && state.profile.accelerator === null) state.profile.accelerator = loads.accelerator
      if (loads.version !== null && state.profile.version === null) state.profile.version = loads.version
    }
    state.online = online
    return sample
  }

  /**
   * Refresh the static profile from /get_model_info + /get_server_info.
   * Failure keeps the last profile (and logs) — it must never affect the
   * online/offline state of the sampler.
   */
  private async refreshProfile(state: ServerState): Promise<void> {
    const [modelRes, serverRes] = await Promise.all([
      this.fetchJson(`${state.baseUrl}/get_model_info`),
      this.fetchJson(`${state.baseUrl}/get_server_info`),
    ])
    if (!modelRes.ok || !serverRes.ok) {
      console.warn(`[dsh-sglang-monitor-xg] profile fetch failed for ${state.baseUrl}: ${modelRes.ok ? '' : (modelRes as { error: string }).error} ${serverRes.ok ? '' : (serverRes as { error: string }).error}`.trim())
      return
    }
    const mi = modelRes.data as Record<string, unknown>
    const si = serverRes.data as Record<string, unknown>
    const str = (v: unknown): string | null => (typeof v === 'string' ? v : null)
    const nn = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null)
    state.profile = {
      baseUrl: state.baseUrl,
      fetchedAt: Date.now(),
      version: str(si.version),
      accelerator: state.profile.accelerator,
      modelPath: str(mi.model_path),
      servedModelName: str(mi.served_model_name) ?? str(si.served_model_name),
      status: str(si.status),
      contextLength: nn(si.context_length),
      kvCacheDtype: str(si.kv_cache_dtype),
      attentionBackend: str(si.attention_backend),
      speculativeAlgorithm: str(si.speculative_algorithm),
      maxRunningRequests: nn(si.max_running_requests),
      memFractionStatic: nn(si.mem_fraction_static),
      chunkedPrefillSize: nn(si.chunked_prefill_size),
    }
    state.model = state.profile.servedModelName
    console.log(`[dsh-sglang-monitor-xg] profile: ${state.baseUrl} → ${state.profile.version ?? '?'} / ${state.profile.servedModelName ?? '?'} (spec=${state.profile.speculativeAlgorithm ?? 'none'})`)
  }

  private push(point: SamplePoint): void {
    this.history.push(point)
    if (this.history.length > this.options.historySize) {
      this.history.splice(0, this.history.length - this.options.historySize)
    }
    try {
      this.options.onPoint?.(point)
    } catch { /* observers must never take the sampler down */ }
  }

  private async fetchJson(url: string): Promise<FetchResult<unknown>> {
    try {
      const res = await fetch(url, { signal: AbortSignal.timeout(this.options.timeoutMs) })
      if (!res.ok) return { ok: false, error: `HTTP ${res.status}` }
      return { ok: true, data: await res.json() }
    } catch (error) {
      return { ok: false, error: describeFetchError(error) }
    }
  }

  private async fetchText(url: string): Promise<FetchResult<string>> {
    try {
      const res = await fetch(url, { signal: AbortSignal.timeout(this.options.timeoutMs) })
      if (!res.ok) return { ok: false, error: `HTTP ${res.status}` }
      return { ok: true, data: await res.text() }
    } catch (error) {
      return { ok: false, error: describeFetchError(error) }
    }
  }
}

function describeFetchError(error: unknown): string {
  if (error instanceof Error) {
    if (error.name === 'TimeoutError' || error.name === 'AbortError') return 'timeout'
    const cause = (error as { cause?: { code?: string } }).cause
    if (cause?.code === 'ECONNREFUSED') return '连接拒绝（后端未启动？）'
    if (cause?.code === 'ENETUNREACH' || cause?.code === 'EHOSTUNREACH') return '网络不可达'
    return error.message.slice(0, 120)
  }
  return String(error).slice(0, 120)
}
