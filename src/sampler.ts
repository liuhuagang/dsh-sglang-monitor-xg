/**
 * EngineSampler: the heart of dsh-engine-monitor-xg.
 *
 * Every tick (default 2s) each configured backend candidate is polled in
 * parallel and sampled by its engine adapter (engines.ts):
 *
 * - **sglang**: `GET {base}/v1/loads` (scheduler state: running/waiting/
 *   retracted, token usage, cache hit, throughput, memory pools, spec
 *   stats, waiting uncached tokens) + `GET {base}/metrics` (Prometheus
 *   text: sglang:* gauges + latency histograms + evictable-KV gauge +
 *   eviction counter).
 * - **strata / basalt**: `GET {base}/metrics` with `Accept: text/plain`
 *   (Prometheus text: vllm: and strata: or basalt_ names, incl. the latency
 *   histograms the window pipeline needs). A JSON /metrics fallback covers
 *   engines that ignore the Accept header (degraded: no latency window /
 *   prefill events).
 * - **ninfer**: `GET {base}/stats` (JSON live shape: requests breakdown,
 *   capacity, KV pool occupancy) + `GET {base}/metrics` (Prometheus text
 *   `llamacpp:*` + `ninfer:*`: speculative-draft / cache / token counters +
 *   the parked gauge). Per-tick throughput comes from token-counter deltas
 *   (the engine's own throughput gauges are slow-moving smoothed averages);
 *   no latency histograms exist → no latency window / prefill events.
 *
 * Engine identification: a candidate whose engine is not yet known is
 * probed via /health (`service` field) → /v1/loads (`loads` array) →
 * /v1/models (`owned_by: "ninfer"`) → /metrics text sniffing. The local
 * engines are time-shared on one card
 * (切换 = 停旧起新, exactly one runs at a time), so the online candidate
 * IS the in-use backend — monitoring follows it automatically when the
 * user switches lines, with no config change. A backend that answers with
 * a foreign signature (engine swapped on the same port) is marked unknown
 * and re-identified on the next tick.
 *
 * A tick also detects prefill events: the TTFT histogram count delta marks
 * how many prefills completed (all engines), and the uncached size comes
 * from the engine-specific source (SGLang: uncached_prompt_tokens
 * histogram Δsum; Strata/Basalt: Δprompt − Δcache-hit over the window).
 *
 * The static profile is refetched on (re)connect only — it is low-churn
 * data, and the offline→online transition is exactly when it can have
 * changed (server restarted with new flags / another engine).
 *
 * Ticks are asynchronous; a per-sampler tickId guards against out-of-order
 * completion — an expired tick is dropped so the ring buffer only ever
 * moves forward.
 *
 * @module dsh-engine-monitor-xg/sampler
 */

import {
  ENGINE_LABELS,
  extractBasaltText,
  extractNinferMetrics,
  extractStrataText,
  identifyFromHealth,
  identifyFromLoads,
  identifyFromMetricsText,
  identifyFromModels,
  latencyNamesFor,
  ninferLiveFromMetrics,
  parseFamilyJson,
  parseNinferStats,
  SGLANG_LATENCY,
  type FamilyLive,
} from './engines.ts'
import type {
  EvictionState,
  HistBaseline,
  PairState,
  ParsedMetrics,
  PrefillEventState,
  PrefillHitState,
  SpecAnchorState,
  TokenRateAnchor,
} from './logic.ts'
import {
  aggregateLoads,
  buildFamilySample,
  buildNinferSample,
  buildOfflineSample,
  buildServerSample,
  evictionSince,
  extractGauges,
  familyUncachedDelta,
  histogramWindows,
  latencyFromWindows,
  pairRate,
  pairStep,
  parsePrometheus,
  prefillEventsSince,
  prefillHitCumulative,
  prefillHitRate,
  specStepFrom,
  tokenRatesSince,
} from './logic.ts'
import type {
  EngineKind,
  EngineProfile,
  LatencyStats,
  PrefillEvent,
  SamplePoint,
  ServerSample,
  SpecStats,
} from './types.ts'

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
  /** identified engine kind ('unknown' until the first successful probe) */
  engine: EngineKind
  /** true once this backend has answered at least one poll */
  online: boolean
  // --- sglang anchors ---
  /** last histogram baseline for latency deltas (null until first /metrics) */
  baseline: HistBaseline | null
  /** cumulative prefill hit-rate accumulator (null until first /metrics) */
  prefill: PrefillHitState | null
  /** prefill-event anchor state (TTFT count) */
  prefillEvents: PrefillEventState | null
  /** eviction counter anchor (Δsglang:evicted_tokens_total) */
  eviction: EvictionState | null
  // --- family (strata/basalt) anchors ---
  /** cumulative prefix-cache (hit, total) pair accumulator */
  pair: PairState | null
  /** speculative-draft counter anchor */
  specAnchor: SpecAnchorState | null
  // --- ninfer anchors ---
  /** window-throughput anchor (cumulative token counters + poll time) */
  rateAnchor: TokenRateAnchor | null
  profile: EngineProfile
  model: string | null
  lastError: string | null
}

function emptyProfile(baseUrl: string): EngineProfile {
  return {
    baseUrl,
    engine: 'unknown',
    fetchedAt: null,
    version: null,
    servedModelName: null,
    contextLength: null,
    status: null,
    extra: {},
  }
}

function emptyLatency(): LatencyStats {
  return { ttftMs: null, itlMs: null, e2eMs: null, queueMs: null, samples: 0 }
}

export class EngineSampler {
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
      engine: 'unknown' as EngineKind,
      online: false,
      baseline: null,
      prefill: null,
      prefillEvents: null,
      eviction: null,
      pair: null,
      specAnchor: null,
      rateAnchor: null,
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

  profiles(): EngineProfile[] {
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
    if (state.engine === 'unknown') {
      const probe = await this.identify(state)
      if (probe.kind === null) {
        return buildOfflineSample({
          baseUrl: state.baseUrl,
          engine: 'unknown',
          now: Date.now(),
          error: probe.error,
          model: state.model,
        })
      }
      state.engine = probe.kind
      state.profile.engine = probe.kind
      console.log(`[dsh-engine-monitor-xg] identified ${state.baseUrl} → ${ENGINE_LABELS[probe.kind]}`)
    }
    const sample = state.engine === 'sglang'
      ? await this.sampleSglang(state)
      : state.engine === 'ninfer'
        ? await this.sampleNinfer(state)
        : await this.sampleFamily(state)
    // (re)connect: refresh the static profile once — flags may have changed
    // (server restarted with new flags, or another engine took the port)
    const nowOnline = sample.status === 'online'
    if (nowOnline && !state.online) void this.refreshProfile(state)
    state.online = nowOnline
    if (!nowOnline) state.lastError = sample.error
    return sample
  }

  /**
   * Identify the engine behind a base URL (probes in cost order):
   * /health (`service` field — Strata/Basalt) → /v1/loads (`loads` array —
   * SGLang) → /v1/models (`owned_by: "ninfer"` — NInfer) → /metrics text
   * sniffing (metric-name prefixes). The returned error explains WHY
   * identification failed: a transport-level failure on every probe
   * (连接拒绝 = the engine simply is not running) vs an HTTP answer
   * carrying no known signature (a foreign service on the port).
   * Null kind keeps the candidate 'unknown' — it is re-probed on the next
   * tick, which is also how a freshly started engine is picked up without
   * any config change.
   */
  private async identify(state: ServerState): Promise<{ kind: EngineKind | null; error: string }> {
    let sawHttp = false
    let firstTransportError: string | null = null
    const note = (r: FetchResult<unknown>): void => {
      if (r.ok || r.error.startsWith('HTTP ')) {
        sawHttp = true
        return
      }
      firstTransportError ??= r.error
    }
    const health = await this.fetchJson(`${state.baseUrl}/health`)
    note(health)
    if (health.ok) {
      const kind = identifyFromHealth(health.data)
      if (kind !== null) return { kind, error: '' }
    }
    const loads = await this.fetchJson(`${state.baseUrl}/v1/loads`)
    note(loads)
    if (loads.ok) {
      const kind = identifyFromLoads(loads.data)
      if (kind !== null) return { kind, error: '' }
    }
    const models = await this.fetchJson(`${state.baseUrl}/v1/models`)
    note(models)
    if (models.ok) {
      const kind = identifyFromModels(models.data)
      if (kind !== null) return { kind, error: '' }
    }
    const metrics = await this.fetchText(`${state.baseUrl}/metrics`)
    note(metrics)
    if (metrics.ok) {
      const kind = identifyFromMetricsText(metrics.data)
      if (kind !== null) return { kind, error: '' }
    }
    if (!sawHttp && firstTransportError !== null) {
      // 每个探针都挂在传输层 → 后端根本没起（而非起了但不认识）
      return { kind: null, error: firstTransportError }
    }
    return { kind: null, error: '无法识别引擎（/health、/v1/loads、/v1/models、/metrics 均无已知特征）' }
  }

  // ------------------------------------------------------------------
  // sglang
  // ------------------------------------------------------------------

  private async sampleSglang(state: ServerState): Promise<ServerSample> {
    const [loadsRes, metricsRes] = await Promise.all([
      this.fetchJson(`${state.baseUrl}/v1/loads`),
      this.fetchText(`${state.baseUrl}/metrics`),
    ])
    const loads = loadsRes.ok ? aggregateLoads(loadsRes.data) : null
    let gauges = null
    let latency: LatencyStats = emptyLatency()
    let prefillEvent: PrefillEvent | null = null
    let evictedWindow: number | null = null
    let cacheHitRateCum: number | null = null
    if (metricsRes.ok) {
      const parsed = parsePrometheus(metricsRes.data)
      gauges = extractGauges(parsed)
      const { windows, baseline } = histogramWindows(state.baseline, parsed)
      state.baseline = baseline
      latency = latencyFromWindows(windows, SGLANG_LATENCY)
      state.prefill = prefillHitCumulative(state.prefill, parsed)
      cacheHitRateCum = prefillHitRate(state.prefill)
      const ttftSeries = parsed.histograms[SGLANG_LATENCY.ttft]
      const ttftCount = ttftSeries === undefined ? null : ttftSeries.reduce((a, s) => a + s.count, 0)
      const unc = windows['sglang:uncached_prompt_tokens_histogram'] ?? null
      const uncached = unc !== null && unc.count > 0 && unc.mean !== null
        ? { tokens: Math.round(unc.mean * unc.count), requests: unc.count }
        : null
      const detected = prefillEventsSince(
        state.prefillEvents,
        ttftCount,
        uncached,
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
    const error = !online
      ? [loadsRes.ok ? null : loadsRes.error, metricsRes.ok ? null : metricsRes.error].filter(e => e !== null).join('；') ?? '无法连接后端'
      : null
    const sample = buildServerSample({
      baseUrl: state.baseUrl,
      now: Date.now(),
      loads,
      gauges,
      latency,
      error,
      model: state.model,
      cacheHitRateCum,
      prefillEvent,
      evictedTokensWindow: evictedWindow,
    })
    if (loads !== null) {
      if (loads.accelerator !== null && state.profile.extra['accelerator'] === undefined) {
        state.profile.extra['accelerator'] = loads.accelerator
      }
      if (loads.version !== null && state.profile.version === null) state.profile.version = loads.version
    }
    return sample
  }

  // ------------------------------------------------------------------
  // strata / basalt family
  // ------------------------------------------------------------------

  private async sampleFamily(state: ServerState): Promise<ServerSample> {
    const engine = state.engine as 'strata' | 'basalt'
    const names = latencyNamesFor(engine)
    const res = await this.fetchTextAccept(`${state.baseUrl}/metrics`, 'text/plain')
    if (!res.ok) {
      return buildOfflineSample({
        baseUrl: state.baseUrl,
        engine,
        now: Date.now(),
        error: res.error,
        model: state.model,
      })
    }
    let parsed: ParsedMetrics | null = null
    let live: FamilyLive | null = null
    let latency: LatencyStats = emptyLatency()
    const body = res.data.trimStart()
    if (body.startsWith('{')) {
      // JSON fallback (engine ignored Accept: text/plain) — degraded mode:
      // no latency histograms, no prefill events; counters still work
      try {
        live = parseFamilyJson(JSON.parse(res.data), engine)
      } catch {
        live = null
      }
    } else {
      parsed = parsePrometheus(res.data)
      live = engine === 'strata' ? extractStrataText(parsed) : extractBasaltText(parsed)
      if (live !== null && names !== null) {
        const { windows, baseline } = histogramWindows(state.baseline, parsed)
        state.baseline = baseline
        latency = latencyFromWindows(windows, names)
      }
    }
    if (live === null) {
      // answered but no engine signature: engine swapped on this port (or
      // the metrics layout changed) → drop anchors, re-identify next tick
      console.warn(`[dsh-engine-monitor-xg] ${state.baseUrl}: ${ENGINE_LABELS[engine]} signature gone — re-identifying`)
      this.resetAnchors(state)
      state.engine = 'unknown'
      return buildOfflineSample({
        baseUrl: state.baseUrl,
        engine,
        now: Date.now(),
        error: '引擎特征不匹配（/metrics 无已知指标，下一 tick 重新识别）',
        model: state.model,
      })
    }
    // cumulative prefix-cache hit rate (counter pair) — both modes
    const pair = pairStep(state.pair, live.cache?.hits ?? null, live.cache?.queries ?? null)
    state.pair = pair.state
    // speculative drafts: window deltas of the cumulative counters
    const spec = this.familySpec(state, live)
    // prefill event: TTFT histogram count delta + pair-delta uncached estimate
    let prefillEvent: PrefillEvent | null = null
    if (parsed !== null && names !== null) {
      const ttftSeries = parsed.histograms[names.ttft]
      const ttftCount = ttftSeries === undefined ? null : ttftSeries.reduce((a, s) => a + s.count, 0)
      const detected = prefillEventsSince(state.prefillEvents, ttftCount, familyUncachedDelta(pair.delta), null, Date.now())
      state.prefillEvents = detected.state
      prefillEvent = detected.event
    }
    if (live.version !== null && state.profile.version === null) state.profile.version = live.version
    return buildFamilySample({
      baseUrl: state.baseUrl,
      engine,
      now: Date.now(),
      live,
      latency,
      error: null,
      model: state.model ?? live.model,
      cacheHitRateCum: pairRate(state.pair),
      prefillEvent,
      spec,
    })
  }

  // ------------------------------------------------------------------
  // ninfer
  // ------------------------------------------------------------------

  /**
   * NInfer sampling: /stats (JSON live shape) + /metrics (Prometheus text
   * counters) in parallel. /stats is the primary live source; when it does
   * not answer but the /metrics text carries the engine signature, a
   * degraded live shape is built from the llamacpp gauges. Counters that
   * only /metrics carries (speculative drafts, parked, cache/token totals)
   * feed the shared anchor pipelines; per-tick throughput comes from the
   * token-counter deltas (tokenRatesSince), activity-gated. NInfer has no
   * latency histograms → no latency window and no prefill events.
   */
  private async sampleNinfer(state: ServerState): Promise<ServerSample> {
    const [statsRes, metricsRes] = await Promise.all([
      this.fetchJson(`${state.baseUrl}/stats`),
      this.fetchText(`${state.baseUrl}/metrics`),
    ])
    const parsed = metricsRes.ok ? parsePrometheus(metricsRes.data) : null
    const m = parsed !== null ? extractNinferMetrics(parsed) : null
    let live = statsRes.ok ? parseNinferStats(statsRes.data) : null
    if (live === null && m !== null) live = ninferLiveFromMetrics(m)
    if (live === null) {
      // answered but no NInfer signature: engine swapped on this port (or
      // the stats layout changed) → drop anchors, re-identify next tick
      console.warn(`[dsh-engine-monitor-xg] ${state.baseUrl}: NInfer signature gone — re-identifying`)
      this.resetAnchors(state)
      state.engine = 'unknown'
      const error = [statsRes.ok ? null : statsRes.error, metricsRes.ok ? null : metricsRes.error]
        .filter((e): e is string => e !== null)
        .join('；') || '无法连接后端'
      return buildOfflineSample({
        baseUrl: state.baseUrl,
        engine: 'ninfer',
        now: Date.now(),
        error,
        model: state.model,
      })
    }
    // cumulative prefix-cache hit rate: NInfer counts are (hits, uncached +
    // hits) — llamacpp:prompt_tokens_total excludes reused prefix tokens
    const hits = m?.cacheHits ?? null
    const computed = m?.prefillTokens ?? null
    const pair = pairStep(state.pair, hits, hits !== null && computed !== null ? computed + hits : null)
    state.pair = pair.state
    // speculative drafts: window deltas of the cumulative counters (no
    // position-1 counter → accept length stays null, rate only)
    const specStep = specStepFrom(state.specAnchor, m?.offered ?? null, m?.accepted ?? null, null)
    state.specAnchor = specStep.anchor
    // window throughput from token-counter deltas, gated on observed
    // activity (the engine's own throughput gauges are smoothed averages)
    const now = Date.now()
    const rates = tokenRatesSince(state.rateAnchor, m?.decodeTokens ?? null, computed, now)
    state.rateAnchor = rates.anchor
    const busyDecode = (live.running ?? 0) > 0 || (rates.decode !== null && rates.decode > 0)
    const busyPrefill = (live.waiting ?? 0) > 0 || (live.prefilling ?? 0) > 0
      || (rates.prefill !== null && rates.prefill > 0)
    const genThroughput = busyDecode && rates.decode !== null ? rates.decode : null
    const prefillThroughput = busyPrefill && rates.prefill !== null ? rates.prefill : null
    return buildNinferSample({
      baseUrl: state.baseUrl,
      now,
      live,
      error: null,
      model: state.model ?? live.model,
      cacheHitRateCum: pairRate(state.pair),
      spec: specStep.spec,
      parked: m?.parked ?? null,
      genThroughput,
      prefillThroughput,
    })
  }

  /** Spec stats for a family engine: window deltas of the cumulative draft counters. */
  private familySpec(state: ServerState, live: FamilyLive): SpecStats | null {
    const step = specStepFrom(
      state.specAnchor,
      live.drafts?.offered ?? null,
      live.drafts?.accepted ?? null,
      live.drafts?.offeredPos1 ?? null,
    )
    state.specAnchor = step.anchor
    return step.spec
  }

  private resetAnchors(state: ServerState): void {
    state.baseline = null
    state.prefill = null
    state.prefillEvents = null
    state.eviction = null
    state.pair = null
    state.specAnchor = null
    state.rateAnchor = null
    state.profile = emptyProfile(state.baseUrl)
    state.model = null
  }

  // ------------------------------------------------------------------
  // profiles
  // ------------------------------------------------------------------

  /**
   * Refresh the static profile on (re)connect. SGLang: /get_model_info +
   * /get_server_info. Strata/Basalt: /health. NInfer: /v1/models +
   * /health + /v1/load. Failure keeps the last profile (and logs) — it
   * must never affect the online/offline state.
   */
  private async refreshProfile(state: ServerState): Promise<void> {
    if (state.engine === 'sglang') return this.refreshSglangProfile(state)
    if (state.engine === 'ninfer') return this.refreshNinferProfile(state)
    return this.refreshFamilyProfile(state)
  }

  private async refreshSglangProfile(state: ServerState): Promise<void> {
    const [modelRes, serverRes] = await Promise.all([
      this.fetchJson(`${state.baseUrl}/get_model_info`),
      this.fetchJson(`${state.baseUrl}/get_server_info`),
    ])
    if (!modelRes.ok || !serverRes.ok) {
      console.warn(`[dsh-engine-monitor-xg] profile fetch failed for ${state.baseUrl}: ${modelRes.ok ? '' : (modelRes as { error: string }).error} ${serverRes.ok ? '' : (serverRes as { error: string }).error}`.trim())
      return
    }
    const mi = modelRes.data as Record<string, unknown>
    const si = serverRes.data as Record<string, unknown>
    const str = (v: unknown): string | null => (typeof v === 'string' ? v : null)
    const nn = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null)
    const extra: Record<string, string> = {}
    const put = (k: string, v: string | null): void => { if (v !== null) extra[k] = v }
    put('model_path', str(mi.model_path))
    put('kv_cache_dtype', str(si.kv_cache_dtype))
    put('attention_backend', str(si.attention_backend))
    put('speculative_algorithm', str(si.speculative_algorithm))
    const maxRunning = nn(si.max_running_requests)
    if (maxRunning !== null) extra['max_running_requests'] = String(maxRunning)
    const memFrac = nn(si.mem_fraction_static)
    if (memFrac !== null) extra['mem_fraction_static'] = memFrac.toFixed(2)
    const chunked = nn(si.chunked_prefill_size)
    if (chunked !== null) extra['chunked_prefill_size'] = String(chunked)
    if (state.profile.extra['accelerator'] !== undefined) put('accelerator', state.profile.extra['accelerator'])
    state.profile = {
      baseUrl: state.baseUrl,
      engine: 'sglang',
      fetchedAt: Date.now(),
      version: str(si.version),
      servedModelName: str(mi.served_model_name) ?? str(si.served_model_name),
      contextLength: nn(si.context_length),
      status: str(si.status),
      extra,
    }
    state.model = state.profile.servedModelName
    console.log(`[dsh-engine-monitor-xg] profile: ${state.baseUrl} → ${state.profile.version ?? '?'} / ${state.profile.servedModelName ?? '?'} (spec=${state.profile.extra['speculative_algorithm'] ?? 'none'})`)
  }

  private async refreshNinferProfile(state: ServerState): Promise<void> {
    const [modelsRes, healthRes, loadRes] = await Promise.all([
      this.fetchJson(`${state.baseUrl}/v1/models`),
      this.fetchJson(`${state.baseUrl}/health`),
      this.fetchJson(`${state.baseUrl}/v1/load`),
    ])
    if (!modelsRes.ok && !healthRes.ok) {
      console.warn(`[dsh-engine-monitor-xg] profile fetch failed for ${state.baseUrl}: ${modelsRes.ok ? '' : (modelsRes as { error: string }).error} ${healthRes.ok ? '' : (healthRes as { error: string }).error}`.trim())
      return
    }
    const str = (v: unknown): string | null => (typeof v === 'string' ? v : null)
    const nn = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null)
    const extra: Record<string, string> = {}
    // launch args from /v1/models status.args — the authoritative flag record
    // (--max-concurrency 2 → max_concurrency: "2"; bare flags → "true")
    const mi = modelsRes.ok ? asRecord(modelsRes.data) : null
    const data = Array.isArray(mi?.['data']) ? (mi as Record<string, unknown>)['data'] as unknown[] : []
    const first = data.length > 0 ? asRecord(data[0]) : null
    const status = asRecord(first?.['status'])
    const args = Array.isArray(status?.['args']) ? status['args'] as unknown[] : []
    for (let i = 0; i < args.length; i++) {
      const a = args[i]
      if (typeof a !== 'string' || !a.startsWith('--')) continue
      const key = a.slice(2).replace(/-/g, '_')
      const next = i + 1 < args.length ? args[i + 1] : undefined
      if (typeof next === 'string' && !next.startsWith('--')) {
        extra[key] = next
        i++
      } else {
        extra[key] = 'true'
      }
    }
    // capacity rows from /v1/load (static: set at startup)
    const load = loadRes.ok ? asRecord(loadRes.data) : null
    const cap = asRecord(load?.['capacity'])
    const occ = asRecord(load?.['occupancy'])
    const kvCap = nn(cap?.['kv_capacity_tokens'])
    if (kvCap !== null) extra['kv_capacity_tokens'] = String(kvCap)
    const hostBudget = nn(cap?.['host_kv_bytes'])
    if (hostBudget !== null) extra['host_kv_budget_gib'] = (hostBudget / 2 ** 30).toFixed(1)
    const hostUsed = nn(occ?.['host_kv_bytes'])
    if (hostUsed !== null) extra['host_kv_used_gib'] = (hostUsed / 2 ** 30).toFixed(1)
    const version = healthRes.ok ? str(asRecord(healthRes.data)?.['version']) : null
    state.profile = {
      baseUrl: state.baseUrl,
      engine: 'ninfer',
      fetchedAt: Date.now(),
      version,
      servedModelName: str(first?.['id']),
      contextLength: nn(first?.['context_length']),
      status: str(status?.['value']),
      extra,
    }
    state.model = state.profile.servedModelName
    console.log(`[dsh-engine-monitor-xg] profile: ${state.baseUrl} → NInfer ${state.profile.version ?? '?'} / ${state.profile.servedModelName ?? '?'} (ctx=${state.profile.contextLength ?? '?'})`)
  }

  private async refreshFamilyProfile(state: ServerState): Promise<void> {
    const res = await this.fetchJson(`${state.baseUrl}/health`)
    if (!res.ok) {
      console.warn(`[dsh-engine-monitor-xg] profile fetch failed for ${state.baseUrl}: ${res.error}`)
      return
    }
    const h = res.data as Record<string, unknown>
    const str = (v: unknown): string | null => (typeof v === 'string' ? v : null)
    const nn = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null)
    const extra: Record<string, string> = {}
    if (typeof h['images'] === 'boolean') extra['images'] = String(h['images'])
    if (typeof h['image_generation'] === 'boolean') extra['image_generation'] = String(h['image_generation'])
    const family = str(h['family'])
    if (family !== null) extra['family'] = family
    const loaded = h['loaded'] === true
    const loading = h['loading'] === true
    state.profile = {
      baseUrl: state.baseUrl,
      engine: state.engine,
      fetchedAt: Date.now(),
      version: state.profile.version,
      servedModelName: str(h['model']),
      contextLength: nn(h['max_context']),
      status: loaded ? 'loaded' : loading ? 'loading' : 'unloaded',
      extra,
    }
    state.model = state.profile.servedModelName
    console.log(`[dsh-engine-monitor-xg] profile: ${state.baseUrl} → ${ENGINE_LABELS[state.engine]} / ${state.profile.servedModelName ?? '?'} (ctx=${state.profile.contextLength ?? '?'})`)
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

  /** Fetch text with an explicit Accept header (Strata/Basalt /metrics text form). */
  private async fetchTextAccept(url: string, accept: string): Promise<FetchResult<string>> {
    try {
      const res = await fetch(url, { signal: AbortSignal.timeout(this.options.timeoutMs), headers: { accept } })
      if (!res.ok) return { ok: false, error: `HTTP ${res.status}` }
      return { ok: true, data: await res.text() }
    } catch (error) {
      return { ok: false, error: describeFetchError(error) }
    }
  }
}

function asRecord(v: unknown): Record<string, unknown> | null {
  return typeof v === 'object' && v !== null && !Array.isArray(v) ? (v as Record<string, unknown>) : null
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