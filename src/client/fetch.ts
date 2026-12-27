/**
 * Synchronous XHR fetch helpers + wire types for the client half.
 *
 * 社区踩坑结论（dsh-status-bar / dsh-system-monitor-xg）：DSH web 的浏览器
 * 环境会随机 stall 异步 fetch/XHR 响应（webserver 5s keep-alive 留下半开
 * socket 时，池化请求会无限挂起），因此高频轮询必须用同步 XHR +
 * cache-busting。本地回环响应 <10ms，同步阻塞可忽略。
 *
 * Wire types mirror the host's src/types.ts (kept independent: the client
 * bundle must not import host code).
 *
 * @module dsh-engine-monitor-xg/client/fetch
 */

export type EngineKind = 'sglang' | 'strata' | 'basalt' | 'ninfer' | 'unknown'

export interface LatencyStats {
  ttftMs: number | null
  itlMs: number | null
  e2eMs: number | null
  queueMs: number | null
  samples: number
}

export interface SpecStats {
  acceptLength: number | null
  acceptRate: number | null
}

export interface Health {
  kind: 'ok' | 'queued' | 'evicting' | 'memory' | 'retract' | 'offline'
  label: string
  detail: string
}

export interface PrefillEvent {
  ts: number
  completions: number
  uncachedTokens: number | null
  uncachedRequests: number | null
  waitingUncached: number | null
}

export interface PrefillCandidate {
  sessionId: string
  title: string | null
  provider: string | null
  model: string | null
  startedAt: number
  firstTokenAt: number | null
  closedAt: number | null
  inputTokens: number | null
}

export interface PrefillAttribution {
  event: PrefillEvent
  candidates: PrefillCandidate[]
  session: { id: string; title: string | null } | null
  confidence: 'exact' | 'ambiguous' | 'external'
}

export interface InFlightInfo {
  sessionId: string
  title: string | null
  provider: string | null
  model: string | null
  startedAt: number
  firstTokenAt: number | null
  waitingMs: number
}

export interface PrefillReport {
  ts: number
  events: PrefillAttribution[]
  inFlight: InFlightInfo[]
}

export interface ServerSample {
  ts: number
  baseUrl: string
  /** engine adapter that produced this sample */
  engine: EngineKind
  status: 'online' | 'offline'
  error: string | null
  model: string | null
  runningReqs: number | null
  waitingReqs: number | null
  /** uncached prompt tokens awaiting prefill (SGLang only) */
  waitingUncachedTokens: number | null
  retractedReqs: number | null
  maxRunningRequests: number | null
  tokenUsage: number | null
  mambaUsage: number | null
  numUsedTokens: number | null
  maxTotalTokens: number | null
  kvEvictableTokens: number | null
  kvPoolUsage: number | null
  kvFreeTokens: number | null
  evictedTokensWindow: number | null
  weightGb: number | null
  kvCacheGb: number | null
  graphGb: number | null
  cacheHitRate: number | null
  cacheHitRateCum: number | null
  prefillEvent: PrefillEvent | null
  genThroughput: number | null
  /** prompt-read throughput (Strata/Basalt; SGLang null) */
  prefillThroughput: number | null
  spec: SpecStats | null
  latency: LatencyStats
  health: Health
  /** engine operating phase: idle / prefill / decode / loading */
  phase: 'idle' | 'prefill' | 'decode' | 'loading'
}

export interface SamplePoint {
  ts: number
  servers: ServerSample[]
}

export interface WindowStats {
  window: number
  samples: number
  avgRunning: number | null
  maxRunning: number | null
  avgWaiting: number | null
  maxWaiting: number | null
  avgTokenUsage: number | null
  maxTokenUsage: number | null
  avgPoolUsage: number | null
  maxPoolUsage: number | null
  minFreeTokens: number | null
  evictedTokensTotal: number | null
  avgMambaUsage: number | null
  avgCacheHitRate: number | null
  avgGenThroughput: number | null
  avgSpecAcceptLength: number | null
  avgTtftMs: number | null
  avgE2eMs: number | null
  avgItlMs: number | null
  latencySamples: number
}

export interface EngineProfile {
  baseUrl: string
  engine: EngineKind
  fetchedAt: number | null
  version: string | null
  servedModelName: string | null
  contextLength: number | null
  status: string | null
  /** engine-specific static rows (technical key → display value) */
  extra: Record<string, string>
}

export interface SnapshotResponse {
  now: SamplePoint | null
}

function getSync(path: string): unknown {
  const xhr = new XMLHttpRequest()
  xhr.open('GET', `${path}${path.includes('?') ? '&' : '?'}_=${Date.now()}`, false)
  xhr.send(null)
  if (xhr.status !== 200) return null
  return JSON.parse(xhr.responseText) as unknown
}

/** Latest sample point (the 2s bar poll). */
export function fetchSnapshotSync(): SamplePoint | null {
  try {
    const body = getSync('/engine-monitor/api/snapshot') as SnapshotResponse | null
    return body?.now ?? null
  } catch {
    return null
  }
}

/** Ring-buffer history for the expanded panel. */
export function fetchHistorySync(window = 20): SamplePoint[] {
  try {
    const body = getSync(`/engine-monitor/api/history?window=${window}`) as { history: SamplePoint[] } | null
    return body?.history ?? []
  } catch {
    return []
  }
}

/** Static backend profiles (expanded panel). */
export function fetchProfilesSync(): EngineProfile[] {
  try {
    const body = getSync('/engine-monitor/api/profile') as { profiles: EngineProfile[] } | null
    return body?.profiles ?? []
  } catch {
    return []
  }
}

/** Per-server window stats (expanded panel). */
export function fetchSummarySync(window = 60): WindowStats[] {
  try {
    const body = getSync(`/engine-monitor/api/summary?window=${window}`) as { summaries: WindowStats[] } | null
    return body?.summaries ?? []
  } catch {
    return []
  }
}

/** Prefill → session attribution (expanded panel; polled live while open). */
export function fetchPrefillsSync(window = 30): PrefillReport | null {
  try {
    return getSync(`/engine-monitor/api/prefills?window=${window}`) as PrefillReport | null
  } catch {
    return null
  }
}