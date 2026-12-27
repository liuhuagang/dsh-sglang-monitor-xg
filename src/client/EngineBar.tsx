/**
 * The engine monitor bar: a `conversation.composer.dock` entry (id
 * 'engine-monitor', order 3 — below the built-in activity(0)/usage(1) stat
 * pills and the system monitor bar at 2) that polls the host's snapshot
 * every 2s and renders the ONLINE backend(s).
 *
 * The local engines are time-shared on one card (切换 = 停旧起新), so the
 * online candidate IS the in-use backend: the bar follows it automatically
 * when the user switches lines (SGLang ↔ Strata ↔ Basalt), no config
 * change. Each row shows: engine label, model, phase (空闲/预填充/解码中/
 * 加载中), queue/running requests, the KV segment (SGLang: pool occupancy +
 * eviction; Basalt: GPU memory parts experts/kv; Strata: no pool gauge →
 * —), prefix-cache hit rate (cumulative primary), window TTFT + generation
 * throughput, spec accept, and the health badge.
 *
 * Clicking the bar expands EVERY candidate (including offline ones):
 * engine profile, window stats, and the last 20 samples — plus a live
 * (2s-poll while open) Prefill session attribution block: recent prefill
 * events with their approximate DSH-session attribution (exact / N
 * candidates / external client) and the in-flight DSH calls.
 *
 * The `dsg-` CSS class prefix is kept from the plugin's former name
 * (internal styling detail, not part of any contract).
 *
 * @module dsh-engine-monitor-xg/client/EngineBar
 */

import { memo, useEffect, useState } from 'react'
import type { PropsLocale, PropsRuntime } from '@deepseek-ai/dsh-client-ui-slots'
import {
  fetchHistorySync,
  fetchPrefillsSync,
  fetchProfilesSync,
  fetchSnapshotSync,
  fetchSummarySync,
  type EngineProfile,
  type PrefillAttribution,
  type PrefillReport,
  type SamplePoint,
  type ServerSample,
  type WindowStats,
} from './fetch.ts'
import { NS, type zh } from './locales.ts'

type T = (key: keyof typeof zh) => string

/** Engine labels (proper nouns; mirrors the host's engines.ENGINE_LABELS). */
const ENGINE_LABELS: Record<string, string> = {
  sglang: 'SGLang',
  strata: 'Strata',
  basalt: 'Basalt',
  ninfer: 'NInfer',
  unknown: '未知引擎',
}

const KIND_COLORS: Record<string, string> = {
  ok: '#46a758',
  queued: '#e8b339',
  evicting: '#e8871e',
  memory: '#e8871e',
  retract: '#e5484d',
  offline: '#e5484d',
}

/** Phase indicator colors. */
const PHASE_COLORS: Record<string, string> = {
  idle: '#6b7280',
  prefill: '#5b8def',
  decode: '#e8b339',
  loading: '#8b5cf6',
}

/** 健康标签走 locale 字典（t('health.<kind>')），随 DSH 当前语言切换。 */
function healthLabel(kind: string, t: T): string {
  return t(`health.${kind}` as keyof typeof zh)
}

/**
 * Phase label + color（locale 驱动）。SGLang 的预填充判据是待算 uncached
 * token（排队 + 分块 prefill 进行中剩余）——长冷 prefill 期间运行/排队计数
 * 均为 0（SGLang 的 chunked_req 不计入两者），只有该量可见；Strata/Basalt
 * 直接报 live.state=reading，附 live prefill 吞吐。
 */
function phaseInfo(sample: ServerSample, t: T): { text: string; color: string; title: string } {
  const { phase } = sample
  const engine = ENGINE_LABELS[sample.engine] ?? sample.engine
  if (phase === 'loading') {
    return { text: t('phaseLoading'), color: PHASE_COLORS.loading, title: `${engine} 模型加载中（加载完成前请求排队）` }
  }
  if (phase === 'idle') {
    return { text: t('phaseIdle'), color: PHASE_COLORS.idle, title: `${engine} 后端空闲（无排队/运行请求）` }
  }
  if (phase === 'prefill') {
    const w = sample.waitingReqs ?? 0
    const unc = sample.waitingUncachedTokens
    const head = unc !== null && unc > 0
      ? `待算 uncached ~${Math.round(unc / 1000)}K tok`
      : sample.prefillThroughput !== null
        ? `~${sample.prefillThroughput.toFixed(0)} tok/s 读入`
        : '有请求排队待预填充'
    return {
      text: t('phasePrefill'),
      color: PHASE_COLORS.prefill,
      title: `${engine} 正在/即将预填充（${head}；等待中 ${w}，运行中 ${sample.runningReqs ?? 0}）`,
    }
  }
  const r = sample.runningReqs ?? 0
  return { text: t('phaseDecode'), color: PHASE_COLORS.decode, title: `${engine} 正在解码生成（运行中 ${r}，等待中 ${sample.waitingReqs ?? 0}）` }
}

function shortHost(baseUrl: string): string {
  try {
    return new URL(baseUrl).host
  } catch {
    return baseUrl
  }
}

function fmtPct(x: number | null): string {
  return x === null ? '—' : `${(x * 100).toFixed(0)}%`
}

function fmtMs(x: number | null): string {
  if (x === null) return '—'
  return x >= 1000 ? `${(x / 1000).toFixed(1)}s` : `${x.toFixed(0)}ms`
}

function fmtTime(ts: number): string {
  const d = new Date(ts)
  const p = (n: number): string => String(n).padStart(2, '0')
  return `${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`
}

function fmtK(x: number | null): string {
  return x === null ? '—' : `${Math.round(x / 1000)}K`
}

function fmtGb(x: number | null): string {
  return x === null ? '—' : `${x.toFixed(1)}G`
}

/**
 * KV 段文本（引擎感知）。SGLang：运行占比（随负载变化）+ 驱逐量（常驻显示，
 * 0 也显示，避免段宽抖动；池满压力的实际信号）+ Mamba 状态。NInfer：设备 KV
 * 池占用（含保留缓存镜像）+ 空闲余量（LRU 驱逐/挂起前余量）。Basalt：GPU 显存
 * 分解（KV 缓存 / 权重驻留）。Strata 等无池口径引擎：—（空闲/池占用是稳态钉死
 * 的水平，只在 SGLang 的 tooltip）。
 */
function kvText(sample: ServerSample, t: T): string {
  if (sample.engine === 'sglang') {
    const evicted = ` ${t('evicted')} ${fmtK(sample.evictedTokensWindow)}`
    const base = `${t('kv')} ${t('running')} ${fmtPct(sample.tokenUsage)}${evicted}`
    return sample.mambaUsage !== null ? `${base} ${t('state')} ${fmtPct(sample.mambaUsage)}` : base
  }
  if (sample.engine === 'ninfer') {
    const base = `${t('kv')} ${t('pool')} ${fmtPct(sample.kvPoolUsage)}`
    return sample.kvFreeTokens !== null ? `${base} ${t('free')} ${fmtK(sample.kvFreeTokens)}` : base
  }
  if (sample.kvCacheGb !== null || sample.weightGb !== null) {
    return `${t('kv')} ${t('cache')} ${fmtGb(sample.kvCacheGb)} ${t('weights')} ${fmtGb(sample.weightGb)}`
  }
  return t('kvNa')
}

/** KV 段 tooltip：SGLang = 运行/缓存/空闲恒等式分解 + 本 tick 驱逐量；NInfer = 池占用口径（含保留缓存）；族引擎 = 显存分解或口径说明。 */
function kvTitle(sample: ServerSample): string {
  if (sample.engine === 'ninfer') {
    return `NInfer 设备 KV 池（起服按 N×max-context 预分配）：占用 ${fmtPct(sample.kvPoolUsage)} = 已用 ${fmtK(sample.numUsedTokens)}（活跃序列 + 保留缓存镜像，引擎不拆分两者）/ 容量 ${fmtK(sample.maxTotalTokens)}；空闲 ${fmtK(sample.kvFreeTokens)} = LRU 驱逐/KV 租约挂起前的余量。无仅运行口径；缓存驱逐压力另看队列段的挂起（parked）计数`
  }
  if (sample.engine !== 'sglang') {
    const parts: string[] = []
    if (sample.kvCacheGb !== null) parts.push(`KV 缓存 ${sample.kvCacheGb.toFixed(1)} GB（GPU 驻留）`)
    if (sample.weightGb !== null) parts.push(`权重 ${sample.weightGb.toFixed(1)} GB（GPU 驻留）`)
    const head = parts.length > 0 ? parts.join(' · ') : '该引擎不报告 KV token 池口径'
    return `${head}——显存总量/利用率/温度见系统监控条`
  }
  const usedK = fmtK(sample.numUsedTokens)
  const evictK = fmtK(sample.kvEvictableTokens)
  const freeK = sample.kvFreeTokens !== null ? `${Math.round(sample.kvFreeTokens / 1000)}K` : '—'
  const maxK = fmtK(sample.maxTotalTokens)
  const body = sample.kvEvictableTokens !== null
    ? `KV 池 ${maxK} = 运行 ${usedK} + 缓存 ${evictK} + 空闲 ${freeK}（运行+缓存+空闲=池恒等式；缓存活跃时空闲稳态≈0，池满压力看驱逐量）`
    : `KV 使用率 ${fmtPct(sample.tokenUsage)}（仅运行请求；/metrics 未启用时无缓存/空闲分解）`
  const evicted = sample.evictedTokensWindow !== null && sample.evictedTokensWindow > 0
    ? ` · 本 tick 驱逐 ${Math.round(sample.evictedTokensWindow)} tok`
    : ''
  return body
    + (sample.mambaUsage !== null ? ` · Mamba 状态池 ${fmtPct(sample.mambaUsage)}` : '')
    + evicted
}

/**
 * 投机段文本/悬停：恒定渲染（无数据占位 `—`），段宽与分隔符永不出现/消失。
 * 族引擎的接受率/长度来自计数器窗口差分——空闲时（或首个锚点 tick）无增量
 * → spec 为 null；预填充/解码时计数增长 → spec 出现。若像此前一样条件渲染，
 * 段一出现就推挤右侧健康徽标、整条居中位置左右漂移。
 */
function specInfo(sample: ServerSample, t: T): { text: string; title: string } {
  const spec = sample.spec
  if (spec !== null && spec.acceptLength !== null) {
    return {
      text: `${t('spec')} ${spec.acceptLength.toFixed(2)}`,
      title: `投机解码接受长度 ${spec.acceptLength.toFixed(2)}${spec.acceptRate !== null ? ` · 接受率 ${(spec.acceptRate * 100).toFixed(0)}%` : ''}`,
    }
  }
  if (spec !== null && spec.acceptRate !== null) {
    return {
      text: `${t('spec')} ${fmtPct(spec.acceptRate)}`,
      title: `投机解码接受率 ${(spec.acceptRate * 100).toFixed(0)}%（该引擎不报告接受长度）`,
    }
  }
  return { text: `${t('spec')} —`, title: '投机解码：暂无统计（计数未增长或引擎未报告）' }
}

function Segment({ text, title, className }: { text: string; title?: string; className?: string }) {
  return <span className={className !== undefined ? `dsg-seg ${className}` : 'dsg-seg'} title={title}>{text}</span>
}

function ServerRow({ sample, multi, t }: { sample: ServerSample; multi: boolean; t: T }) {
  const color = sample.health.kind in KIND_COLORS ? KIND_COLORS[sample.health.kind] : '#9aa0aa'
  const offline = sample.status === 'offline'
  const engineLabel = ENGINE_LABELS[sample.engine] ?? sample.engine
  const spec = specInfo(sample, t)
  return (
    <>
      {multi && <Segment className="dsg-host" text={shortHost(sample.baseUrl)} title={shortHost(sample.baseUrl)} />}
      <Segment className="dsg-engine" text={engineLabel} title={`引擎：${engineLabel}`} />
      <span className="dsg-model" style={{ color }} title={sample.model ?? engineLabel}>
        <span className="dsg-dot" style={{ backgroundColor: color }} aria-hidden />
        <span className="dsg-model-name">{sample.model ?? engineLabel}</span>
      </span>
      {offline ? (
        <Segment className="dsg-err" text={sample.error ?? ''} title={sample.error ?? undefined} />
      ) : (
        <>
          <span className="dsg-sep" aria-hidden>│</span>
          {(() => {
            const { text, color, title } = phaseInfo(sample, t)
            return <span className={`dsg-seg dsg-fixed-phase`} style={{ color }} title={title}>{text}</span>
          })()}
          <span className="dsg-sep" aria-hidden>│</span>
          <Segment
            className="dsg-fixed-queue"
            text={`${t('queue')} ${sample.waitingReqs ?? '—'} · ${t('running')} ${sample.runningReqs ?? '—'}${sample.maxRunningRequests !== null ? `/${sample.maxRunningRequests}` : ''}`}
            title={`等待调度 ${sample.waitingReqs ?? 0} · 运行中 ${sample.runningReqs ?? 0}${sample.maxRunningRequests !== null ? `（上限 ${sample.maxRunningRequests}）` : ''}${sample.retractedReqs !== null ? ` · 被抢占 ${sample.retractedReqs}` : ''}`}
          />
          <span className="dsg-sep" aria-hidden>│</span>
          <Segment
            className="dsg-fixed-kv"
            text={kvText(sample, t)}
            title={kvTitle(sample)}
          />
          <span className="dsg-sep" aria-hidden>│</span>
          <Segment
            className="dsg-fixed-hit"
            text={`${t('hit')} ${fmtPct(sample.cacheHitRateCum ?? sample.cacheHitRate)}`}
            title={sample.cacheHitRate !== null
              ? `前缀缓存命中：累计 ${fmtPct(sample.cacheHitRateCum)}（自计数锚点/后端重启以来）· 最近 batch ${fmtPct(sample.cacheHitRate)}（引擎 gauge：decode 阶段恒为 0，仅 prefill 有真实值）`
              : `前缀缓存命中：累计 ${fmtPct(sample.cacheHitRateCum)}（自计数锚点/引擎重启以来）`}
          />
          <span className="dsg-sep" aria-hidden>│</span>
          <Segment
            className="dsg-fixed-lat"
            text={`${t('ttft')} ${fmtMs(sample.latency.ttftMs)} · ${sample.genThroughput !== null ? `${sample.genThroughput.toFixed(0)}${t('tps')}` : '—'}`}
            title={`TTFT 窗口均值 ${fmtMs(sample.latency.ttftMs)}（${sample.latency.samples} 个新请求）· 生成吞吐 ${sample.genThroughput !== null ? `${sample.genThroughput.toFixed(1)} tok/s` : '—'}${sample.prefillThroughput !== null ? ` · prefill ${sample.prefillThroughput.toFixed(0)} tok/s` : ''}`}
          />
          <span className="dsg-sep" aria-hidden>│</span>
          <Segment className="dsg-fixed-spec" text={spec.text} title={spec.title} />
          <span className="dsg-badge" style={{ color }} title={sample.health.detail}>
            {healthLabel(sample.health.kind, t)}
          </span>
        </>
      )}
    </>
  )
}

/** 引擎画像（通用行 + 引擎特有 extra 行；SGLang 的 model_path/KV 精度等、Strata/Basalt 的 family/images 等）。 */
function ProfileBlock({ profile, t }: { profile: EngineProfile | null; t: T }) {
  if (profile === null || profile.fetchedAt === null) return null
  const rows: Array<[string, string]> = [
    [t('fEngine'), ENGINE_LABELS[profile.engine] ?? profile.engine],
    [t('fVersion'), profile.version ?? '—'],
    [t('fModel'), profile.servedModelName ?? '—'],
    [t('fCtx'), profile.contextLength !== null ? `${Math.round(profile.contextLength / 1024)}K` : '—'],
    [t('fStatus'), profile.status ?? '—'],
    ...Object.entries(profile.extra),
  ]
  return (
    <table className="dsg-table dsg-profile">
      <tbody>
        {rows.map(([k, v]) => (
          <tr key={k}>
            <td className="dsg-key">{k}</td>
            <td className="dsg-num" title={v}>{v}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function SummaryBlock({ stats, t }: { stats: WindowStats | null; t: T }) {
  if (stats === null || stats.samples === 0) return null
  const kvPart = stats.avgTokenUsage !== null || stats.maxTokenUsage !== null
    ? `，${t('kv')} ${t('running')} 均值/峰值 ${fmtPct(stats.avgTokenUsage)}/${fmtPct(stats.maxTokenUsage)}${stats.evictedTokensTotal !== null && stats.evictedTokensTotal > 0 ? `，窗口内驱逐 ${Math.round(stats.evictedTokensTotal)} tok` : ''}`
    : ''
  const hitPart = stats.avgCacheHitRate !== null ? `，${t('hit')} ${fmtPct(stats.avgCacheHitRate)}` : ''
  return (
    <div className="dsg-summary" title={`${t('summaryTitle')}（${stats.samples} 个采样点）`}>
      {t('summaryTitle')} {stats.samples} 点：
      {t('running')} 均值/峰值 {stats.avgRunning !== null ? stats.avgRunning.toFixed(1) : '—'}/{stats.maxRunning !== null ? Math.round(stats.maxRunning) : '—'}，
      {t('queue')} 均值 {stats.avgWaiting?.toFixed(1) ?? '—'}{kvPart}{hitPart}，
      TTFT {fmtMs(stats.avgTtftMs)}（{stats.latencySamples} 点），
      {t('colTps')} {stats.avgGenThroughput !== null ? `${stats.avgGenThroughput.toFixed(0)}` : '—'}
    </div>
  )
}

function fmtUncached(a: PrefillAttribution): string {
  const ev = a.event
  if (ev.uncachedTokens !== null) {
    return ev.uncachedRequests !== null && ev.uncachedRequests > 1
      ? `${ev.uncachedTokens}tok / ${ev.uncachedRequests} 请求`
      : `${ev.uncachedTokens}tok`
  }
  return '—'
}

function confLabel(a: PrefillAttribution, t: T): string {
  if (a.confidence === 'exact') return t('confExact')
  if (a.confidence === 'ambiguous') return `${a.candidates.length} ${t('prefCandidates')}`
  return t('confExternal')
}

/**
 * Prefill 会话归属块（跨后端全局）：最近 prefill 事件 + 时间窗近似归属
 * （精确→会话 / 多候选 / 外部客户端），以及在飞的 DSH 调用。
 */
function PrefillBlock({ report, t }: { report: PrefillReport | null; t: T }) {
  if (report === null) return null
  const events = report.events.slice(0, 12)
  return (
    <div
      className="dsg-prefill"
      title="近似时间窗 join：各引擎均不暴露逐请求身份。候选 = prefill 时刻仍开放、且开始于事件前 3 分钟内的 DSH 调用；唯一候选 = 精确，多个 = 候选，无候选 = 外部客户端（如评测作业直连）。"
    >
      <div className="dsg-panel-title">{t('prefillTitle')}</div>
      {events.length === 0 ? (
        <div className="dsg-panel-empty">{t('noEvents')}</div>
      ) : (
        <table className="dsg-table dsg-prefill-table">
          <thead>
            <tr>
              <th>{t('colTime')}</th>
              <th className="dsg-num">{t('prefColDone')}</th>
              <th className="dsg-num">{t('prefColUncached')}</th>
              <th>{t('prefColSession')}</th>
            </tr>
          </thead>
          <tbody>
            {events.map((a, i) => (
              <tr key={i}>
                <td>{fmtTime(a.event.ts)}</td>
                <td className="dsg-num">+{a.event.completions}</td>
                <td className="dsg-num">{fmtUncached(a)}</td>
                <td>
                  <span className={`dsg-conf dsg-conf-${a.confidence}`}>{confLabel(a, t)}</span>
                  {a.session !== null && (
                    <span className="dsg-sub"> {a.session.title ?? a.session.id}</span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      <div className="dsg-prefill-inflight">
        <span className="dsg-sub">{t('inFlightTitle')}：</span>
        {report.inFlight.length === 0 ? (
          <span className="dsg-sub">{t('noInFlight')}</span>
        ) : (
          report.inFlight.slice(0, 5).map(c => (
            <span key={c.sessionId} className="dsg-sub dsg-inflight-item">
              {c.title ?? c.sessionId.slice(0, 8)}
              {c.model !== null ? `（${c.model}）` : ''}
              {` ${Math.round(c.waitingMs / 1000)}s`}
            </span>
          ))
        )}
      </div>
    </div>
  )
}

function SamplesTable({ history, serverIndex, t }: { history: SamplePoint[]; serverIndex: number; t: T }) {
  const rows = history.map(p => p.servers[serverIndex]).filter((s): s is ServerSample => s !== undefined).slice(-20).reverse()
  if (rows.length === 0) return <div className="dsg-panel-empty">{t('noData')}</div>
  return (
    <table className="dsg-table">
      <thead>
        <tr>
          <th>{t('colTime')}</th>
          <th className="dsg-num">{t('colRunning')}</th>
          <th className="dsg-num">{t('colQueue')}</th>
          <th className="dsg-num">{t('colKv')}</th>
          <th className="dsg-num">{t('colEvicted')}</th>
          <th className="dsg-num">{t('colHit')}</th>
          <th className="dsg-num">{t('colHitCum')}</th>
          <th className="dsg-num">{t('colTtft')}</th>
          <th className="dsg-num">{t('colTps')}</th>
          <th>{t('colPhase')}</th>
          <th>{t('colHealth')}</th>
        </tr>
      </thead>
      <tbody>
        {rows.map(s => (
          <tr key={s.ts}>
            <td>{fmtTime(s.ts)}</td>
            <td className="dsg-num">{s.status === 'offline' ? '—' : `${s.runningReqs ?? 0}${s.maxRunningRequests !== null ? `/${s.maxRunningRequests}` : ''}`}</td>
            <td className="dsg-num">{s.status === 'offline' ? '—' : String(s.waitingReqs ?? 0)}</td>
            <td className="dsg-num">{fmtPct(s.tokenUsage)}</td>
            <td className="dsg-num">{s.evictedTokensWindow !== null ? String(s.evictedTokensWindow) : '—'}</td>
            <td className="dsg-num">{fmtPct(s.cacheHitRate)}</td>
            <td className="dsg-num">{fmtPct(s.cacheHitRateCum)}</td>
            <td className="dsg-num">{fmtMs(s.latency.ttftMs)}</td>
            <td className="dsg-num">{s.genThroughput !== null ? s.genThroughput.toFixed(0) : '—'}</td>
            <td style={{ color: PHASE_COLORS[s.phase] ?? undefined }}>{phaseInfo(s, t).text}</td>
            <td style={{ color: s.health.kind in KIND_COLORS ? KIND_COLORS[s.health.kind] : undefined }}>{healthLabel(s.health.kind, t)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

export const EngineBar = memo(function EngineBar(props: PropsRuntime<'conversation.composer.dock'> & PropsLocale<typeof NS>) {
  const { t } = props
  const [point, setPoint] = useState<SamplePoint | null>(null)
  const [expanded, setExpanded] = useState(false)
  const [history, setHistory] = useState<SamplePoint[]>([])
  const [profiles, setProfiles] = useState<EngineProfile[]>([])
  const [summaries, setSummaries] = useState<WindowStats[]>([])
  const [prefillReport, setPrefillReport] = useState<PrefillReport | null>(null)

  // 2s 轮询最新采样（同步 XHR，见 fetch.ts 的社区踩坑说明）。
  useEffect(() => {
    let alive = true
    const poll = (): void => {
      if (!alive) return
      const next = fetchSnapshotSync()
      if (next !== null) setPoint(next)
      window.setTimeout(poll, 2000)
    }
    poll()
    return () => { alive = false }
  }, [])

  // 展开时 2s 轮询 prefill 归属（跨后端全局，非按 server）。
  useEffect(() => {
    if (!expanded) return
    let alive = true
    let timer = 0
    const poll = (): void => {
      if (!alive) return
      const next = fetchPrefillsSync(30)
      if (next !== null) setPrefillReport(next)
      timer = window.setTimeout(poll, 2000)
    }
    poll()
    return () => { alive = false; clearTimeout(timer) }
  }, [expanded])

  const toggle = (): void => {
    const next = !expanded
    setExpanded(next)
    if (next) {
      setHistory(fetchHistorySync(20))
      setProfiles(fetchProfilesSync())
      setSummaries(fetchSummarySync(60))
      setPrefillReport(fetchPrefillsSync(30))
    }
  }

  const all = point?.servers ?? []
  // 收起态只渲染在线候选（单卡分时 → 在线者即在役者，换线自动跟随）；
  // 全部离线时给一行提示。展开面板列出全部候选（含离线）。
  const active = all.filter(s => s.status === 'online')
  const multi = all.length > 1

  return (
    <div className="dsg-wrap">
      <button
        type="button"
        className="dsg-bar"
        onClick={toggle}
        aria-expanded={expanded}
        title={t('clickHint')}
      >
        {point === null ? (
          <Segment text={`${t('barLoading')} …`} />
        ) : active.length === 0 ? (
          <Segment text={t('noActive')} title={all.map(s => `${shortHost(s.baseUrl)}：${s.error ?? ''}`).join('；')} />
        ) : (
          active.map((s) => (
            <span key={s.baseUrl} className="dsg-row">
              <ServerRow sample={s} multi={multi} t={t} />
            </span>
          ))
        )}
      </button>
      {expanded && (
        <div className="dsg-panel">
          {all.length === 0 ? (
            <div className="dsg-panel-empty">{t('noData')}</div>
          ) : all.map((s, i) => (
            <div key={s.baseUrl} className="dsg-server">
              <div className="dsg-panel-title">
                {ENGINE_LABELS[s.engine] ?? s.engine} · {shortHost(s.baseUrl)}
                {s.model !== null && <span className="dsg-sub"> · {s.model}</span>}
                {s.status === 'offline' && (
                  <span className="dsg-sub" style={{ color: KIND_COLORS.offline }}> · {healthLabel('offline', t)}：{s.error ?? ''}</span>
                )}
              </div>
              <div className="dsg-cols">
                <ProfileBlock profile={profiles[i] ?? null} t={t} />
                <SummaryBlock stats={summaries[i] ?? null} t={t} />
              </div>
              <SamplesTable history={history} serverIndex={i} t={t} />
            </div>
          ))}
          <PrefillBlock report={prefillReport} t={t} />
          <button type="button" className="dsg-close" onClick={() => setExpanded(false)}>{t('close')}</button>
        </div>
      )}
    </div>
  )
})
