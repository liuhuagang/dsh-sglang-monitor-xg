/**
 * The SGLang monitor bar: a `conversation.composer.dock` entry (id
 * 'sglang-monitor', order 3 — below the built-in activity(0)/usage(1) stat
 * pills and the system monitor bar at 2) that polls the host's snapshot
 * every 2s and renders
 * per backend: model, queue/running requests, KV + Mamba state usage,
 * prefix-cache hit rate (cumulative primary; the last-batch engine gauge is
 * in the tooltip and the sample table), window TTFT + generation throughput,
 * spec accept length, and the health badge
 * (离线 / 抢占中 / 显存压力 / 缓存驱逐 / 排队中 / 正常). The KV segment
 * shows pool occupancy (running + evictable cache) when the engine reports
 * it, not just the running-only usage.
 *
 * Clicking the bar expands the backend profile (engine version, model,
 * context, KV dtype, spec algorithm…), window stats, and the last 20
 * samples — plus a live (2s-poll while open) Prefill session attribution
 * block: recent prefill events with their approximate DSH-session
 * attribution (exact / N candidates / external client) and the in-flight
 * DSH calls.
 *
 * @module dsh-sglang-monitor-xg/client/SglangBar
 */

import { memo, useEffect, useState } from 'react'
import type { PropsLocale, PropsRuntime } from '@deepseek-ai/dsh-client-ui-slots'
import {
  fetchHistorySync,
  fetchPrefillsSync,
  fetchProfilesSync,
  fetchSnapshotSync,
  fetchSummarySync,
  type PrefillAttribution,
  type PrefillReport,
  type SamplePoint,
  type SglangProfile,
  type ServerSample,
  type WindowStats,
} from './fetch.ts'
import { NS, type zh } from './locales.ts'

type T = (key: keyof typeof zh) => string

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
}

/** 健康标签走 locale 字典（t('health.<kind>')），随 DSH 当前语言切换。 */
function healthLabel(kind: string, t: T): string {
  return t(`health.${kind}` as keyof typeof zh)
}

/**
 * Phase label + color. 预填充判据是待算 uncached token（排队 + 分块 prefill
 * 进行中剩余）——长冷 prefill 期间运行/排队计数均为 0（SGLang 的 chunked_req
 * 不计入两者），只有该量可见，故 tooltip 以它为主。
 */
function phaseInfo(sample: ServerSample, t: T): { text: string; color: string; title: string } {
  const { phase } = sample
  if (phase === 'idle') return { text: '空闲', color: PHASE_COLORS.idle, title: 'SGLang 后端空闲（无排队/运行请求）' }
  if (phase === 'prefill') {
    const w = sample.waitingReqs ?? 0
    const unc = sample.waitingUncachedTokens
    const head = unc !== null && unc > 0
      ? `待算 uncached ~${Math.round(unc / 1000)}K tok`
      : '有请求排队待预填充'
    return {
      text: '预填充',
      color: PHASE_COLORS.prefill,
      title: `SGLang 正在/即将预填充（${head}；等待中 ${w}，运行中 ${sample.runningReqs ?? 0}）`,
    }
  }
  const r = sample.runningReqs ?? 0
  return { text: '解码中', color: PHASE_COLORS.decode, title: `SGLang 正在解码生成（运行中 ${r}，等待中 ${sample.waitingReqs ?? 0}）` }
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

/** KV 段文本：运行占比（随负载变化）+ 驱逐量（常驻显示，0 也显示，避免段宽抖动；池满压力的实际信号）+ Mamba 状态。空闲/池占用是稳态钉死的水平，只在 tooltip。 */
function kvText(sample: ServerSample, t: T): string {
  const evicted = ` ${t('evicted')} ${fmtK(sample.evictedTokensWindow)}`
  const base = `${t('kv')} ${t('running')} ${fmtPct(sample.tokenUsage)}${evicted}`
  return sample.mambaUsage !== null ? `${base} ${t('state')} ${fmtPct(sample.mambaUsage)}` : base
}

/** KV 段 tooltip：运行/缓存/空闲恒等式分解（稳态空闲≈0 为常态）+ 本 tick 驱逐量。 */
function kvTitle(sample: ServerSample): string {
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
function Segment({ text, title, className }: { text: string; title?: string; className?: string }) {
  return <span className={className !== undefined ? `dsg-seg ${className}` : 'dsg-seg'} title={title}>{text}</span>
}

function ServerRow({ sample, multi, t }: { sample: ServerSample; multi: boolean; t: T }) {
  const color = sample.health.kind in KIND_COLORS ? KIND_COLORS[sample.health.kind] : '#9aa0aa'
  const offline = sample.status === 'offline'
  return (
    <>
      {multi && <Segment className="dsg-host" text={shortHost(sample.baseUrl)} />}
      <span className="dsg-model" style={{ color }}>
        <span className="dsg-dot" style={{ backgroundColor: color }} aria-hidden />
        {sample.model ?? t('prefix')}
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
            text={`${t('queue')} ${sample.waitingReqs ?? '—'} · ${t('running')} ${sample.runningReqs ?? '—'}${sample.maxRunningRequests !== null ? `/${sample.maxRunningRequests}` : ''}`}
            title={`等待调度 ${sample.waitingReqs ?? 0} · 运行中 ${sample.runningReqs ?? 0}${sample.maxRunningRequests !== null ? `（上限 ${sample.maxRunningRequests}）` : ''} · 被抢占 ${sample.retractedReqs ?? 0}`}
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
            title={`前缀缓存命中：累计 ${fmtPct(sample.cacheHitRateCum)}（自计数锚点/后端重启以来）· 最近 batch ${fmtPct(sample.cacheHitRate)}（引擎 gauge：decode 阶段恒为 0，仅 prefill 有真实值）`}
          />
          <span className="dsg-sep" aria-hidden>│</span>
          <Segment
            className="dsg-fixed-lat"
            text={`${t('ttft')} ${fmtMs(sample.latency.ttftMs)} · ${sample.genThroughput !== null ? `${sample.genThroughput.toFixed(0)}${t('tps')}` : '—'}`}
            title={`TTFT 窗口均值 ${fmtMs(sample.latency.ttftMs)}（${sample.latency.samples} 个新请求）· 生成吞吐 ${sample.genThroughput !== null ? `${sample.genThroughput.toFixed(1)} tok/s` : '—'}`}
          />
          {sample.spec !== null && sample.spec.acceptLength !== null && (
            <>
              <span className="dsg-sep" aria-hidden>│</span>
              <Segment
                className="dsg-fixed-spec"
                text={`${t('spec')} ${sample.spec.acceptLength.toFixed(2)}`}
                title={`投机解码接受长度 ${sample.spec.acceptLength.toFixed(2)}${sample.spec.acceptRate !== null ? ` · 接受率 ${(sample.spec.acceptRate * 100).toFixed(0)}%` : ''}`}
              />
            </>
          )}
          <span className="dsg-badge" style={{ color }} title={sample.health.detail}>
            {healthLabel(sample.health.kind, t)}
          </span>
        </>
      )}
    </>
  )
}

function ProfileBlock({ profile, t }: { profile: SglangProfile | null; t: T }) {
  if (profile === null || profile.fetchedAt === null) return null
  const rows: Array<[string, string]> = [
    [t('fVersion'), profile.version ?? '—'],
    [t('fModelPath'), profile.modelPath ?? '—'],
    [t('fCtx'), profile.contextLength !== null ? `${Math.round(profile.contextLength / 1024)}K` : '—'],
    [t('fKvDtype'), profile.kvCacheDtype ?? '—'],
    [t('fAttn'), profile.attentionBackend ?? '—'],
    [t('fSpec'), profile.speculativeAlgorithm ?? 'none'],
    [t('fMaxRunning'), profile.maxRunningRequests !== null ? String(profile.maxRunningRequests) : '—'],
    [t('fMemFrac'), profile.memFractionStatic !== null ? profile.memFractionStatic.toFixed(2) : '—'],
    [t('fStatus'), profile.status ?? '—'],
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
  return (
    <div className="dsg-summary" title={`${t('summaryTitle')}（${stats.samples} 个采样点）`}>
      {t('summaryTitle')} {stats.samples} 点：
      {t('running')} 均值/峰值 {stats.avgRunning !== null ? stats.avgRunning.toFixed(1) : '—'}/{stats.maxRunning !== null ? Math.round(stats.maxRunning) : '—'}，
      {t('queue')} 均值 {stats.avgWaiting?.toFixed(1) ?? '—'}，
      {t('kv')} {t('running')} 均值/峰值 {fmtPct(stats.avgTokenUsage)}/{fmtPct(stats.maxTokenUsage)}{stats.evictedTokensTotal !== null && stats.evictedTokensTotal > 0 ? `，窗口内驱逐 ${Math.round(stats.evictedTokensTotal)} tok` : ''}，
      {t('hit')} {fmtPct(stats.avgCacheHitRate)}，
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
      title="近似时间窗 join：SGLang 不暴露逐请求身份。候选 = prefill 时刻仍开放、且开始于事件前 3 分钟内的 DSH 调用；唯一候选 = 精确，多个 = 候选，无候选 = 外部客户端（如评测作业直连）。"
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

export const SglangBar = memo(function SglangBar(props: PropsRuntime<'conversation.composer.dock'> & PropsLocale<typeof NS>) {
  const { t } = props
  const [point, setPoint] = useState<SamplePoint | null>(null)
  const [expanded, setExpanded] = useState(false)
  const [history, setHistory] = useState<SamplePoint[]>([])
  const [profiles, setProfiles] = useState<SglangProfile[]>([])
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

  const servers = point?.servers ?? []
  const multi = servers.length > 1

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
          <Segment text={`${t('prefix')} …`} />
        ) : (
          servers.map((s, i) => (
            <span key={s.baseUrl} className="dsg-row">
              <ServerRow sample={s} multi={multi} t={t} />
            </span>
          ))
        )}
      </button>
      {expanded && (
        <div className="dsg-panel">
          {servers.length === 0 ? (
            <div className="dsg-panel-empty">{t('noData')}</div>
          ) : servers.map((s, i) => (
            <div key={s.baseUrl} className="dsg-server">
              <div className="dsg-panel-title">
                {shortHost(s.baseUrl)}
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
