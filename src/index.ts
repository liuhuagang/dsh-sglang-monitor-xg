/**
 * dsh-sglang-monitor-xg host entry: sampler lifecycle + REST API + the
 * `sglang_metrics` tool.
 *
 * The host side provides everything the browser cannot:
 *  1. 轮询各 SGLang 后端（/v1/loads + /metrics，默认 2s）：
 *     排队/运行/被抢占请求数、KV 与 Mamba 状态使用率、
 *     缓存命中率（最近 batch + 进程累计）、
 *     生成吞吐、TTFT/逐 token/E2E/排队延迟（采样窗口均值）、
 *     投机解码接受长度/接受率
 *  2. 健康评估（离线 / 抢占中 / 显存压力 / 排队中 / 正常）
 *  3. 静态配置画像（/get_model_info + /get_server_info，重连时刷新）
 *  4. Prefill 会话归属（近似）：TTFT 计数增量 → prefill 事件；
 *     会话事件流（step/start → assistant/message）维护 DSH 调用台账；
 *     时间窗 + 路由 join 出 精确/多候选/外部 三级归属
 *  5. REST API（底栏轮询）：/sglang-monitor/api/{snapshot,history,profile,summary,prefills}
 *  6. JSONL 落盘（~/.dsh/dsh-sglang-monitor/）
 *  7. sglang_metrics 工具：agent 会话内随时查询后端状态（评测归因；
 *     与 dsh-system-monitor-xg 的 system_metrics 互补——那是 GPU 硬件侧，
 *     本工具是引擎调度侧 + prefill 会话归属）
 *
 * 会话监听（session/created 批量重放 + session/event 增量）与
 * dsh-session-quality-xg 同构；归属是时间窗近似 join（SGLang 不暴露
 * 逐请求身份），局限见 README「Prefill 会话归属」。
 *
 * @module dsh-sglang-monitor-xg
 */

import type { Context } from '@deepseek-ai/cordis'
import { defineTool } from '@deepseek-ai/dsh-tools'
import type { Session, SessionEvent } from '@deepseek-ai/dsh-session'
import type { ServerResponse } from 'node:http'
// Type-only: 拉入 webServer 服务的模块增强（ctx.webServer 类型）。
import type {} from '@deepseek-ai/dsh-host-webserver'
import { Ledger } from './ledger.ts'
import { windowStats } from './logic.ts'
import { PrefillTrace, type PrefillReport } from './prefill-trace.ts'
import { SglangSampler } from './sampler.ts'
import type { Config, SamplePoint, SnapshotResponse, SglangProfile, WindowStats } from './types.ts'

export const name = 'dsh-sglang-monitor-xg'
export const inject = ['webServer', 'tools']

const API_PREFIX = '/sglang-monitor/api'

export interface HostConfig {
  /** single base URL or a list; default: local XGLLMEval SGLang backend */
  servers?: string | string[]
  intervalMs?: number
  historySize?: number
  persist?: boolean
  timeoutMs?: number
}

function normalizeServers(raw: string | string[] | undefined): string[] {
  if (typeof raw === 'string') {
    const t = raw.trim()
    return t === '' ? [] : [t]
  }
  if (Array.isArray(raw)) return raw.map(s => String(s).trim()).filter(s => s !== '')
  return []
}

function resolveConfig(raw: HostConfig | undefined): Config {
  let servers = normalizeServers(raw?.servers)
  if (servers.length === 0) servers = ['http://127.0.0.1:30000']
  return {
    servers,
    intervalMs: Math.max(500, Math.min(60_000, raw?.intervalMs ?? 2000)),
    historySize: Math.max(60, Math.min(86_400, raw?.historySize ?? 1800)),
    persist: raw?.persist ?? true,
    timeoutMs: Math.max(500, Math.min(30_000, raw?.timeoutMs ?? 3000)),
  }
}

function json(res: ServerResponse, status: number, body: unknown): void {
  const text = JSON.stringify(body)
  // Connection: close —— 每次响应独立连接，避免 webserver 5s keep-alive
  // 留下半开 socket 导致浏览器池化请求挂死（dsh-status-bar 社区踩坑结论）。
  res.writeHead(status, {
    'content-type': 'application/json; charset=utf-8',
    'cache-control': 'no-store',
    'connection': 'close',
  })
  res.end(text)
}

function fmtPct(x: number | null): string {
  return x === null ? '—' : `${(x * 100).toFixed(0)}%`
}

function fmtMs(x: number | null): string {
  if (x === null) return '—'
  return x >= 1000 ? `${(x / 1000).toFixed(1)}s` : `${x.toFixed(0)}ms`
}

function fmtNum(x: number | null): string {
  return x === null ? '—' : String(Math.round(x))
}

/** 模型可读的纯文本渲染（tool 的 Native 内容）。 */
function formatForModel(value: Record<string, unknown>): string {
  const lines: string[] = []
  const now = value.now as SamplePoint | null
  const servers = value.servers as SamplePoint['servers'] | []
  const stats = value.stats as WindowStats[]
  const profiles = value.profiles as SglangProfile[]
  lines.push(`时间 ${new Date(value.ts as number).toISOString()}（采样窗口 ${String(value.window)} 个采样点）`)
  if (servers.length === 0) {
    lines.push('尚无采样数据（后端未配置或采样器刚启动）')
    if (now === null) return lines.join('\n')
  }
  servers.forEach((s, i) => {
    const st = stats[i]
    lines.push(`── ${s.baseUrl}（${s.health.label}）──`)
    if (s.status === 'offline') {
      lines.push(`  离线：${s.error ?? '无法连接'}`)
      return
    }
    const specAlgo = profiles[i]?.speculativeAlgorithm
    // 预填充阶段附待算 uncached token 量（排队 + 分块 prefill 进行中剩余，
    // 见 logic.computePhase 注释）——长冷 prefill 期间运行/排队均为 0，
    // 该量是唯一直接可见的 prefill 进行中信号
    const uncachedTok = s.waitingUncachedTokens
    const phaseLabel = s.phase === 'idle' ? '空闲'
      : s.phase === 'prefill'
        ? (uncachedTok !== null && uncachedTok > 0
            ? `预填充（待算 uncached ~${Math.round(uncachedTok / 1000)}K tok）`
            : '预填充')
        : '解码中'
    lines.push(`  模型 ${s.model ?? '—'}，运行 ${fmtNum(s.runningReqs)}/${fmtNum(s.maxRunningRequests)}，排队 ${fmtNum(s.waitingReqs)}，抢占 ${fmtNum(s.retractedReqs)}，阶段 ${phaseLabel}`)
    const freePart = s.kvFreeTokens !== null
      ? `，空闲 ${Math.round(s.kvFreeTokens / 1000)}K${s.kvEvictableTokens !== null && s.numUsedTokens !== null && s.maxTotalTokens !== null ? `（运行 ${Math.round(s.numUsedTokens / 1000)}K + 可驱逐缓存 ${Math.round(s.kvEvictableTokens / 1000)}K / 池 ${Math.round(s.maxTotalTokens / 1000)}K）` : ''}`
      : ''
    const evictPart = s.evictedTokensWindow !== null && s.evictedTokensWindow > 0
      ? `，本 tick 驱逐 ${Math.round(s.evictedTokensWindow)} tok`
      : ''
    lines.push(`  KV 运行 ${fmtPct(s.tokenUsage)}${s.numUsedTokens !== null && s.maxTotalTokens !== null ? `（${Math.round(s.numUsedTokens / 1000)}K/${Math.round(s.maxTotalTokens / 1000)}K tokens，仅运行请求）` : ''}${freePart}${evictPart}，Mamba 状态 ${fmtPct(s.mambaUsage)}，缓存命中 ${fmtPct(s.cacheHitRate)}（最近 batch）/ 累计 ${fmtPct(s.cacheHitRateCum)}，吞吐 ${s.genThroughput !== null ? `${s.genThroughput.toFixed(0)} tok/s` : '—'}`)
    lines.push(`  本窗口延迟：TTFT ${fmtMs(s.latency.ttftMs)}，逐 token ${fmtMs(s.latency.itlMs)}，E2E ${fmtMs(s.latency.e2eMs)}，排队等待 ${fmtMs(s.latency.queueMs)}（${s.latency.samples} 个新请求）`)
    if (s.spec !== null) {
      lines.push(`  投机解码：接受长度 ${s.spec.acceptLength !== null ? s.spec.acceptLength.toFixed(2) : '—'}，接受率 ${fmtPct(s.spec.acceptRate)}${specAlgo !== null ? `（${specAlgo}）` : ''}`)
    } else if (specAlgo !== null) {
      lines.push(`  投机解码：${specAlgo}（尚未统计）`)
    }
    if (st !== undefined && st.samples > 1) {
      lines.push(`  窗口统计（${st.samples} 点）：运行均值 ${st.avgRunning?.toFixed(1) ?? '—'}，排队均值 ${st.avgWaiting?.toFixed(1) ?? '—'}，KV 均值/峰值 ${fmtPct(st.avgTokenUsage)}/${fmtPct(st.maxTokenUsage)}${st.minFreeTokens !== null ? `，空闲最小 ${Math.round(st.minFreeTokens / 1000)}K` : ''}${st.evictedTokensTotal !== null && st.evictedTokensTotal > 0 ? `，窗口内驱逐 ${Math.round(st.evictedTokensTotal)} tok` : ''}，命中均值 ${fmtPct(st.avgCacheHitRate)}，TTFT 均值 ${fmtMs(st.avgTtftMs)}（${st.latencySamples} 点有延迟），吞吐均值 ${st.avgGenThroughput !== null ? `${st.avgGenThroughput.toFixed(0)} tok/s` : '—'}`)
    }
  })
  const report = value.prefills as PrefillReport | undefined
  if (report !== undefined) {
    if (report.events.length > 0) {
      lines.push(`── Prefill 归属（最近 ${report.events.length} 个事件，时间窗近似 join）──`)
      for (const a of report.events.slice(0, 5)) {
        const size = a.event.uncachedTokens !== null
          ? `uncached ${a.event.uncachedTokens}tok${a.event.uncachedRequests !== null && a.event.uncachedRequests > 1 ? `（${a.event.uncachedRequests} 个请求完成）` : ''}`
          : 'uncached 未知（本 tick 无请求完成）'
        const who = a.session !== null
          ? `会话「${a.session.title ?? a.session.id}」`
          : a.confidence === 'ambiguous'
            ? `${a.candidates.length} 个候选会话（${a.candidates.map(c => c.title ?? c.sessionId).join('、')}）`
            : '外部客户端（无 DSH 会话候选，如评测作业直连）'
        const conf = a.confidence === 'exact' ? '精确' : a.confidence === 'ambiguous' ? '多候选' : '外部'
        lines.push(`- ${new Date(a.event.ts).toISOString()} prefill +${a.event.completions} ${size} → ${conf}：${who}`)
      }
    }
    if (report.inFlight.length > 0) {
      const parts = report.inFlight.slice(0, 8).map(c =>
        `${c.title ?? c.sessionId.slice(0, 8)}（${Math.round(c.waitingMs / 1000)}s${c.model !== null ? ` · ${c.model}` : ''}）`)
      lines.push(`在飞 DSH 调用 ${report.inFlight.length}：${parts.join(' · ')}`)
    }
  }
  return lines.join('\n')
}

export function apply(ctx: Context, rawConfig?: HostConfig): void {
  const config = resolveConfig(rawConfig)
  const ledger = config.persist ? new Ledger() : null
  const trace = new PrefillTrace()
  const sampler = new SglangSampler(config.servers, {
    intervalMs: config.intervalMs,
    historySize: config.historySize,
    timeoutMs: config.timeoutMs,
    onPoint: point => {
      ledger?.recordPoint(point)
      trace.recordPoint(point)
    },
  })

  ctx.effect(() => {
    sampler.start()
    console.log(`[dsh-sglang-monitor-xg] sampler started (servers: ${config.servers.join(', ')}; interval ${config.intervalMs}ms, history ${config.historySize}, persist ${config.persist})`)
    return () => sampler.dispose()
  }, 'dsh-sglang-monitor-xg: sampler')

  // ---------- Prefill 会话归属：DSH 会话事件 → 调用台账 ----------
  // 与 dsh-session-quality-xg 同构：session/created 批量重放该会话自身事件，
  // session/event 实时增量；监听器异常不得 veto 发布，整体兜底。

  ctx.on('session/created', (session: Session) => {
    try {
      trace.replaySession(String(session.id), session.ownEvents())
    } catch (error) {
      console.warn(`[dsh-sglang-monitor-xg] session/created replay failed: ${String(error)}`)
    }
  })

  ctx.on('session/event', (session: Session, event: SessionEvent) => {
    try {
      trace.applyEvent(String(session.id), event)
    } catch (error) {
      console.warn(`[dsh-sglang-monitor-xg] session/event listener failed: ${String(error)}`)
    }
  })

  ctx.effect(() => ctx.webServer.register({
    kind: 'prefix',
    path: API_PREFIX,
    handler: async (req, res) => {
      const url = new URL(req.url ?? '/', 'http://127.0.0.1')
      const path = url.pathname
      if (path === `${API_PREFIX}/snapshot`) {
        const body: SnapshotResponse = { now: sampler.latest() }
        json(res, 200, body)
        return
      }
      if (path === `${API_PREFIX}/history`) {
        const raw = Number(url.searchParams.get('window') ?? '120')
        const window = Number.isInteger(raw) && raw > 0 ? Math.min(raw, config.historySize) : 120
        json(res, 200, { history: sampler.historySlice(window) })
        return
      }
      if (path === `${API_PREFIX}/profile`) {
        json(res, 200, { profiles: sampler.profiles() })
        return
      }
      if (path === `${API_PREFIX}/summary`) {
        const raw = Number(url.searchParams.get('window') ?? '60')
        const window = Number.isInteger(raw) && raw > 0 ? Math.min(raw, config.historySize) : 60
        const summaries = config.servers.map(baseUrl =>
          windowStats(sampler.serverHistory(baseUrl, window), window))
        json(res, 200, { summaries })
        return
      }
      if (path === `${API_PREFIX}/prefills`) {
        const raw = Number(url.searchParams.get('window') ?? '30')
        const window = Number.isInteger(raw) && raw > 0 ? Math.min(raw, 300) : 30
        json(res, 200, trace.report(window))
        return
      }
      json(res, 404, { error: 'not-found' })
    },
  }), 'dsh-sglang-monitor-xg: rest api')

  ctx.effect(() => ctx.tools.register(defineTool({
    name: 'sglang_metrics',
    description: '查询本地 SGLang 推理后端（/v1/loads + /metrics）的引擎调度侧状态：在线情况、排队/运行/被抢占请求数、KV 运行使用率与池占用/空闲余量（恒等式：运行 + 可驱逐缓存 + 空闲 = 池；缓存活跃时空闲稳态≈0，属正常，池满压力看驱逐量）、本 tick 驱逐量、Mamba 状态使用率、缓存命中率（最近 batch + 进程累计）、生成吞吐、TTFT/逐 token/E2E/排队延迟（采样窗口均值）、投机解码接受长度/接受率，以及健康评估（离线/抢占中/显存压力/缓存驱逐/排队中/正常）与窗口统计。' +
      '另附 Prefill 会话归属（时间窗近似 join：每个 prefill 事件 精确→某 DSH 会话 / 多候选 / 外部客户端，及当前在飞的 DSH 调用）——用于回答"SGLang 正在 Prefill 的是哪个会话"。' +
      '用于推理评测时的后端观测与性能归因（与 system_metrics 的 GPU 硬件侧互补：本工具看队列/显存容量/调度延迟，system_metrics 看算力/带宽/功耗）。',
    parameters: {
      window: { type: 'number', description: '统计窗口（采样点条数，默认 30，最大 300）；采样间隔由插件配置决定（默认 2s/点）' },
    },
    output: {
      schema: {
        type: 'object',
        additionalProperties: false,
        properties: {
          ts: { type: 'number' },
          window: { type: 'number' },
          now: { type: 'json', description: '最新采样点 { ts, servers: [...] } 或 null' },
          servers: { type: 'array', description: '每个后端的最新采样（ServerSample 数组）' },
          profiles: { type: 'array', description: '每个后端的静态配置画像' },
          stats: { type: 'array', description: '每个后端在 window 内的窗口统计' },
          prefills: {
            type: 'json',
            description:
              'Prefill 会话归属报告：events（最近 prefill 事件 + 候选会话 + 置信度 exact/ambiguous/external，最新在前）+ inFlight（当前在飞的 DSH 会话模型调用）',
          },
        },
      },
      render: (_args, value) => [{ type: 'text', text: formatForModel(value) }],
    },
    async execute(args) {
      const window = Math.max(1, Math.min(Math.trunc(args.window ?? 30), 300))
      const now = sampler.latest()
      const servers = now?.servers ?? []
      const stats = config.servers.map(baseUrl =>
        windowStats(sampler.serverHistory(baseUrl, window), window))
      return {
        ts: now?.ts ?? Date.now(),
        window,
        now: now ?? null,
        servers,
        profiles: sampler.profiles(),
        stats,
        prefills: trace.report(10),
      }
    },
  })), 'dsh-sglang-monitor-xg: sglang_metrics tool')
}
