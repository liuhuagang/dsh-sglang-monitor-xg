/**
 * dsh-engine-monitor-xg host entry: sampler lifecycle + REST API + the
 * `engine_metrics` tool (and the `sglang_metrics` compatibility alias).
 *
 * The host side provides everything the browser cannot:
 *  1. 轮询各本地推理后端（默认 2s）：引擎自动识别（SGLang / Strata /
 *     Basalt / NInfer，见 engines.ts 适配器层）+ 在役后端自动跟随——本地
 *     引擎单卡分时（切换 = 停旧起新），在线者即在役者，换线无需改配置
 *  2. 健康评估（离线 / 排队中 / 正常；SGLang 另有 抢占中 / 显存压力 /
 *     缓存驱逐——Strata/Basalt 不报告抢占与 KV 池口径，NInfer 的 parked
 *     （KV 租约挂起）映射抢占字段，相应徽标按各自口径触发）
 *  3. 静态配置画像（SGLang /get_model_info + /get_server_info；
 *     Strata/Basalt /health；NInfer /v1/models + /health + /v1/load；
 *     重连时刷新）
 *  4. Prefill 会话归属（近似）：TTFT 计数增量 → prefill 事件（全引擎）；
 *     会话事件流（step/start → assistant/message）维护 DSH 调用台账；
 *     时间窗 + 路由 join 出 精确/多候选/外部 三级归属
 *  5. REST API（底栏轮询）：/engine-monitor/api/{snapshot,history,profile,summary,prefills}
 *  6. JSONL 落盘（~/.dsh/dsh-engine-monitor/）
 *  7. engine_metrics 工具（+ sglang_metrics 兼容别名）：agent 会话内随时
 *     查询后端状态（评测归因；与 dsh-system-monitor-xg 的 system_metrics
 *     互补——那是 GPU 硬件侧，本工具是引擎调度侧 + prefill 会话归属）
 *
 * 会话监听（session/created 批量重放 + session/event 增量）与
 * dsh-session-quality-xg 同构；归属是时间窗近似 join（各引擎均不暴露
 * 逐请求身份），局限见 README「Prefill 会话归属」。
 *
 * @module dsh-engine-monitor-xg
 */

import type { Context } from '@deepseek-ai/cordis'
import { defineTool } from '@deepseek-ai/dsh-tools'
import type { Session, SessionEvent } from '@deepseek-ai/dsh-session'
import type { ServerResponse } from 'node:http'
// Type-only: 拉入 webServer 服务的模块增强（ctx.webServer 类型）。
import type {} from '@deepseek-ai/dsh-host-webserver'
import { ENGINE_LABELS } from './engines.ts'
import { Ledger } from './ledger.ts'
import { windowStats } from './logic.ts'
import { PrefillTrace, type PrefillReport } from './prefill-trace.ts'
import { EngineSampler } from './sampler.ts'
import type { Config, EngineProfile, SamplePoint, SnapshotResponse, WindowStats } from './types.ts'

export const name = 'dsh-engine-monitor-xg'
export const inject = ['webServer', 'tools']

const API_PREFIX = '/engine-monitor/api'

/**
 * 缺省后端候选：XGLLMEval 的本地引擎阵容。四引擎单卡分时（切换 = 停旧
 * 起新），同一时刻至多一个在线——在线者即在役者，监控自动跟随，换线
 * 无需改配置。显式 `servers` 列表覆盖缺省。
 */
const DEFAULT_SERVERS = [
  'http://127.0.0.1:30000', // SGLang（qwen4 主档线）
  'http://127.0.0.1:8081',  // Strata（Flash-Next 线）
  'http://127.0.0.1:8083',  // Basalt（试验线）
  'http://127.0.0.1:8082',  // NInfer（Qwen4-35B-A3B NVFP4 线；stats 同址）
]

export interface HostConfig {
  /** single base URL or a list; default: the known local engine lineup (see DEFAULT_SERVERS) */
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
  if (servers.length === 0) servers = [...DEFAULT_SERVERS]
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

/** 模型可读的纯文本渲染（tool 的 Native 内容）。引擎感知：字段缺失显 —。 */
function formatForModel(value: Record<string, unknown>): string {
  const lines: string[] = []
  const servers = value.servers as SamplePoint['servers']
  const stats = value.stats as WindowStats[]
  const profiles = value.profiles as EngineProfile[]
  lines.push(`时间 ${new Date(value.ts as number).toISOString()}（采样窗口 ${String(value.window)} 个采样点）`)
  if (servers.length === 0) {
    lines.push('尚无采样数据（后端未配置或采样器刚启动）')
  }
  const offline: string[] = []
  servers.forEach((s, i) => {
    const st = stats[i]
    const prof = profiles[i]
    const label = ENGINE_LABELS[s.engine] ?? s.engine
    if (s.status === 'offline') {
      offline.push(`${label} ${s.baseUrl}：${s.error ?? '无法连接'}`)
      return
    }
    lines.push(`── ${label} ${s.baseUrl}（${s.health.label}）──`)
    const specAlgo = prof?.extra['speculative_algorithm']
    // 预填充阶段附工作量信号：SGLang = 待算 uncached token（排队 + 分块
    // prefill 进行中剩余，见 logic.computePhase 注释）；Strata/Basalt =
    // live prefill 吞吐（reading 阶段）
    const uncachedTok = s.waitingUncachedTokens
    const phaseLabel = s.phase === 'loading' ? '加载中'
      : s.phase === 'idle' ? '空闲'
        : s.phase === 'prefill'
          ? (s.engine === 'sglang' && uncachedTok !== null && uncachedTok > 0
              ? `预填充（待算 uncached ~${Math.round(uncachedTok / 1000)}K tok）`
              : s.prefillThroughput !== null
                ? `预填充（~${s.prefillThroughput.toFixed(0)} tok/s 读入）`
                : '预填充')
          : '解码中'
    lines.push(`  模型 ${s.model ?? '—'}，运行 ${fmtNum(s.runningReqs)}${s.maxRunningRequests !== null ? `/${s.maxRunningRequests}` : ''}，排队 ${fmtNum(s.waitingReqs)}${s.retractedReqs !== null && s.retractedReqs > 0 ? `，抢占 ${fmtNum(s.retractedReqs)}` : ''}，阶段 ${phaseLabel}`)
    const kvBits: string[] = []
    if (s.tokenUsage !== null) kvBits.push(`运行 ${fmtPct(s.tokenUsage)}`)
    if (s.numUsedTokens !== null && s.maxTotalTokens !== null) kvBits.push(`tokens ${Math.round(s.numUsedTokens / 1000)}K/${Math.round(s.maxTotalTokens / 1000)}K（${s.engine === 'ninfer' ? '含保留缓存' : '仅运行'}）`)
    if (s.kvFreeTokens !== null) kvBits.push(`空闲 ${Math.round(s.kvFreeTokens / 1000)}K`)
    if (s.evictedTokensWindow !== null && s.evictedTokensWindow > 0) kvBits.push(`本 tick 驱逐 ${Math.round(s.evictedTokensWindow)} tok`)
    if (s.kvCacheGb !== null) kvBits.push(`KV 缓存 ${s.kvCacheGb.toFixed(1)}G`)
    if (s.weightGb !== null) kvBits.push(`权重 ${s.weightGb.toFixed(1)}G`)
    if (s.mambaUsage !== null) kvBits.push(`Mamba 状态 ${fmtPct(s.mambaUsage)}`)
    if (kvBits.length > 0) lines.push(`  KV ${kvBits.join('，')}`)
    const hitBits: string[] = []
    if (s.cacheHitRateCum !== null) hitBits.push(`累计 ${fmtPct(s.cacheHitRateCum)}`)
    if (s.cacheHitRate !== null) hitBits.push(`最近 batch ${fmtPct(s.cacheHitRate)}`)
    if (hitBits.length > 0) lines.push(`  缓存命中 ${hitBits.join(' / ')}`)
    const tput = s.genThroughput !== null ? `${s.genThroughput.toFixed(0)} tok/s` : '—'
    lines.push(`  吞吐 ${tput}${s.prefillThroughput !== null ? `（prefill ${s.prefillThroughput.toFixed(0)} tok/s）` : ''}`)
    lines.push(`  本窗口延迟：TTFT ${fmtMs(s.latency.ttftMs)}，逐 token ${fmtMs(s.latency.itlMs)}，E2E ${fmtMs(s.latency.e2eMs)}${s.latency.queueMs !== null ? `，排队等待 ${fmtMs(s.latency.queueMs)}` : ''}（${s.latency.samples} 个新请求）`)
    if (s.spec !== null) {
      const parts: string[] = []
      if (s.spec.acceptLength !== null) parts.push(`接受长度 ${s.spec.acceptLength.toFixed(2)}`)
      if (s.spec.acceptRate !== null) parts.push(`接受率 ${fmtPct(s.spec.acceptRate)}`)
      if (parts.length > 0) lines.push(`  投机解码：${parts.join('，')}${specAlgo !== undefined ? `（${specAlgo}）` : ''}`)
    } else if (specAlgo !== undefined) {
      lines.push(`  投机解码：${specAlgo}（尚未统计）`)
    }
    if (st !== undefined && st.samples > 1) {
      const kvPart = st.avgTokenUsage !== null || st.maxTokenUsage !== null
        ? `，KV 均值/峰值 ${fmtPct(st.avgTokenUsage)}/${fmtPct(st.maxTokenUsage)}`
        : ''
      const freePart = st.minFreeTokens !== null ? `，空闲最小 ${Math.round(st.minFreeTokens / 1000)}K` : ''
      const evictPart = st.evictedTokensTotal !== null && st.evictedTokensTotal > 0 ? `，窗口内驱逐 ${Math.round(st.evictedTokensTotal)} tok` : ''
      const hitPart = st.avgCacheHitRate !== null ? `，命中均值 ${fmtPct(st.avgCacheHitRate)}` : ''
      lines.push(`  窗口统计（${st.samples} 点）：运行均值 ${st.avgRunning?.toFixed(1) ?? '—'}，排队均值 ${st.avgWaiting?.toFixed(1) ?? '—'}${kvPart}${freePart}${evictPart}${hitPart}，TTFT 均值 ${fmtMs(st.avgTtftMs)}（${st.latencySamples} 点有延迟），吞吐均值 ${st.avgGenThroughput !== null ? `${st.avgGenThroughput.toFixed(0)} tok/s` : '—'}`)
    }
  })
  if (offline.length > 0) {
    lines.push(`离线候选后端（未占卡；单卡分时，起服后自动接管监控）：${offline.join('；')}`)
  }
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
  const sampler = new EngineSampler(config.servers, {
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
    console.log(`[dsh-engine-monitor-xg] sampler started (servers: ${config.servers.join(', ')}; interval ${config.intervalMs}ms, history ${config.historySize}, persist ${config.persist})`)
    return () => sampler.dispose()
  }, 'dsh-engine-monitor-xg: sampler')

  // ---------- Prefill 会话归属：DSH 会话事件 → 调用台账 ----------
  // 与 dsh-session-quality-xg 同构：session/created 批量重放该会话自身事件，
  // session/event 实时增量；监听器异常不得 veto 发布，整体兜底。

  ctx.on('session/created', (session: Session) => {
    try {
      trace.replaySession(String(session.id), session.ownEvents())
    } catch (error) {
      console.warn(`[dsh-engine-monitor-xg] session/created replay failed: ${String(error)}`)
    }
  })

  ctx.on('session/event', (session: Session, event: SessionEvent) => {
    try {
      trace.applyEvent(String(session.id), event)
    } catch (error) {
      console.warn(`[dsh-engine-monitor-xg] session/event listener failed: ${String(error)}`)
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
  }), 'dsh-engine-monitor-xg: rest api')

  // ---------- agent 工具：engine_metrics（主名）+ sglang_metrics（兼容别名） ----------

  const TOOL_DESCRIPTION = '查询本地推理后端（SGLang / Strata / Basalt / NInfer；引擎自动识别、在役后端自动跟随——单卡分时，在线者即在役者）的引擎调度侧状态：在线情况、排队/运行请求数、KV 运行使用率与池占用/空闲余量（SGLang 口径；恒等式：运行 + 可驱逐缓存 + 空闲 = 池，缓存活跃时空闲稳态≈0 属正常，池满压力看驱逐量）、本 tick 驱逐量、Mamba 状态使用率、缓存命中率（累计；SGLang 另有最近 batch 口径）、生成吞吐与 prefill 吞吐、TTFT/逐 token/E2E 延迟（采样窗口均值）、投机解码接受长度/接受率，以及健康评估（离线/排队中/正常等）与窗口统计。Strata/Basalt 不报告 KV token 池、抢占计数与最近 batch 命中（相应字段为 —）。NInfer 口径：KV 池占用含保留缓存镜像（无仅运行口径，tokenUsage 为 —；空闲余量 = LRU 驱逐/挂起前余量）、吞吐为窗口计数器差分、parked（KV 租约挂起）映射抢占字段、无延迟直方图（TTFT/E2E 与 prefill 会话归属对 NInfer 不可用）。' +
    '另附 Prefill 会话归属（时间窗近似 join：每个 prefill 事件 精确→某 DSH 会话 / 多候选 / 外部客户端，及当前在飞的 DSH 调用）——用于回答"引擎正在 Prefill 的是哪个会话"。' +
    '用于推理评测时的后端观测与性能归因（与 system_metrics 的 GPU 硬件侧互补：本工具看队列/显存容量/调度延迟，system_metrics 看算力/带宽/功耗）。'
  const ALIAS_DESCRIPTION = '兼容别名：等同 engine_metrics（监控已泛化为 SGLang / Strata / Basalt / NInfer 多引擎，自动识别并跟随在役本地后端）。'

  /**
   * 两个工具定义共享的选项工厂。`as const` 断言保留 schema 的字面量类型
   * （defineTool 的 const 泛型需要；预构建对象会把 type: 'number' 拓宽成
   * string 而失配 ParameterSchemaSpec / ValueSchemaSpec）。
   */
  const toolOptions = (toolName: string, description: string) => ({
    name: toolName,
    description,
    parameters: {
      window: { type: 'number' as const, description: '统计窗口（采样点条数，默认 30，最大 300）；采样间隔由插件配置决定（默认 2s/点）' },
    },
    output: {
      schema: {
        type: 'object' as const,
        additionalProperties: false as const,
        properties: {
          ts: { type: 'number' as const },
          window: { type: 'number' as const },
          now: { type: 'json' as const, description: '最新采样点 { ts, servers: [...] } 或 null' },
          servers: { type: 'array' as const, description: '每个后端候选的最新采样（ServerSample 数组，含 engine 字段）' },
          profiles: { type: 'array' as const, description: '每个后端候选的静态配置画像' },
          stats: { type: 'array' as const, description: '每个后端候选在 window 内的窗口统计' },
          prefills: {
            type: 'json' as const,
            description:
              'Prefill 会话归属报告：events（最近 prefill 事件 + 候选会话 + 置信度 exact/ambiguous/external，最新在前）+ inFlight（当前在飞的 DSH 会话模型调用）',
          },
        },
      },
      render: (_args: unknown, value: Record<string, unknown>) => [{ type: 'text' as const, text: formatForModel(value) }],
    },
    execute: async (args: { window?: number }) => {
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
  })

  ctx.effect(() => ctx.tools.register(defineTool(toolOptions('engine_metrics', TOOL_DESCRIPTION))), 'dsh-engine-monitor-xg: engine_metrics tool')

  ctx.effect(() => ctx.tools.register(defineTool(toolOptions('sglang_metrics', ALIAS_DESCRIPTION))), 'dsh-engine-monitor-xg: sglang_metrics alias')
}