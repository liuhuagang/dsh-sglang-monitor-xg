/**
 * Locale dictionaries for the client half. zh is the key-set source of
 * truth; en is checked complete against it. The namespace merges into
 * LocaleNamespaceMap so the framework synthesizes the typed `t` seat for
 * registered entries.
 *
 * 引擎标签（SGLang / Strata / Basalt）是专有名词，不走字典。
 *
 * @module dsh-engine-monitor-xg/client/locales
 */

export const NS = 'engine-monitor'

const zh = {
  barLoading: '引擎监控',
  noActive: '无在线本地后端',
  queue: '队列',
  running: '运行',
  phaseIdle: '空闲',
  phasePrefill: '预填充',
  phaseDecode: '解码中',
  phaseLoading: '加载中',
  kv: 'KV',
  cache: '缓存',
  weights: '权重',
  state: '状态',
  evicted: '驱逐',
  pool: '池',
  free: '空',
  kvNa: 'KV 无池口径',
  hit: '命中',
  ttft: 'TTFT',
  tps: 't/s',
  spec: '投机',
  clickHint: '点击查看后端详情与近期采样',
  'health.ok': '正常',
  'health.queued': '排队中',
  'health.evicting': '缓存驱逐',
  'health.memory': '显存压力',
  'health.retract': '抢占中',
  'health.offline': '离线',
  fEngine: '引擎',
  fVersion: '版本',
  fModel: '模型',
  fCtx: '上下文',
  fStatus: '状态',
  summaryTitle: '窗口统计',
  colTime: '时间',
  colRunning: '运行',
  colQueue: '队列',
  colKv: 'KV',
  colEvicted: '驱逐',
  colHit: '命中',
  colHitCum: '累计命中',
  colTtft: 'TTFT',
  colTps: '吞吐',
  colPhase: '阶段',
  colHealth: '状态',
  prefillTitle: 'Prefill 会话归属',
  prefColDone: '完成',
  prefColUncached: 'uncached',
  prefColSession: '会话',
  confExact: '精确',
  prefCandidates: '候选',
  confExternal: '外部',
  inFlightTitle: '在飞 DSH 调用',
  noEvents: '最近无 prefill 事件（TTFT 计数未增长）',
  noInFlight: '无',
  noData: '暂无数据',
  close: '收起',
}

const en: Record<keyof typeof zh, string> = {
  barLoading: 'engine monitor',
  noActive: 'no local backend online',
  queue: 'queue',
  running: 'run',
  phaseIdle: 'idle',
  phasePrefill: 'prefill',
  phaseDecode: 'decode',
  phaseLoading: 'loading',
  kv: 'KV',
  cache: 'cache',
  weights: 'weights',
  state: 'state',
  evicted: 'evict',
  pool: 'pool',
  free: 'free',
  kvNa: 'KV n/a',
  hit: 'hit',
  ttft: 'TTFT',
  tps: 't/s',
  spec: 'spec',
  clickHint: 'click for backend detail & recent samples',
  'health.ok': 'ok',
  'health.queued': 'queued',
  'health.evicting': 'evicting',
  'health.memory': 'memory pressure',
  'health.retract': 'retracting',
  'health.offline': 'offline',
  fEngine: 'engine',
  fVersion: 'version',
  fModel: 'model',
  fCtx: 'ctx',
  fStatus: 'status',
  summaryTitle: 'Window stats',
  colTime: 'time',
  colRunning: 'run',
  colQueue: 'queue',
  colKv: 'KV',
  colEvicted: 'evict',
  colHit: 'hit',
  colHitCum: 'cum hit',
  colTtft: 'TTFT',
  colTps: 'tps',
  colPhase: 'phase',
  colHealth: 'health',
  prefillTitle: 'Prefill session attribution',
  prefColDone: 'done',
  prefColUncached: 'uncached',
  prefColSession: 'session',
  confExact: 'exact',
  prefCandidates: 'candidates',
  confExternal: 'external',
  inFlightTitle: 'in-flight DSH calls',
  noEvents: 'no prefill events (TTFT count not growing)',
  noInFlight: 'none',
  noData: 'no data',
  close: 'close',
}

declare module '@deepseek-ai/dsh-client-ui-slots' {
  interface LocaleNamespaceMap {
    /** dsh-engine-monitor-xg dictionary namespace. */
    'engine-monitor': keyof typeof zh
  }
}

export { zh, en }