/**
 * Unit tests for the pure logic layer of dsh-engine-monitor-xg:
 * Prometheus parsing, histogram windows, cumulative prefill hit rate
 * (SGLang mode counters + family counter pair), cross-rank gauge selection,
 * /v1/loads aggregation, KV pool occupancy + eviction counter, health
 * assessment, sample assembly (sglang / family / ninfer / offline), window
 * stats, engine adapters (identify + Strata/Basalt extraction + JSON
 * fallback + NInfer /stats + /metrics) and family spec/prefill-event
 * composition.
 *
 * Runnable without any cordis machinery: `node --test tests/logic.spec.mjs`.
 * The modules under test are pure functions over plain JSON / strings.
 */

import { test } from 'node:test'
import assert from 'node:assert/strict'
import {
  aggregateLoads,
  assessHealth,
  attributePrefills,
  buildFamilySample,
  buildNinferSample,
  buildOfflineSample,
  buildServerSample,
  canonicalSeries,
  computePhase,
  counterDelta,
  evictionSince,
  extractGauges,
  familyUncachedDelta,
  firstTokenTimeFromStream,
  histogramWindows,
  kvFreeTokens,
  latencyFromWindows,
  ledgerApplyEvent,
  ledgerFinalizeOpen,
  ledgerPruneStale,
  newCallLedger,
  pairRate,
  pairStep,
  parsePrometheus,
  poolUsage,
  prefillEventsSince,
  prefillHitCumulative,
  prefillHitRate,
  specStepFrom,
  tokenRatesSince,
  windowStats,
} from '../lib/logic.js'
import {
  BASALT_LATENCY,
  ENGINE_LABELS,
  SGLANG_LATENCY,
  STRATA_LATENCY,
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
  phaseFromState,
} from '../lib/engines.js'

/** A realistic metrics snippet (labels as emitted by SGLang 0.5.18). */
const METRICS = `
# HELP sglang:num_running_reqs Number of running requests.
# TYPE sglang:num_running_reqs gauge
sglang:num_running_reqs{engine_type="unified",model_name="qwen3.8-27b",moe_ep_rank="0",pid="943",pp_rank="0",tp_rank="0"} 2.0
sglang:num_running_reqs{engine_type="unified",model_name="qwen3.8-27b",moe_ep_rank="0",pid="943",pp_rank="0",tp_rank="1"} 2.0
sglang:num_queue_reqs{engine_type="unified",model_name="qwen3.8-27b",moe_ep_rank="0",pp_rank="0",tp_rank="0"} 1.0
sglang:num_retracted_reqs{engine_type="unified",model_name="qwen3.8-27b",moe_ep_rank="0",pp_rank="0",tp_rank="0"} 3.0
sglang:token_usage{engine_type="unified",model_name="qwen3.8-27b",tp_rank="0",pp_rank="0"} 0.81
sglang:token_usage{engine_type="unified",model_name="qwen3.8-27b",tp_rank="1",pp_rank="0"} 0.77
sglang:mamba_usage{engine_type="unified",model_name="qwen3.8-27b",tp_rank="0",pp_rank="0"} 0.62
sglang:num_used_tokens{engine_type="unified",model_name="qwen3.8-27b",tp_rank="0",pp_rank="0"} 810000.0
sglang:max_total_num_tokens{engine_type="unified",model_name="qwen3.8-27b",tp_rank="0",pp_rank="0"} 1.00624e+06
sglang:kv_evictable_tokens{engine_type="unified",model_name="qwen3.8-27b",tp_rank="0",pp_rank="0"} 100000.0
sglang:weight_memory_usage_gb{engine_type="unified",model_name="qwen3.8-27b",tp_rank="0",pp_rank="0"} 21.84
sglang:kv_cache_memory_usage_gb{engine_type="unified",model_name="qwen3.8-27b",tp_rank="0",pp_rank="0"} 30.71
sglang:cache_hit_rate{engine_type="unified",model_name="qwen3.8-27b",tp_rank="0",pp_rank="0"} 0.45
sglang:gen_throughput{engine_type="unified",model_name="qwen3.8-27b",tp_rank="0",pp_rank="0"} 45.5
sglang:spec_accept_length{engine_type="unified",model_name="qwen3.8-27b",tp_rank="0",pp_rank="0"} 3.42
sglang:spec_accept_rate{engine_type="unified",model_name="qwen3.8-27b",tp_rank="0",pp_rank="0"} 0.35
sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="true",le="0.1",model_name="qwen3.8-27b"} 5.0
sglang:time_to_first_token_seconds_sum{engine_type="unified",is_streaming="true",model_name="qwen3.8-27b"} 20.709
sglang:time_to_first_token_seconds_count{engine_type="unified",is_streaming="true",model_name="qwen3.8-27b"} 38.0
sglang:inter_token_latency_seconds_sum{engine_type="unified",is_streaming="true",model_name="qwen3.8-27b"} 42.0
sglang:inter_token_latency_seconds_count{engine_type="unified",is_streaming="true",model_name="qwen3.8-27b"} 1000.0
sglang:e2e_request_latency_seconds_sum{engine_type="unified",is_streaming="true",model_name="qwen3.8-27b"} 100.0
sglang:e2e_request_latency_seconds_count{engine_type="unified",is_streaming="true",model_name="qwen3.8-27b"} 10.0
sglang:queue_time_seconds_sum{engine_type="unified",is_streaming="true",model_name="qwen3.8-27b"} 3.0
sglang:queue_time_seconds_count{engine_type="unified",is_streaming="true",model_name="qwen3.8-27b"} 10.0
`

test('parsePrometheus: gauges keep per-rank series', () => {
  const parsed = parsePrometheus(METRICS)
  assert.equal(parsed.gauges['sglang:num_running_reqs'].length, 2)
  assert.equal(parsed.gauges['sglang:num_running_reqs'][0].value, 2)
  assert.equal(parsed.gauges['sglang:num_running_reqs'][0].labels.tp_rank, '0')
  assert.equal(parsed.gauges['sglang:token_usage'][0].value, 0.81)
  // exponential form
  assert.equal(parsed.gauges['sglang:max_total_num_tokens'][0].value, 1_006_240)
  // HELP/TYPE/bucket lines must not leak into gauges
  assert.equal(parsed.gauges['sglang:time_to_first_token_seconds_bucket'], undefined)
  assert.equal(parsed.gauges['sglang:HELP'], undefined)
})

test('parsePrometheus: histogram sum/count merge per label set', () => {
  const parsed = parsePrometheus(METRICS)
  const ttft = parsed.histograms['sglang:time_to_first_token_seconds']
  assert.equal(ttft.length, 1)
  assert.equal(ttft[0].sum, 20.709)
  assert.equal(ttft[0].count, 38)
  assert.equal(ttft[0].labels.is_streaming, 'true')
})

test('parsePrometheus: label values may contain spaces and escaped quotes', () => {
  // Basalt model ids carry spaces ("Qwen3.8-Flash-Next NVIDIA-NVFP4") —
  // the old first-space split dropped such lines entirely
  const parsed = parsePrometheus('basalt_requests_running{model_name="Qwen3.8-Flash-Next NVIDIA-NVFP4",gpu="0"} 2\n')
  const s = parsed.gauges['basalt_requests_running'][0]
  assert.equal(s.value, 2)
  assert.equal(s.labels.model_name, 'Qwen3.8-Flash-Next NVIDIA-NVFP4')
  assert.equal(s.labels.gpu, '0')
  // a } inside a quoted value does not end the label block early
  const odd = parsePrometheus('foo{le="a}b",x="y"} 1\n')
  assert.equal(odd.gauges['foo'][0].labels.le, 'a}b')
  assert.equal(odd.gauges['foo'][0].value, 1)
})

test('canonicalSeries: prefers tp/pp/ep rank 0, falls back to first', () => {
  const series = [
    { labels: { tp_rank: '1', pp_rank: '0', moe_ep_rank: '0' }, value: 9 },
    { labels: { tp_rank: '0', pp_rank: '0', moe_ep_rank: '0' }, value: 2 },
  ]
  assert.equal(canonicalSeries(series)?.value, 2)
  const unlabeled = [{ labels: { model_name: 'm' }, value: 7 }]
  assert.equal(canonicalSeries(unlabeled)?.value, 7)
  assert.equal(canonicalSeries([]), null)
})

test('extractGauges: canonical counters, worst-case usage', () => {
  const g = extractGauges(parsePrometheus(METRICS))
  assert.equal(g.running, 2)
  assert.equal(g.queue, 1)
  assert.equal(g.retracted, 3)
  assert.equal(g.numUsedTokens, 810_000)
  assert.equal(g.maxTotalTokens, 1_006_240)
  assert.equal(g.kvEvictableTokens, 100_000)
  assert.equal(g.weightGb, 21.84)
  assert.equal(g.kvCacheGb, 30.71)
  // token_usage: max across ranks (0.81 vs 0.77)
  assert.ok(Math.abs(g.tokenUsage - 0.81) < 1e-9)
  assert.equal(g.mambaUsage, 0.62)
  assert.ok(Math.abs(g.cacheHitRate - 0.45) < 1e-9)
  assert.equal(g.genThroughput, 45.5)
  assert.ok(Math.abs(g.specAcceptLength - 3.42) < 1e-9)
})

test('histogramWindows: window means from counter deltas', () => {
  const prev = {
    'sglang:time_to_first_token_seconds': { sum: 10, count: 10 },
    'sglang:e2e_request_latency_seconds': { sum: 50, count: 5 },
  }
  const { windows, baseline } = histogramWindows(prev, parsePrometheus(METRICS))
  // TTFT: Δsum = 20.709 - 10 = 10.709, Δcount = 38 - 10 = 28 → 0.38246...s
  assert.ok(Math.abs(windows['sglang:time_to_first_token_seconds'].mean - 10.709 / 28) < 1e-12)
  assert.equal(windows['sglang:time_to_first_token_seconds'].count, 28)
  // E2E: Δsum = 100 - 50, Δcount = 10 - 5 → 10s
  assert.ok(Math.abs(windows['sglang:e2e_request_latency_seconds'].mean - 10) < 1e-12)
  // ITL/queue had no baseline in `prev` → null window, but baseline recorded
  assert.equal(windows['sglang:inter_token_latency_seconds'].mean, null)
  assert.ok(baseline['sglang:inter_token_latency_seconds'] !== undefined)
})

test('histogramWindows: counter reset and no-new-samples yield null', () => {
  const parsed = parsePrometheus(METRICS)
  const { baseline } = histogramWindows(null, parsed)
  const reduced = parsePrometheus(METRICS.replace('38.0', '10.0'))
  // reset: count goes backwards (server restart) → null, baseline re-anchors
  const reset = histogramWindows(baseline, reduced)
  assert.equal(reset.windows['sglang:time_to_first_token_seconds'].mean, null)
  assert.equal(reset.windows['sglang:time_to_first_token_seconds'].count, 0)
  // unchanged: Δcount = 0 → null
  const idle = histogramWindows(reset.baseline, reduced)
  assert.equal(idle.windows['sglang:time_to_first_token_seconds'].mean, null)
})

test('latencyFromWindows: ms conversion and sample count', () => {
  const windows = {
    'sglang:time_to_first_token_seconds': { mean: 0.5, count: 2 },
    'sglang:e2e_request_latency_seconds': { mean: 1.2, count: 2 },
    'sglang:inter_token_latency_seconds': { mean: 0.02, count: 2 },
    'sglang:queue_time_seconds': { mean: null, count: 0 },
  }
  const l = latencyFromWindows(windows, SGLANG_LATENCY)
  assert.equal(l.ttftMs, 500)
  assert.equal(l.e2eMs, 1200)
  assert.equal(l.itlMs, 20)
  assert.equal(l.queueMs, null)
  assert.equal(l.samples, 2)
})

test('latencyFromWindows: family engines map their own histogram names (no queue histogram)', () => {
  const l = latencyFromWindows({
    'vllm:time_to_first_token_seconds': { mean: 0.5, count: 2 },
    'vllm:inter_token_latency_seconds': { mean: 0.005, count: 2 },
    'vllm:e2e_request_latency_seconds': { mean: 1.2, count: 2 },
  }, STRATA_LATENCY)
  assert.equal(l.ttftMs, 500)
  assert.equal(l.itlMs, 5)
  assert.equal(l.e2eMs, 1200)
  assert.equal(l.queueMs, null) // Strata exposes no queue-time histogram
  const b = latencyFromWindows({
    'basalt_time_to_first_token_seconds': { mean: 0.25, count: 1 },
    'basalt_time_per_output_token_seconds': { mean: 0.003, count: 1 },
    'basalt_request_duration_seconds': { mean: 2.0, count: 1 },
  }, BASALT_LATENCY)
  assert.equal(b.ttftMs, 250)
  assert.equal(b.itlMs, 3)
  assert.equal(b.e2eMs, 2000)
  assert.equal(b.queueMs, null)
})

/** Prefill effective-token counters (as emitted by SGLang 0.5.18). */
const PREFILL = (input, deviceHit, hostHit, storageHit, extra = '') => `
sglang:prefill_effective_tokens_total{engine_type="unified",model_name="qwen3.8-27b",mode="input",pp_rank="0",tp_rank="0"} ${input}
sglang:prefill_effective_tokens_total{engine_type="unified",model_name="qwen3.8-27b",mode="device_hit",pp_rank="0",tp_rank="0"} ${deviceHit}
sglang:prefill_effective_tokens_total{engine_type="unified",model_name="qwen3.8-27b",mode="host_hit",pp_rank="0",tp_rank="0"} ${hostHit}
sglang:prefill_effective_tokens_total{engine_type="unified",model_name="qwen3.8-27b",mode="storage_hit",pp_rank="0",tp_rank="0"} ${storageHit}
${extra}
`

test('prefillHitCumulative: first observation anchors baseline, rate null', () => {
  const s = prefillHitCumulative(null, parsePrometheus(PREFILL(500, 1500, 0, 0)))
  assert.equal(s.input, 0)
  assert.equal(s.hit, 0)
  assert.equal(s.baseline.input, 500)
  assert.equal(s.baseline.device_hit, 1500)
  assert.equal(prefillHitRate(s), null)
})

test('prefillHitCumulative: deltas accumulate, rank series summed', () => {
  const s0 = prefillHitCumulative(null, parsePrometheus(PREFILL(500, 1500, 0, 0)))
  const tp1 = `
sglang:prefill_effective_tokens_total{engine_type="unified",model_name="qwen3.8-27b",mode="input",pp_rank="0",tp_rank="1"} 50
sglang:prefill_effective_tokens_total{engine_type="unified",model_name="qwen3.8-27b",mode="device_hit",pp_rank="0",tp_rank="1"} 100
`
  // tp0: input 1000 / device 3500 / host 100; tp1: input 50 / device 100
  const s1 = prefillHitCumulative(s0, parsePrometheus(PREFILL(1000, 3500, 100, 0, tp1)))
  // input: (1000 + 50) - 500 = 550; hit: (3500 + 100 - 1500) + 100 + 0 = 2200
  assert.equal(s1.input, 550)
  assert.equal(s1.hit, 2200)
  assert.ok(Math.abs(prefillHitRate(s1) - 0.8) < 1e-12) // 2200 / 2750
})

test('prefillHitCumulative: counter regression (restart) re-anchors, totals cleared', () => {
  const s0 = prefillHitCumulative(null, parsePrometheus(PREFILL(500, 1500, 0, 0)))
  const s1 = prefillHitCumulative(s0, parsePrometheus(PREFILL(1000, 3500, 0, 0)))
  assert.ok(prefillHitRate(s1) !== null)
  const s2 = prefillHitCumulative(s1, parsePrometheus(PREFILL(10, 0, 0, 0)))
  assert.equal(s2.input, 0)
  assert.equal(s2.hit, 0)
  assert.equal(s2.baseline.input, 10)
  assert.equal(prefillHitRate(s2), null)
})

test('prefillHitCumulative: counter absent (older engine) carries previous state', () => {
  const s0 = prefillHitCumulative(null, parsePrometheus(PREFILL(500, 1500, 0, 0)))
  const s1 = prefillHitCumulative(s0, parsePrometheus(PREFILL(1000, 3500, 0, 0)))
  const carried = prefillHitCumulative(s1, parsePrometheus(METRICS)) // no prefill counter lines
  assert.equal(carried.input, s1.input)
  assert.equal(carried.hit, s1.hit)
  assert.equal(carried.baseline, s1.baseline)
  assert.equal(prefillHitRate(carried), prefillHitRate(s1))
})

const LOADS = {
  timestamp: '2026-09-03T22:21:57.353801+00:00',
  version: '0.5.18',
  accelerator: 'NVIDIA RTX PRO 6000 Blackwell Workstation Edition',
  num_accelerators: 1,
  loads: [
    {
      timestamp: 1788474117.3534367,
      dp_rank: 0,
      num_running_reqs: 2,
      num_waiting_reqs: 1,
      num_waiting_uncached_tokens: 512,
      total_prefill_uncached_tokens: 1000,
      num_used_tokens: 810_000,
      num_total_tokens: 810_000,
      max_total_num_tokens: 1_006_240,
      max_running_requests: 4,
      token_usage: 0.81,
      gen_throughput: 45.5,
      cache_hit_rate: 0.45,
      memory: { weight_gb: 21.84, kv_cache_gb: 30.708, graph_gb: 1.514, token_capacity: 1_006_240 },
      speculative: { accept_length: 3.46, accept_rate: 0.4 },
      queues: { waiting: 1, grammar: 0, paused: 0, retracted: 0, prealloc_ready: 0 },
    },
    {
      timestamp: 1788474117.3534367,
      dp_rank: 1,
      num_running_reqs: 1,
      num_waiting_reqs: 2,
      num_waiting_uncached_tokens: 2048,
      total_prefill_uncached_tokens: 2000,
      num_used_tokens: 100_000,
      num_total_tokens: 100_000,
      max_total_num_tokens: 1_006_240,
      max_running_requests: 4,
      token_usage: 0.7,
      gen_throughput: 30.0,
      cache_hit_rate: 0.9,
      memory: { weight_gb: 21.84, kv_cache_gb: 30.708, graph_gb: 1.514, token_capacity: 1_006_240 },
      speculative: { accept_length: 3.0, accept_rate: 0.3 },
      queues: { waiting: 2, grammar: 0, paused: 0, retracted: 2, prealloc_ready: 0 },
    },
  ],
}

test('aggregateLoads: dp-rank sums, usage max, spec average', () => {
  const a = aggregateLoads(LOADS)
  assert.ok(a !== null)
  assert.equal(a.running, 3)
  assert.equal(a.waiting, 3)
  assert.equal(a.retracted, 2)
  assert.equal(a.waitingUncachedTokens, 2560)
  assert.equal(a.totalPrefillUncachedTokens, 3000)
  assert.equal(a.maxRunning, 8)
  assert.equal(a.numUsedTokens, 910_000)
  assert.equal(a.maxTotalTokens, 2_012_480)
  assert.ok(Math.abs(a.tokenUsage - 0.81) < 1e-9)
  assert.ok(Math.abs(a.cacheHitRate - 0.9) < 1e-9)
  assert.equal(a.genThroughput, 75.5)
  assert.equal(a.weightGb, 43.68)
  assert.ok(Math.abs(a.specAcceptLength - 3.23) < 1e-9)
  assert.ok(Math.abs(a.specAcceptRate - 0.35) < 1e-9)
  assert.equal(a.version, '0.5.18')
  assert.equal(a.accelerator, 'NVIDIA RTX PRO 6000 Blackwell Workstation Edition')
})

test('aggregateLoads: rejects malformed payloads', () => {
  assert.equal(aggregateLoads(null), null)
  assert.equal(aggregateLoads({}), null)
  assert.equal(aggregateLoads({ loads: [] }), null)
  assert.equal(aggregateLoads('garbage'), null)
})

test('assessHealth: severity order offline > retract > memory > queued > ok', () => {
  assert.equal(
    assessHealth({ status: 'offline', error: 'HTTP 404', retractedReqs: 5, tokenUsage: 0.99, mambaUsage: 0.99, waitingReqs: 9 }).kind,
    'offline',
  )
  assert.equal(
    assessHealth({ status: 'online', error: null, retractedReqs: 2, tokenUsage: 0.99, mambaUsage: 0.99, waitingReqs: 9 }).kind,
    'retract',
  )
  assert.equal(
    assessHealth({ status: 'online', error: null, retractedReqs: 0, tokenUsage: 0.95, mambaUsage: 0.1, waitingReqs: 3 }).kind,
    'memory',
  )
  assert.equal(
    assessHealth({ status: 'online', error: null, retractedReqs: 0, tokenUsage: 0.5, mambaUsage: 0.91, waitingReqs: 3 }).kind,
    'memory',
  )
  assert.equal(
    assessHealth({ status: 'online', error: null, retractedReqs: 0, tokenUsage: 0.5, mambaUsage: 0.5, waitingReqs: 3 }).kind,
    'queued',
  )
  const ok = assessHealth({ status: 'online', error: null, retractedReqs: 0, tokenUsage: 0.3, mambaUsage: null, waitingReqs: 0 })
  assert.equal(ok.kind, 'ok')
  assert.equal(ok.label, '正常')
  assert.match(ok.detail, /30%/)
})

test('assessHealth: evicting ranks between memory and queued', () => {
  // active eviction beats queued
  const ev = assessHealth({ status: 'online', error: null, retractedReqs: 0, tokenUsage: 0.1, mambaUsage: null, evictedTokens: 512, kvPoolUsage: 0.99, waitingReqs: 3 })
  assert.equal(ev.kind, 'evicting')
  assert.match(ev.detail, /512 tok/)
  assert.match(ev.detail, /99%/)
  // running usage ≥90% (memory) still beats eviction
  assert.equal(
    assessHealth({ status: 'online', error: null, retractedReqs: 0, tokenUsage: 0.95, mambaUsage: null, evictedTokens: 512, kvPoolUsage: 0.99, waitingReqs: 0 }).kind,
    'memory',
  )
  // no eviction this tick → back to queued
  assert.equal(
    assessHealth({ status: 'online', error: null, retractedReqs: 0, tokenUsage: 0.1, mambaUsage: null, evictedTokens: 0, kvPoolUsage: 0.99, waitingReqs: 1 }).kind,
    'queued',
  )
  // missing counter (null) → no evicting
  assert.equal(
    assessHealth({ status: 'online', error: null, retractedReqs: 0, tokenUsage: 0.1, mambaUsage: null, evictedTokens: null, kvPoolUsage: 0.5, waitingReqs: 0 }).kind,
    'ok',
  )
})

test('computePhase: chunked prefill in progress is prefill even with zero queues', () => {
  // 大冷 prompt 分块 prefill 期间（--chunked-prefill-size 2048）：chunked_req
  // 既不在 running batch 也不在 waiting queue（运行 0、排队 0），
  // 只有 num_waiting_uncached_tokens（剩余待算 token）> 0 —— 旧判据会误报空闲
  assert.equal(computePhase(0, 0, 88_364), 'prefill')
  assert.equal(computePhase(null, null, 1), 'prefill')
})

test('computePhase: queue / decode / idle', () => {
  // 有待算 uncached → prefill（优先于 decode：运行中同时排队/分块中）
  assert.equal(computePhase(1, 2, 512), 'prefill')
  // 无待算 token 但有排队请求（如全缓存命中、uncached 估计为 0）→ prefill
  assert.equal(computePhase(1, 0, 0), 'prefill')
  assert.equal(computePhase(1, 0, null), 'prefill')
  // 仅运行中请求 → decode
  assert.equal(computePhase(0, 3, 0), 'decode')
  assert.equal(computePhase(null, 3, null), 'decode') // 旧引擎无 uncached 字段
  // 全零 → idle
  assert.equal(computePhase(0, 0, 0), 'idle')
  assert.equal(computePhase(null, null, null), 'idle')
})

test('poolUsage: running + evictable occupancy, clamped at 1', () => {
  // sub-100% occupancy is exact
  assert.ok(Math.abs(poolUsage(102559, 800000, 1006240) - (102559 + 800000) / 1006240) < 1e-12)
  // live-shaped overshoot (103K + 917K > 1006K pool) clamps at 1
  assert.equal(poolUsage(102559, 916895, 1006240), 1)
  assert.equal(poolUsage(600, 500, 1000), 1)
  // any missing input → null
  assert.equal(poolUsage(null, 100, 1000), null)
  assert.equal(poolUsage(100, null, 1000), null)
  assert.equal(poolUsage(100, 100, null), null)
  assert.equal(poolUsage(100, 100, 0), null)
})

test('kvFreeTokens: pool − running − evictable, floored at 0', () => {
  // live-shaped pin: 103K + 917K overshoots the 1006K pool → free is exactly 0
  assert.equal(kvFreeTokens(102559, 916895, 1006240), 0)
  // headroom present: pool − running − evictable
  assert.equal(kvFreeTokens(102559, 800000, 1006240), 103681)
  // fresh pool: nothing running, nothing cached
  assert.equal(kvFreeTokens(0, 0, 1006240), 1006240)
  // any missing input or non-positive pool → null
  assert.equal(kvFreeTokens(null, 100, 1000), null)
  assert.equal(kvFreeTokens(100, null, 1000), null)
  assert.equal(kvFreeTokens(100, 100, null), null)
  assert.equal(kvFreeTokens(100, 100, 0), null)
})

const EVICT = (total) => `sglang:evicted_tokens_total{cache_type="UnifiedRadixCache"} ${total}\n`

test('evictionSince: anchor / delta / regression / absent', () => {
  const anchor = evictionSince(null, parsePrometheus(EVICT(1000)))
  assert.equal(anchor.evictedTokens, null)
  assert.equal(anchor.state.total, 1000)
  const grew = evictionSince(anchor.state, parsePrometheus(EVICT(1512)))
  assert.equal(grew.evictedTokens, 512)
  assert.equal(grew.state.total, 1512)
  // counter regression (backend restart) → re-anchor, null
  const reset = evictionSince(grew.state, parsePrometheus(EVICT(10)))
  assert.equal(reset.evictedTokens, null)
  assert.equal(reset.state.total, 10)
  // counter absent this poll → previous state carried through
  const absent = evictionSince(reset.state, parsePrometheus(''))
  assert.equal(absent.evictedTokens, null)
  assert.equal(absent.state, reset.state)
  // multiple label series are summed
  const multi = evictionSince(null, parsePrometheus('sglang:evicted_tokens_total{cache_type="A"} 5\nsglang:evicted_tokens_total{cache_type="B"} 7\n'))
  assert.equal(multi.state.total, 12)
  assert.equal(multi.evictedTokens, null)
})

test('buildServerSample: loads preferred over metrics gauges', () => {
  const loads = aggregateLoads(LOADS)
  const gauges = extractGauges(parsePrometheus(METRICS))
  const s = buildServerSample({
    baseUrl: 'http://127.0.0.1:30000',
    now: 1_000_000,
    loads,
    gauges,
    latency: { ttftMs: 500, itlMs: 20, e2eMs: 1200, queueMs: null, samples: 2 },
    error: null,
    model: 'qwen3.8-27b',
    cacheHitRateCum: 0.8,
    prefillEvent: { ts: 999, completions: 2, uncachedTokens: 719, uncachedRequests: 2, waitingUncached: 0 },
    evictedTokensWindow: 128,
  })
  assert.equal(s.status, 'online')
  assert.equal(s.engine, 'sglang')
  assert.equal(s.runningReqs, 3) // from loads (sum), not gauges (2)
  assert.equal(s.waitingReqs, 3)
  assert.equal(s.waitingUncachedTokens, 2560) // loads sum: 512 + 2048
  assert.equal(s.retractedReqs, 2)
  assert.ok(Math.abs(s.tokenUsage - 0.81) < 1e-9)
  assert.equal(s.mambaUsage, 0.62) // metrics-only field
  assert.ok(s.spec !== null && Math.abs(s.spec.acceptLength - 3.23) < 1e-9)
  assert.equal(s.health.kind, 'retract') // retracted = 2
  assert.equal(s.maxRunningRequests, 8)
  assert.equal(s.graphGb, 3.028)
  assert.ok(Math.abs(s.cacheHitRate - 0.9) < 1e-9) // loads gauge wins
  assert.equal(s.cacheHitRateCum, 0.8)
  assert.deepEqual(s.prefillEvent, { ts: 999, completions: 2, uncachedTokens: 719, uncachedRequests: 2, waitingUncached: 0 })
  assert.equal(s.kvEvictableTokens, 100000) // metrics-only field
  assert.equal(s.phase, 'prefill') // 待算 uncached 2560 > 0
  // pool = (loads numUsed 810K+100K + evictable 100K) / (1006240*2)
  assert.ok(Math.abs(s.kvPoolUsage - 1_010_000 / 2_012_480) < 1e-9)
  // free = pool − running − evictable = 2_012_480 − 910_000 − 100_000
  assert.equal(s.kvFreeTokens, 1_002_480)
  assert.equal(s.evictedTokensWindow, 128)
})

test('buildServerSample: offline when both sources fail', () => {
  const s = buildServerSample({
    baseUrl: 'http://127.0.0.1:30001',
    now: 1_000_000,
    loads: null,
    gauges: null,
    latency: { ttftMs: null, itlMs: null, e2eMs: null, queueMs: null, samples: 0 },
    error: '连接拒绝（后端未启动？）',
    model: null,
  })
  assert.equal(s.status, 'offline')
  assert.equal(s.engine, 'sglang')
  assert.equal(s.runningReqs, null)
  assert.equal(s.waitingUncachedTokens, null)
  assert.equal(s.cacheHitRateCum, null) // argument omitted → null
  assert.equal(s.prefillEvent, null) // argument omitted → null
  assert.equal(s.kvEvictableTokens, null)
  assert.equal(s.kvPoolUsage, null)
  assert.equal(s.kvFreeTokens, null)
  assert.equal(s.evictedTokensWindow, null)
  assert.equal(s.phase, 'idle') // 无任何计数器 → 空闲
  assert.equal(s.health.kind, 'offline')
  assert.match(s.health.detail, /连接拒绝/)
})

test('windowStats: averages ignore nulls, caps at available samples', () => {
  const base = {
    ts: 0,
    baseUrl: 'http://x',
    engine: 'sglang',
    status: 'online',
    error: null,
    model: 'm',
    runningReqs: 1,
    waitingReqs: 0,
    retractedReqs: 0,
    maxRunningRequests: 4,
    tokenUsage: 0.5,
    mambaUsage: null,
    numUsedTokens: null,
    maxTotalTokens: null,
    kvEvictableTokens: null,
    kvPoolUsage: 0.5,
    kvFreeTokens: 500,
    evictedTokensWindow: 100,
    weightGb: null,
    kvCacheGb: null,
    graphGb: null,
    cacheHitRate: 0.4,
    cacheHitRateCum: 0.8,
    genThroughput: 100,
    prefillThroughput: null,
    spec: null,
    latency: { ttftMs: 500, itlMs: null, e2eMs: 1000, queueMs: null, samples: 1 },
    health: { kind: 'ok', label: '正常', detail: '' },
  }
  const samples = [
    base,
    { ...base, ts: 1, runningReqs: 3, tokenUsage: 0.7, kvPoolUsage: 0.6, kvFreeTokens: 300, cacheHitRate: null, cacheHitRateCum: null, genThroughput: null, spec: { acceptLength: 3.5, acceptRate: 0.5 }, latency: { ttftMs: 700, itlMs: 25, e2eMs: null, queueMs: 10, samples: 1 } },
    // offline sample: numeric fields nulled out, like buildServerSample produces
    { ...base, ts: 2, status: 'offline', runningReqs: null, tokenUsage: null, kvPoolUsage: null, kvFreeTokens: null, evictedTokensWindow: null, cacheHitRate: null, cacheHitRateCum: null, genThroughput: null, latency: { ttftMs: null, itlMs: null, e2eMs: null, queueMs: null, samples: 0 } },
  ]
  const w = windowStats(samples, 10)
  assert.equal(w.samples, 3)
  assert.equal(w.avgRunning, (1 + 3) / 2) // null ignored
  assert.equal(w.maxRunning, 3)
  assert.equal(w.avgTokenUsage, (0.5 + 0.7) / 2)
  assert.equal(w.avgPoolUsage, (0.5 + 0.6) / 2)
  assert.equal(w.maxPoolUsage, 0.6)
  assert.equal(w.minFreeTokens, 300) // tightest headroom in window; null ignored
  assert.equal(w.evictedTokensTotal, 200) // 100 + 100, offline sample nulled
  assert.equal(w.avgCacheHitRate, 0.4) // one null ignored
  assert.equal(w.avgGenThroughput, 100)
  assert.equal(w.avgSpecAcceptLength, 3.5)
  assert.equal(w.avgTtftMs, (500 + 700) / 2)
  assert.equal(w.avgItlMs, 25)
  assert.equal(w.latencySamples, 2)
  // window larger than the sample set
  assert.equal(windowStats(samples, 1).samples, 1)
})

// ---------------------------------------------------------------------------
// Prefill events (TTFT count deltas) + session attribution
// ---------------------------------------------------------------------------

// two-poll helper: parsePrometheus → histogramWindows(prevBaseline, cur) so the
// uncached window is a real Δsum/Δcount; TTFT totals 3+1 (streaming + non-streaming)
const pollPair = (a, b) => {
  const pa = parsePrometheus(a)
  const pb = parsePrometheus(b)
  const base = histogramWindows(null, pa).baseline
  return { a: pa, b: pb, windows: histogramWindows(base, pb).windows }
}

const TTFT = (count, sum) => `
sglang:time_to_first_token_seconds_count{engine_type="unified",is_streaming="true",model_name="qwen3.8-27b"} ${count}
sglang:time_to_first_token_seconds_sum{engine_type="unified",is_streaming="true",model_name="qwen3.8-27b"} ${sum}
sglang:time_to_first_token_seconds_count{engine_type="unified",is_streaming="false",model_name="qwen3.8-27b"} 1
sglang:time_to_first_token_seconds_sum{engine_type="unified",is_streaming="false",model_name="qwen3.8-27b"} 1.5
`

const UNCA = (count, sum) => `
sglang:uncached_prompt_tokens_histogram_count{engine_type="unified",model_name="qwen3.8-27b"} ${count}
sglang:uncached_prompt_tokens_histogram_sum{engine_type="unified",model_name="qwen3.8-27b"} ${sum}
`

const UNCACHED = 'sglang:uncached_prompt_tokens_histogram'

/** TTFT histogram total count of a parsed scrape (the event anchor value). */
const ttftTotal = (parsed) => {
  const s = parsed.histograms['sglang:time_to_first_token_seconds']
  return s === undefined ? null : s.reduce((x, y) => x + y.count, 0)
}

/** Uncached window → the caller-supplied {tokens, requests} shape. */
const uncachedOf = (w) => (w !== null && w.count > 0 && w.mean !== null
  ? { tokens: Math.round(w.mean * w.count), requests: w.count }
  : null)

test('prefillEventsSince: first observation anchors, no event', () => {
  const { a } = pollPair(TTFT(3, 3) + UNCA(40, 40000), TTFT(3, 3) + UNCA(40, 40000))
  const r = prefillEventsSince(null, ttftTotal(a), null, 0, 1000)
  assert.equal(r.event, null)
  assert.equal(r.state.ttftCount, 4) // 3 (streaming) + 1 (non-streaming)
})

test('prefillEventsSince: count delta → event with exact uncached sum', () => {
  const { a, b, windows } = pollPair(TTFT(3, 3) + UNCA(40, 40000), TTFT(5, 7) + UNCA(42, 40716))
  const anchor = prefillEventsSince(null, ttftTotal(a), null, 0, 1000).state
  // two prefills complete: ttft 4→6; uncached Δcount 40→42, Δsum 40000→40716 (mean 358)
  const r = prefillEventsSince(anchor, ttftTotal(b), uncachedOf(windows[UNCACHED]), 512, 2000)
  assert.deepEqual(r.event, {
    ts: 2000,
    completions: 2,
    uncachedTokens: 716,
    uncachedRequests: 2,
    waitingUncached: 512,
  })
  assert.equal(r.state.ttftCount, 6)
})

test('prefillEventsSince: no uncached window → sizes stay unknown', () => {
  const { a, b } = pollPair(TTFT(3, 3) + UNCA(40, 40000), TTFT(5, 7) + UNCA(42, 40716))
  const anchor = prefillEventsSince(null, ttftTotal(a), null, 0, 1000).state
  const r = prefillEventsSince(anchor, ttftTotal(b), null, 0, 2000)
  assert.equal(r.event !== null, true)
  assert.equal(r.event.completions, 2)
  assert.equal(r.event.uncachedTokens, null)
  assert.equal(r.event.uncachedRequests, null)
})

test('prefillEventsSince: idle, regression and missing-metrics handling', () => {
  const { a, b } = pollPair(TTFT(3, 3) + UNCA(40, 40000), TTFT(3, 3) + UNCA(40, 40000))
  const anchor = prefillEventsSince(null, ttftTotal(a), null, 0, 1000).state
  // no new completion → no event, state values unchanged
  const idle = prefillEventsSince(anchor, ttftTotal(b), null, 0, 3000)
  assert.equal(idle.event, null)
  assert.deepEqual(idle.state, anchor)
  // counter regression (restart) → re-anchor, no event
  const reset = prefillEventsSince(idle.state, ttftTotal(parsePrometheus(TTFT(1, 1) + UNCA(2, 200))), null, 0, 4000)
  assert.equal(reset.event, null)
  assert.equal(reset.state.ttftCount, 2)
  // ttft count absent this poll (metrics parse miss) → previous state kept
  const missed = prefillEventsSince(reset.state, null, null, 0, 5000)
  assert.equal(missed.event, null)
  assert.equal(missed.state, reset.state)
})

test('firstTokenTimeFromStream: packed run takes time0, raw chunk takes time, non-token records skipped', () => {
  assert.equal(firstTokenTimeFromStream([
    { type: 'chunk', time: 100, chunk: { type: 'usage', usage: { inputTokens: 1, outputTokens: 1 } } },
    { type: 'reasoning-chunks', time0: 250, dt: [0, 10], texts: ['r1', 'r2'] },
    { type: 'text-chunks', time0: 300, dt: [0], texts: ['t'] },
  ]), 250)
  assert.equal(firstTokenTimeFromStream([{ type: 'chunk', time: 420, chunk: { type: 'reasoning-delta', index: 0, text: 'x' } }]), 420)
  assert.equal(firstTokenTimeFromStream([{ type: 'text-chunks', time0: 10, dt: [], texts: [] }]), null)
  assert.equal(firstTokenTimeFromStream(undefined), null)
  assert.equal(firstTokenTimeFromStream([null, { type: 'unknown' }]), null)
})

test('ledgerApplyEvent: title / route / call lifecycle', () => {
  const L = newCallLedger()
  ledgerApplyEvent(L, 's1', { time: 1000, type: 'session/title', data: { title: 'my session' } })
  ledgerApplyEvent(L, 's1', { time: 2000, type: 'request/context', data: { provider: 'sglang', model: 'qwen3.8-27b', contextWindow: 262144 } })
  ledgerApplyEvent(L, 's1', { time: 3000, type: 'step/start', data: { turn: 1, step: 1 } })
  const call = L.calls.get('s1\u00001\u00001')
  assert.ok(call !== undefined)
  assert.equal(call.startedAt, 3000)
  assert.equal(call.provider, 'sglang') // inherited from the session route
  assert.equal(call.closedAt, null)
  // 首 token 时刻来自 assistant/message 的内嵌压缩流（现词表里没有 assistant/chunk，
  // 直播增量走 cordis agent/assistant-stream，落盘是 message + stream）
  ledgerApplyEvent(L, 's1', {
    time: 9000,
    type: 'assistant/message',
    data: {
      turn: 1,
      step: 1,
      usage: { inputTokens: 1234, outputTokens: 10 },
      message: { source: { provider: 'sglang', model: 'qwen3.8-27b' } },
      stream: [
        // 非 delta 类型保留为裸 chunk 记录：usage 不算首 token
        { type: 'chunk', time: 3300, chunk: { type: 'usage', usage: { inputTokens: 1234, outputTokens: 10 } } },
        // 连续 delta 打包成 run：time0 即首 token 时刻
        { type: 'text-chunks', time0: 3500, dt: [0, 200], texts: ['a', 'b'] },
      ],
    },
  })
  assert.equal(call.firstTokenAt, 3500)
  // 流里没有任何 token delta → firstTokenAt 保持 null
  ledgerApplyEvent(L, 's2', { time: 1, type: 'step/start', data: { turn: 1, step: 1 } })
  ledgerApplyEvent(L, 's2', {
    time: 2,
    type: 'assistant/message',
    data: {
      turn: 1,
      step: 1,
      usage: { inputTokens: 5, outputTokens: 0 },
      message: {},
      stream: [{ type: 'chunk', time: 2, chunk: { type: 'finish', reason: { kind: 'stop' } } }],
    },
  })
  assert.equal(L.calls.get('s2\u00001\u00001').firstTokenAt, null)
  assert.equal(L.calls.get('s2\u00001\u00001').inputTokens, 5)
  // close with usage + message.source; the second close is ignored
  ledgerApplyEvent(L, 's1', { time: 9000, type: 'assistant/message', data: { turn: 1, step: 1, usage: { inputTokens: 1234, outputTokens: 10 }, message: { source: { provider: 'sglang', model: 'qwen3.8-27b' } } } })
  assert.equal(call.closedAt, 9000)
  assert.equal(call.inputTokens, 1234)
  ledgerApplyEvent(L, 's1', { time: 9500, type: 'assistant/message', data: { turn: 1, step: 1, usage: { inputTokens: 1, outputTokens: 1 }, message: { source: { provider: 'x', model: 'y' } } } })
  assert.equal(call.inputTokens, 1234)
  assert.equal(call.provider, 'sglang')
  // unknown events are ignored
  ledgerApplyEvent(L, 's1', { time: 9600, type: 'turn/start', data: {} })
})

test('ledgerFinalizeOpen + ledgerPruneStale', () => {
  const L = newCallLedger()
  ledgerApplyEvent(L, 's1', { time: 1000, type: 'step/start', data: { turn: 1, step: 1 } })
  ledgerFinalizeOpen(L, 's1', 2000)
  assert.equal(L.calls.get('s1\u00001\u00001').closedAt, 2000)
  // a recent open call stays; an old closed call is pruned
  ledgerApplyEvent(L, 's2', { time: 9_000_000, type: 'step/start', data: { turn: 1, step: 1 } })
  assert.equal(ledgerPruneStale(L, 10_000_000), 1)
  assert.equal(L.calls.has('s2\u00001\u00001'), true)
  // an in-flight call older than openMaxMs is pruned too
  ledgerApplyEvent(L, 's3', { time: 1_000_000, type: 'step/start', data: { turn: 1, step: 1 } })
  assert.equal(ledgerPruneStale(L, 10_000_000), 1)
  assert.equal(L.calls.has('s3\u00001\u00001'), false)
})

function makeLedger(entries) {
  const L = newCallLedger()
  for (const e of entries) {
    if (e.title !== undefined) L.titles.set(e.id, e.title)
    L.calls.set(`${e.id}\u00001\u00001`, {
      key: `${e.id}\u00001\u00001`,
      sessionId: e.id,
      turn: 1,
      step: 1,
      provider: e.provider ?? null,
      model: e.model ?? null,
      startedAt: e.startedAt,
      firstTokenAt: e.firstTokenAt ?? null,
      closedAt: e.closedAt ?? null,
      inputTokens: e.inputTokens ?? null,
    })
  }
  return L
}

const pref = (ts) => ({ ts, completions: 1, uncachedTokens: 1000, uncachedRequests: 1, waitingUncached: 0 })

test('attributePrefills: exact / ambiguous / external', () => {
  const T = 1_000_000
  const exact = attributePrefills([pref(T)], makeLedger([{ id: 'a', title: 'sess A', startedAt: T - 1000 }]))[0]
  assert.equal(exact.confidence, 'exact')
  assert.deepEqual(exact.session, { id: 'a', title: 'sess A' })
  assert.equal(exact.candidates.length, 1)

  const ambig = attributePrefills([pref(T)], makeLedger([
    { id: 'a', title: 'sess A', startedAt: T - 1000 },
    { id: 'b', title: 'sess B', startedAt: T - 500 },
  ]))[0]
  assert.equal(ambig.confidence, 'ambiguous')
  assert.equal(ambig.session, null)
  assert.deepEqual(ambig.candidates.map(c => c.sessionId), ['a', 'b']) // oldest first

  const external = attributePrefills([pref(T)], makeLedger([{ id: 'a', startedAt: T - 1000, closedAt: T - 60_000 }]))[0]
  assert.equal(external.confidence, 'external')
  assert.equal(external.session, null)
  assert.equal(external.candidates.length, 0)
})

test('attributePrefills: candidate window edges', () => {
  const T = 1_000_000
  const run = (entry) => attributePrefills([pref(T)], makeLedger([entry]))[0].candidates.length
  // started AFTER event.ts + forwardWindow(3s) → not a candidate
  assert.equal(run({ id: 'a', startedAt: T + 4000 }), 0)
  assert.equal(run({ id: 'a', startedAt: T + 3000 }), 1)
  // started before event.ts − backWindow(3min) → not a candidate
  assert.equal(run({ id: 'a', startedAt: T - 200_000 }), 0)
  assert.equal(run({ id: 'a', startedAt: T - 180_000 }), 1)
  // closed before the grace (5s) window → too late; within the grace → still a candidate
  assert.equal(run({ id: 'a', startedAt: T - 1000, closedAt: T - 6000 }), 0)
  assert.equal(run({ id: 'a', startedAt: T - 1000, closedAt: T - 4000 }), 1)
  // closed slightly after the event (next-poll latency) → still a candidate
  assert.equal(run({ id: 'a', startedAt: T - 1000, closedAt: T + 2000 }), 1)
})

// ---------------------------------------------------------------------------
// Engine adapters (engines.ts): identification, Strata/Basalt extraction,
// JSON fallback, phase mapping; family composition (spec / prefill event)
// ---------------------------------------------------------------------------

test('identify: /health service field, /v1/loads loads array, /metrics text prefixes', () => {
  // Strata/Basalt stamp `service` into /health; SGLang's /health has none
  assert.equal(identifyFromHealth({ service: 'strata', status: 'ok' }), 'strata')
  assert.equal(identifyFromHealth({ service: 'basalt', status: 'ok' }), 'basalt')
  assert.equal(identifyFromHealth({ status: 'ok' }), null)
  assert.equal(identifyFromHealth(null), null)
  assert.equal(identifyFromHealth('garbage'), null)
  // SGLang answers /v1/loads with a loads array
  assert.equal(identifyFromLoads({ loads: [{ dp_rank: 0 }] }), 'sglang')
  assert.equal(identifyFromLoads({}), null)
  assert.equal(identifyFromLoads('garbage'), null)
  // text sniffing (line-anchored; comment lines and label values never match)
  assert.equal(identifyFromMetricsText('sglang:num_running_reqs 2\n'), 'sglang')
  assert.equal(identifyFromMetricsText('vllm:num_requests_running 1\nstrata:live_tok_s 190\n'), 'strata')
  assert.equal(identifyFromMetricsText('basalt_requests_running 1\n'), 'basalt')
  assert.equal(identifyFromMetricsText('# HELP sglang:x foo\n# TYPE sglang:x gauge\n'), null)
  assert.equal(identifyFromMetricsText('le="sglang:fake" 1\n'), null)
  assert.equal(identifyFromMetricsText(''), null)
})

test('latencyNamesFor + ENGINE_LABELS: per-engine maps', () => {
  assert.equal(latencyNamesFor('sglang'), SGLANG_LATENCY)
  assert.equal(latencyNamesFor('strata'), STRATA_LATENCY)
  assert.equal(latencyNamesFor('basalt'), BASALT_LATENCY)
  assert.equal(latencyNamesFor('unknown'), null)
  assert.equal(SGLANG_LATENCY.queue, 'sglang:queue_time_seconds')
  assert.equal(STRATA_LATENCY.queue, null)
  assert.equal(BASALT_LATENCY.queue, null)
  assert.equal(BASALT_LATENCY.itl, 'basalt_time_per_output_token_seconds')
  assert.equal(ENGINE_LABELS.strata, 'Strata')
  assert.equal(ENGINE_LABELS.unknown, '未知引擎')
})

test('phaseFromState: raw engine state → normalized phase', () => {
  assert.equal(phaseFromState('reading'), 'prefill')
  assert.equal(phaseFromState('generating'), 'decode')
  assert.equal(phaseFromState('loading'), 'loading')
  assert.equal(phaseFromState('idle'), 'idle')
  assert.equal(phaseFromState('unloaded'), 'idle')
  assert.equal(phaseFromState('asleep'), 'idle')
  assert.equal(phaseFromState(null), 'idle')
})

/** Strata /metrics Prometheus text (serve/prometheus.py render: vllm:* + strata:* names). */
const STRATA_GEN = `
vllm:num_requests_running{model_name="qwen3.8-flash-next-iq3_s"} 2
vllm:num_requests_waiting{model_name="qwen3.8-flash-next-iq3_s"} 1
strata:live_state{model_name="qwen3.8-flash-next-iq3_s",state="unloaded"} 0
strata:live_state{model_name="qwen3.8-flash-next-iq3_s",state="idle"} 0
strata:live_state{model_name="qwen3.8-flash-next-iq3_s",state="reading"} 0
strata:live_state{model_name="qwen3.8-flash-next-iq3_s",state="generating"} 1
strata:live_tok_s{model_name="qwen3.8-flash-next-iq3_s"} 190.1
strata:live_prefill_tok_s_mean{model_name="qwen3.8-flash-next-iq3_s"} 6184.4
vllm:spec_decode_num_draft_tokens_total{model_name="qwen3.8-flash-next-iq3_s"} 1000
vllm:spec_decode_num_accepted_tokens_total{model_name="qwen3.8-flash-next-iq3_s"} 400
vllm:prefix_cache_queries_total{model_name="qwen3.8-flash-next-iq3_s"} 5000
vllm:prefix_cache_hits_total{model_name="qwen3.8-flash-next-iq3_s"} 3000
strata:engine_max_context{model_name="qwen3.8-flash-next-iq3_s"} 262144
vllm:time_to_first_token_seconds_sum{model_name="qwen3.8-flash-next-iq3_s"} 20.709
vllm:time_to_first_token_seconds_count{model_name="qwen3.8-flash-next-iq3_s"} 38
`

/** Same server, idle (the text form emits tok_s 0 while idle — must be gated). */
const STRATA_IDLE = STRATA_GEN
  .replace('state="generating"} 1', 'state="generating"} 0')
  .replace('state="idle"} 0', 'state="idle"} 1')
  .replace('strata:live_tok_s{model_name="qwen3.8-flash-next-iq3_s"} 190.1', 'strata:live_tok_s{model_name="qwen3.8-flash-next-iq3_s"} 0')

test('extractStrataText: generating → decode phase, live counters, model from label', () => {
  const live = extractStrataText(parsePrometheus(STRATA_GEN))
  assert.ok(live !== null)
  assert.equal(live.state, 'generating')
  assert.equal(live.phase, 'decode')
  assert.equal(live.running, 2)
  assert.equal(live.waiting, 1)
  assert.equal(live.tokS, 190.1)
  assert.equal(live.prefillTokS, 6184.4) // busy → reported
  assert.deepEqual(live.drafts, { offered: 1000, accepted: 400, offeredPos1: null })
  assert.deepEqual(live.cache, { queries: 5000, hits: 3000 })
  assert.equal(live.maxContext, 262144)
  assert.equal(live.model, 'qwen3.8-flash-next-iq3_s')
  assert.equal(live.version, null) // text form carries no version
  assert.equal(live.weightGb, null)
})

test('extractStrataText: idle gates tok/s and prefill rate to null; foreign text → null', () => {
  const live = extractStrataText(parsePrometheus(STRATA_IDLE))
  assert.ok(live !== null)
  assert.equal(live.phase, 'idle')
  assert.equal(live.tokS, null) // emitted 0 while idle — gated by the state one-hot
  assert.equal(live.prefillTokS, null)
  // SGLang text carries no Strata/Basalt signature (and vice versa)
  assert.equal(extractStrataText(parsePrometheus(METRICS)), null)
  assert.equal(extractBasaltText(parsePrometheus(METRICS)), null)
})

/** Basalt /metrics Prometheus text (serve/prometheus.py render_prometheus: basalt_* names). */
const BASALT_READING = `
basalt_model_state{model_name="Qwen3.8-Flash-Next NVIDIA-NVFP4",state="idle"} 0
basalt_model_state{model_name="Qwen3.8-Flash-Next NVIDIA-NVFP4",state="reading"} 1
basalt_model_state{model_name="Qwen3.8-Flash-Next NVIDIA-NVFP4",state="generating"} 0
basalt_requests_running{model_name="Qwen3.8-Flash-Next NVIDIA-NVFP4"} 1
basalt_requests_waiting{model_name="Qwen3.8-Flash-Next NVIDIA-NVFP4"} 0
basalt_decode_tokens_per_second{model_name="Qwen3.8-Flash-Next NVIDIA-NVFP4"} 0
basalt_prefill_tokens_per_second{model_name="Qwen3.8-Flash-Next NVIDIA-NVFP4"} 6184.4
basalt_draft_tokens_total{model_name="Qwen3.8-Flash-Next NVIDIA-NVFP4"} 500
basalt_draft_tokens_accepted_total{model_name="Qwen3.8-Flash-Next NVIDIA-NVFP4"} 200
basalt_draft_position_offered_total{model_name="Qwen3.8-Flash-Next NVIDIA-NVFP4",position="1"} 100
basalt_draft_position_offered_total{model_name="Qwen3.8-Flash-Next NVIDIA-NVFP4",position="2"} 90
basalt_prefix_cache_query_tokens_total{model_name="Qwen3.8-Flash-Next NVIDIA-NVFP4"} 4000
basalt_prefix_cache_hit_tokens_total{model_name="Qwen3.8-Flash-Next NVIDIA-NVFP4"} 1000
basalt_max_context_tokens{model_name="Qwen3.8-Flash-Next NVIDIA-NVFP4"} 262144
basalt_gpu_memory_part_bytes{model_name="Qwen3.8-Flash-Next NVIDIA-NVFP4",gpu="0",part="kv"} 13000000000
basalt_gpu_memory_part_bytes{model_name="Qwen3.8-Flash-Next NVIDIA-NVFP4",gpu="0",part="experts"} 46800000000
basalt_time_to_first_token_seconds_sum{model_name="Qwen3.8-Flash-Next NVIDIA-NVFP4"} 5.5
basalt_time_to_first_token_seconds_count{model_name="Qwen3.8-Flash-Next NVIDIA-NVFP4"} 12
`

test('extractBasaltText: reading → prefill phase, GPU memory parts, position-1 steps', () => {
  const live = extractBasaltText(parsePrometheus(BASALT_READING))
  assert.ok(live !== null)
  assert.equal(live.state, 'reading')
  assert.equal(live.phase, 'prefill')
  assert.equal(live.running, 1)
  assert.equal(live.waiting, 0)
  assert.equal(live.tokS, null) // not generating
  assert.equal(live.prefillTokS, 6184.4)
  assert.deepEqual(live.drafts, { offered: 500, accepted: 200, offeredPos1: 100 })
  assert.deepEqual(live.cache, { queries: 4000, hits: 1000 })
  assert.equal(live.maxContext, 262144)
  assert.ok(Math.abs(live.weightGb - 46.8) < 1e-9) // experts part / 1e9
  assert.ok(Math.abs(live.kvCacheGb - 13) < 1e-9)  // kv part / 1e9
})

test('parseFamilyJson: strata JSON (live.running, totals prompt_tokens + drafts)', () => {
  const live = parseFamilyJson({
    live: { state: 'generating', queued: 0, running: 2, tok_s: 190.1, prefill_tok_s_mean: 6184.4 },
    engine: { model: 'qwen3.8-flash-next-iq3_s', max_context: 262144, version: '0.1.70' },
    totals: { prompt_tokens: 5000, reused: 3000, drafts_offered: 1000, drafts_accepted: 400 },
  }, 'strata')
  assert.ok(live !== null)
  assert.equal(live.phase, 'decode')
  assert.equal(live.running, 2)
  assert.equal(live.waiting, 0)
  assert.equal(live.tokS, 190.1)
  assert.deepEqual(live.cache, { queries: 5000, hits: 3000 })
  assert.deepEqual(live.drafts, { offered: 1000, accepted: 400, offeredPos1: null })
  assert.equal(live.version, '0.1.70')
})

test('parseFamilyJson: basalt JSON (running from slots.active; drafts absent in JSON)', () => {
  const live = parseFamilyJson({
    live: { state: 'idle', queued: 1, slots: { queue_depth: 1, active: 0 } },
    engine: { model: 'm' },
    totals: { prompt: 4000, reused: 1000 },
  }, 'basalt')
  assert.ok(live !== null)
  assert.equal(live.phase, 'idle')
  assert.equal(live.running, 0)
  assert.equal(live.waiting, 1)
  assert.deepEqual(live.cache, { queries: 4000, hits: 1000 })
  assert.equal(live.drafts, null) // basalt keeps drafts in the Prometheus snapshot only
  // no live object → null
  assert.equal(parseFamilyJson({}, 'strata'), null)
  assert.equal(parseFamilyJson(null, 'basalt'), null)
})

test('pairStep + pairRate: anchor / delta / regression / absent', () => {
  // first observation anchors, no delta, rate null
  const s0 = pairStep(null, 3000, 5000)
  assert.equal(s0.delta, null)
  assert.deepEqual(s0.state.baseline, { hit: 3000, total: 5000 })
  assert.equal(pairRate(s0.state), null)
  // advance: Δhit 500, Δtotal 1000 → uncached 500, cumulative rate 0.5
  const s1 = pairStep(s0.state, 3500, 6000)
  assert.deepEqual(s1.delta, { hit: 500, total: 1000 })
  assert.equal(s1.state.uncached, 500)
  assert.equal(s1.state.hit, 500)
  assert.ok(Math.abs(pairRate(s1.state) - 0.5) < 1e-12)
  // regression (restart) → reset + re-anchor
  const s2 = pairStep(s1.state, 100, 200)
  assert.equal(s2.delta, null)
  assert.equal(s2.state.uncached, 0)
  assert.deepEqual(s2.state.baseline, { hit: 100, total: 200 })
  assert.equal(pairRate(s2.state), null)
  // absent counters → previous state carried through
  const s3 = pairStep(s2.state, null, null)
  assert.equal(s3.state, s2.state)
  assert.equal(s3.delta, null)
})

test('counterDelta: null on unknown/regression, non-negative otherwise', () => {
  assert.equal(counterDelta(null, 5), null)
  assert.equal(counterDelta(5, null), null)
  assert.equal(counterDelta(5, 3), null) // regression (restart)
  assert.equal(counterDelta(5, 12), 7)
  assert.equal(counterDelta(5, 5), 0)
})

test('specStepFrom: window accept rate; basalt position-1 steps give accept length; regression re-anchors', () => {
  // anchor: no deltas yet
  const s0 = specStepFrom(null, 1000, 400, 100)
  assert.equal(s0.spec, null)
  assert.deepEqual(s0.anchor, { offered: 1000, accepted: 400, pos1: 100 })
  // advance: Δoffered 200, Δaccepted 100 → rate 0.5; Δpos1 20 → length 1 + 100/20 = 6
  const s1 = specStepFrom(s0.anchor, 1200, 500, 120)
  assert.ok(s1.spec !== null)
  assert.ok(Math.abs(s1.spec.acceptRate - 0.5) < 1e-12)
  assert.ok(Math.abs(s1.spec.acceptLength - 6) < 1e-12)
  // strata (no position counter) → rate only, length stays null
  const s2 = specStepFrom({ offered: 1000, accepted: 400, pos1: null }, 1200, 500, null)
  assert.ok(s2.spec !== null)
  assert.equal(s2.spec.acceptLength, null)
  assert.ok(Math.abs(s2.spec.acceptRate - 0.5) < 1e-12)
  // regression (restart) → no deltas, anchor re-set
  const s3 = specStepFrom(s1.anchor, 10, 5, 1)
  assert.equal(s3.spec, null)
  assert.deepEqual(s3.anchor, { offered: 10, accepted: 5, pos1: 1 })
  // no drafts at all → null/null
  const s4 = specStepFrom(s1.anchor, null, null, null)
  assert.equal(s4.spec, null)
  assert.equal(s4.anchor, null)
})

test('familyUncachedDelta: Δtotal − Δhit floored at 0; null when the pair did not advance', () => {
  assert.equal(familyUncachedDelta(null), null)
  assert.equal(familyUncachedDelta({ hit: 0, total: 0 }), null)
  assert.deepEqual(familyUncachedDelta({ hit: 400, total: 800 }), { tokens: 400, requests: null })
  assert.deepEqual(familyUncachedDelta({ hit: 900, total: 800 }), { tokens: 0, requests: null }) // overshoot → 0
})

test('family prefill event: TTFT count delta + pair-delta uncached estimate compose', () => {
  const anchor = prefillEventsSince(null, 10, null, null, 1000).state
  const pair0 = pairStep(null, 3000, 5000)
  const pair1 = pairStep(pair0.state, 3400, 5800) // Δhit 400, Δtotal 800 → uncached 400
  const r = prefillEventsSince(anchor, 12, familyUncachedDelta(pair1.delta), null, 2000)
  assert.ok(r.event !== null)
  assert.equal(r.event.completions, 2)
  assert.equal(r.event.uncachedTokens, 400)
  assert.equal(r.event.uncachedRequests, null) // family engines report no per-completion count
  assert.equal(r.event.waitingUncached, null)
})

test('buildFamilySample: normalized fields, engine-absent fields null, health from queue', () => {
  const s = buildFamilySample({
    baseUrl: 'http://127.0.0.1:8081',
    engine: 'strata',
    now: 1_000_000,
    live: { phase: 'decode', running: 2, waiting: 1, tokS: 190.1, prefillTokS: 6184.4, weightGb: null, kvCacheGb: null },
    latency: { ttftMs: 500, itlMs: 5.3, e2eMs: 1200, queueMs: null, samples: 2 },
    error: null,
    model: 'qwen3.8-flash-next-iq3_s',
    cacheHitRateCum: 0.4,
    prefillEvent: null,
    spec: { acceptLength: null, acceptRate: 0.4 },
  })
  assert.equal(s.engine, 'strata')
  assert.equal(s.status, 'online')
  assert.equal(s.phase, 'decode')
  assert.equal(s.genThroughput, 190.1)
  assert.equal(s.prefillThroughput, 6184.4)
  assert.equal(s.cacheHitRateCum, 0.4)
  assert.equal(s.cacheHitRate, null) // no last-batch gauge on this engine
  assert.equal(s.tokenUsage, null)   // no KV token-pool gauge
  assert.equal(s.kvPoolUsage, null)
  assert.equal(s.retractedReqs, null)
  assert.equal(s.health.kind, 'queued') // waiting 1
  assert.ok(s.spec !== null && s.spec.acceptLength === null && Math.abs(s.spec.acceptRate - 0.4) < 1e-9)
})

test('buildOfflineSample: keeps the engine label, health offline, everything else null', () => {
  const s = buildOfflineSample({
    baseUrl: 'http://127.0.0.1:8083',
    engine: 'unknown',
    now: 1_000_000,
    error: '无法识别引擎（/health、/v1/loads、/metrics 均无已知特征）',
    model: null,
  })
  assert.equal(s.status, 'offline')
  assert.equal(s.engine, 'unknown')
  assert.equal(s.phase, 'idle')
  assert.equal(s.health.kind, 'offline')
  assert.match(s.health.detail, /无法识别/)
  assert.equal(s.genThroughput, null)
  assert.equal(s.prefillThroughput, null)
  assert.equal(s.latency.samples, 0)
})

// ---------------------------------------------------------------------------
// NInfer adapter (identify + /stats parse + /metrics extract + assembly)
// ---------------------------------------------------------------------------

/** A realistic /stats snippet (shape served by NInfer-all 2026-12-20.2 on :8082). */
const NINFER_STATS = {
  object: 'ninfer.stats',
  model: 'qwen4-35b-a3b',
  capacity: {
    device_state_slots: 4, host_kv_bytes: 25769803776, host_state_slots: 0,
    kv_capacity_pages: 0, kv_capacity_tokens: 1572864, kv_page_tokens: 0,
    max_admitted_requests: 18, max_concurrency: 2, max_context: 786432,
    max_pending_requests: 16,
  },
  counters: {
    committed_decode_tokens: 118385, computed_prefill_tokens: 3121641,
    decode_rounds: 41717, decode_row_rounds: 41757, reused_prompt_tokens: 29921749,
    shared_prefill_passes: 0, shared_prefill_requests: 0,
  },
  occupancy: {
    device_main_kv_pages: 0, device_main_kv_tokens: 67102, device_state_slots: 0,
    host_kv_bytes: 25744637952, host_state_slots: 0,
  },
  requests: { admitted: 0, decode_ready: 0, materializing: 0, peak_admitted: 2, prefilling: 0, running: 0, waiting: 0 },
  queue: { depth: 0, entries: [] },
  throughput_tokens_per_second: { decode: 105.04, prefill: 2769.88 },
  uptime_seconds: 1126.99,
}

/** A realistic /metrics snippet (llamacpp:* + ninfer:* names, no histograms). */
const NINFER_METRICS = `
# HELP llamacpp:prompt_tokens_total Prompt tokens evaluated by prefill; reused prefix tokens are excluded.
# TYPE llamacpp:prompt_tokens_total counter
llamacpp:prompt_tokens_total 3121641
# HELP llamacpp:tokens_predicted_total Tokens committed by decode rounds.
# TYPE llamacpp:tokens_predicted_total counter
llamacpp:tokens_predicted_total 118385
# HELP llamacpp:requests_processing Requests holding an execution lane.
# TYPE llamacpp:requests_processing gauge
llamacpp:requests_processing 1
# HELP llamacpp:requests_deferred Requests waiting for admission.
# TYPE llamacpp:requests_deferred gauge
llamacpp:requests_deferred 0
# HELP ninfer:parked_requests Parked requests waiting in the queue to resume.
# TYPE ninfer:parked_requests gauge
ninfer:parked_requests 0
# HELP ninfer:draft_tokens_total Speculative draft tokens proposed for completed requests.
# TYPE ninfer:draft_tokens_total counter
ninfer:draft_tokens_total 139355
# HELP ninfer:draft_accepted_tokens_total Speculative draft tokens accepted for completed requests.
# TYPE ninfer:draft_accepted_tokens_total counter
ninfer:draft_accepted_tokens_total 91119
# HELP ninfer:prefix_cache_hit_tokens_total Prompt tokens of completed requests served from a cached prefix.
# TYPE ninfer:prefix_cache_hit_tokens_total counter
ninfer:prefix_cache_hit_tokens_total 29921749
# HELP ninfer:gpu_utilization_percent Share of the last sample period in which a kernel ran on the GPU, 0-100 (NVML).
# TYPE ninfer:gpu_utilization_percent gauge
ninfer:gpu_utilization_percent{device="0"} 25
`

test('identifyFromModels: NInfer stamps owned_by "ninfer" into /v1/models', () => {
  assert.equal(identifyFromModels({ data: [{ id: 'qwen4-35b-a3b', owned_by: 'ninfer' }] }), 'ninfer')
  // other OpenAI-compatible engines report their own vendor strings — no match
  assert.equal(identifyFromModels({ data: [{ id: 'm', owned_by: 'vllm' }] }), null)
  assert.equal(identifyFromModels({ data: [] }), null)
  assert.equal(identifyFromModels({}), null)
  assert.equal(identifyFromModels(null), null)
  assert.equal(identifyFromModels('x'), null)
})

test('identifyFromMetricsText: ninfer: prefix identifies NInfer; llamacpp: alone does not', () => {
  assert.equal(identifyFromMetricsText('ninfer:requests_total 121\nllamacpp:prompt_tokens_total 5\n'), 'ninfer')
  // a plain llama.cpp server also emits llamacpp: names — not NInfer-specific
  assert.equal(identifyFromMetricsText('llamacpp:prompt_tokens_total 5\n'), null)
  // existing engines keep their verdicts
  assert.equal(identifyFromMetricsText('sglang:num_running_reqs 1'), 'sglang')
  assert.equal(identifyFromMetricsText('vllm:num_requests_running 1'), 'strata')
  assert.equal(identifyFromMetricsText('basalt_requests_running 1'), 'basalt')
})

test('ENGINE_LABELS / latencyNamesFor: NInfer label present, no latency histograms', () => {
  assert.equal(ENGINE_LABELS.ninfer, 'NInfer')
  assert.equal(latencyNamesFor('ninfer'), null)
})

test('parseNinferStats: /stats JSON → normalized live shape (prefill verdict outranks running)', () => {
  const base = { ...NINFER_STATS }
  const idle = parseNinferStats(base)
  assert.ok(idle !== null)
  assert.equal(idle.phase, 'idle')
  assert.equal(idle.running, 0)
  assert.equal(idle.waiting, 0)
  assert.equal(idle.prefilling, 0)
  assert.equal(idle.maxRunning, 2)
  assert.equal(idle.numUsedTokens, 67102)
  assert.equal(idle.maxTotalTokens, 1572864)
  assert.equal(idle.maxContext, 786432)
  assert.equal(idle.model, 'qwen4-35b-a3b')
  // prefilling and running co-exist for a request with a large prompt → prefill wins
  const pre = parseNinferStats({ ...base, requests: { ...base.requests, running: 1, prefilling: 1 } })
  assert.equal(pre.phase, 'prefill')
  // waiting alone → prefill
  const w = parseNinferStats({ ...base, requests: { ...base.requests, waiting: 2 } })
  assert.equal(w.phase, 'prefill')
  // running only → decode
  const d = parseNinferStats({ ...base, requests: { ...base.requests, running: 1 } })
  assert.equal(d.phase, 'decode')
  // lenient signature: requests+capacity pair without the object field still parses
  const lenient = parseNinferStats({ requests: base.requests, capacity: base.capacity })
  assert.ok(lenient !== null)
  assert.equal(lenient.model, null)
  // foreign / malformed payloads → null
  assert.equal(parseNinferStats({ object: 'other.stats' }), null)
  assert.equal(parseNinferStats({ requests: { running: 0 } }), null) // capacity missing
  assert.equal(parseNinferStats(null), null)
  assert.equal(parseNinferStats('x'), null)
})

test('extractNinferMetrics: llamacpp/ninfer counters from the text; foreign text → null', () => {
  const m = extractNinferMetrics(parsePrometheus(NINFER_METRICS))
  assert.ok(m !== null)
  assert.equal(m.running, 1)
  assert.equal(m.waiting, 0)
  assert.equal(m.parked, 0)
  assert.equal(m.offered, 139355)
  assert.equal(m.accepted, 91119)
  assert.equal(m.cacheHits, 29921749)
  assert.equal(m.prefillTokens, 3121641)
  assert.equal(m.decodeTokens, 118385)
  // no known NInfer/llamacpp metric → null (foreign engine on the port)
  assert.equal(extractNinferMetrics(parsePrometheus('sglang:num_running_reqs 1')), null)
  assert.equal(extractNinferMetrics(parsePrometheus('')), null)
})

test('ninferLiveFromMetrics: degraded tier maps llamacpp gauges through computePhase', () => {
  const mk = (over) => ninferLiveFromMetrics({
    running: 0, waiting: 0, parked: 0, offered: null, accepted: null,
    cacheHits: null, prefillTokens: null, decodeTokens: null, ...over,
  })
  const dec = mk({ running: 1 })
  assert.equal(dec.phase, 'decode')
  assert.equal(dec.running, 1)
  assert.equal(dec.prefilling, null) // capacity breakdown needs /stats
  assert.equal(dec.maxRunning, null)
  assert.equal(dec.numUsedTokens, null)
  assert.equal(dec.model, null)
  assert.equal(mk({ running: 0, waiting: 1 }).phase, 'prefill')
  assert.equal(mk({}).phase, 'idle')
})

test('tokenRatesSince: anchor → window rates → idle zero → regression re-anchor; missing carries through', () => {
  const s0 = tokenRatesSince(null, 100, 500, 1000)
  assert.equal(s0.decode, null)
  assert.equal(s0.prefill, null)
  assert.deepEqual(s0.anchor, { decode: 100, prefill: 500, ts: 1000 })
  // Δdecode 500 / 2s = 250 tok/s; Δprefill 5000 / 2s = 2500 tok/s
  const s1 = tokenRatesSince(s0.anchor, 600, 5500, 3000)
  assert.ok(Math.abs(s1.decode - 250) < 1e-9)
  assert.ok(Math.abs(s1.prefill - 2500) < 1e-9)
  // idle tick → 0 (exact, not null)
  const s2 = tokenRatesSince(s1.anchor, 600, 5500, 5000)
  assert.equal(s2.decode, 0)
  assert.equal(s2.prefill, 0)
  // regression (engine restart) → re-anchor, no rates
  const s3 = tokenRatesSince(s2.anchor, 10, 20, 7000)
  assert.equal(s3.decode, null)
  assert.equal(s3.prefill, null)
  assert.deepEqual(s3.anchor, { decode: 10, prefill: 20, ts: 7000 })
  // missing counters (e.g. /metrics down) → previous anchor carried through
  const s4 = tokenRatesSince(s3.anchor, null, null, 9000)
  assert.equal(s4.anchor, s3.anchor)
  assert.equal(s4.decode, null)
})

test('NInfer cumulative hit rate: hits over (uncached + hits) via the shared pair accumulator', () => {
  // NInfer totals: total = computed (uncached) + hits; hits = prefix_cache_hit_tokens_total
  const p0 = pairStep(null, 29921749, 3121641 + 29921749)
  assert.equal(pairRate(p0.state), null) // first observation anchors
  // later: Δhits 1000, Δcomputed 500 → Δtotal 1500 → uncached 500, rate 1000/1500
  const p1 = pairStep(p0.state, 29922749, 3122141 + 29922749)
  assert.equal(p1.state.hit, 1000)
  assert.equal(p1.state.uncached, 500)
  assert.ok(Math.abs(pairRate(p1.state) - 1000 / 1500) < 1e-12)
})

test('buildNinferSample: online assembly — pool/free from occupancy, parked→retract, health from queue', () => {
  const base = {
    baseUrl: 'http://127.0.0.1:8082',
    now: 1_000_000,
    error: null,
    model: 'qwen4-35b-a3b',
    cacheHitRateCum: 0.9,
    spec: { acceptLength: null, acceptRate: 0.79 },
    parked: 0,
    genThroughput: 480.2,
    prefillThroughput: null,
  }
  const s = buildNinferSample({
    ...base,
    live: { phase: 'decode', running: 1, waiting: 0, maxRunning: 2, numUsedTokens: 182855, maxTotalTokens: 1572864 },
  })
  assert.equal(s.engine, 'ninfer')
  assert.equal(s.status, 'online')
  assert.equal(s.phase, 'decode')
  assert.equal(s.runningReqs, 1)
  assert.equal(s.maxRunningRequests, 2)
  assert.equal(s.tokenUsage, null) // no running-only gauge on NInfer
  assert.ok(Math.abs(s.kvPoolUsage - 182855 / 1572864) < 1e-12)
  assert.equal(s.kvFreeTokens, 1572864 - 182855)
  assert.equal(s.numUsedTokens, 182855)
  assert.equal(s.maxTotalTokens, 1572864)
  assert.equal(s.kvEvictableTokens, null) // occupancy already includes the retained cache
  assert.equal(s.retractedReqs, 0) // parked gauge mapped onto the retract field
  assert.equal(s.genThroughput, 480.2)
  assert.equal(s.cacheHitRateCum, 0.9)
  assert.equal(s.cacheHitRate, null) // no last-batch gauge
  assert.equal(s.prefillEvent, null) // no TTFT-count source on NInfer
  assert.equal(s.latency.samples, 0)
  assert.equal(s.health.kind, 'ok')
  assert.ok(s.spec !== null && s.spec.acceptLength === null && Math.abs(s.spec.acceptRate - 0.79) < 1e-9)
  // parked > 0 → retract badge (KV-lease suspensions)
  const s2 = buildNinferSample({ ...base, parked: 2, live: { phase: 'decode', running: 1, waiting: 0, maxRunning: 2, numUsedTokens: 100, maxTotalTokens: 1000 } })
  assert.equal(s2.health.kind, 'retract')
  // waiting > 0 → queued badge
  const s3 = buildNinferSample({ ...base, live: { phase: 'prefill', running: 0, waiting: 1, maxRunning: 2, numUsedTokens: 100, maxTotalTokens: 1000 } })
  assert.equal(s3.health.kind, 'queued')
  // live null (no signature anywhere) → offline sample
  const s4 = buildNinferSample({ ...base, live: null, error: 'HTTP 404', cacheHitRateCum: null, spec: null, parked: null, genThroughput: null, prefillThroughput: null })
  assert.equal(s4.status, 'offline')
  assert.equal(s4.health.kind, 'offline')
  assert.equal(s4.phase, 'idle')
  assert.equal(s4.kvPoolUsage, null)
  assert.equal(s4.kvFreeTokens, null)
})
