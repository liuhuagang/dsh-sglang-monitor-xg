/**
 * Unit tests for the pure logic layer of dsh-sglang-monitor-xg:
 * Prometheus parsing, histogram windows, cumulative prefill hit rate,
 * cross-rank gauge selection, /v1/loads aggregation, KV pool occupancy +
 * eviction counter, health assessment, sample assembly, window stats.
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
  buildServerSample,
  canonicalSeries,
  computePhase,
  evictionSince,
  extractGauges,
  firstTokenTimeFromStream,
  histogramWindows,
  kvFreeTokens,
  latencyFromWindows,
  ledgerApplyEvent,
  ledgerFinalizeOpen,
  ledgerPruneStale,
  newCallLedger,
  parsePrometheus,
  poolUsage,
  prefillEventsSince,
  prefillHitCumulative,
  prefillHitRate,
  windowStats,
} from '../lib/logic.js'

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
  const l = latencyFromWindows(windows)
  assert.equal(l.ttftMs, 500)
  assert.equal(l.e2eMs, 1200)
  assert.equal(l.itlMs, 20)
  assert.equal(l.queueMs, null)
  assert.equal(l.samples, 2)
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

test('prefillEventsSince: first observation anchors, no event', () => {
  const { a } = pollPair(TTFT(3, 3) + UNCA(40, 40000), TTFT(3, 3) + UNCA(40, 40000))
  const r = prefillEventsSince(null, a, null, 0, 1000)
  assert.equal(r.event, null)
  assert.equal(r.state.ttftCount, 4) // 3 (streaming) + 1 (non-streaming)
})

test('prefillEventsSince: count delta → event with exact uncached sum', () => {
  const { a, b, windows } = pollPair(TTFT(3, 3) + UNCA(40, 40000), TTFT(5, 7) + UNCA(42, 40716))
  const anchor = prefillEventsSince(null, a, null, 0, 1000).state
  // two prefills complete: ttft 4→6; uncached Δcount 40→42, Δsum 40000→40716 (mean 358)
  const r = prefillEventsSince(anchor, b, windows[UNCACHED], 512, 2000)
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
  const anchor = prefillEventsSince(null, a, null, 0, 1000).state
  const r = prefillEventsSince(anchor, b, null, 0, 2000)
  assert.equal(r.event !== null, true)
  assert.equal(r.event.completions, 2)
  assert.equal(r.event.uncachedTokens, null)
  assert.equal(r.event.uncachedRequests, null)
})

test('prefillEventsSince: idle, regression and missing-metrics handling', () => {
  const { a, b } = pollPair(TTFT(3, 3) + UNCA(40, 40000), TTFT(3, 3) + UNCA(40, 40000))
  const anchor = prefillEventsSince(null, a, null, 0, 1000).state
  // no new completion → no event, state values unchanged
  const idle = prefillEventsSince(anchor, b, null, 0, 3000)
  assert.equal(idle.event, null)
  assert.deepEqual(idle.state, anchor)
  // counter regression (restart) → re-anchor, no event
  const reset = prefillEventsSince(idle.state, parsePrometheus(TTFT(1, 1) + UNCA(2, 200)), null, 0, 4000)
  assert.equal(reset.event, null)
  assert.equal(reset.state.ttftCount, 2)
  // ttft count absent this poll (metrics parse miss) → previous state kept
  const missed = prefillEventsSince(reset.state, { gauges: {}, histograms: {} }, null, 0, 5000)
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
