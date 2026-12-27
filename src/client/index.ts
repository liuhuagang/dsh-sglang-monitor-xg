/**
 * dsh-engine-monitor-xg client entry: installs stylesheet and locale, then
 * registers the engine monitor bar on `conversation.composer.dock` (id
 * 'engine-monitor', order 3 — below the built-in activity(0)/usage(1) stat
 * pills and the system monitor bar at order 2; DSH v0.2.0 split the single
 * 'stats' entry into two).
 *
 * @module dsh-engine-monitor-xg/client
 */

import { en, NS, zh } from './locales.ts'
import { EngineBar } from './EngineBar.tsx'
// Type-only: 拉入 ui-conversation 的 SlotMap 合并（composer.dock 槽位声明）。
import type {} from '@deepseek-ai/dsh-client-ui-conversation/client'

/** Structural slots face (register/inject) — matches the runtime SlotRegistry. */
type SlotsService = {
  inject(key: string, callback: () => () => void): () => void
  register(options: Record<string, unknown>, component: unknown): () => void
}

type ClientContext = {
  slots: SlotsService
  locale: {
    register(ns: string, dictionaries: { zh: Record<string, string>; en: Record<string, string> }): void
    bind(ns: string): (key: string, params?: Record<string, string | number>) => string
  }
  effect(fn: () => void | (() => void), label: string): void
}

/** Bar + panel styles. Class names prefixed `dsg-` to stay collision-free. */
const STYLES = `
.dsg-wrap {
  display: block;
  width: 100%;
  margin: 0 auto;
  box-sizing: border-box;
  /* 新 host 的 composer.dock 是横向 flex 条（内置统计 pill + 槽位条目 +
     上下文百分比排同一行）。flex 0 0 100% 让底栏在条内独占一整行，margin
     auto 保持居中；旧 host 的块级/纵向布局里 flex 被忽略，行为不变。 */
  /* 不得再加 max-width 上限：host 的 .dock 把 --dsh-composer-card-max-width
     重置为 initial，fallback 780px 会把 flex-basis: 100% 钳到 780px——本条
     固定段宽合计约 1150px > 780px，被迫在 .dsg-row 内折成两行（2026-12-27
     截图实证）。全宽 basis 才是独占一行的前提。 */
  flex: 0 0 100%;
}
/* host 的 .dock 是 nowrap：basis 100% 的项不会换行，而是整行横向溢出
   （底栏内容被挤到侧栏/视口外）。给容器补 flex-wrap: wrap。槽位渲染点带
   一层 div[data-slot] 锚点（display:contents，布局透明；其子才是 flex
   项）——.dsg-wrap 的直接父是锚点而非 .dock，容器须经锚点反查：“以
   composer.dock 锚点为直接子元素的 div”即 host 的 .dock（锚点是契约化的
   可寻址接缝）。首位选择器兜底宿主去掉锚点的形态（条目直接为 .dock 子
   元素），两者命中同一目标、互不冲突。特异性 (0,1,2)/(0,1,1) 均高于
   host 的 .dock 类 (0,1,0)。 */
div:has(> div[data-slot='conversation.composer.dock']),
div:has(> .dsg-wrap) {
  flex-wrap: wrap;
}
/* wrap 生效后，dock 的末个子元素（内置 ContextMeter）会独自占一行：
   order -1 把它拉回第 1 行，与统计 pill 组成居中的首行条带；:not 守卫
   保证槽位锚点/兄弟监控条不会被误拉。 */
div:has(> div[data-slot='conversation.composer.dock'])
  > :last-child:not(div[data-slot='conversation.composer.dock']),
div:has(> .dsg-wrap) > :last-child:not(.dsm-wrap):not(.dsg-wrap) {
  order: -1;
}
.dsg-bar {
  display: flex;
  flex-direction: column;
  align-items: center;
  width: 100%;
  margin: 0;
  padding: 4px 0 0;
  border: none;
  background: transparent;
  font: inherit;
  font-size: 12px;
  line-height: 20px;
  color: var(--dsw-alias-label-tertiary, #9aa0aa);
  font-variant-numeric: tabular-nums;
  cursor: pointer;
  text-align: center;
}
.dsg-bar:hover {
  color: var(--dsw-alias-label-secondary, #c8ccd4);
}
.dsg-row {
  display: flex;
  flex-wrap: wrap;
  justify-content: center;
  align-items: center;
  column-gap: 6px;
  row-gap: 2px;
  width: 100%;
}
.dsg-seg {
  display: inline-block;
  white-space: nowrap;
}
/* 固定段宽口径：每段固定 width（按中英双语最坏情况定宽）+ flex:none +
   overflow 省略号。轮询 tick 的数字位数变化（队列/运行计数、KV%、驱逐量、
   命中率、TTFT、吞吐、投机值）与换引擎（模型名长度差异大）都不改变段宽与
   整条总宽——居中的条不再左右移位，flex-wrap 换行数只取决于容器宽度、不随
   内容跳变（条高度稳定）。极端长值（超长模型名/超长 TTFT 等）省略号截断，
   悬停 title 显示完整值。调整任一段宽时须重新估中英最坏情况并同步 README
   开发节。 */
.dsg-host,
.dsg-engine,
.dsg-model,
.dsg-fixed-phase,
.dsg-fixed-queue,
.dsg-fixed-kv,
.dsg-fixed-hit,
.dsg-fixed-lat,
.dsg-fixed-spec,
.dsg-badge {
  flex: none;
  overflow: hidden;
  text-overflow: ellipsis;
}
/* host 段：127.0.0.1:8082 ≈ 7.7em；更长主机名截断 + 悬停看全值 */
.dsg-host {
  width: 8em;
  color: var(--dsw-alias-label-tertiary, #9aa0aa);
}
/* 引擎标签段（SGLang / Strata / Basalt 专有名词，固定宽防抖） */
.dsg-engine {
  width: 4.2em; /* 最宽「未知引擎」4 个 CJK = 4em；SGLang/Basalt ≈ 3.5em */
  color: var(--dsw-alias-label-tertiary, #9aa0aa);
  font-weight: 600;
}
/* 模型段固定槽位：dot + 名 ≈ 19 个拉丁字符（qwen4-35b-a3b-nvfp4 等常见名
   完整可见）；换引擎不整条跳变，超长模型名（如带空格的 Basalt id）截断，
   悬停 title 显示全值 */
.dsg-model {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  width: 11.2em; /* 19 字符 ≈ 10.6em + dot/间隙余量 */
  white-space: nowrap;
  font-weight: 600;
}
.dsg-model-name {
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.dsg-model .dsg-dot {
  width: 7px;
  height: 7px;
  flex: none;
}
/* 阶段段：预填充/解码中/加载中 = 3em；en loading ≈ 3.8em（600 字重） */
.dsg-fixed-phase {
  width: 4.0em;
  font-weight: 600;
}
/* 队列段：队列 999 · 运行 999/999 的中英最坏情况（逐 tick 抖动最大来源） */
.dsg-fixed-queue {
  width: 11.0em; /* 中英最坏 ≈ 10.4em */
}
/* KV 段：SGLang 带 Mamba 最坏情况「KV 运行 100% 驱逐 9999K 状态 100%」；
   5 位以上驱逐量等极端值截断，恒等式分解悬停可见 */
.dsg-fixed-kv {
  width: 16em;
}
/* 命中段：命中 100% / hit 100% */
.dsg-fixed-hit {
  width: 4.8em; /* 命中 100% ≈ 4.3em */
}
/* 延迟段：TTFT 123.4s · 1234t/s 最坏情况；更长 TTFT/吞吐截断 */
.dsg-fixed-lat {
  width: 10.4em; /* 最坏 ≈ 9.9em */
}
/* 投机段：投机 12.34 / spec 100%（无数据时恒定渲染「投机 —」占位，
   段与分隔符永不出现/消失，否则空闲↔预填充/解码切换会推挤健康徽标） */
.dsg-fixed-spec {
  width: 4.4em; /* 投机 12.34 ≈ 4.1em */
}
.dsg-err {
  color: var(--dsw-alias-label-tertiary, #9aa0aa);
  max-width: 26em;
  overflow: hidden;
  text-overflow: ellipsis;
}
.dsg-sep {
  color: var(--dsw-alias-border-l3, rgba(0, 0, 0, 0.25));
}
.dsg-badge {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 5px;
  font-weight: 600;
  /* 固定宽：中英文本长度差异大（正常 ↔ memory pressure），
     状态切换不引起整条伸缩 */
  width: 8.8em;
}
.dsg-dot {
  display: inline-block;
  width: 7px;
  height: 7px;
  border-radius: 50%;
  box-shadow: 0 0 0 2px color-mix(in srgb, currentColor 12%, transparent);
}
.dsg-panel {
  margin: 4px auto 0;
  max-width: 100%;
  padding: 10px 12px;
  border: 1px solid var(--dsw-alias-border-l2, rgba(0, 0, 0, 0.12));
  border-radius: 10px;
  background: var(--dsw-alias-bg-layer-1, #ffffff);
  font-size: 12px;
  color: var(--dsw-alias-label-primary, #1a1d24);
  color-scheme: light dark;
}
.dsg-server + .dsg-server {
  margin-top: 14px;
  padding-top: 10px;
  border-top: 1px solid var(--dsw-alias-border-l2, rgba(0, 0, 0, 0.08));
}
.dsg-panel-title {
  margin: 0 0 8px;
  font-size: 12px;
  font-weight: 600;
  color: var(--dsw-alias-label-secondary, #5b6472);
}
.dsg-sub {
  font-weight: 400;
}
.dsg-panel-empty {
  padding: 6px 0;
  color: var(--dsw-alias-label-tertiary, #9aa0aa);
}
.dsg-cols {
  display: flex;
  flex-wrap: wrap;
  gap: 16px;
  align-items: flex-start;
  margin-bottom: 8px;
}
.dsg-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12px;
  font-variant-numeric: tabular-nums;
}
.dsg-table th,
.dsg-table td {
  padding: 4px 10px;
  text-align: left;
  border-bottom: 1px solid var(--dsw-alias-border-l2, rgba(0, 0, 0, 0.08));
  white-space: nowrap;
}
.dsg-table th {
  font-weight: 500;
  color: var(--dsw-alias-label-tertiary, #9aa0aa);
}
.dsg-table .dsg-num {
  text-align: right;
}
.dsg-profile {
  width: auto;
  min-width: 16em;
}
.dsg-profile td.dsg-key {
  color: var(--dsw-alias-label-tertiary, #9aa0aa);
  padding-right: 14px;
}
.dsg-profile td.dsg-num {
  max-width: 22em;
  overflow: hidden;
  text-overflow: ellipsis;
}
.dsg-summary {
  flex: 1;
  min-width: 20em;
  color: var(--dsw-alias-label-secondary, #5b6472);
}
.dsg-close {
  margin-top: 8px;
  padding: 4px 14px;
  border: 1px solid var(--dsw-alias-border-l2, rgba(0, 0, 0, 0.12));
  border-radius: 6px;
  background: transparent;
  color: var(--dsw-alias-label-secondary, #5b6472);
  font-size: 12px;
  cursor: pointer;
}
.dsg-close:hover {
  border-color: var(--dsw-alias-label-secondary, #5b6472);
}
/* Prefill 会话归属块（跨后端全局） */
.dsg-prefill {
  margin-top: 12px;
  padding-top: 10px;
  border-top: 1px solid var(--dsw-alias-border-l2, rgba(0, 0, 0, 0.08));
}
.dsg-prefill-table {
  margin-top: 4px;
}
.dsg-conf {
  display: inline-block;
  min-width: 5.4em;
  padding: 0 6px;
  border-radius: 4px;
  font-size: 11px;
  font-weight: 600;
  text-align: center;
  white-space: nowrap;
}
.dsg-conf-exact {
  color: #2c8a45;
  background: color-mix(in srgb, #46a758 14%, transparent);
}
.dsg-conf-ambiguous {
  color: #b0790a;
  background: color-mix(in srgb, #e8b339 16%, transparent);
}
.dsg-conf-external {
  color: #6b7280;
  background: color-mix(in srgb, #9aa0aa 16%, transparent);
}
.dsg-prefill-inflight {
  margin-top: 6px;
  color: var(--dsw-alias-label-secondary, #5b6472);
}
.dsg-inflight-item + .dsg-inflight-item::before {
  content: ' · ';
}
`

function installStyles(): () => void {
  const style = document.createElement('style')
  style.dataset.plugin = 'dsh-engine-monitor-xg'
  style.textContent = STYLES
  document.head.appendChild(style)
  return () => { style.remove() }
}

/** Client services required by this plugin. */
export const inject = ['slots', 'locale']

/** Register the engine monitor bar on the composer dock. */
export function apply(ctx: ClientContext): void {
  ctx.effect(installStyles, 'dsh-engine-monitor-xg: styles')
  ctx.effect(() => ctx.locale.register(NS, { zh, en }), 'dsh-engine-monitor-xg: locale')
  // DSH v0.2.0 起内置统计拆成 activity(order 0)、usage(order 1)；system-monitor
  // 条在 order 2。本条取 order 3 保持三条从上到下：内置 pill → 系统条 → 引擎条。
  ctx.slots.inject('conversation.composer.dock', () => ctx.slots.register({
    name: 'conversation.composer.dock',
    id: 'engine-monitor',
    order: 3,
    locale: NS,
  }, EngineBar))
}
