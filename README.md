# dsh-engine-monitor-xg

**简体中文** · [English](README_EN.md)

DSH（DeepSeek Harness）多引擎后端观测插件：轮询本地推理后端，**引擎调度侧**
状态实时显示——排队/运行请求、KV 使用率与驱逐量（SGLang 口径）、缓存命中
率、TTFT/逐 token 延迟、生成吞吐、投机解码接受度，并自动给出健康徽标。
NInfer 线的口径差异（无延迟直方图、KV 池含保留缓存、吞吐为计数器差分）
见「引擎支持矩阵」与「已知限制」。

**引擎自动识别 + 在役后端自动跟随**：支持 SGLang / Strata / Basalt / NInfer
（以及任何暴露同族指标的面板引擎，见「扩展新引擎」）。本地引擎单卡分时
（切换 = 停旧起新，同一时刻至多一个在线），插件每 2s 探测全部候选后端并
识别引擎类型——**在线者即在役者**，换线（如 Strata → Basalt）无需改任何
配置，底栏自动切换。

与 `dsh-system-monitor-xg`（GPU 硬件侧：算力/带宽/功耗/温度）互补：本插件看
「引擎里发生了什么」——请求排队多深、KV 容量还够不够、前缀缓存命中没有、
投机解码接得住多少。两者配合即可回答「慢是排队还是算力」「显存压力来自谁」。

另附 **Prefill 会话归属**（近似）：把引擎侧的 prefill 事件（TTFT 计数增长）
与 DSH 会话的模型调用时间线做时间窗 join，回答「引擎正在 Prefill 的具体是
哪个会话」——精确 / 多候选 / 外部客户端 三级置信度。

## 引擎支持矩阵

| 引擎 | 识别信号 | 数据源 | 可用口径 | 不报告的口径（显示 —） |
|---|---|---|---|---|
| **SGLang**（qwen4 主档线，:30000） | `GET /v1/loads` 返回 `loads` 数组 | `/v1/loads` + `/metrics`（Prometheus 文本 `sglang:*`）+ `/get_model_info` + `/get_server_info` | 全部：排队/运行/抢占、KV 池三口径（运行/池占用/空闲余量）+ 驱逐量、Mamba 状态、命中双口径、TTFT/逐 token/E2E/排队延迟、投机接受长度+接受率、prefill 事件（uncached 精确和） | — |
| **Strata**（Flash-Next 线，:8081） | `GET /health` 返回 `service: "strata"` | `/metrics`（`Accept: text/plain` → Prometheus 文本 `vllm:*` + `strata:*`，含 TTFT/ITL/E2E 直方图；JSON 回退）+ `/health` 画像 | 排队/运行、阶段（reading→预填充 / generating→解码中）、实时 decode/prefill 吞吐、累计前缀缓存命中、投机接受率、TTFT/逐 token/E2E 延迟、prefill 事件（uncached ≈ Δprompt − Δ命中） | KV token 池三口径、抢占计数、Mamba、最近 batch 命中、排队延迟直方图、接受长度（无步数计数器）、max_running |
| **Basalt**（试验线，:8083） | `GET /health` 返回 `service: "basalt"` | `/metrics`（`Accept: text/plain` → Prometheus 文本 `basalt_*`，含 TTFT/E2E/TPOT 直方图与 GPU 显存分解；JSON 回退）+ `/health` 画像 | 同 Strata，另加：投机**接受长度**（position-1 报价 = 验证步数，长度 ≈ 1 + Δ接受/Δ步）、GPU 显存分解（KV 缓存 / 权重驻留 GB）、加载中阶段（loading） | KV token 池口径（以显存分解替代）、抢占计数、Mamba、最近 batch 命中、排队延迟直方图 |
| **NInfer**（Qwen4-35B-A3B NVFP4 线，:8082；stats 与主 API 同址） | `GET /v1/models` 返回 `owned_by: "ninfer"`（兜底：`/metrics` 的 `ninfer:` 前缀） | `/stats`（JSON：requests 分解 / capacity / KV 占用）+ `/metrics`（Prometheus 文本 `llamacpp:*` + `ninfer:*`）+ `/v1/models` + `/health` + `/v1/load` 画像 | 排队/运行（含 prefilling 分解）、阶段（prefilling/waiting→预填充）、KV 池占用 + 空闲余量（含保留缓存）、窗口吞吐（计数器差分、活动门控）、累计前缀缓存命中、投机接受率、parked→抢占字段 | KV 仅运行口径（tokenUsage）、TTFT/逐 token/E2E 延迟（无直方图）、prefill 事件（无 TTFT 计数源）、接受长度（无步数计数器）、权重/显存分解、Mamba、最近 batch 命中、驱逐量 |

识别顺序：`/health`（`service` 字段）→ `/v1/loads`（`loads` 数组）→
`/v1/models`（`owned_by: "ninfer"`）→ `/metrics` 文本前缀嗅探（`sglang:` /
`vllm:`+`strata:` / `basalt_` / `ninfer:`，行首锚定）。
候选在已知端口上换了引擎（特征消失）会自动标记 unknown 并在下一 tick
重新识别；离线候选每 tick 重试探测——**新起的引擎无需任何操作即被接管**。

> 本地四引擎均不校验鉴权（`/metrics`、`/health` 开放）。若未来某引擎开启
> API key，本插件暂不支持带鉴权探测（会显示 HTTP 401 → 离线）。

## 解决什么问题

本地引擎跑大模型时，多路并发评测最常见的三种"卡"各有明确信号，肉眼盯终端
日志看不全：

| 现象 | 本插件的信号 |
|---|---|
| 请求在排队（TTFT 分钟级） | `队列 N` 段 + 排队中徽标 + 排队等待延迟（SGLang） |
| 长冷 prefill 进行中（大上下文 20–90s） | `阶段：预填充` 段（SGLang 附待算 uncached ~N tok；Strata/Basalt/NInfer 附 ~N tok/s 读入） |
| KV 容量吃紧（请求被抢占/吞吐受损） | `显存压力`（KV ≥90%）→ `抢占中`（retracted > 0）——SGLang 口径；NInfer 以 parked（KV 租约挂起）计数映射抢占字段 |
| 投机解码没接住（decode 变慢） | `投机 x.xx` 接受长度 / `投机 xx%` 接受率段 |
| 换线后监控对着空端口 | 自动识别 + 自动切换（在线者即在役者），无需改配置 |

前缀缓存命中率（命中态 prefill 0.1s 级 vs 未命中 20–90s）也直接可见。

## 特性

- **Web 底栏实时显示**（2s 轮询，只渲染在线后端）：引擎标签（SGLang /
  Strata / Basalt / NInfer）、模型名、阶段（空闲/预填充/解码中/加载中，悬停可见判据
  与工作量信号）、`队列 · 运行/上限`、KV 段（SGLang：运行使用率 + 驱逐量
  常驻 + Mamba 状态，悬停恒等式分解；NInfer：池占用（含保留缓存）+ 空闲
  余量；Basalt：KV 缓存/权重显存分解；Strata：
  无池口径显示 —）、缓存命中（累计口径为主）、TTFT 窗口均值 + 生成吞吐、
  投机接受段，健康徽标（正常=绿 / 排队=琥珀 / 显存压力·缓存驱逐=橙 /
  抢占/离线=红）
- **点击展开**：全部候选后端（含离线及其原因）逐一分区——引擎配置画像
  （引擎/版本/模型/上下文/状态 + 引擎特有行）、60 点窗口统计、最近 20 个
  采样点表格
- **agent 工具 `engine_metrics`**（+ `sglang_metrics` 兼容别名，同一实现）：
  会话内随时查询后端状态 + 窗口统计（评测报告与性能归因可直接引用；参数
  `window` 控制统计窗口），输出另含 Prefill 会话归属段；离线候选汇总为一行
- **Prefill 会话归属**（展开面板底部 + 工具输出）：每个 prefill 事件标注
  精确→会话 / N 候选 / 外部客户端，及当前在飞的 DSH 调用；面板展开时 2s
  实时刷新
- **多后端**：`servers` 配置支持多个基址（如 router 前后端分离场景）；
  缺省 = 自动探测四个本地引擎（30000 / 8081 / 8083 / 8082）
- **采样 JSONL 落盘**：`~/.dsh/dsh-engine-monitor/engine-<日期>.jsonl`
  （2026-12-06 前身为 dsh-sglang-monitor-xg，旧目录
  `~/.dsh/dsh-sglang-monitor/sglang-*.jsonl` 保留不迁移）
- **零运行时依赖**：Node 内置 fetch 轮询，Prometheus 文本解析纯函数实现
  （label 值含空格/转义引号均可解析——Basalt 的 model id 就带空格）

## 数据来源

| 端点 / 事件 | 用途 |
|---|---|
| `GET /v1/loads`（SGLang） | 调度器状态主源（运行/等待/抢占请求、token 使用率、缓存命中、吞吐、显存分布、投机统计；跨 dp-rank 求和/取最值；另含 `num_waiting_uncached_tokens` 排队未命中 token——阶段判定的关键信号，见「阶段推断」；`total_prefill_uncached_tokens` 仅作参考信息——引擎仅在"上一步也是 prefill"的步上累加，单 chunk prefill 会漏计，不作为归属数据源） |
| `GET /metrics`（SGLang，Prometheus 文本） | `sglang:*` gauge 补充（如 `mamba_usage` 仅此处有）+ 延迟直方图 `_sum/_count` 差分 → 窗口均值（TTFT / 逐 token / E2E / 排队）+ `prefill_effective_tokens_total` 计数差分 → 累计前缀缓存命中率（跨 rank 求和；计数回退自动重新锚定）+ `time_to_first_token_seconds` 计数差分 → prefill 事件（完成数）+ `uncached_prompt_tokens_histogram` `_sum/_count` 差分 → uncached token 精确和 + `kv_evictable_tokens`（池内可驱逐缓存）→ KV 池占用与空闲余量 + `evicted_tokens_total` 计数差分 → 本 tick 驱逐量（缓存驱逐徽标） |
| `GET /metrics`（Strata/Basalt，`Accept: text/plain`） | Prometheus 文本（Strata：`vllm:*` + `strata:*`；Basalt：`basalt_*`）：运行/等待请求、状态 one-hot（`strata:live_state` / `basalt_model_state`）、实时 decode/prefill 吞吐、前缀缓存 queries/hits 计数器（累计命中率 + prefill 事件 uncached 估算）、投机 draft 计数器（Basalt 另有 position 分位报价 = 验证步数）、延迟直方图 `_sum/_count` 差分 → 窗口均值、Basalt GPU 显存分解（`basalt_gpu_memory_part_bytes` part=experts/kv/other）。引擎忽略 Accept 头时回退 JSON `/metrics`（降级：无延迟窗口与 prefill 事件，计数仍工作） |
| `GET /stats` + `GET /metrics`（NInfer） | `/stats`（JSON，`object: "ninfer.stats"`）为活态主源：requests 分解（running/waiting/prefilling/admitted）、capacity（max_concurrency / kv_capacity_tokens / max_context）、occupancy.device_main_kv_tokens（设备 KV 占用，**含保留缓存镜像**，引擎不拆分活跃与缓存）。`/metrics`（Prometheus 文本 `llamacpp:*` + `ninfer:*`）补 /stats 没有的：投机 draft 计数器（`ninfer:draft_tokens_total` / `draft_accepted_tokens_total` → 窗口接受率）、前缀缓存命中计数（`ninfer:prefix_cache_hit_tokens_total`）、uncached prefill / decode token 计数器（`llamacpp:prompt_tokens_total` / `tokens_predicted_total` → 窗口吞吐差分）、parked gauge（→ 抢占字段）。`/stats` 未应答而 metrics 特征在时按 llamacpp gauge 建降级活态。NInfer 无延迟直方图 → 无延迟窗口与 prefill 事件 |
| `GET /v1/models` + `GET /health` + `GET /v1/load`（NInfer 画像） | 静态配置画像：served 模型 / 上下文窗口 / 状态 + **起服全参数**（`status.args` → extra 行：max_concurrency / kv_dtype / disk_kv_path / host_kv_mib 等）+ 容量行（kv_capacity_tokens / host_kv_budget_gib / host_kv_used_gib）；仅在上线/重连时刷新 |
| `GET /health`（识别 + 画像） | Strata/Basalt 的 `service` 字段识别引擎；画像行（模型 / max_context / images / loaded / family）仅在上线/重连时刷新 |
| `GET /get_model_info` + `GET /get_server_info`（SGLang） | 静态配置画像（版本 / 模型路径 / 上下文 / KV 精度 / 注意力后端 / 投机算法 / 最大并发 / 显存预留；仅在上线/重连时刷新，低变更数据） |
| DSH 会话事件流（`session/created` + `session/event`） | Prefill 会话归属的 DSH 侧时间线：`step/start`（调用开始）→ `assistant/message`（内嵌 `stream` 给出首 token 时刻；关闭调用 + usage + 路由），辅以 `request/context`（路由）与 `session/title`（标题） |

SGLang 后端需要 `--enable-metrics` 才能提供 `/metrics`（XGLLMEval 的
`Scripts/sglang-qwen4/serve.sh` 已启用）；未启用时插件仍工作（`/v1/loads`
独立提供调度器状态，延迟段显示 —）。Strata/Basalt 的 `/metrics` 默认可用。

## 安装（部署到 DSH web profile）

```powershell
# 1. 构建（在插件目录；从 DSH checkout 借 tsc/tsdown，无需 npm install）
cd plugins\dsh-engine-monitor-xg
npm run build

# 2. 无需拷贝：web profile 已把本插件声明为 link: 依赖（node_modules/
#    dsh-engine-monitor-xg 是本仓库 plugins/dsh-engine-monitor-xg 的符号
#    链接），构建通过即完成部署；并确认 cordis.patch.yml 含 insert 条目
#    （见下方配置；缺省 servers = 自动探测四个本地引擎）

# 3. 重启 DSH Web，打开任意会话页，输入框下方出现引擎条（在线者即在役者）：
#    SGLang ● qwen4-35b-a3b-nvfp4 │ 空闲 │ 队列 0 · 运行 0 │ KV 运行 0% 驱逐 0K │ 命中 0% │ TTFT — · 255t/s ●正常
#    （Strata/Basalt/NInfer 在线时同一位置显示对应引擎标签与各自可用口径）
```

## 使用

- 底栏每 2s 刷新一次，只渲染在线后端（单卡分时 → 在线者即在役者）；悬停
  查看细节（token 数 / 接受率 / 健康依据 / 引擎判据）
- 点击展开**全部候选**（含离线及原因）：引擎配置 + 窗口统计 + 近期采样表 +
  Prefill 会话归属（最近 prefill 事件的 精确/候选/外部 标注 + 在飞 DSH 调用，
  2s 实时刷新）
- Agent 会话中直接调用工具（例）：
  ```
  使用 engine_metrics 工具查询当前在役推理后端状态，window=30
  ```
  （`sglang_metrics` 为兼容别名，同一实现）

## REST API（host 侧，供脚本/底栏轮询）

| 端点 | 说明 |
|---|---|
| `GET /engine-monitor/api/snapshot` | 最新采样点 `{ now: { ts, servers } }`（servers 含全部候选，每个带 `engine` 字段） |
| `GET /engine-monitor/api/history?window=120` | 采样历史窗口（环形缓冲） |
| `GET /engine-monitor/api/profile` | 各候选静态配置画像 |
| `GET /engine-monitor/api/summary?window=60` | 各候选窗口统计（均值/峰值） |
| `GET /engine-monitor/api/prefills?window=30` | Prefill 会话归属：`{ events: [{event, candidates, session, confidence}], inFlight }` |

## 配置（cordis.patch.yml insert 的 config）

```yaml
- insert:
    - id: dsh-engine-monitor-xg
      name: 'dsh-engine-monitor-xg'
      config:
        # servers 缺省 = 自动探测四个本地引擎：
        #   http://127.0.0.1:30000（SGLang）/ :8081（Strata）/ :8083（Basalt）
        #   / :8082（NInfer；stats 与主 API 同址）
        # 显式列表覆盖缺省（单个或多个基址）
        # servers:
        #   - 'http://127.0.0.1:30000'
        intervalMs: 2000    # 轮询间隔（500–60000ms）
        historySize: 1800   # 内存环形缓冲条数（60–86400；2s 间隔下 ≈1 小时）
        persist: true       # JSONL 落盘开关（目录 ~/.dsh/dsh-engine-monitor/）
        timeoutMs: 3000     # 单次请求超时（500–30000ms）
```

## 健康评估语义

徽标按严重度取第一个命中（纯函数 `assessHealth`，引擎无关——引擎不报告的
字段为 null，不参与对应判定）：

1. **离线**：全部数据源失败（附失败原因：超时/连接拒绝（后端未启动？）/
   HTTP 状态/无法识别引擎）
2. **抢占中**：`num_retracted_reqs > 0`——KV 容量不足触发抢占，吞吐已受损
   （SGLang 口径；NInfer 把 `ninfer:parked_requests`——KV 租约不足被挂起排队
   恢复的请求——映射到该字段；Strata/Basalt 不报告抢占 → 不触发）
3. **显存压力**：`token_usage ≥ 90%` 或 `mamba_usage ≥ 90%`（SGLang 口径；
   NInfer 无仅运行口径 → 不触发——池满且缓存活跃是 NInfer 的正常态，
   压力信号看 parked 计数与空闲余量）
4. **缓存驱逐**：本 tick `evicted_tokens_total` 有增长——池实质已满，前缀
   缓存正在被丢弃（SGLang 口径）
5. **排队中**：等待调度请求 > 0（全引擎）
6. **正常**：其余

## 缓存命中率：SGLang 双口径与族引擎累计口径

**SGLang** 的 `cache_hit_rate` gauge（`/v1/loads` 与 `/metrics` 同源）记录的是
**调度器最近一次日志 batch 的命中率**：prefill batch 写入该批前缀命中
（cached / (cached + new)），decode batch 无条件写 0。agent 会话大部分时间
在 decode，所以该值在 0% ↔ ~100% 间跳动，**不能当作缓存整体健康度**。因此
插件另算一个**累计命中率**：对 `/metrics` 的
`sglang:prefill_effective_tokens_total` 计数器（mode: input / device_hit /
host_hit / storage_hit）做跨 rank 求和与差分，hit / (hit + input) 自计数
锚点起累计；后端重启（计数回退）自动清零并重新锚定。底栏"命中"段显示累计
值（锚点后尚无 prefill 流量时回退显示最近 batch 值），悬停与"近期采样"表
同时给出两个口径。

**Strata/Basalt** 没有"最近 batch"口径，只有累计计数器：前缀缓存
queries/hits（Strata `vllm:prefix_cache_queries_total` /
`vllm:prefix_cache_hits_total`；Basalt `basalt_prefix_cache_query_tokens_total`
/ `basalt_prefix_cache_hit_tokens_total`）做差分累计，hit / (hit + uncached)
自锚点起累计（回退重锚同上）。底栏"命中"段即累计值。注意这与 SGLang 的
"最近 batch" gauge 语义不同——族引擎没有该概念，悬停说明已注明。

**NInfer** 同样只有累计口径：`ninfer:prefix_cache_hit_tokens_total`（命中）
与 `llamacpp:prompt_tokens_total`（uncached，复用前缀不计入）构成
(hit, uncached + hit) 计数器对，hit / (hit + uncached) 自锚点起累计（回退
重锚同上）。底栏"命中"段即累计值。

## 阶段推断（空闲 / 预填充 / 解码中 / 加载中）

每个采样点推断引擎工作阶段，底栏独立段显示（悬停可见判据）：

| 引擎 | 预填充 | 解码中 | 加载中 | 空闲 |
|---|---|---|---|---|
| SGLang | `num_waiting_uncached_tokens > 0`（有 uncached prompt token 待 prefill 计算）或 `num_waiting_reqs > 0` | 无待算 prefill 工作且 `num_running_reqs > 0` | —（引擎就绪才响应） | 全零 |
| Strata/Basalt | `live.state = reading` | `live.state = generating` | `live.state = loading`（Basalt） | `idle` / `unloaded` / `asleep` |
| NInfer | `requests.prefilling > 0` 或 `requests.waiting > 0` | `requests.running > 0` | —（就绪前不响应） | 全零 |

**SGLang 的关键信号是 `num_waiting_uncached_tokens`**：SGLang 的 chunked
prefill（`--chunked-prefill-size`，如 8192）把大 prompt 分块计算，正在分块
的请求（引擎内部 `chunked_req`）**既不属于运行 batch 也不属于等待队列**——
长冷 prefill（大上下文 20–90s）全程 `运行 0 · 排队 0`，只看这两个计数器会把
整个 prefill 期误报为「空闲」。该字段 = 等待队列 uncached token + 进行中
分块请求的剩余 uncached token，随 prefill 推进逐 chunk 递减，是「prefill
进行中」的唯一精确信号。`cache_hit_rate` **不**用作阶段判据（decode 恒 0、
冷 prefill 亦 0，二者不可区分）。

**Strata/Basalt** 直接报告引擎状态机（`live.state`），reading 即 prefill
进行中；底栏附 live prefill 吞吐（`strata:live_prefill_tok_s_mean` /
`basalt_prefill_tokens_per_second`，reading/generating 阶段有效）。

**NInfer** 报告 requests 分解（`/stats`）：prefilling/waiting 即 prefill，
running 即 decode。注意 NInfer 的 running 计数**涵盖 prefill 中的请求**
（实测大 prompt 请求全程 prefilling 与 running 并存），故 prefill 判定优先。
底栏附窗口 prefill 吞吐（计数器差分，活动门控）。

## KV 口径：SGLang 三水平 vs 族引擎

**SGLang** 对"KV 容量还剩多少"有三个口径，插件一起显示：

| 口径 | 计算 | 含义 |
|---|---|---|
| 运行 `token_usage` | `num_used_tokens / max_total_num_tokens` | 仅**当前运行请求**的 token 占比；radix 缓存驻留前缀（evictable）不计入 |
| 池占用 | `(num_used + kv_evictable) / max_total`，钳制在 1 | 池的物理占用；缓存活跃时钉在 ~100% |
| 空闲余量 | `max_total − num_used − kv_evictable`，向下取 0 | 不驱逐任何已缓存前缀还能吸收的新 prefill |

稳态下三者的"水平"都是常量（SGLang 的设计就是用缓存前缀把池填满），
**有信息量的是变化率：前缀被驱逐的速率**（`evicted_tokens_total` 计数差分）
——底栏"KV"段常驻显示驱逐量（无驱逐显示 0K），驱逐 > 0 亮「缓存驱逐」橙色
徽标；悬停给出 运行/缓存/空闲 恒等式分解。怎么读：空闲 ≈ 0 + 零驱逐 = 正常
稳态；驱逐持续 > 0 = 池满抖动（其他会话的前缀正在被丢）；retracted > 0 =
容量硬失败（抢占）。

**Strata/Basalt** 不报告 KV token 池（无对应 gauge）：底栏 KV 段对 Strata
显示 —（显存总量/利用率看系统监控条），对 Basalt 显示 GPU 显存分解
（`KV 缓存 XG 权重 YG`，来自 `basalt_gpu_memory_part_bytes` 的 kv/experts
部分——elastic KV 的驻留形态）。投机解码的 KV 压力在族引擎上体现为 decode
间隙/吞吐变化，而非池占用数字。

**NInfer** 报告设备 KV 池（`/stats`）：占用 = `occupancy.device_main_kv_tokens
/ capacity.kv_capacity_tokens`（池起服时按 N × max-context 预分配），空闲
余量 = 容量 − 占用（LRU 驱逐 / KV 租约挂起前的余量），底栏 KV 段显示
`KV 池 X% 空 YK`。注意 NInfer 的占用**含保留缓存镜像**（引擎不拆分活跃
序列与缓存），因此没有仅运行口径（tokenUsage 为 —，显存压力徽标不触发——
池满且缓存活跃是它的正常态）；缓存驱逐压力另看队列段的 parked 计数（KV
租约不足被挂起，映射抢占字段）与空闲余量的消耗速度。

## Prefill 会话归属（哪个会话正在 Prefill）

各引擎均不暴露逐请求身份（请求 id 不出现在调度接口或指标里），因此归属是
**近似的时间窗 join**，两侧信号分别是：

- **引擎侧（何时发生了 prefill）**：TTFT 直方图计数在一个采样间隔内增长
  Δ 次 → 该 tick 产生一个 prefill 事件（Δ 个 prefill 完成）。uncached 尺寸
  按引擎取值：SGLang = 同 tick `uncached_prompt_tokens_histogram` 的 Δsum
  （精确和，按**请求完成时**观测，长 decode 会把 prefill 的尺寸推入后续
  tick）；Strata/Basalt = 同窗口 前缀缓存计数器 Δprompt − Δhit（估算，无
  逐请求直方图）。**NInfer 无延迟直方图、也无 prefill 完成计数 → 不产生
  prefill 事件**（归属对 NInfer 不可用；实时"正在预填充"仍可由阶段段与
  prefill 吞吐观察，在飞 DSH 调用列表也不受影响）
- **DSH 侧（那时哪个会话在飞）**：会话事件流维护调用台账——`step/start`
  开启调用（turn/step 键），DSH 侧首 token 时间取自 `assistant/message`
  内嵌压缩流里的第一个 token 记录，同一事件关闭调用并记录 usage 与路由；
  `session/title` 提供展示标题

归属判据（纯函数 `attributePrefills`）：候选 = 开始于
`[事件时刻 − 3 分钟, 事件时刻 + 3 秒]` 内、且在事件时刻仍开放（或 5 秒
宽限内刚关闭）的 DSH 调用——3 分钟回看窗覆盖长冷 prefill（大上下文首日
调用可达 20–90s），3 秒前瞻窗覆盖"TTFT 样本下一轮才可见"的管线延迟。

- **精确（exact）**：唯一候选 → 归属该会话
- **多候选（ambiguous）**：≥2 个候选（同一 tick 内 ≥2 路 DSH 会话并发
  prefill）→ 列出全部候选
- **外部（external）**：无候选 → 流量来自 DSH 之外（如 XGLLMEval 评测
  作业直连后端）

入口：展开面板底部的「Prefill 会话归属」块（展开时 2s 轮询
`/engine-monitor/api/prefills`）、`engine_metrics` 工具的归属段、每个采样点
携带 `prefillEvent`（随 JSONL 落盘，可事后离线归因）。

**归属局限（请诚实解读结果）**：

1. 时间窗 join，非精确 join：引擎无逐请求身份，候选窗口外的调用不可见
2. 同一 tick 内 ≥2 路 DSH 会话并发 prefill → 多候选（无法再细分）
3. 无候选 = 外部客户端——若 DSH 会话的模型路由未指向被监控后端
   （多后端/多 provider 场景），其调用仍是候选，可能误挂
4. uncached 尺寸：SGLang 按**请求完成时**观测（非 prefill 完成时）；
   Strata/Basalt 为窗口估算（Δprompt − Δhit），与归属会话不必严格对应
   同一调用；DSH 侧 inputTokens 是 tokenizer 估算，两者不必严格相等
5. DSH/插件重启后台账为空：重启到首次新调用之间的 prefill 事件会显示
   为外部（会话恢复时 `session/created` 重放只补历史调用，不补实时）
6. 更精确的替代：引擎 `--log-requests` + 请求 id 代理层透传 + 日志 tail
   ——可覆盖外部客户端，但日志含用户内容且需重启后端，故未作为默认

## 已知限制

- 采样间隔内无新请求完成时，TTFT 等延迟段显示 —（窗口无样本，非后端故障）
- Strata/Basalt 不报告：KV token 池三口径、抢占计数、Mamba 状态、最近 batch
  命中、排队延迟直方图、max_running（Strata 的接受长度——无验证步数计数器；
  Basalt 的接受长度为 position-1 报价推导的近似值）
- NInfer 不报告/不具备：延迟直方图（TTFT/逐 token/E2E → 窗口延迟与 prefill
  会话归属对 NInfer 不可用）、KV 仅运行口径（tokenUsage）、权重/显存分解、
  Mamba、最近 batch 命中、驱逐量计数、投机接受长度（无验证步数计数器，
  只报接受率）；引擎自身的 `throughput_tokens_per_second` 是慢平滑均值
  （实测几乎不随当前活动变化），故吞吐改用累计 token 计数器差分 ÷ tick
  间隔并做活动门控；host/disk 缓存层占用只在画像行给出连接时快照
  （host_kv_used_gib），非逐 tick
- Strata/Basalt 的 `/metrics` 若忽略 `Accept: text/plain` 回退 JSON：延迟
  窗口与 prefill 事件不可用（计数/命中率/阶段仍工作）——当前两引擎版本
  （Strata 0.2.23 / Basalt 0.7.0）均正常返回 Prometheus 文本
- 引擎开启 API key 鉴权时暂不支持（探测 401 → 离线）；本地四引擎均无鉴权
- 跨 dp-rank 的投机统计按均值聚合；单卡单引擎（XGLLMEval 现状）无此问题
- 底栏挂在会话页（composer.dock），无会话时不显示（与内置统计行一致）
- SGLang `/metrics` 未启用（无 `--enable-metrics`）时延迟、mamba 与 KV 空闲
  余量段不可用
- 累计命中率自计数锚点起算：后端重启 / DSH 重启后重新锚定（计数回退自动
  检测），不是进程启动以来的全量
- Prefill 会话归属是时间窗近似 join（非逐请求精确）：局限清单见上节 6 条
- 未知服务占用候选端口时显示「无法识别引擎」并每 tick 重试（不会误报为
  某引擎）

## 开发

```powershell
npm run build   # tsc host + tsdown client bundle + 类型检查
npm test        # node --test（纯逻辑层 58 个用例：Prometheus 解析（含空格 label）/差分/累计命中率（双机制 + NInfer 计数器对）/阶段推断/KV 池占用与空闲余量与驱逐/prefill 事件/会话归属/聚合/健康/窗口统计/引擎识别与提取（含 NInfer /stats+/metrics）/NInfer 窗口吞吐与组装/族投机与 uncached 估算）
```

- 结构：`src/` host（`engines.ts` 引擎适配层 / `logic.ts` 纯函数层 /
  `sampler.ts` 轮询器 / `prefill-trace.ts` 会话归属存储 / `ledger.ts` 落盘 /
  `index.ts` 入口：REST + 工具 + 会话事件监听）、
  `src/client/` 浏览器端（`EngineBar.tsx` 底栏 + 归属块、`fetch.ts` 同步 XHR
  轮询、`locales.ts` 双语字典）
- **底栏固定段宽口径**：每段（host / 引擎 / 模型 / 阶段 / 队列 / KV / 命中 /
  延迟 / 投机 / 健康徽标）固定宽度（按中英双语最坏情况定宽）+ `flex:none` +
  overflow 省略号——轮询 tick 的数字位数变化与换引擎（模型名长度差异大）都
  不改变段宽与整条总宽：居中的条不左右移位，`flex-wrap` 换行数只取决于容器
  宽度、不随内容跳变（条高度稳定）。极端长值（超长模型名、超长 TTFT 等）
  省略号截断，悬停 title 显示完整值。段宽常量在 `src/client/index.ts` 的
  STYLES，调整须重新估中英最坏情况
- 判断逻辑全部是 `logic.ts` / `engines.ts` 纯函数，调整判据/阈值必须同步
  更新 `tests/logic.spec.mjs`
- 构建脚本从 DSH checkout（默认 `D:\deepseek-harness`，`$env:DSH_CHECKOUT`
  可覆盖）junction 类型依赖并借用其 tsc/tsdown，本插件目录无需 `npm install`
- web profile 以 link: 符号链接部署（node_modules 里的插件目录即本仓库目录）：
  改代码后重新构建 + 重启 DSH 即生效，勿向 `node_modules/` 拷贝 `lib/`

### 扩展新引擎（泛化接口）

`engines.ts` 是唯一的引擎知识所在，新增一个引擎 = 三件事：

1. **识别规则**：`identifyFrom*` 加一个分支（该引擎的自报信号，如 /health
   的 service 字段、/v1/models 的 owned_by 或独有指标前缀），`EngineKind`
   加一个成员
2. **提取函数**：`extract<Engine>Text(parsed)` 把该引擎的 /metrics 载荷映射
   到统一的 `FamilyLive`（或像 SGLang 那样走 `/v1/loads` + gauge 提取，或
   像 NInfer 那样走 `/stats` JSON + `/metrics` 计数器提取），
   引擎不报告的字段留 null（底栏/工具自动降级为 —）
3. **延迟直方图名映射**：`LatencyNames` 常量（ttft/itl/e2e/queue 的指标
   基名；无排队直方图的引擎 queue 填 null；无直方图的引擎整体返回 null）

采样器的识别→采样→特征消失重识别、计数锚定/回退重锚、prefill 事件、累计
命中率、健康评估全部引擎无关，新引擎免费获得。

### 关键技术决策

- **数据通道**：底栏 2s 轮询 host REST API（同步 XHR——DSH web 环境会随机
  stall 异步 fetch，与 dsh-system-monitor-xg 同款结论）
- **引擎适配层**：引擎知识集中在 `engines.ts`（识别 + 提取 + 指标名映射，
  全部纯函数）；采样器只编排 I/O 与锚定状态。Strata/Basalt 首选
  `Accept: text/plain` 的 Prometheus 文本（带延迟直方图，复用 SGLang 时代
  的 `_sum/_count` 窗口管线），JSON 回退兜底
- **自动切换**：候选集 = 配置 `servers` 或缺省三引擎；每 tick 全量探测，
  在线者出数据（单卡分时 → 在线者即在役者）；特征消失（同端口换引擎）
  → 标记 unknown 下 tick 重识别；离线→在线转变时重取静态画像
- **跨 rank 聚合**（SGLang）：请求计数器/显存池跨 dp-rank 求和（独立调度器）；
  使用率/命中率取最值（告警取最坏）；TP 部署下 gauge 取规范 rank
  （tp/pp/ep=0，各 rank 状态一致）
- **延迟窗口**：Prometheus 直方图 `_sum/_count` 差分求窗口均值
  （Δsum/Δcount）；计数回退（后端重启）→ 该窗口为 null 并重新锚定基线
- **累计命中率双机制**：SGLang 用 mode 计数器（input/hit 分模式），族引擎用
  (hit, total) 计数器对——同一锚定语义（首观测锚定/回退重锚/缺失携带）
- **族引擎投机统计**：累计 draft 计数器差分 → 窗口接受率；Basalt 的
  position-1 报价 = 验证步数 → 接受长度 ≈ 1 + Δ接受/Δ步（近似，文档注明）；
  Strata 无步数计数器 → 只报接受率；NInfer 同 Strata（只报接受率）
- **NInfer 吞吐与 KV 池**：引擎自身 `throughput_tokens_per_second` 是慢平滑
  均值（实测几乎不随当前活动变化），故窗口吞吐 = 累计 token 计数器差分
  （committed decode / computed prefill）÷ tick 间隔，活动门控（running/
  prefilling/waiting 或差分 > 0 才报）；命中用共享 (hit, total) 计数器对
  （total = uncached + hit）；KV 池占用含保留缓存（引擎不拆分），故无
  tokenUsage、显存压力徽标不触发，parked 计数映射抢占字段
- **KV 池占用 / 空闲 / 驱逐**（SGLang）：`num_used_tokens`（运行）+
  `kv_evictable_tokens`（可驱逐缓存）除以池容量得池占用，钳制 1；空闲余量 =
  池 − 运行 − 可驱逐（向下取 0）。稳态水平钉死无信息量；**决策变量是驱逐
  速率**（`evicted_tokens_total` 计数差分），底栏段内常驻显示 + 缓存驱逐徽标
- **画像刷新**：静态画像是低变更大 payload，仅在离线→在线转变时重取
  （覆盖"重启换了参数/换了引擎"的场景）
- **prefill 事件**：TTFT 直方图计数差分（跨 label 变体求和）标记 prefill
  完成；计数回退重新锚定，期间不产生事件。uncached 尺寸引擎相关（见上）
- **会话归属**：DSH 侧时间线（会话事件流）与引擎侧 prefill 事件按时间窗
  join；台账纯内存，重启即清空，重放由 `session/created` 的 `ownEvents()` 完成
- **Prometheus 解析**：label 块按引号感知扫描（值可含空格与转义引号——
  Basalt 的 model id `Qwen3.8-Flash-Next NVIDIA-NVFP4` 带空格，旧的首空格
  切分会整行丢弃）

## 历史

2026-12-21 v0.6.0 适配 **NInfer** 线（Qwen4-35B-A3B NVFP4，:8082；`/stats` +
`/metrics` 适配层，默认候选扩为四引擎）。2026-12-06 由 **dsh-sglang-monitor-xg**
v0.4.4 泛化改名而来（SGLang 单引擎观测 → SGLang/Strata/Basalt 多引擎观测 +
自动识别切换）。旧落盘目录 `~/.dsh/dsh-sglang-monitor/` 保留；GitHub 快照库
待新建（dsh-engine-monitor-xg）。

## License

MIT
