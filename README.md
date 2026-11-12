# dsh-sglang-monitor-xg

**简体中文** · [English](README_EN.md)

DSH（DeepSeek Harness）SGLang 后端观测插件：轮询推理服务的 `/v1/loads` 与
`/metrics`，**引擎调度侧**状态实时显示——排队/运行/被抢占请求、KV 运行
使用率与驱逐量（池满压力信号；池占用/空闲余量见悬停分解）、缓存命中率、
TTFT/逐 token 延迟、生成吞吐、投机解码接受度，并自动给出健康徽标（离线 /
抢占中 / 显存压力 / 缓存驱逐 / 排队中 / 正常）。

与 `dsh-system-monitor-xg`（GPU 硬件侧：算力/带宽/功耗/温度）互补：本插件看
「引擎里发生了什么」——请求排队多深、KV 容量还够不够、前缀缓存命中没有、
投机解码接得住多少。两者配合即可回答「慢是排队还是算力」「显存压力来自谁」。

另附 **Prefill 会话归属**（近似）：把引擎侧的 prefill 事件（TTFT 计数增长）
与 DSH 会话的模型调用时间线做时间窗 join，回答「SGLang 正在 Prefill 的
具体是哪个会话」——精确 / 多候选 / 外部客户端 三级置信度。

## 解决什么问题

SGLang 跑本地大模型（如 XGLLMEval 的 Qwen3.8-27B / WSL / 30000 端口）时，
多路并发评测最常见的三种"卡"各有明确信号，肉眼盯终端日志看不全：

| 现象 | 本插件的信号 |
|---|---|
| 请求在排队（TTFT 分钟级） | `队列 N` 段 + 排队中徽标 + 排队等待延迟 |
| 长冷 prefill 进行中（大上下文 20–90s） | `阶段：预填充（待算 uncached ~N tok）` 段 |
| KV 容量吃紧（请求被抢占/吞吐受损） | `显存压力`（KV ≥90%）→ `抢占中`（retracted > 0） |
| 投机解码没接住（decode 变慢） | `投机 x.xx` 接受长度/接受率段 |

前缀缓存命中率（命中态 prefill 0.1s 级 vs 未命中 20–90s）也直接可见。

## 特性

- **Web 底栏实时显示**（2s 轮询）：模型名、阶段（空闲/预填充/解码中，
  悬停可见判据与待算 uncached token 量）、`队列 · 运行/上限`、KV 运行使用率
  + 驱逐量（常驻，无驱逐显示 0K；悬停可见运行 / 可驱逐缓存 / 空闲的恒等式
  token 分解）+ Mamba 状态、缓存命中（累计口径为主；悬停可见最近 batch 的
  引擎 gauge）、TTFT 窗口均值 + 生成吞吐、投机接受长度，
  健康徽标（正常=绿 / 排队=琥珀 / 显存压力·缓存驱逐=橙 / 抢占/离线=红）
- **点击展开**：引擎配置画像（版本 / 模型路径 / 上下文 / KV 精度 / 注意力后端 /
  投机算法 / 最大并发 / 显存预留）、60 点窗口统计、最近 20 个采样点表格
- **agent 工具 `sglang_metrics`**：会话内随时查询后端状态 + 窗口统计
  （评测报告与性能归因可直接引用；参数 `window` 控制统计窗口），
  输出另含 Prefill 会话归属段
- **Prefill 会话归属**（展开面板底部 + 工具输出）：每个 prefill 事件
  标注 精确→会话 / N 候选 / 外部客户端，及当前在飞的 DSH 调用；
  面板展开时 2s 实时刷新
- **多后端**：`servers` 配置支持多个基址（如 router 前后端分离场景），
  底栏逐行显示
- **采样 JSONL 落盘**：`~/.dsh/dsh-sglang-monitor/sglang-<日期>.jsonl`
- **零运行时依赖**：Node 内置 fetch 轮询，Prometheus 文本解析纯函数实现

## 数据来源

| 端点 / 事件 | 用途 |
|---|---|
| `GET /v1/loads` | 调度器状态主源（运行/等待/抢占请求、token 使用率、缓存命中、吞吐、显存分布、投机统计；跨 dp-rank 求和/取最值；另含 `num_waiting_uncached_tokens` 排队未命中 token——阶段判定的关键信号，见「阶段推断」；`total_prefill_uncached_tokens` 仅作参考信息——引擎仅在"上一步也是 prefill"的步上累加，单 chunk prefill 会漏计，不作为归属数据源） |
| `GET /metrics` | `sglang:*` gauge 补充（如 `mamba_usage` 仅此处有）+ 延迟直方图 `_sum/_count` 差分 → 窗口均值（TTFT / 逐 token / E2E / 排队）+ `prefill_effective_tokens_total` 计数差分 → 累计前缀缓存命中率（跨 rank 求和；计数回退自动重新锚定）+ `time_to_first_token_seconds` 计数差分 → prefill 事件（完成数）+ `uncached_prompt_tokens_histogram` `_sum/_count` 差分 → uncached token 精确和 + 请求数（按请求完成时观测）+ `kv_evictable_tokens`（池内可驱逐缓存）→ KV 池占用与空闲余量（池 − 运行 − 可驱逐）+ `evicted_tokens_total` 计数差分 → 本 tick 驱逐量（缓存驱逐徽标） |
| `GET /get_model_info` + `GET /get_server_info` | 静态配置画像（仅在上线/重连时刷新，低变更数据） |
| DSH 会话事件流（`session/created` + `session/event`） | Prefill 会话归属的 DSH 侧时间线：`step/start`（调用开始）→ `assistant/message`（内嵌 `stream` 给出首 token 时刻；关闭调用 + usage + 路由），辅以 `request/context`（路由）与 `session/title`（标题） |

后端需要 `--enable-metrics` 才能提供 `/metrics`（XGLLMEval 的
`Scripts/sglang/server_args.sh` 已启用）；未启用时插件仍工作（`/v1/loads`
独立提供调度器状态，延迟段显示 —）。

## 安装（部署到 DSH web profile）

```powershell
# 1. 构建（在插件目录；从 DSH checkout 借 tsc/tsdown，无需 npm install）
cd plugins\dsh-sglang-monitor-xg
npm run build

# 2. 无需拷贝：web profile 已把本插件声明为 link: 依赖（2026-10-12 迁移，
#    node_modules/dsh-sglang-monitor-xg 是本仓库 plugins/dsh-sglang-monitor-xg
#    的符号链接），构建通过即完成部署；
#    并确认 cordis.patch.yml 含 insert 条目（见下方配置；缺省服务器
#    http://127.0.0.1:30000 即 XGLLMEval 的本地 SGLang）

# 3. 重启 DSH Web，打开任意会话页，输入框下方出现 SGL 行：
#    SGL ● qwen3.8-27b │ 队列 0 · 运行 0/4 │ KV 6% 状态 8% │ 命中 0% │ TTFT 545ms · 77t/s │ 投机 3.86 ●正常
```

## 使用

- 底栏每 2s 刷新一次，直接可读；悬停查看细节（token 数 / 接受率 / 健康依据）
- 点击展开引擎配置 + 窗口统计 + 近期采样表 + Prefill 会话归属
  （最近 prefill 事件的 精确/候选/外部 标注 + 在飞 DSH 调用，2s 实时刷新）
- Agent 会话中直接调用工具（例）：
  ```
  使用 sglang_metrics 工具查询 SGLang 后端当前状态，window=30
  ```

## REST API（host 侧，供脚本/底栏轮询）

| 端点 | 说明 |
|---|---|
| `GET /sglang-monitor/api/snapshot` | 最新采样点 `{ now: { ts, servers } }` |
| `GET /sglang-monitor/api/history?window=120` | 采样历史窗口（环形缓冲） |
| `GET /sglang-monitor/api/profile` | 各后端静态配置画像 |
| `GET /sglang-monitor/api/summary?window=60` | 各后端窗口统计（均值/峰值） |
| `GET /sglang-monitor/api/prefills?window=30` | Prefill 会话归属：`{ events: [{event, candidates, session, confidence}], inFlight }` |

## 配置（cordis.patch.yml insert 的 config）

```yaml
- insert:
    - id: dsh-sglang-monitor-xg
      name: 'dsh-sglang-monitor-xg'
      config:
        servers:            # 后端基址（单个或多个；缺省 http://127.0.0.1:30000）
          - 'http://127.0.0.1:30000'
        intervalMs: 2000    # 轮询间隔（500–60000ms）
        historySize: 1800   # 内存环形缓冲条数（60–86400；2s 间隔下 ≈1 小时）
        persist: true       # JSONL 落盘开关（目录 ~/.dsh/dsh-sglang-monitor/）
        timeoutMs: 3000     # 单次请求超时（500–30000ms）
```

## 健康评估语义

徽标按严重度取第一个命中（纯函数 `assessHealth`）：

1. **离线**：`/v1/loads` 与 `/metrics` 均失败（附失败原因：超时/连接拒绝/HTTP 状态）
2. **抢占中**：`num_retracted_reqs > 0`——KV 容量不足触发抢占，吞吐已受损
3. **显存压力**：`token_usage ≥ 90%` 或 `mamba_usage ≥ 90%`（运行请求自身接近占满池）
4. **缓存驱逐**：本 tick `evicted_tokens_total` 有增长——池实质已满，前缀缓存正在被丢弃
5. **排队中**：`num_waiting_reqs > 0`
6. **正常**：其余

## 缓存命中率的两个口径

SGLang 的 `cache_hit_rate` gauge（`/v1/loads` 与 `/metrics` 同源）记录的是
**调度器最近一次日志 batch 的命中率**：prefill batch 写入该批前缀命中
（cached / (cached + new)），decode batch 无条件写 0。agent 会话大部分时间
在 decode，所以该值在 0% ↔ ~100% 间跳动（新会话 prefill 无缓存前缀 → 0%，
继续会话 prefill 几乎全命中 → ~100%），**不能当作缓存整体健康度**。

因此本插件另算一个**累计命中率**：对 `/metrics` 的
`sglang:prefill_effective_tokens_total` 计数器（mode: input /
device_hit / host_hit / storage_hit）做跨 rank 求和与差分，
hit / (hit + input) 自计数锚点起累计；后端重启（计数回退）自动清零并重新
锚定。底栏"命中"段显示累计值（锚点后尚无 prefill 流量时回退显示最近
batch 值），悬停与"近期采样"表同时给出两个口径；`sglang_metrics` 工具
输出两者。

## 阶段推断（空闲 / 预填充 / 解码中）

每个采样点推断引擎工作阶段（纯函数 `computePhase`），底栏独立段显示
（悬停可见判据）：

| 阶段 | 判据 |
|---|---|
| 预填充 | `num_waiting_uncached_tokens > 0`（有 uncached prompt token 待 prefill 计算）或 `num_waiting_reqs > 0`（有请求排队，如全缓存命中、uncached 估计为 0） |
| 解码中 | 无待算 prefill 工作且 `num_running_reqs > 0` |
| 空闲 | 全零 |

**关键信号是 `num_waiting_uncached_tokens`**：SGLang 的 chunked prefill
（`--chunked-prefill-size`，如 2048）把大 prompt 分块计算，正在分块的请求
（引擎内部 `chunked_req`）**既不属于运行 batch 也不属于等待队列**——长冷
prefill（大上下文 20–90s）全程 `运行 0 · 排队 0`，只看这两个计数器会把
整个 prefill 期误报为「空闲」。该字段 = 等待队列 uncached token + 进行中
分块请求的剩余 uncached token，随 prefill 推进逐 chunk 递减，是「prefill
进行中」的唯一精确信号。

`cache_hit_rate` **不**用作阶段判据：它是最近一次日志 batch 的命中率，
decode 恒为 0，冷 prefill（无缓存前缀）也是 0——与解码不可区分（见「缓存
命中率的两个口径」）。

`sglang_metrics` 工具的预填充阶段附「待算 uncached ~N tok」
（90K token 冷 prefill 期间显示 ~88K tok 并逐块递减），进行中的工作量
直接可读。

## KV 占用的三个数字

SGLang 对"KV 容量还剩多少"有三个口径，本插件一起显示：

| 口径 | 计算 | 含义 |
|---|---|---|
| 运行 `token_usage` | `num_used_tokens / max_total_num_tokens`（`/v1/loads` 与 `/metrics` 同源） | 仅**当前运行请求**的 token 占比；radix 缓存里驻留的前缀（evictable）不计入，池实际 ~99% 占满时可能只显示 10–25% |
| 池占用 | `(num_used_tokens + kv_evictable_tokens) / max_total_num_tokens`，钳制在 1 以内（两个 gauge 在引擎记账下可能轻微超池） | 池的物理占用；缓存活跃时钉在 ~100% |
| 空闲余量 | `max_total_num_tokens − num_used_tokens − kv_evictable_tokens`，向下取 0 | 不驱逐任何已缓存前缀还能吸收的新 prefill |

**但稳态下三者的"水平"都是常量**：SGLang 的设计就是用缓存前缀把池填满
（radix 缓存常驻、无 TTL），缓存一旦活跃，池占用钉 ~100%、空闲钉 ~0——
三者是 `运行 + 可驱逐 + 空闲 = 池` 的恒等式，水平没有信息量，正如现代
OS 的空闲内存恒 ≈0（管理得好的内存不闲置，压力看换页速率）。

**有信息量的是变化率：前缀被驱逐的速率**（`evicted_tokens_total` 计数差分）
——它决定"其他会话的前缀正在被丢多快"，才是"正在进行的会话后续轮次 /
新会话会不会全量 prefill"的预测变量。所以显示分层是：

- 底栏"KV"段：运行% + 状态%（随负载变化的水平）+ **驱逐量常驻**（无驱逐显
  示 0K，/metrics 未启用显 —；量级即信息：2K 与 200K 是两回事），驱逐 > 0
  时亮「缓存驱逐」橙色徽标
- 悬停：运行 / 可驱逐缓存 / 空闲 的恒等式 token 分解（空闲只在过渡期——
  重启预热、大规模驱逐——才有水平意义）
- 窗口统计：窗口内驱逐总量（速率口径）；"近期采样"表有逐点驱逐列；
  `sglang_metrics` 工具输出三个水平 + 驱逐口径

**怎么读**：

- 空闲 ≈ 0 + 零驱逐 = 正常稳态（缓存填满池、前缀在被复用而非被顶掉）
- 驱逐量持续 > 0 → 池满抖动：LRU 正在丢弃其他会话的前缀，后续轮次 / 新
  会话可能全量 prefill（命中受损、prefill 成本回升）
- retracted > 0 → 容量硬失败（抢占，见「抢占中」徽标）
- 空闲很大（十万~百万 token 级）→ 池有余量（通常刚重启、或刚发生大规模
  驱逐后缓存尚未回填）
- 深度排查还可看 `eviction_duration_seconds` 的 pass 计数与小请求 TTFT

## Prefill 会话归属（哪个会话正在 Prefill）

SGLang 不暴露逐请求身份（请求 id 不出现在 `/v1/loads` 或 `/metrics`），
因此归属是**近似的时间窗 join**，两侧信号分别是：

- **引擎侧（何时发生了 prefill）**：`time_to_first_token_seconds` 计数在
  一个采样间隔内增长 Δ 次 → 该 tick 产生一个 prefill 事件（Δ 个 prefill
  完成）；事件的 uncached 尺寸取同 tick `uncached_prompt_tokens_histogram`
  的 `_sum/_count` 差分——Δsum 即窗口内完成请求的 uncached prompt token
  精确和，Δcount 即完成请求数（两者跨 label 变体求和；注意该直方图按
  **请求完成时**观测，长 decode 会把 prefill 的尺寸推入后续 tick）
- **DSH 侧（那时哪个会话在飞）**：会话事件流维护调用台账——
  `step/start` 开启调用（turn/step 键），DSH 侧首 token 时间取自
  `assistant/message` 内嵌压缩流里的第一个 token 记录（现事件词表没有
  `assistant/chunk`：直播增量走 cordis `agent/assistant-stream`，落盘形态是
  `assistant/message` 的 `stream`），同一事件关闭调用并记录 usage 与路由；
  `session/title` 提供展示标题

归属判据（纯函数 `attributePrefills`）：候选 = 开始于
`[事件时刻 − 3 分钟, 事件时刻 + 3 秒]` 内、且在事件时刻仍开放
（或 5 秒宽限内刚关闭）的 DSH 调用——3 分钟回看窗覆盖长冷 prefill
（大上下文首日调用可达 20–90s），3 秒前瞻窗覆盖"TTFT 样本下一轮
才可见"的管线延迟。

- **精确（exact）**：唯一候选 → 归属该会话
- **多候选（ambiguous）**：≥2 个候选（同一 tick 内 ≥2 路 DSH 会话并发
  prefill）→ 列出全部候选
- **外部（external）**：无候选 → 流量来自 DSH 之外（如 XGLLMEval 评测
  作业直连后端）

入口：展开面板底部的「Prefill 会话归属」块（展开时 2s 轮询
`/sglang-monitor/api/prefills`）、`sglang_metrics` 工具的归属段、
每个采样点携带 `prefillEvent`（随 JSONL 落盘，可事后离线归因）。

**归属局限（请诚实解读结果）**：

1. 时间窗 join，非精确 join：SGLang 无逐请求身份，候选窗口外的调用不可见
2. 同一 tick 内 ≥2 路 DSH 会话并发 prefill → 多候选（无法再细分；
   候选的 uncached 尺寸与 DSH 侧 inputTokens 可人工对照）
3. 无候选 = 外部客户端——若 DSH 会话的模型路由未指向被监控后端
   （多后端/多 provider 场景），其调用仍是候选，可能误挂
4. uncached 尺寸按**请求完成时**观测（非 prefill 完成时）：长 decode 会把
   某次 prefill 的尺寸推入后续 tick，事件尺寸与归属会话不必严格对应同一
   调用；且 DSH 侧 inputTokens 是 tokenizer 估算，两者不必严格相等
5. DSH/插件重启后台账为空：重启到首次新调用之间的 prefill 事件会显示
   为外部（会话恢复时 `session/created` 重放只补历史调用，不补实时）
6. 更精确的替代（方案 B）：SGLang `--log-requests` + 请求 id 代理层
   透传 + 日志 tail——可覆盖外部客户端，但日志含用户内容且需重启后端，
   故未作为默认

## 开发

```powershell
npm run build   # tsc host + tsdown client bundle + 类型检查
npm test        # node --test（纯逻辑层 31 个用例：Prometheus 解析/差分/累计命中率/阶段推断/KV 池占用与空闲余量与驱逐/prefill 事件/会话归属/聚合/健康/窗口统计）
```

- 结构：`src/` host（`logic.ts` 纯函数层 / `sampler.ts` 轮询器 /
  `prefill-trace.ts` 会话归属存储 / `ledger.ts` 落盘 /
  `index.ts` 入口：REST + 工具 + 会话事件监听）、
  `src/client/` 浏览器端（`SglangBar.tsx` 底栏 + 归属块、`fetch.ts` 同步 XHR 轮询）
- 判断逻辑全部是 `logic.ts` 纯函数，调整判据/阈值必须同步更新
  `tests/logic.spec.mjs`
- 构建脚本从 DSH checkout（默认 `D:\deepseek-harness`，`$env:DSH_CHECKOUT`
  可覆盖）junction 类型依赖并借用其 tsc/tsdown，本插件目录无需 `npm install`
- web profile 以 link: 符号链接部署（node_modules 里的插件目录即本仓库目录）：
  改代码后重新构建 + 重启 DSH 即生效，勿向 `node_modules/` 拷贝 `lib/`

### 关键技术决策

- **数据通道**：底栏 2s 轮询 host REST API（同步 XHR——DSH web 环境会随机
  stall 异步 fetch，与 dsh-system-monitor-xg 同款结论）
- **跨 rank 聚合**：请求计数器/显存池跨 dp-rank 求和（独立调度器）；
  使用率/命中率取最值（告警取最坏）；TP 部署下 gauge 取规范 rank
  （tp/pp/ep=0，各 rank 状态一致）
- **延迟窗口**：Prometheus 直方图 `_sum/_count` 差分求窗口均值
  （Δsum/Δcount）；计数回退（后端重启）→ 该窗口为 null 并重新锚定基线
- **KV 池占用 / 空闲 / 驱逐**：`num_used_tokens`（运行，/v1/loads 优先）+
  `kv_evictable_tokens`（可驱逐缓存，仅 /metrics）除以池容量得池占用，钳制 1；
  空闲余量 = 池 − 运行 − 可驱逐（向下取 0）。三者是恒等式，稳态下水平钉死
  （池≈100%、空闲≈0），无信息量；**决策变量是驱逐速率**——驱逐量取
  `evicted_tokens_total` 计数差分（跨 cache_type 求和，回退重锚），底栏段内
  常驻显示（无驱逐 0K）+ 缓存驱逐徽标，空闲/池占用下沉到悬停分解
- **画像刷新**：`/get_server_info` 是低变更大 payload，仅在
  离线→在线转变时重取（覆盖"重启换了参数"的场景）
- **prefill 事件**：`time_to_first_token_seconds` 计数差分（跨
  `is_streaming` 变体求和）标记 prefill 完成；计数回退（后端重启）
  重新锚定，期间不产生事件。uncached 尺寸取
  `uncached_prompt_tokens_histogram` 的 `_sum/_count` 差分（Δsum 为精确
  token 和），而非 `/v1/loads` 的 `total_prefill_uncached_tokens`——后者仅在
  连续 prefill 步上累加，单 chunk prefill 漏计（实测冷 473 token prefill
  增量为 0）
- **阶段推断**：以 `num_waiting_uncached_tokens > 0` 为 prefill 主判据
  （含进行中分块请求的剩余 uncached token——`chunked_req` 不计入运行/排队
  计数器，长冷 prefill 期间是唯一精确信号）；`cache_hit_rate` 不作判据
  （decode 恒 0、冷 prefill 亦 0，二者不可区分，见「阶段推断」）
- **会话归属**：DSH 侧时间线（会话事件流）与引擎侧 prefill 事件按
  时间窗 join（见「Prefill 会话归属」）；台账纯内存，重启即清空，
  重放由 `session/created` 的 `ownEvents()` 完成

## 已知限制

- 采样间隔内无新请求完成时，TTFT 等延迟段显示 —（窗口无样本，非后端故障）
- 跨 dp-rank 的投机统计按均值聚合；单卡单引擎（XGLLMEval 现状）无此问题
- 底栏挂在会话页（composer.dock），无会话时不显示（与内置统计行一致）
- `/metrics` 未启用（无 `--enable-metrics`）时延迟、mamba 与 KV 空闲余量段
  不可用（空闲余量需要 `kv_evictable_tokens` gauge）
- 累计命中率自计数锚点起算：后端重启 / DSH 重启后重新锚定（计数回退自动
  检测），不是进程启动以来的全量
- Prefill 会话归属是时间窗近似 join（非逐请求精确）：局限清单见
  「Prefill 会话归属」节的 6 条说明（并发多候选 / 外部客户端 / 重启空白期等）

## License

MIT
