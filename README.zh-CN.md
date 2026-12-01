# warmswitch

[English](README.md) | **简体中文**

一个兼容 OpenAI 接口的多模型路由网关，面向“每一步都可能换模型”的 Agent。
Agent 在执行工具的空档里，warmswitch 会把当前对话预先填进路由器接下来可能选中的模型，
等真的切过去时，目标模型的前缀缓存已经是热的，不用把它上次之后的所有内容重新算一遍。
用的是目标模型自己的 KV，所以输出和冷启动完全一致，没有精度损失。

```
 第 t 步：planner 回答 ──► Agent 执行工具（加速卡空闲 1–3 秒）──► 第 t+1 步：路由器选中 executor
                            │                                               │
                            └─ warmswitch 把对话预填进 executor              └─ executor 的前缀缓存里
                               （以及其他可能被选中的模型）                       除了工具输出都已经有了
```

## 为什么做这个

按步路由在 Agent 里已经很常见：大模型做规划，小模型执行工具调用，再来一个模型做审查。
每次切到一个没看过最新几轮的模型，都要把它上次之后的内容全部 prefill 一遍，
这正是首字延迟里随对话变长而变长的那部分。

避免这部分开销有两条路：

* **把 KV 跨模型翻译过去。** 把上一个模型的缓存映射到下一个模型的空间
  （DroidSpeak、C2C、同家族不同尺寸之间的岭回归映射、vLLM semantic-router 的跨模型 KV 复用 epic）。
  快，但有损，而且只适用于有人训练过映射的模型对。这个方向已经有不少开源实现，比较拥挤。
* **在空闲时间里给其他模型预填。** ShadowPrefill（arXiv 2611.13176，2026 年 11 月）表明，
  在 Agent 调用工具期间预填路由器 *没有* 选中的模型，可以把切换延迟降低 8.5%–21.4%，且不损失精度。
  论文没有公开代码。

warmswitch 把第二条路做成了一个可以直接接入的网关开源实现，并补上部署时真正需要的几块：
决定预热 *谁*；保证预填的 token 在不同聊天模板和分词器下确实是下一次请求的前缀；
真实请求一到就立刻让路；以及每个请求在“不切、预热切、冷切、映射切（插件）”之间做选择。

## 工作原理

**1. 跨模板的稳定前缀。** 只有现在预填的 token 正好是下一次请求（按 *该模型自己的* token）的前缀，预热才有用。
这并不等于“到目前为止的对话”：生成提示符下一轮不在同一位置；BPE 合并会跨过和后续内容的边界；
有些模板还会改写历史（Qwen3 在新的 user 轮到来时会删掉之前 assistant 轮里的 `<think>`，但工具结果之后不会）。
`stable_prefix` 不为每种模板写特判，而是在对话后面拼上“预期下一轮角色”的探针
（带 `tool_calls` 的 assistant 之后是工具结果，否则是工具或用户），用目标模型自己的分词器编码，取公共前缀。
乐观一点是安全的：请求只会复用真正匹配上的 token，猜错只浪费预热算力，不会影响正确性。（`src/warmswitch/prefix.py`）

**2. 预热谁。** 如果模型 *m* 还差 *d* 个 token 没填，预热要花它 `t(d)` 秒算力；如果下一步路由器选中 *m*，
就能省下同样 `t(d)` 秒的延迟。所以每花一秒预热算力，期望节省的延迟恰好是 `P(下一个 = m)`。
配合可分块、可抢占、保留部分进度的 prefill，这就是一个分数背包问题：按 `P(下一个 = m)` 从高到低预热，
低于价格线（`min_probability`）的不预热，下一个请求一到就停。`P(下一个 = m)` 来自带衰减的转移计数
（全局和每个会话各一份），也可以混入你自己路由器给出的分布。（`scheduler.py`、`predictor.py`）

**3. 抢占。** 预热按块执行（128–256 个 token）。同一后端来了真实请求，会在下一个块边界拿到锁；
同一会话来了新请求，会取消该会话剩下的预热。已经填进去的部分留在缓存里。（`backends/local.py`、`gateway.py`）

**4. 切换决策。** 每个请求，决策器都根据各后端的缓存状态和在线延迟模型
`t = a + b·n + c·n·ctx/1024`（用每次请求和预热的实测值做递推最小二乘拟合）给各个选项打分：

| 动作 | 含义 |
|---|---|
| `same` | 路由器选的就是上一步的模型 |
| `warm` | 切换；目标模型已缓存历史（到最后一个 assistant 轮为止）的 95% 以上 |
| `cold` | 切换；目标模型除了新的一轮，还要补算一部分历史 |
| `mapped` | 由 KV 映射插件把上一个模型的缓存翻译过去后切换（按实测保留率设门槛） |
| `hold` | 仅 `tradeoff` 策略：路由器的偏好不值一次冷切，留在上一个模型 |

默认的 `honor` 策略总是使用路由器的选择，只决定怎么切。（`costmodel.py`、`mapping.py`）

**5. 后端。**

* `OpenAICompatBackend`：接 vLLM（`--enable-prefix-caching`）和 SGLang。预热就是一个 `max_tokens=1`、
  以最后一个 assistant 轮结尾、带 `add_generation_prompt: false` 的请求。网关记一本“发过什么”的账，
  并用 `usage.prompt_tokens_details.cached_tokens` 校正（vLLM 需 `--enable-prompt-tokens-details`）。
* `LocalBackend`：进程内的 transformers 模型，自带前缀 KV 存储、分块 prefill 和抢占，CPU 演示就跑在它上面。
* `SimBackend`：用延迟公式代替模型，用于测试和模拟。

## 结果

在 CPU 上回放一段按步路由的编码 Agent 轨迹（planner → executor 1–3 步 → planner，打补丁后偶尔交给 reviewer；
每次工具调用 0.8–2.5 秒），3 条轨迹 × 每条 24 步，预热在后台实时进行：

| 策略 | 切换首字延迟中位数 (ms) | 切换首字延迟均值 (ms) | 切换首字延迟最大值 (ms) | 同模型首字延迟均值 (ms) | 预热 token | 其中被用到 | prefill 总 token |
|---|---:|---:|---:|---:|---:|---:|---:|
| cold | 398 | 586 | 7152 | 211 | 0 | 0 | 25744 |
| all | 177 | 196 | 493 | 201 | 23454 | 16751 | 32447 |
| predict | 182 | 315 | 6919 | 200 | 17358 | 14599 | 28502 |

三条轨迹共 52 次切换。`predict` 让切换首字延迟的中位数**降低 54%（398 → 182 ms）**，总 prefill 算力多花 11%。
每次空档预热所有模型（`all`）的中位数差不多，还覆盖了那一次罕见的 reviewer 切换（最差 0.5 秒而不是 6.9 秒），
但算力多花 26%。`predict` 在第 0 条轨迹的第 22 步时已经学到 reviewer 很少被选中，就没预热它，那次切换是冷切。
这正是 `min_probability` 控制的取舍。（表中 cold = 不预热，all = 全部预热，predict = warmswitch 默认策略）

* **切换首字延迟**统计的是模型和上一步不同的那些步。**同模型首字延迟**用来确认预热没有拖慢其他步。
* **预热 token** 是额外花掉的 prefill 算力；**其中被用到**是之后在该模型上真正从缓存读到的预热 token。
* 三个模型都是 **随机初始化权重** 的 Llama 架构模型（替身权重；这个环境下载不了模型权重），
  参数量约 2400 万、300 万、2400 万，分词器不同（三套 BPE 词表），聊天模板也不同
  （带 Qwen3 风格思考剥离的 ChatML、Llama 3、ChatML）。延迟取决于形状和 token 数，与权重数值无关，
  所以这些时间是这台 CPU 上该尺寸模型的真实测量；生成的文本是噪声，回放时历史里保留的是轨迹里记录的回复，
  保证每种策略看到的是同一段对话。
* 换成 GPU 上真实的 8B–70B 模型，绝对数值会差很多；多个模型共用一张卡时，预热还会和其他会话的解码抢资源。
  这些数字只用来演示机制，不是性能预测。复现：`python benchmarks/bench_trace.py`，逐步原始数据在 `benchmarks/results/`。

缓存命中是精确的：`tests/test_local_backend.py` 检查了预热命中后的首 token logits 与完整重算一致。

## 快速开始

```bash
pip install -e ".[server]"          # 只要网关（vLLM / SGLang 后端）
pip install -e ".[all]"             # 加上本地 transformers 后端，用于 CPU 演示
```

接在两个 vLLM 服务前面：

```bash
vllm serve Qwen/Qwen3-32B --port 8001 --enable-prefix-caching --enable-prompt-tokens-details
vllm serve Qwen/Qwen3-4B  --port 8002 --enable-prefix-caching --enable-prompt-tokens-details
warmswitch serve --config examples/vllm.json --port 8080
```

```bash
curl -s localhost:8080/v1/chat/completions -H 'X-Session-Id: task-42' \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "修一下 loader 的测试"}]}' -D -
# x-warmswitch-action: same | warm | cold | mapped | hold
# x-warmswitch-cached-tokens: ...
```

`"model": "auto"` 交给配置的路由器选；写具体后端名则强制使用它（其他模型照样预热）。
每次 Agent 运行用一个会话 id。`GET /warmswitch/stats` 可以看决策、首字延迟和预热账目。

进程内调用：

```python
from warmswitch import WarmSwitch
from warmswitch.backends.openai_compat import OpenAICompatBackend

gw = WarmSwitch([
    OpenAICompatBackend("planner", "http://localhost:8001/v1", model="Qwen/Qwen3-32B"),
    OpenAICompatBackend("executor", "http://localhost:8002/v1", model="Qwen/Qwen3-4B"),
])
out = gw.chat(messages, session="task-42", model="planner")
print(out.decision.action, out.result.cached_tokens, out.result.ttft_s)
```

没有 GPU 时：

```bash
python examples/quickstart.py                              # 模拟后端，秒出结果
warmswitch trace --steps 24 --out trace.json               # 生成合成 Agent 轨迹
warmswitch replay --config examples/local-cpu.json --trace trace.json
python benchmarks/bench_trace.py                           # 上面的结果表
```

## 与已有工作的区别

| | 模型之间传递什么 | 是否精确 | 是否需要训练映射 | 开源代码 |
|---|---|---|---|---|
| DroidSpeak、C2C、岭回归/学习式 KV 映射、vllm-cross-model-kv | 翻译后的 KV | 否 | 是，每对模型一份 | 有多个 |
| vLLM semantic-router 跨模型 KV epic（#2976）、vLLM RFC #70410 | 翻译后的 KV，在 vLLM 路由器内部 | 否 | 是 | 进行中 |
| ShadowPrefill（arXiv 2611.13176） | 不传；未被选中的模型在空闲时预填 | 是 | 否 | 无 |
| **warmswitch** | 不传；预测可能被选中的模型在空闲时预填，映射作为可选、带门槛的插件 | 是 | 否 | 本仓库 |

warmswitch 本身不实现 KV 映射，`mapping.py` 只定义插件接口，并按你对该模型对实测的保留率设门槛。

## 局限

* vLLM/SGLang 后端只在一个模拟其 `usage` 字段的假服务器上测过，没有接真实 vLLM 跑过，因为开发时没有 GPU。
  如果你的服务端版本不接受 `add_generation_prompt`，可以用 `warm_extra_body` 调整预热请求。
* 远程后端的缓存状态是网关的估计，服务端可能悄悄驱逐；每次响应里的 `cached_tokens` 会校正这个估计。
* 预热要花加速卡时间。每个模型独占 GPU 时，这段时间在工具调用期间本来就是空闲的；多模型共用一张卡时，
  它会和其他会话抢资源，`min_probability` 就是用来控制这个的。
* 预测用的是转移模型。如果你的路由器能给出下一步模型的分布，可以作为 `router_hint` 传入。

## 开发

```bash
pip install -e ".[dev]"
pytest -q
```

## 许可证

Apache-2.0
