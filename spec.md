# Spec：把 SpecWM 推测推理接入实时世界模型的统一框架

- 分支：`feat/specwm_spec`（基于 `origin/main` `161e0044b`）
- 论文：SpecWM, arXiv:2611.26211v1（2026-11-19）；主页 <https://mair-lab-hust.github.io/SpecWM/>；代码标注 "coming soon"，以下实现细节均来自论文正文，补充材料未读到
- 状态：P0 已实现（LingBot separate-weights，同步），仅 CPU 验证，未上 GPU；实现说明见 §11

## 1. 要解决什么

实时世界模型按 chunk 自回归生成，每个 chunk 跑大模型 N 步。SpecWM 的做法：

1. 小模型（draft）先生成 chunk 的 clean latent ẑ_i。
2. 大模型（target）只在**最后一个去噪阶段**做一次 probe，得到 target 的 clean 预测 u_i 和打分
   `e_i = ‖ẑ_i − u_i‖₁ / (‖u_i‖₁ + 1e-6)`。
3. 按两个阈值 `τ < τ_r` 分流：
   - `e < τ` 时 Accept，直接用 ẑ_i。
   - `τ ≤ e < τ_r` 时 Refine，target 从对齐后的 draft 状态补跑 ℓ∈{1,2,3} 步。ℓ=1 时直接提交 probe 的 u_i，零额外调用。
   - `e ≥ τ_r` 时 Reject，target 用自己的噪声完整重跑。
4. ℓ 由**控制切换**决定，走 3→2→1 调度：切换点（含首 chunk）用 3，下一个 chunk 用 2，之后持续运动用 1。
5. 连续 m=2 次 Reject 后进入 burst fallback：接下来 n=4 个 chunk 直接由 target 生成，跳过 draft 和 probe。
6. 选定的 latent 用 clean forward 写进 draft 和 target **两边**的 KV。

论文数据（WBench 导航，LingBot-World 2.0 1.3B→14B，单模型 4 卡、overlap 8 卡）：

- SpecWM 3→2→1：1.63×，NavScore 85.63。对比 target-only 85.49、draft-only 75.99。
- Accept/Refine/Reject/Fallback 占比为 68/13/10/9。
- 关掉 draft/verify 流水线重叠后只剩 1.29×。
- Hy-Nomas（同权重、仅去噪步数不同）为 1.33×。

本 spec 的目标：把这套机制做成 `experimental/ar_diffusion` 上的**模型无关能力**。通用层只负责打分、路由和调度，模型适配器只提供 5 个原语，首批接 LingBot-World 和 Hy-Nomas。

## 2. main 现状与论文概念的对应

| SpecWM 概念 | main 上已有的东西 | 缺口 |
| --- | --- | --- |
| chunk 级会话、控制事件 | `ARDiffusionSession` / `ARDiffusionTickRequest`（`experimental/ar_diffusion/session.py`、`tick_protocol.py`），控制按 `ARDiffusionControlInput` 透传，模型侧 reducer 解释 | 没有"本 chunk 是否控制切换"的信号 |
| 单步 probe | LingBot `LingBotDMDBlockRunner.probe_step()`（`lingbot_world/dmd_block.py:139`）；Hy-Nomas `_forward_chunk(..., commit=False)` | 无 |
| 重加噪/状态转移 | `apply_transition()`：`x0 = x_t − σ·flow`，再以 `(1−σ')x0 + σ'·ε` 重加噪 | 需要能从外部指定 ε（target 噪声）和起始阶段 |
| 选定后写 KV | `commit_block_kv()`：第 5 次前向，t=0，clean x0 写入并 `commit_paged_context` | 需要对**两个**模型各提交一次 |
| "probe/修正后恢复临时状态" | noisy probe 的 KV 只写 scratch（`commit_current=False`），不进历史 | **已满足**，同步模式下无需回滚 |
| 条件编码器的事务性 | LingBot 条件编码器分 committed / in-flight 两份历史，失败不污染 | 复用即可 |
| Hy-Nomas 同权重 | `request.steps` 可变，`EulerSolver.set_timesteps(steps)`；history archive 有 `stage/publish/rollback` | 同一 cache，draft 和 target 只差步数 |
| 两个异构模型共存 | `ARDiffusionKVCacheSpec` 是**单一几何**（层数、头数、head_size）；branch 只能区分同几何的 CFG 分支 | **需要多 KV pool**（按 role） |
| draft/verify 重叠 | 单 runner、`max_num_seqs=1`、单副本 | P1 要做 |

结论：P0（同步版本）不需要动 KV 核心语义，只需要两样东西：一个多 role 的 KV pool，加一层通用的推测控制器。

## 3. 设计原则与非目标

- 通用层不解析相机或动作。"是否切换"由模型适配器根据 reducer 状态判定，通用层只消费一个布尔值。
- 以下两个退化配置必须与现有路径**逐位一致**，作为正确性锚点：
  - `τ = τ_r = 0`：全部 Reject，输出应与 target-only 相同。
  - `τ = τ_r = +∞`：全部 Accept，输出应与 draft-only 相同。
- 推测元数据不放进 `metadata["ar_diffusion"]`。该字段会被 session 做精确相等校验，因此另起 key。
- 非目标：
  - 训练 draft。
  - 多候选（K>1）。
  - 树状推测。
  - 跨 worker 的 session 迁移。
  - 在本 spec 内复现论文的 NavScore 或 HPSv3 数字（评测工具链见 §9）。

## 4. 架构

```
ARDiffusionSession (不变)
   └─ tick ─► ARDiffusionModelRunner
                ├─ KV pools: {"target": ARDiffusionKVCache, "draft": ARDiffusionKVCache}   ← 新：按 role 分配
                └─ pipeline.forward(tick)
                     └─ SpeculativeChunkController.run_chunk(adapter, ctx)   ← 新：通用
                          ├─ adapter.draft_propose()
                          ├─ adapter.target_probe()      → score e_i, u_i
                          ├─ route(e_i, τ, τ_r, burst)   → A / F(ℓ) / R / T
                          ├─ adapter.target_refine(ℓ) | adapter.target_full()
                          └─ adapter.commit(z_i)         → 两边 KV 各一次 clean forward
```

### 4.1 模型适配器协议（新增 `experimental/ar_diffusion/speculative.py`）

```python
class SupportsSpeculativeChunk(Protocol):
    def spec_roles(self) -> SpeculativeRoles: ...            # SEPARATE_WEIGHTS / SHARED_WEIGHTS + 各自步数
    def draft_propose(self, ctx) -> DraftProposal: ...       # ẑ_i + 每阶段 clean 预测（用于对齐）
    def target_probe(self, ctx, proposal) -> TargetProbe: ...# 对齐到 target 噪声网格，跑最后阶段一次
    def target_refine(self, ctx, proposal, probe, steps: int) -> torch.Tensor: ...
    def target_full(self, ctx) -> torch.Tensor: ...          # 原生 target 采样，用 target 自己的噪声
    def commit(self, ctx, latent: torch.Tensor, *, roles) -> None: ...
    def is_control_transition(self, ctx) -> bool: ...
```

- `DraftProposal` 中保存 draft 每个去噪阶段的 x0 预测。`target_probe` 负责论文式 (3) 的对齐：把 draft 的 clean 预测插值到 target 的 σ 网格，再用 **target 的初始噪声 η 和重加噪噪声 ε** 加噪。
  - LingBot 两个模型都是同一个 4 步 DMD 表（`LINGBOT_DMD_TIMESTEPS`），插值退化为按阶段取值。
  - Hy-Nomas 的 draft 是 4 步、target 是 8 步，需要真正按 σ 插值。
- `target_refine(steps=1)` 必须直接返回 `probe.u`，不允许再调用模型。`steps=2/3` 从对齐后的 `x^D_{4−ℓ}` 开始走式 (7)。
- 所有随机量都来自**按 role 分开的 generator**：draft 一份，target 的 η 一份，target 的 ε 一份，seed 由 `(session seed, chunk_index, role)` 派生。这样第 3 节的两个退化配置才可能逐位一致。

### 4.2 通用控制器 `SpeculativeChunkController`

- 状态只有 burst 计数和 3→2→1 调度游标，存在 session 级的模型状态里，随 reset/close 一起清掉。
- 每个 chunk 的流程：
  1. 若处于 fallback 剩余窗口，直接调用 `target_full`，路由记为 T。
  2. 否则调用 `draft_propose`，再调用 `target_probe` 得到 e_i。
  3. 路由：
     - `e<τ` 记为 A。
     - `e<τ_r` 记为 F，`ℓ = schedule(transition_age)`。
     - 否则记为 R，并累加 burst 计数。
  4. 调用 `commit(z_i, roles=both)`。
- 调度：`transition_age` 在 `is_control_transition()` 为真或 `chunk_index==0` 时归零，之后每个 chunk 加 1。`schedule = steps_by_age[min(age, len-1)]`，默认取 `(3, 2, 1)`。调度推进与路由结果无关，与论文一致。
- 打分只在有效 latent 元素上计算。padding 掩码由适配器给出，可选。

### 4.3 KV 与状态

- **多 role pool**（runner 改动，P0 必需）：
  - 能力协议新增可选方法 `ar_diffusion_kv_cache_specs() -> Mapping[str, ARDiffusionKVCacheSpec]`。没有实现该方法的 pipeline 继续走单 spec，行为不变。
  - runner 为每个 role 建一个 `ARDiffusionKVCache`。容量公式中，`required(capacity)` 按 role 求和。
  - LRU、reset、close、fail-closed 都按 session 释放**全部 role**。
  - `bind_ar_diffusion_state` 接收 `Mapping[role, ARDiffusionKVState]`。
- **SHARED_WEIGHTS（Hy-Nomas）**：只有一个 pool，draft 和 target 是同一个 cache、同一份历史，只在选定输出后提交一次。
- **同步模式不需要回滚**：
  - draft 的 4 次 probe、target 的 probe 和 refine 都只写 scratch。
  - 只有 `commit()` 中的 clean forward 写历史。
  - 失败时沿用现有 fail-closed，session 进入 FAILED。
- 条件编码器（LingBot）和流式 VAE 解码只看最终提交的 latent。两边模型共用同一份条件 latent，因此不需要双份编码器状态，只需要双份 text cross-attn KV（每个 role 各算一次 `encode_prompt` 投影）。

### 4.4 每个 chunk 的代价模型（LingBot，单位：一次 transformer 前向）

| 路由 | draft (1.3B) | target (14B) |
| --- | --- | --- |
| A | 4 + 1 commit | 1 probe + 1 commit = **2** |
| F(1) | 4 + 1 | 1 + 1 |
| F(ℓ≥2) | 4 + 1 | 1 + ℓ + 1（按式 (7) 从对齐状态重跑 ℓ 个阶段） |
| R | 4 + 1 | 1 + 4 + 1 = 6 |
| T | 0 + 1 commit | 4 + 1 = 5 |

target-only 每个 chunk 是 5 次前向。说明：

- 即使 100% Accept，target 也要做 2 次前向，同步模式的理论上限约为 2.5×（还要扣掉 draft 开销）。论文同步模式实测 1.29×。
- commit 的 clean forward 是推测路径上最大的固定开销。可选优化是用 `lingbot_reuse_last_step_kv` 让 probe 本身兼作 commit，使 A 路径只需 1 次 target 前向。该路径属于"质量未验证"实验项，放到 P2。

## 5. 执行模式与分期

### P0：单 stage 同步（先做）

- 一个 pipeline 同时持有两份 transformer，或者同权重时只有一份，共用同一组 GPU/SP group，走 request 模式的 `forward()`。
- 显存估算（bf16）：14B 约 28 GiB，1.3B 约 2.6 GiB，外加两份 KV pool，单张 80/96G 卡可放下。
- ~~首个落地对象选 Hy-Nomas 自推测~~。更正：`robbyant/lingbot-world-v2-1.3b-causal-fast` 已在 HF 发布（原始 Wan 键名、无 config.json，30 层 / dim 1536 / 12 头 / ffn 8960），因此 P0 先做 LingBot 1.3B→14B，与论文主实验同一对模型。Hy-Nomas 自推测作为第二个适配器。

### P1：draft/verify 流水线重叠

论文中 1.29× → 1.63× 的提升主要来自这一项。做法是验证 chunk i 时，draft 已经在 `H_i‖ẑ_i` 上提议 i+1。需要两块：

- **KV 暂存提交与回滚**：draft pool 中 ẑ_i 先暂时提交，Refine/Reject 时撤回该 chunk 的页，再用 z_i 重新提交。
  - 在 `KVCacheLifecycle` 上新增 `publish_tentative(owner, chunk)`、`confirm(chunk)`、`revert(chunk)`。
  - 窗口滑动和 sink 不能在 tentative 状态下淘汰旧页，否则无法回滚。
  - WorldKV bank 发布也必须等到 confirm 之后。
- **放置**，二选一：
  - (a) 同一 worker 组用两条 CUDA stream。实现简单，但 14B 和 1.3B 抢同一组 SM，预期收益有限。
  - (b) draft 作为**独立 diffusion stage**，放在不相交的 GPU 上（论文是 4+4），控制器上移到 `ARDiffusionSession` 层。stage 之间只传 chunk latent（4×H/8×W/8×16，很小）。两个 stage 都必须 session-affine。
  - 建议先拿 P0 的路由分布和 (a) 的实测数据，再决定是否做 (b)。(b) 涉及 orchestrator，改动面明显更大。

### P2：可选项

- stepwise（`execute_stepwise` / `chunk_executor`）路径。推测会让每个 chunk 的步数变成可变，`ChunkStepPlan.num_slots` 需要按最坏路由（R）设定上界。
- probe 兼作 commit（§4.4）。
- 阈值在线自标定。
- NPU。

## 6. 配置与输出

```yaml
model_config:
  speculative:
    mode: separate_weights        # 或 shared_weights
    draft_model: <path or hf id>  # separate_weights 时必填
    draft_steps: 4                # shared_weights 时 draft 的步数
    target_steps: 8               # shared_weights 时 target 的步数；LingBot 固定 4
    tau_accept: 0.2381
    tau_reject: 0.2704
    refine_schedule: [3, 2, 1]
    burst_reject_count: 2         # m
    burst_fallback_chunks: 4      # n
```

- 阈值没有通用默认值，必须按（draft, target, 分辨率, chunk 大小）标定。论文的标定方法是在 20 个 case 上跑 Accept-all，取 e 的 P70 和 P90。我们提供一个离线标定脚本，输出这两个分位数。
- 每个 chunk 的输出元数据放在 `metadata["ar_diffusion_speculative"] = {route, score, refine_steps, transition_age}`。
- session 级累计 A/F/R/T 计数，通过日志和 benchmark 输出。`benchmarks/realtime_video` 增加按路由拆分的 chunk 时延。

## 7. 兼容性矩阵（P0）

| 特性 | P0 处理 |
| --- | --- |
| Ulysses SP | 两个模型共用同一 SP group。draft 的头数需能被 SP 度整除，否则拒绝启动 |
| WorldKV | 拒绝。draft pool 的检索语义未定义，P1 之后再评估 |
| `lingbot_share_first_block_kv` | 首 chunk 两个 role 各自缓存；P0 先拒绝 |
| `lingbot_reuse_last_step_kv` | P0 拒绝，作为 P2 的优化入口 |
| Noisy PP / CausVid 成员批 | 拒绝 |
| stepwise | 拒绝（P2） |
| torch.compile / CUDA graph | 允许。但 refine 的 ℓ 可变、target 可能跳过前几个阶段，需确认不会触发重编译，已知 LingBot 有 recompile_limit 回退 eager 的坑 |
| CFG 双 branch（DreamZero） | 不在首批范围；协议允许每个 role 再有多个 branch |

## 8. 风险与未决问题

1. ~~LingBot 1.3B draft 权重未发布~~：已发布于 `robbyant/lingbot-world-v2-1.3b-causal-fast`。仍未确认的是：它是否按与 14B 相同的 3 帧 block / 18 帧窗口 / 9 帧 sink 训练（实现中 draft 沿用 target 的这些设置），需要 GPU 上先看 draft-only 的画质。
2. **chunk 大小不一致**：论文 LingBot 配置为每个 chunk 4 个 latent 帧、18 帧窗口、6 帧 sink；main 上 LingBot 为每个 block 3 帧。阈值和调度节奏都需要按 main 的配置重新标定，不能直接搬论文数字。
3. 补充材料里还有两处细节未读到：
   - 控制切换的精确判定规则，论文原话是 "controls or navigation-turn metadata"。
   - 2 步 refine 时 k=3 阶段是否重新调用 target。
   - P0 的处理：切换定义为"reducer 规约后的动作与上一个 chunk 不同，或 prompt 变化"，并在代码中标注为本项目的选择。
4. 打分依赖对齐时用的 ε。不同 seed 下 e_i 的方差需要实测，否则阈值附近的路由会抖动。
5. 加速比口径。按 lessons L002，论文的 1.63× 用的是 8 卡 overlap 对比 4 卡 target-only。我们报告时必须写清卡数、overlap 与否、分辨率和 revision，P0 同步结果不能拿来和论文直接比较。
6. 质量评测：NavScore 需要相机位姿估计（论文用 MegaSaM 等），仓库内没有现成工具。P0 只承诺以下几项：
   - 两个退化配置逐位一致。
   - 对 target-only 的 SSIM/PSNR 分布。
   - 路由分布。
   - 时延。
   NavScore 作为可选的外部评测。

## 9. 验证计划

**CPU（必须）**

- 控制器路由：边界值（e==τ、e==τ_r）、burst 计数与 fallback 窗口、调度 age 在切换时归零、reset/close 清空状态。
- 多 role pool 的容量求和、LRU 和 fail-closed 都要释放全部 role。不实现新方法的 pipeline 行为必须逐位不变。
- 元数据：`metadata["ar_diffusion"]` 相等校验不受影响，新 key 可解析。
- 使用 mock 适配器测试 refine(1) 零额外调用、调用次数与 §4.4 表一致。

**GPU**

- 正确性锚点：`τ=τ_r=0` 与 target-only、`τ=τ_r=∞` 与 draft-only，latent 逐位一致（eager，固定 seed）。
- Hy-Nomas 自推测：标定 τ，统计路由分布、每个 chunk 的时延，以及相对 8 步 target 的 SSIM/PSNR。
- LingBot：权重到位后跑同一套流程，并加入控制切换脚本，检查 3→2→1 是否在切换点生效。
- realtime 服务：WebSocket 会话中途切换动作和 prompt，跑 reset/close，确认 session 语义不变。

## 10. 落地步骤（P0）

1. `experimental/ar_diffusion/speculative.py`：协议、数据类、控制器和路由，附带 CPU 单测。
2. runner 多 role KV pool（可选方法、容量求和、按 role 绑定），附带 CPU 单测。
3. Hy-Nomas 适配器（shared_weights）：实现 draft/probe/refine/full/commit，加上阈值标定脚本。
4. GPU 跑正确性锚点、标定和 A/B 测试。
5. LingBot 适配器（separate_weights）：probe/transition/commit 复用 `LingBotDMDBlockRunner`，第二份 transformer 和 text KV 按 role 区分。依赖风险 1。
6. 文档：在 `docs/design/feature/realtime_ar_diffusion.md` 中补一节 speculative，说明配置字段和兼容性矩阵。

## 11. P0 实现说明（与上文设计的差异）

接入方式仿照仓库内 spec decode（vLLM MRv2 的 `SpeculatorConfig` + `BaseSpeculator`，Higgs Audio v3 同款）：

| vLLM spec decode | 本实现 |
| --- | --- |
| `speculative_config={method, model, ...}` | `model_config.ar_diffusion_speculative_config`（与 `ar_diffusion_kv_config` 并列，免去 CLI/stage 参数透传） |
| `SpeculatorConfig.speculator_class` + `register_speculative_method` | `ARDiffusionSpeculatorConfig` + `register_ar_diffusion_speculative_method`；内置 `lingbot_world_draft` 以 qualname 惰性解析 |
| runner 持有 `self.speculator`，加载草稿、分配 draft KV | `ARDiffusionModelRunner.speculator`：`load_model` 前加载草稿；目标池之后分配 draft 池，容量取两池最小值 |
| rejection sampler | `spec_decode/router.py`：打分、A/F/R/T 路由、3→2→1、burst fallback |
| `bind_model_state`（Higgs 挂到 model state） | LingBot speculator 替换 pipeline 的 `_dmd_block_runner`，**pipeline 文件零改动** |

- 对实时世界模型的改动面：`runner.py` +45 行（构造、加载、分配、bind/finish/release 四个钩子）；LingBot 只新增 `spec_config.py` / `spec_decode.py`。
- 请求模式和 stepwise 走同一条接缝：pipeline 仍按 4 步调用 `probe_step` / `apply_transition`。绑定会话时前 3 次只记录输入、按原生顺序从请求 generator 抽重加噪噪声，第 4 次 transition 一次性跑完推测；`commit_block_kv` 同时提交 target 和 draft。
- draft 直接用 target 的 η 与 ε 采样，因此 draft 各阶段输入本身就对齐到 target 噪声网格（式 3 的插值在同一 4 步 DMD 表下退化为恒等）。由此 τ=0 与 target-only、τ=∞ 与 draft-only 逐位一致，已由 CPU 测试（假 transformer）验证。
- §4.1 的 5 原语收敛为 `SpeculativeChunkOps(propose, probe, refine, generate)`；`commit` 留在模型侧的 commit 路径里。
- 推测元数据暂未写入输出 metadata（避免改 pipeline），只在日志中按 chunk 记 debug、每 32 chunk 汇总路由分布。
- 未做：draft/verify 重叠（P1）、Hy-Nomas 适配器、阈值标定脚本、GPU 验证。
