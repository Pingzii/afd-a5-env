# GLM-5.4 原生 GLM eager（社区 0.34）第一阶段范围与差异清单

当前 gate 更新：G0 已收到用户回传 PASS 摘要；仅 native TP8/EP1、L4096 有
静态容量可能，余量约 239 MiB。当前 8 卡 AFD G2/G3 因 F 权重容量下界失败
而暂停。G1 **尚未授权**，需先应用本轮冻结 native patch、确认 NPU0/1 健康
及稳定窗口；完整记录见 [G0 结果](handoff-glm54-0.34-mxfp8-budget.md#g0-accepted-result-2026-12-26)
与 [patch-only 交接](handoff-glm54-0.34-native-patch.md)。下表中的 `3ba7e1cd`
仍表示上一次绿区已应用状态，不代表本轮新 patch 已在绿区应用。

更新：2026-12-26。本文只覆盖 **原生 GLM-5.4 eager**，不包含 AFD 同步 eager、Graph、HiSparse、DCP/PCP、MTP、DBO/ubatching 或 PD。导入/注册预检里程碑已关闭；原生模型构造、checkpoint 加载、设备数值尚未验证。

## 1. 身份与已关闭里程碑

| 项 | 固定值 |
|---|---|
| vLLM | `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`（v0.34.0） |
| vLLM-Ascend 基底 | `7dcdb690caf879a17ab07382880d5773f5202e20` |
| vLLM-Ascend 实际运行身份 | **`7dcdb690` 基底 + 回移 patch**；patch 源码 `3ba7e1cde5aacc9d4405b331be35e431495ee08b` 生成 |
| 回移 patch | `glm54-034-import-handoff` 中的 `0001-glm54-034-import.patch`；SHA256 `10518127f01b4ab4cbb0e5c52cfa57ee97c5bd853d130ecbad3fc9331b80bf0c` |
| AFD | `Pingzii/afd-plugin:feat/glm54-stage1` @ `6eaff4c155204f67ac48168ba7f8074b1a02ec8c` |
| GLM 供体 | `glm54-main-2026-12-05` @ `9eb6c707d5c424593d47457dfd0add68556d8568` |
| 原生端口当前 HEAD | `031c27224296e48d5e0ce527558c750b8a2bf0d9`（MXFP8 修复 + logical coda 排除测试修正；冻结 native patch SHA256 `c577afb2d526e8a717ee47d7ce9d582caa4a15a37d72a86910930bd48fe55332`，绿区应用与 G1 仍待执行） |

导入/注册 smoke 已于 2026-12-26 在 125（`glm54-t0-afd`）六阶段 PASS；结果只证明导入、配置 hook、别名注册和准入 helper。**里程碑关闭，但原生模型适配未完成。**

`ascend_sha=3ba7e1cd` 在历史回报中表示 patch 的来源分支，不是实际运行的 vLLM-Ascend 基底；后续报告统一写：

```text
ascend_base=7dcdb690 + patch_source=3ba7e1cd + patch_sha256=10518127...
```

## 2. 第一阶段边界

必须保持关闭/固定：

- **HiSparse**：`attention_config.hisparse_config is None`；不移植 `sfa_hisparse`、C8 window view、HiSparse cache groups。
- **DCP/PCP**：`prefill_context_parallel_size=decode_context_parallel_size=1`；不移植 DCP gather/`_record_dcp_kv_gather_context` 与 PCP loop position hook。
- **MTP/speculative**：`speculative_config is None`；不加载 draft，不验证 MTP 数值。
- **DBO/微批**：`enable_dbo=False`、`use_ubatching=False`；eager 基线不使用 uBatch。
- **PD/EPLB/ready batching**：不在本阶段；不引入额外调度/传输路径。
- **QLI/QSFA/sparse decode**：当前回移的 `vllm_ascend` typed config **没有**
  `enable_catlass_qsfa`、`enable_tilelang_qsfa`、`fusion_ops_tilelang_qli` 这些字段；
  不要把供体字段写进启动配置。独立 `glm54_sparse_decode` helper 也尚未接入 SFA，
  本轮调用路径不会进入 QLI/QSFA；无需为它们扩大回移。若需冻结现有非 TileLang
  two-bank 路径，可显式设置 `ascend_fusion_config.fusion_ops_two_bank_mla=False`；
  该字段与 QLI/QSFA 不是同一个开关。
- **Prolog**：GLM 当前强制 native preprocess；Prolog 优化与权重准备不纳入本轮。`kv_reuse_prolog_weight_uk` 保持 `None`，不启用 `has_kv_reuse_cache` 的 Prolog 分支。

### 2.1 原生基线的 AFD 隔离

原生基线**不需要切回 `7825a29`**，保留当前 AFD stage1 源码 checkout。但仅“不传
AFD role/config”不能保证 `register_afd()` 未执行：AFD general plugin 会自动加载，
可能在原生路径安装配置 hook 和兼容补丁。

原生基线的每个新进程（含子进程）必须用 `VLLM_PLUGINS` 白名单保留 Ascend 插件、
排除 `afd`。当前源码声明的 entry point 为：

```text
vllm.platform_plugins:
  ascend

vllm.general_plugins:
  ascend_kv_connector
  ascend_model_loader
  ascend_service_profiling
  ascend_model
```

因此启动原生基线时固定：

```bash
export VLLM_PLUGINS=ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model
```

不要用空清单关闭所有插件（会丢掉 Ascend 平台/模型注册）；不要在父进程设置后只给
部分子进程继承。绿区需记录实际 entry points、最终加载的 native model/config hook，
并确认日志/对象中**没有** `register_afd()` 及其兼容补丁痕迹。该隔离预检尚未在绿区执行。

### 2.2 原生 ConditionalGeneration 入口

当前回移已注册：

```text
GlmLoopForConditionalGeneration -> glm54.multimodal.Glm54ForConditionalGeneration
```

如果真实 checkpoint 使用该架构，原生基线可以保留该 wrapper，仅提供文本输入做
文本验证；其构造/视觉塔处理和内存预算仍需现场验证。**缺失的是后续 AFD text-only
wrapper，不是原生基线的前置条件。** 不要修改 checkpoint architecture 来绕过 wrapper；
也不要把尚未实现的 AFD wrapper 当作原生 eager 的阻塞。

但实际采集到的目标 checkpoint 正是 `GlmLoopForConditionalGeneration`。对**AFD 模型
验收**而言，缺口在 **A 侧 text-only wrapper**，不是再复制一个 F 模型类：
`select_glm54_architecture()` 在 role=ffn 时已能把 ConditionalGeneration 选为
`AFDGlm54SyncFFN`；仍需验证 nested config 和权重前缀。A 侧原先只有
`AFDGlmLoopForCausalLM -> AFDGlm54ForCausalLM`，对 ConditionalGeneration 且
text-only A wrapper 不可用时直接抛出“text-only AFD wrapper ... is not
implemented”。蓝区已在 AFD `bf7947b0` 增加并注册
`AFDGlm54TextOnlyConditionalGeneration`（从 nested text config 构造 A 角色、跳过视觉
塔），配置/注册 host 测试通过；实际 nested config、权重前缀和 NPU 构造仍需绿区
验证。原生基线仍可继续使用原生 multimodal wrapper + 文本输入。

## 3. SFA / worker / KV 必需差异审计

判定标准：只列原生 GLM eager 在 **非 HiSparse、PCP=DCP=1、MTP 关闭、Prolog 关闭、QLI/QSFA 关闭**路径必需或可能影响构造/加载/执行的差异。

### 3.1 SFA

| 差异/接口 | 当前端口状态 | 第一阶段判定 |
|---|---|---|
| GLM 强制 native preprocess：`force_native_preprocess = is_glm_loop_sfa(...)` | 已存在 | **第一阶段保留** |
| 供体 tag 移除该 flag、启用 Prolog 的行为 | **有意不跟随**；保留 native fallback | 非第一阶段必需；后续启用 Prolog 再成套回移 |
| `LoopAttention` 调用 `AscendSFAImpl.preprocess_kv_reuse()` | 已补 | **必需，待设备验证** |
| `LoopAttention` 调用 `_finish_native_qkv()` | 已补 | **必需，待设备验证** |
| `position_rope` / `on_topk_selected` / `kv_reuse_forward` | 已存在 | **必需，待设备验证** |
| `AscendSFAImpl.has_kv_reuse_cache`、`kv_reuse_prolog_weight_uk` | 已补属性；Prolog 路径未移植 | native fallback 必需；Prolog 不启用 |
| `sfa_cp.sfa_softmax_lse()` | 已补 | **必需，窗口 sink/loop 数学依赖** |
| `attention/utils.get_cann_sfa_lse_op()` | 已补 | **必需，窗口 sink 查询依赖** |
| `attention/indexer.indexer_checkpoint_prefix()` 与 GLM indexer 开关 | 已补/已存在 | **必需，待设备验证** |
| `has_requests_to_run_as_prefill`、精确 seq-len、通用 hybrid page 对齐等目标 main 主线改动 | 未整体迁入 | 非 GLM 必需；不要因目标主线改动扩大回移 |
| 供体 `_prepare_kv_reuse_prolog()` / `process_weights_after_loading` Prolog 分支 / `_sfa_preprocess_prolog_v3(weight_uk=..., use_indexer=False)` 新签名 | **未移植** | **不纳入第一版**；当前 `force_native_preprocess` 使 Prolog 不进入；若以后启用需成套移植并验证 |
| `supports_glm54_sparse_decode`、`_use_*_qsfa`、QLI/QSFA | **未接线** | **排除**；当前 typed config 无对应字段，不写入供体字段 |
| HiSparse `_loop_decode_kv` / `_c8_resident_prefill_view` / `_stage_prefill_topk` | **未移植** | **排除** |
| DCP `_record_dcp_kv_gather_context` | **未移植** | **排除**（PCP=DCP=1） |

结论：默认原生 eager 路径的 SFA 桥接没有发现新的必需代码差异；`preprocess_kv_reuse`/`_finish_native_qkv` 是本轮已补齐的关键点。Prolog 缺失不是当前 eager 路径的阻塞，但必须在配置上保持关闭。

### 3.2 Worker

| 差异/接口 | 当前端口状态 | 第一阶段判定 |
|---|---|---|
| `worker/v2/attn_utils.py`：GLM `Glm54WindowCacheSpec` 识别、窗口 guard、`allocate_glm54_cache`、KV reshape | 已存在；HiSparse source rewrite guard 已补 | **必需，待设备验证** |
| `worker/worker.py`：`is_glm54_cache_groups` 时跳过通用多 group 缩放，保留 GLM pool bytes 预算 | 已存在 | **必需，待设备验证** |
| `core/kv_cache_config_builder.py`：GLM `glm54_cache_groups`/`glm54_pool_bytes`/`glm54_cache_config(num_blocks)` | 已补 `num_blocks` 适配 | **必需，待设备验证** |
| 目标 `kv_cache_config_builder` 中 HiSparse 专用 `Glm54WindowCacheSpec` 拆组逻辑 | 未移植 | **排除**（HiSparse 关闭） |
| `worker/v2/model_states/default.py` GLM PCP positions 钩子 | 未移植 | **排除**（PCP=1） |
| `worker/v2/model_runner.py`、`pp_transport.py` 的 GLM 专用差异 | 未发现额外 GLM 必需项；目标主线改动不整体迁入 | 本阶段不变 |
| worker PT/DP/EP 扩展 | 本阶段按单一固定配置冻结，见第 4 节 | 不做动态扩展 |

结论：非 HiSparse、非 PCP 的 worker 必需桥接已经具备；剩余是真实 worker/缓存构造验证。HiSparse/PCP 缺失不应作为扩大回移的理由。

### 3.3 KV

| 差异/接口 | 当前端口状态 | 第一阶段判定 |
|---|---|---|
| `models/glm54/cache_config.py`：main/window group、pool bytes、window alias/source layer | 已从供体回移 | **必需，待设备验证** |
| `glm54_cache_config(..., num_blocks)` 与 0.34 builder 的 memory→blocks 转换 | 已修正；测试改为小 block 数 | **必需，待设备验证** |
| `Glm54WindowCacheSpec` 的 `uses_packed_sfa_main_cache`/window alias/reshape | 已存在 | **必需，待设备验证** |
| 目标 `_get_hisparse_cache_groups` 的 window 拆组 | 未移植 | **排除** |
| KV dtype/量化选择 | 原生校验支持 auto/bf16/fp8/int8；`int8` 还有设备/SFA 条件 | **必须由 checkpoint/量化冻结后确定** |

结论：KV 代码侧的 0.34 适配已经具备；本轮重点是确认实际 checkpoint 的 cache 形状、`num_blocks`/预算和 window alias，不再为 HiSparse 增加拆组分支。

## 4. 必须冻结的 checkpoint、量化格式和资源预算

当前尚不能把供体测试里的 78/106 层、FP8 配置当成真实 checkpoint 身份；这些只是供体测试 fixture 值，必须与目标 checkpoint 核对后固化到 `env/versions.json`/本次运行 manifest。

**最少现场输入**（由绿区/用户先给出）：

1. 真实 checkpoint 的**绝对路径**；
2. 本轮**可使用的 NPU 列表/资源约束**（实际卡数、是否独占、可用 HBM/进程内存上限）。

其余身份信息由绿区**只读采集导出**，不要让人逐项手填：

- `config.json`（架构入口、层数、维度、rope/MRoPE、indexer 配置）；
- 量化文件与说明（native FP8/MXFP8、Ascend、ModelSlim/`quant_model_description.json`，以及 scale format/dtype）；
- checkpoint 文件清单、文件数、SHA256/总大小；
- 设备可用内存与拓扑约束（`npu-smi` 等只读采集）。

采集后再决定并冻结：

- 架构入口：`GlmLoopForCausalLM` 或原生 `GlmLoopForConditionalGeneration`（原生 wrapper 已存在；AFD text-only wrapper 是后续事项，不是原生前置条件）；
- 物理层/展开层：`num_hidden_layers`、`loop_physical_num_hidden_layers`、`loop_prelude_layers`、`loop_layers`、`loop_coda_layers`、`loop_cycles`、`loop_swa_window`；
- 模型维度：`hidden_size`、`q_lora_rank`、`kv_lora_rank`、`qk_nope_head_dim`、`qk_rope_head_dim`、`v_head_dim`、`num_attention_heads`、`index_topk`、`indexer_types`；
- 量化：`quant_method`、`weight_block_size`、`modules_to_not_convert`、scale format/dtype；
- cache：KV dtype（建议先固定为 BF16 或与 checkpoint 一致的受支持格式）、`block_size`/page size、window cache 预算；
- 运行资源：实际分配的卡数、HBM 单卡/进程预算、运行拓扑（native 可先验证 TP=1；若必须多卡需明确 TP/DP/EP/PP 和是否 AFD）、`max_model_len`、`max_num_batched_tokens`、`max_num_seqs`、workspace/通信内存、是否使用 eager/Graph（本阶段应 eager、Graph 关闭）。

**当前缺项**：真实 checkpoint 绝对路径、可分配的 NPU 列表/资源约束尚未在本会话中提供。这些是启动只读采集的最低输入；没有它们不能把原生 eager 结果写成已固定基线。

供体测试 fixture 中出现的候选数值（**仅供核对，不是实际 checkpoint 身份**）：

```text
physical_layers=78, logical_slots=106
loop_prelude_layers=26, loop_layers=28, loop_coda_layers=24, loop_cycles=2,
loop_swa_window=128
hidden_size=6144, q_lora_rank=2048, kv_lora_rank=512,
qk_nope_head_dim=192, qk_rope_head_dim=64, v_head_dim=256, num_attention_heads=64,
index_topk=2048, indexer_types pattern: 78 physical entries, 21 full anchors
quantization example: quant_method=fp8, weight_block_size=[128,128]
```

在确认前不要把这些值写入运行配置或宣称目标 checkpoint 已固定。原生 eager 基线至少需要：

- `MODEL_PATH` 与 checkpoint 文件/哈希；
- `config.json` 中实际架构、层数、维度、量化字段；
- 量化方式（native FP8/MXFP8、Ascend、ModelSlim）及 scale 格式；
- 125 上实际使用的 NPU 数、每卡 HBM/进程内存预算、TP/DP/EP/PP/CP 与 eager 配置；
- `max_model_len`、`max_num_batched_tokens`、`max_num_seqs`、KV dtype、窗口/主缓存预算。

## 5. 原生 eager 验收顺序

1. 在 125 上保留当前 `6eaff4c` AFD checkout（不切回 `7825a29`），设置
   `VLLM_PLUGINS=ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model`
   排除 `afd`，以 `7dcdb690 + patch` 构造原生 `GlmLoopForCausalLM` 或原生
   `GlmLoopForConditionalGeneration`（文本输入；不加载 AFD 适配器）；记录实际 entry points
   和确认没有 `register_afd()` 执行；
2. 先只读采集 checkpoint 绝对路径、config/量化/文件信息及可用 NPU 资源；再冻结拓扑；
3. 加载真实 checkpoint，记录加载到的参数/manifest 和缺失项；MTP/vision 仅在允许排除清单内；
4. 用固定小输入做 prefill，再 decode；确认 loop 两轮 gate、coda、MRoPE、main/window KV 和 indexer 路径；
5. 记录数值参考、内存/KV 峰值、`num_blocks`、失败路径；
6. 通过后再进入 AFD 同步 eager 的 A/F 构造、权重加载、通信与数值对比。

在上述完成前，状态保持为：**import/registration milestone closed；native GLM eager pending；AFD model validation pending。**

## 6. 2026-12-26 现场只读采集结果（125）

- checkpoint：`/home/weights/GLM-5.4-OPD-MXFP8`（别名 `/mnt/share/weight/GLM-5.4-OPD-MXFP8`）；
  282 个 safetensors 分片，权重约 **726.654 GiB**，顶层 289 文件；vision 存在，MTP=1（仍排除）。
- 架构：`GlmLoopForConditionalGeneration`，`model_type=glm_loop`；物理层 78、
  逻辑槽 106（26+28×2+24）；hidden 6144、q_lora 2048、kv_lora 512、64 heads、
  index_topk 2048；vision 配置存在。
- 量化：`quant_method=mxfp8`、`fmt=e4m3`、`weight_block_size=[1,32]`、
  `scale_fmt=ue8m0`、scale 嵌入 `weight_scale_inv`（U8）；未发现 `quant_model_description.json`；
  `modules_to_not_convert` 893 项。
- 设备：141.61.101.125，8 × Ascend950DT，单卡 HBM 98,304 MiB（96 GiB/卡）；
  用户/调度口径 8 卡可用，但当前 NPU 4-7 被 `hajimi-sglang` 占用，共享、需机时协商；
  容器 `glm54-t0-afd`，`/dev/shm=2 GiB`。
- **资源阻塞（算术）**：8 卡物理 HBM 合计 768 GiB；按空闲基线 4,766 MiB/卡扣减约
  730.77 GiB，对比 726.65 GiB 权重仅余约 **4.12 GiB**（未计 KV、activation、通信、workspace）。
  4 卡物理 384 GiB 明显不足。**当前不能据此启动完整原生 eager 加载；需要用户决定扩容、
  释放资源或调整目标资源/checkpoint 方案。**
- 现场还发现 `SOC_VERSION=ascend950dt_9582` 与实际 `npu-smi` NPU Name `9592` 不同；
  不能仅凭 NPU Name 改构建目标或启动时 export 修正；需按复核记录核对安装包 build
  info、运行时 SoC ID 和 CANN 支持。
- 量化兼容性：实际 checkpoint 的 `mxfp8` 会解析为 `modelopt_mxfp8`，而原生
  `validate_glm54_config()` 原先只接受 `fp8`/`ascend`；蓝区先提交 `11193dc3b`
  做 allowlist + `modules_to_not_convert -> ignored_layers` 字段桥接。复核指出该提交
  仍缺 native scale 名称转换和真实 ModelOpt 排除匹配；蓝区随后在
  `d9b86550a` 补上 `weight_scale_inv -> weight_scale`（仅 MXFP8）、参数路径到
  module prefix 的排除归一化及 loader/ModelOpt matcher 测试。该提交尚未生成/发布
  native patch，也未在绿区执行；不得把旧 import-smoke patch 当作 native eager 输入。

**下一步不是直接启动模型**：4.12 GiB 只是全 checkpoint 1:1 装入后的粗略差额，必须
按真实加载路径扣除不加载的 MTP、核对视觉塔是否保留、TP/EP 分片与每 rank 复制参数、
格式转换/padding、加载峰值以及 KV/activation/HCCL/workspace。蓝区已提交只读预算交接
`docs/operations/handoff-glm54-0.34-mxfp8-budget.md`（env 分支
`glm54-034-native-collect`），要求绿区按 safetensors header 统计 tensor 字节、
导出真实 893 条排除清单并给出 uniform rank 参考值，同时只读核对 build/runtime SoC；
不据 NPU Name 直接改 `SOC_VERSION`。资源与 rank 预算确定后再发布含 `d9b86550a` 的
native patch。采集期间绿区曾误写一个 `quantization_config.json` 到 checkpoint 目录，
已删除并按 289/289 顶层 manifest 核对一致；后续采集脚本只能写独立 `<run_dir>`。
`d9b86550a` 的 scale/exclusion 修复仍缺绿区原生测试验证；`031c2722` 修正了 coda 排除
测试（物理 76 只映射 logical 104，logical 76 是负例）。

## 7. AFD 单独容量约束（不能由原生 TP8 推出）

stage1 CAMP2P 的角色分工是 `routes_on_attention=False`：

- **A 角色**：attention/indexer、dense MLP、embedding/lm_head、norm、loop gates 等；
- **F 角色**：router/gate、shared experts、routed experts（及其 scales）；
- **A ≥ F**，当前 8 卡总数下最多只有 **4 张 F 卡**。

因此即使原生 GLM TP8 在 8 卡上能装入，也不能推出 8 卡 AFD 可行。需要单独核算 F
所属权重（router/shared/routed experts + scales）在 ≤4 卡上的每 rank 预算，以及 A 在
剩余卡上的预算。F 权重按模型结构很可能占 checkpoint 的大部分；在绿区只读统计确认前
不给出可行性承诺，也不启动 AFD 构造。

能力预算交接需在原生 stats 之外额外给出 F-owned / A-owned 字节归类；若 F-owned 总量
已经超过 4 卡可用的静态 HBM，则 8 卡 AFD 在 CAMP2P A≥F 约束下直接不可行，需要更多
总卡数或调整部署约束。A 侧 text-only wrapper 的 host 入口已加入 AFD `bf7947b0`；
F 侧沿用 `AFDGlm54SyncFFN`，不复制第二套 F 模型，但其 nested config/权重前缀仍需
与 A 侧一起在绿区验证。
