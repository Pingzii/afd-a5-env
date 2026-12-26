# 蓝绿交接：GLM-5.4 MXFP8 只读权重统计与 rank 预算（社区 0.34）

## G0 accepted result (2026-12-26)

用户回传 G0 报告结论为 **PASS**；作为本轮静态容量判断依据。原始报告和
设备输出留在绿区，蓝区仅收到摘要，未独立复核原始文件。

| 路径 | 静态结论 |
| --- | --- |
| Native TP8/EP1、L4096 | 单 rank 权重预算 89.863992 GiB；预算估算运行峰值 91.354166 GiB；可用 91.587891 GiB；margin 0.233725 GiB（约 239 MiB） |
| Native TP1/2/4 或 L8192 | 未通过，不进入本轮加载验证 |
| AFD F-owned 权重/scales | 总量 699.032664 GiB |
| AFD 4A4F | 单 F rank 174.923015 GiB，超过可用 HBM；理想均分下界也失败 |
| AFD 5A3F / 6A2F / 7A1F | 全部失败，当前 8 卡 G2/G3 暂停 |

估算峰值不是已加载模型的实测数据。F 仅从容量下界就约需 8 卡，当前
CAMP2P 的 A≥F 因而给出总卡数至少 16 的下界，**并非 16 卡可运行承诺**；
更大部署仍需逐 rank、复制权重、A 侧 KV 及运行开销预算。

G1 尚未授权：现场仍是 SHA256 `10518127...` 的旧 import patch，NPU0/1
Health=Warning，`NPU_EXCLUSIVE=no`。下一步先按
[冻结 native patch 交接](handoff-glm54-0.34-native-patch.md)更换补丁并回报；
之后确认设备健康、稳定窗口/共享风险接受以及最新内存预算，再由用户放行 G1。

以下保留 G0 采集方法和当时的软件状态，不应再视为等待本轮预算结果。

> 私仓分支：`Pingzii/afd-a5-env:glm54-034-native-collect`。
>
> 被测源码：
> - AFD：`6eaff4c155204f67ac48168ba7f8074b1a02ec8c`
> - vLLM-Ascend：`7dcdb690caf879a17ab07382880d5773f5202e20` +
>   当前端口源码（本交接对应的蓝区 HEAD：
>   `031c27224296e48d5e0ce527558c750b8a2bf0d9`；采集时尚未发布，当前新 patch 已冻结交付，绿区应用仍待回报）
> - vLLM：`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`
>
> 本轮**只读**：不构造/加载模型，不导入权重 tensor，不启动服务，不运行 NPU
> kernel，不修改源码、patch、容器或 checkpoint；只读取 config、safetensors
> header 和现有设备信息。输出全部写入独立 `<run_dir>`。

## 1. 目的

在完整加载前，回答两个容量问题：

1. checkpoint 中每类 tensor 实际占多少字节（尤其是 language / visual / MTP，
   weight / scale，routed experts / shared experts / dense / attention / indexer /
   router / norm / loop gates）；
2. 在候选拓扑下，最紧张 rank 的静态预算是否仍可能容纳权重 + 运行开销。

同时补齐上一轮未拿到的量化排除信息，并核对 build/runtime SoC 身份。结论仍不替代
真实加载，但必须把“726.65 GiB 文件大小”换成按实际加载路径和 rank 的静态预算。

## 2. 量化排除清单与 build/SoC 身份（只读）

从 checkpoint 的 `config.json` 导出：

- `quantization_config` 的全部 key；
- `modules_to_not_convert` 的完整条目（当前记录 893 项）和样本；
- 是否存在 `ignored_layers` / `ignore`，以及它与 `modules_to_not_convert` 的关系；
- 每条目的形态统计：以 `.weight`、`.bias`、`.weight_scale_inv` 结尾的条目数，
  模块前缀数，重复数；如有通配符请记录原始文本。

将完整清单保存为 `<run_dir>/quant_exclusions.txt`，每行一条；不要改写或回填。
该信息用于验证 `vllm_ascend/models/glm54/config.py` 的排除名单归一化是否与实际
893 条一致，尤其是 `kv_b_proj` 是否保持 BF16。

另只读记录：

- 已安装 vllm-ascend 的 `_build_info` / 构建目标；
- `npu-smi info` 与 `npu-smi info -t board -i 0` 的 NPU Name；
- 运行时实际 SoC（如现有 Python 探针可安全读取 `torch_npu.npu.get_soc_version()`，
  记录结果；不要为此外加 probe、不要修改 `SOC_VERSION`）；
- CANN 版本和构建/运行差异说明。

不要仅凭 NPU Name 要求把构建目标从 `ascend950dt_9582` 改成 `ascend950dt_9592`；
本轮只报告事实，不切换二进制。

## 3. safetensors header 字节统计（不加载 tensor）

对 282 个分片逐个读取 safetensors header，**不要读取 tensor data**：

- 从每个 header 的 `tensors[name]` 读取 `dtype`、`shape`、`data_offsets`；
- 单 tensor 字节数取 `data_offsets[1] - data_offsets[0]`，同时与
  `shape × dtype_bytes` 做一致性校验；
- 汇总文件实际大小与 header 统计的差额，确认没有漏项；
- 物理 bank 只按文件中的实际 tensor 计一次，不能因两轮 loop 重复计算。

至少输出以下维度（每行 name 可省略，保留规则/匹配模式）：

| 分组 | 说明 |
|---|---|
| language / visual / mtp / other | 按顶层 prefix 或 tensor name 识别；视觉权重单独列出 |
| weight / scale / norm / embedding / lm_head / router/gate / loop gate | 按 tensor 名后缀和模块角色区分；scale 含 `weight_scale_inv` 等 |
| routed experts / shared experts / dense MLP / attention / indexer | 语言模型内部细分，能用前缀/正则稳定识别即可 |
| 每个分片/分组 | 可选：按 shard 或 layer 序号给出字节数，用于定位最大项 |

请报告：

- 总 tensor 数、总权重大小、总 scale 大小、每组字节数和条目数；
- `modules_to_not_convert` 覆盖的 tensor 字节数（若可按名字匹配统计）；
- MTP/visual 分别多少字节；**不要**假定 native 运行一定会跳过它们，当前 native
  `Glm54ForConditionalGeneration` 会构造视觉塔；
- 当前 loader 是否可能跳过某些前缀（只读代码判断，不加载）。

## 4. rank 静态预算（临时参考值）

先给出 **uniform reference**，不要把它写成最终可用了多少：

```text
uniform_per_rank = 总 tensor 字节 / 候选 rank 数
candidate TP = 1, 2, 4, 8（如模型配置支持；记录实际可选项）
```

每组同时列出 total 与 `total / candidate_tp`。明确标注：

- 这是“按总字节均分”的参考值，不是实际 TP/EP 分片结果；
- 每 rank 复制的参数（如 norm、router/gate、embedding/head、loop gates 等）、
  scales、TP/EP 切分规则和 padding 需要蓝区按模型/并行配置复核；
- 不把 `uniform_per_rank` 当作 KV/activation/HCCL/workspace 的余量。

蓝区拿到本交接后，会结合 `Glm54ForCausalLM`/`Glm54ForConditionalGeneration`
的实际加载和释放路径，给出候选 TP/EP 的每 rank 常驻估算及加载峰值；在此之前不启动
完整模型加载。

### 4.1 AFD A/F 角色预算（必须另算）

原生 TP8 可行不能推出 8 卡 AFD 可行。stage1 CAMP2P 使用
`routes_on_attention=False`，且要求 **A ≥ F**：

- A 角色：attention/indexer、dense MLP、embedding/lm_head、norm、loop gates 等；
- F 角色：router/gate、shared experts、routed experts，以及所有对应 scales；
- 8 卡总数下最多只有 **4 张 F 卡**。

请在统计中额外输出：

```text
F_OWNED_BYTES: total=<bytes> router=<bytes> shared=<bytes> routed=<bytes> scales=<bytes>
A_OWNED_BYTES: total=<bytes> attention=<bytes> indexer=<bytes> dense=<bytes> norms=<bytes> embedding_head=<bytes> gates=<bytes> scales=<bytes>
F_PER_RANK: uniform_f1=<bytes> f2=<bytes> f3=<bytes> f4=<bytes>
AFD_LAYOUT: candidate=<A cards + F cards> f_bytes_vs_4x96gib=<fits|exceeds|unknown>
```

F 权重必须包含 scale；F 每个 rank 的预算按候选 F 卡数给出。任何 `F` 总量超过 4 卡
静态 HBM 的结果都应直接记录，不要求绿区启动；这会让 8 卡 AFD 在 A≥F 下不可行。
视觉塔和 MTP 仍单独列出，不要混入 F-owned。

## 5. 设备现场

记录当前：

- `npu-smi info` 的卡状态、空闲/占用 PID、HBM 已用；
- 本轮可用卡与共享限制（用户后续报告 8 卡已空闲；现场以 `npu-smi` 为准，只记录
  当前事实，不改变分配）；
- 单卡 HBM、容器内存限制、`/dev/shm`、host 可用内存；
- 若只是读 `npu-smi`，不要 kill/stop 任何进程。

## 6. 回报格式

```text
BUDGET_RESULT: status=<PASS|BLOCKED|FAIL>
QUANT_CONFIG_KEYS=<keys>
EXCLUSIONS: count=<n> weight_suffix=<n> bias_suffix=<n> module_prefix=<n> has_ignored_layers=<yes/no>
BUILD: target=<...> runtime_soc=<...> cann=<...> npu_smi_name=<...>
TENSOR_BYTES: total=<bytes> weight=<bytes> scale=<bytes> language=<bytes> visual=<bytes> mtp=<bytes>
F_OWNED_BYTES: total=<bytes> router=<bytes> shared=<bytes> routed=<bytes> scales=<bytes>
A_OWNED_BYTES: total=<bytes> attention=<bytes> indexer=<bytes> dense=<bytes> norms=<bytes> embedding_head=<bytes> gates=<bytes> scales=<bytes>
F_PER_RANK: f1=<bytes> f2=<bytes> f3=<bytes> f4=<bytes>
AFD_LAYOUT: candidate=<...> f_bytes_vs_4x96gib=<fits|exceeds|unknown>
UNIFORM_REF: tp1=<bytes> tp2=<bytes> tp4=<bytes> tp8=<bytes>
NPU: free=<...> occupied=<...> per_rank_hbm=<...>
EVIDENCE=<run_dir>/
```

证据建议保存：

- `quant_exclusions.txt`；`quant_exclusions_stats.txt`；
- `tensor_bytes_summary.tsv`（分组/字节数/条目数）；
- `tensor_bytes_consistency.txt`（header 合计 vs 文件大小）；
- `rank_uniform_reference.tsv`；
- `npu-smi.txt`、`npu-smi-board.txt`、`environment_build.txt`；
- 说明本轮未加载 tensor / 未构造模型 / 未修改 checkpoint。

## 7. 本轮明确不做

- 不加载权重、不构造模型、不创建 vLLM engine、不启动服务；
- 不跑 NPU kernel、prefill/decode、Graph 或 AFD 通信；
- 不改源码、patch、排除列表、`SOC_VERSION` 或并行配置；
- 不把 uniform reference 当作实际运行预算；
- 不因看到 NPU Name 就改构建目标，不因看到总文件大小就承诺 8 卡可运行。

本轮 G0 已按用户回传摘要关闭；蓝区已把 `031c2722` 冻结为完整 native patch。
后续仅执行 patch-only 更换；G1 待健康/窗口与明确放行，8 卡 AFD G2/G3 暂停。
