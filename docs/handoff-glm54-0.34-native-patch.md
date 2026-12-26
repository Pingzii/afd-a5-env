# 蓝绿交接：GLM-5.4 冻结 native patch 更换（仅 patch，不运行 G1）

交接分支：`Pingzii/afd-a5-env:glm54-034-native-patch`。绿区获取蓝区最终回报的
精确交接 commit，并以 detached HEAD 读取本文件；记录 `git rev-parse HEAD`。
不要在 framework 的工作树中 checkout 环境仓分支，也不更新完整环境快照。

**本次只交付/更换 patch。G1 尚未授权。** 不构造模型、不加载 checkpoint、
不启动服务，不运行 native/AFD prefill、decode 或 NPU kernel。应用完停止，
先由用户确认设备健康和稳定窗口，再安排一次最小 G1。

## 1. 冻结身份与 G0 结论

| 项目 | 固定值 |
| --- | --- |
| vLLM runtime | `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` / 0.34.0 |
| vLLM-Ascend base | `7dcdb690caf879a17ab07382880d5773f5202e20` |
| 本次 native source | `031c27224296e48d5e0ce527558c750b8a2bf0d9` |
| 新 patch | `patches/vllm-ascend/glm54-034/0001-glm54-034-native.patch` |
| 新 SHA256 | `c577afb2d526e8a717ee47d7ce9d582caa4a15a37d72a86910930bd48fe55332` |
| 旧 patch source | `3ba7e1cde5aacc9d4405b331be35e431495ee08b` |
| 旧 SHA256 | `10518127f01b4ab4cbb0e5c52cfa57ee97c5bd853d130ecbad3fc9331b80bf0c` |
| 模型候选 | `/home/weights/GLM-5.4-OPD-MXFP8`，`GlmLoopForConditionalGeneration` |

新 patch 是对 `7dcdb690` 的完整替换补丁，不是叠加在旧 patch 上的增量。
两份 patch 均保留在交接内，回滚不依赖重新生成历史内容。

G0 按用户回传摘要记为 PASS；原始证据仍留绿区，蓝区未独立检查原始报告。
Native 仅 TP8/EP1、L4096 有静态可能；预算估算运行峰值 91.354166 GiB，
可用 91.587891 GiB，余量 0.233725 GiB。**不是实测 runtime peak。**
8 卡 AFD 的 F 权重/scales 下界已超过容量；G2/G3 暂停，不能调整 Graph、
通信或 F 并行设置绕过。详见 [G0 记录](handoff-glm54-0.34-mxfp8-budget.md#g0-accepted-result-2026-12-26)。

## 2. 只读预检

在实际容器内确认 Python 使用哪个源码 checkout；保留当前 AFD checkout。
记录环境仓交接 commit、两个 framework SHA、`git status --short`、已应用
patch 状态、实际 import 路径、CANN/构建 target/runtime SoC。不要切换版本、
改 `SOC_VERSION`、杀进程或清理设备。

后续所有新 Python 进程及子进程保留 native 插件白名单：

```bash
export VLLM_PLUGINS=ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model
```

这排除 general plugin `afd`；不要调用 AFD import/admission smoke 代替 native
验证。仅保留旧 AFD checkout 不表示其 hook 已加载，仍需记录实际插件状态。

设置指向独立交接 checkout 和证据目录的 shell 变量；均使用实际绝对路径：

```bash
glm_patch_delivery_root=/absolute/path/to/frozen/afd-a5-env
glm_patch_run_dir=/absolute/path/to/patch-only-evidence
mkdir -p "$glm_patch_run_dir"
glm_old_patch="$glm_patch_delivery_root/patches/vllm-ascend/glm54-034/0001-glm54-034-import.patch"
glm_new_patch="$glm_patch_delivery_root/patches/vllm-ascend/glm54-034/0001-glm54-034-native.patch"
printf '%s  %s\n' '10518127f01b4ab4cbb0e5c52cfa57ee97c5bd853d130ecbad3fc9331b80bf0c' "$glm_old_patch" | sha256sum -c -
printf '%s  %s\n' 'c577afb2d526e8a717ee47d7ce9d582caa4a15a37d72a86910930bd48fe55332' "$glm_new_patch" | sha256sum -c -
```

任一失败即停止。进入**实际加载的 vllm-ascend checkout**，核对 HEAD 为
`7dcdb690caf879a17ab07382880d5773f5202e20`，并保存修改清单：

```bash
git rev-parse HEAD
git status --short | tee "$glm_patch_run_dir/status-before.txt"
git diff --binary HEAD > "$glm_patch_run_dir/tracked-before.patch"
git diff --cached --quiet
git apply --numstat "$glm_old_patch"
```

仅允许已知旧 patch 的改动及此前独立 `results/` 等证据。若有不属于旧 patch
的源码改动、已暂存修改或版本不符，停止，回报 BLOCKED，不重置、不删除。

## 3. 更换 patch

每条命令核对退出码；失败即停止，不把后续命令自动串联执行。

目前现场报告旧 patch 已应用，先检查、撤销旧 patch：

```bash
git apply -R --check "$glm_old_patch"
git apply -R "$glm_old_patch"
git diff --exit-code
git diff --cached --exit-code
git status --short
```

撤销后源码应恢复到基底，仅保留此前无关的独立证据文件。若仍有源码改动或
遗留 GLM 新文件，停止，并在可安全应用时重新应用旧 patch 恢复原状；不要
强制 reset 或删除文件。若实际已是干净基底，记录这一事实并跳过旧 patch
撤销，不能把反向检查失败一律当作干净状态。

在确认干净基底后应用新 patch：

```bash
git apply --check "$glm_new_patch"
git apply "$glm_new_patch"
git apply -R --check "$glm_new_patch"
git diff --stat
git status --short | tee "$glm_patch_run_dir/status-after.txt"
```

应用失败时保留首错；若仍在干净基底可重新应用旧 patch 恢复。不要在绿区
手工修补冲突。成功后保留新 patch 的应用状态，**停止在 patch-only 阶段**。
此阶段没有模型运行结果，不改变 G1 授权状态。

## 4. 撤销/恢复到此前旧 patch

仅在确认没有其他源码编辑后执行：

```bash
git apply -R --check "$glm_new_patch"
git apply -R "$glm_new_patch"
git apply --check "$glm_old_patch"
git apply "$glm_old_patch"
git apply -R --check "$glm_old_patch"
git status --short
```

## 5. 后续 G1 的前置条件与冻结候选

新 patch 在实际 import checkout 应用并核对后，还必须：

1. 重新采集 `npu-smi`，确认 NPU0/1 的 Warning 已查明并恢复可用；TP8 不能
   避开其中两张卡运行。本交接不处理硬件告警。
2. 确认全部 8 卡的稳定运行窗口和资源约束。当前回报 `NPU_EXCLUSIVE=no`；
   如继续共享，必须由用户明确接受风险，不能把时间经过当作授权。
3. 使用最新空闲 HBM 和完整 G0 参数复核预算；239 MiB 左右的静态余量不保证
   加载/初始化可行。任何额外内存变化应重新判定，而非继续上调参数掩盖问题。
4. 由用户明确放行最小 G1。**本次发布不包含可自动执行的 G1 launch。**

G1 候选保持 native `GlmLoopForConditionalGeneration` 文本输入；TP8/EP1、
`max_model_len=4096`，eager/no Graph；禁用 MTP/HiSparse/PCP/DCP/DBO 和
QLI-QSFA 优化。`gpu_memory_utilization≈0.997565` 是用户回报的预算候选，
须随完整报告参数和现场 HBM 核对；不能沿用默认 0.92。不尝试 TP1/2/4 或 L8192。

未来先加载再做极小 prefill/decode，记录真实峰值、KV/group/pool bytes、
`num_blocks`、首个失败阶段和 teardown。区分 106 个 logical execution slots、
78 个 physical layers 与实际去重的主/窗/indexer cache owners；不能只拿层数
乘以单层 KV 估算。真实 KV 分配须运行确认。

## 6. 短回报与验收边界

```text
PATCH_RESULT: status=<PASS|FAIL|BLOCKED> phase=patch-only source=031c2722 g1=NOT_AUTHORIZED
DELIVERY_COMMIT=<exact commit>
ASCEND_BASE=7dcdb690caf879a17ab07382880d5773f5202e20
PATCH_SHA256=c577afb2d526e8a717ee47d7ce9d582caa4a15a37d72a86910930bd48fe55332
PATCH_STATE=<new_applied|old_restored|unchanged>
NPU_HEALTH=<not_rechecked|summary> WINDOW=<not_confirmed|confirmed>
EVIDENCE=<local run_dir> FIRST_ERROR=<first stage and short error, if any>
```

绿区不 push/upload。用户只需带回短结果，完整证据留在绿区。
PASS 只证明 patch 过渡成功，不能关闭 native eager、模型精度或 AFD E2E gate。
