# 绿区交接：GLM-5.4 Mega PoC 的 T0 基线

> 状态更新：2026-12-25 绿区 r5 已在 8×Ascend950DT 通过本 T0 基线（97/97 轮、194 条精度；工件留在
> 绿区本地，未上传）；本文件保留为执行说明，修改版仍需重新跑 T0。
>
> 适用对象：本轮在绿区执行任务的 agent。
> 当前阶段：第二阶段（不含 DBO 的合批）PoC 的第 1 个执行步骤：旧路径 T0 基线。
> 结论边界：本交接**只要求跑 T0 基线**。新 PoC、22 项配置、双来源合批、kernel 修改、
> GLM-5.4 模型和 DBO 均不在本次范围。T0 通过只证明绿区的 AFD 0.34 基线和原 Mega 路径正常。
> AFD 基线固定为 `7825a29ce9411d223507da33194accb8df6a6057`。

## 1. 这次要做什么

在绿区的独立 AFD checkout 中，运行未修改的 `mega_precision`，参数固定为：

- 4 个可见 NPU：2 个 Attention、2 个 FFN（2A2F），A DP=2、TP=1；
- 2 层，97 轮；
- 现有小几何：`H=1024, intermediate=256, experts=8, top-k=2`；
- 精度模式，不做性能或 trace。

`mega_precision` 会把全部有效输出行与仓库自带的 CPU 量化合约参考比较，并检查每轮完成。
这份结果将作为后续修改的对照基线；本次先不要进入新的双来源 PoC。

## 2. 硬约束

- 绿区不能 `git push`、上传、发布日志或发送代码到外部。
- **只运行、只记录，不修改 AFD 源码**；构建产物和日志留在本地。
- 不要使用蓝区工作区里的旧 v0.26 源码、旧 `env/versions.json` 或旧框架 checkout 顶替本基线。
- 不要自己升级或降级 CANN、torch、torch-npu、vLLM 或 vLLM-Ascend。环境不匹配时停止并回报。
- 不要使用 `mega_performance`、`--trace`、DBO、Graph、模型服务或 GLM 私有分支。
- `--reserve` 必须是保留通信域的完整设备列表，不是只写实际参与计算的 4 张卡。
- 每次运行使用**新的**输出目录；不覆盖、不删除已有失败结果。

## 3. 必须核对的环境

参考基线（来自 AFD 安装 pin，不允许用相近版本“凑合”）：

| 项 | 期望值 |
|---|---|
| Python | 3.12 |
| vLLM | 0.34.0，commit `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` |
| vLLM-Ascend | commit `7dcdb690caf879a17ab07382880d5773f5202e20` |
| CANN | 9.3.0 |
| torch | 2.10.0+cpu |
| torch-npu | 2.10.0.post7 |
| AFD | `7825a29ce9411d223507da33194accb8df6a6057` |

在开始前记录版本、模块路径和设备名：

```bash
python - <<'PY'
import importlib.metadata as md
for name in ("vllm", "vllm-ascend", "vllm-afd-plugin", "torch", "torch-npu"):
    try:
        print(name, md.version(name))
    except Exception as exc:
        print(name, "MISSING", exc)
import torch
import torch_npu
import vllm
import vllm_ascend
import afd_plugin
print("torch", torch.__version__)
print("torch-npu", torch_npu.__version__)
print("device0", torch.npu.get_device_name(0))
print("vllm", vllm.__version__, vllm.__file__)
print("vllm-ascend", vllm_ascend.__file__)
print("afd_plugin", afd_plugin.__file__)
PY
```

同时记录实际 SoC/PR 子型号、驱动/固件、完整通信域设备列表和 `npu-smi` 可见性。
设备名必须能确认是 Ascend 950/A5，且运行时 `topo_type == 0`（同一 MTE supernode）；
只看到 generic `950` 名称时，仍要记录实际子型号。

## 4. 操作步骤

### 4.1 固定 AFD 源码

在一个独立目录中准备 AFD checkout：

```bash
cd <独立目录>/afd-plugin
git rev-parse HEAD
git status --short
```

`git rev-parse HEAD` 必须是：

```text
7825a29ce9411d223507da33194accb8df6a6057
```

`git status --short` 只应有预期的构建忽略文件；源码不应有本地改动。
如果当前已有别的 AFD checkout 或工作区，不要原地切换或覆盖它，另建独立目录。

如果绿区还没有这份源码，可从 `Pingzii/afd-plugin` 的
`feat/glm54-mega-poc` 分支获取（它包含 `7825a29` 父提交），但 T0 必须检出
`7825a29ce9411d223507da33194accb8df6a6057`，**不能检出该分支头**（分支头含 host 侧 PoC
修改，只属于后续阶段）。例如：

```bash
git clone --branch feat/glm54-mega-poc --no-checkout https://github.com/Pingzii/afd-plugin.git afd-plugin
cd afd-plugin
git checkout --detach 7825a29ce9411d223507da33194accb8df6a6057
```

### 4.2 重新构建扩展和 Ascend 950 OPP

确保当前 shell 已激活 CANN 9.3 环境，然后在 AFD 根目录执行：

```bash
AFD_BUILD_ASCEND_OPS=1 SOC_VERSION=950 \
  python -m pip install -v --no-build-isolation --no-deps -e .
```

- 需要重建 **Python/C++ 扩展和私有 Ascend 950 OPP**；只安装旧 wheel 不够。
- 不需要额外外置 `umdk_cam_mega` wheel。
- 构建失败时停止，记录第一批错误；不要通过修改源码绕过构建。

### 4.3 先跑 dry-run

```bash
python -m tests.npu.mega_precision --dry-run --layers 2 --timeout-seconds 1500
```

这一步只检查参数解析和 CLI，不需要设备；确认没有参数或导入错误后再进入真机运行。

### 4.4 运行 T0 基线

示例按 8 卡共享通信域、实际使用前 4 卡编写：

```bash
python -m tests.npu.mega_device_guard \
  --devices 0,1,2,3 \
  --reserve 0,1,2,3,4,5,6,7 \
  --reservation GLM-PAIR-BASELINE \
  --timeout-seconds 1800 --drain-timeout 30 \
  --output results/poc-baseline-reservation \
  -- torchrun --standalone --nproc-per-node=4 -m tests.npu.mega_precision \
  --attention-ranks 2 --ffn-ranks 2 --tp 1 \
  --hidden 1024 --intermediate 256 --experts 8 --top-k 2 \
  --layers 2 --iterations 97 --timeout-seconds 1500 \
  --output results/poc-baseline
```

注意：

- `--devices` 是实际参与计算的卡；`--reserve` 是同一共享通信域的全部卡（包括空闲卡）。
  示例的 `0..7` 不是固定值，按实际分配和完整域替换；不能删掉域内的空闲设备。
- 两个 `--output` 目录必须是新目录。若已有同名目录，换新目录并保留旧结果，不要覆盖。
- 运行前确认没有别人使用保留域内的 NPU。
- 这是 precision 测试，不需要 `--trace`，也不要用 `mega_performance`。

## 5. 通过标准

只有在以下条件全部满足时，才报告 T0 PASS：

1. guard 命令和 torchrun 命令退出码都为 0；
2. `results/poc-baseline/result.json` 的 `status` 为 `passed`；
3. `results/poc-baseline-reservation` 中的 guard 报告正常关闭，无超时；
4. 97 轮全部完成，2 层 bank 切换覆盖到；
5. 没有精度失败、NaN/Inf、设备异常、HCCL 异常、OOM 或挂死；
6. 没有残留 NPU 进程。

结果只在本地保留，不要求上传。需要人工带回的是短结果和产物路径（见第 7 节）。

## 6. 失败处理

遇到以下任一情况，**停止并回报**，不要修改 kernel、测试或框架源码：

- 版本、commit、设备名不匹配；
- 构建失败或扩展/OPP 加载失败；
- dry-run 参数/导入失败；
- guard 或 T0 超时、挂死、OOM、精度失败；
- 进程退出但 `result.json` 不是 `passed`；
- 设备不是同一 MTE supernode，或保留域不完整。

保留失败现场和原始日志；不要为了提高通过率放宽误差门槛、重跑前改名隐藏失败、
或只保留成功结果。若确需重试，先使用新的输出目录并说明第一次失败原因。

## 7. 回报格式

只回报下面的短结果，不要求上传大日志；完整产物留在绿区本地路径：

```text
RESULT: project=afd-plugin commit=7825a29 stage=T0 status=PASS
ENV: python=<...> vllm=<...> vllm-ascend=<...> torch=<...> torch-npu=<...> CANN=<...> SoC=<...> driver=<...>
DEVICES: used=0,1,2,3 reserved=0..7 topo=<...>
ARTIFACTS: results/poc-baseline/result.json; results/poc-baseline-reservation/reservation.json; logs=<...>
```

失败时：

```text
RESULT: project=afd-plugin commit=7825a29 stage=T0 status=FAIL
FIRST_FAILURE: <第一条错误/失败的阶段和短摘要>
ARTIFACTS: <保留的本地路径>
```

只给第一条错误的短摘要即可，不要在消息里贴完整多进程日志、源码或内部地址。

## 8. 本次不要做的事

- 不要运行 `tests.npu.mega_pair_poc`（目前尚不存在），不要提前实现 22 项配置或双来源合批。
- 不要改动 `afd_plugin/`、`csrc/` 或 `tests/` 的生产代码。
- 不要跑 GLM-5.4 私有分支、模型服务、HTTP、DBO、Graph 或性能测量。
- 不要 push/upload，不要把日志上传到外部服务。

## 9. T0 通过之后的下一步（本次不执行）

T0 PASS 后只回报结果，等待蓝区提供修改后的精确 commit 和下一份执行说明。

下一次绿区执行才会在修改版上先复跑同一 T0（2 层、97 轮），确认旧路径未回归；
随后再按 `T8 → T1 → T5 → T4 → T2 → T3 → T6` 逐步验证新 PoC，并从第一次双来源测试起
执行 plan 一致性检查。当前无需预先做任何后续操作。

## 10. 已推送的 host 侧代码分支（不属于 T0）

蓝区已把 **host 侧**最小契约和测试推到 `Pingzii/afd-plugin` 的
`feat/glm54-mega-poc` 分支；初始 host 提交为
`5757e00f87b92c5aefc4b6dbf44109b43d0f44f5`，当前分支头为
`16a252bfabe90d5910f1e7b70673dd71aa81b5d5`：

- 只包含 17/22 项配置共享解析、tiling 字段和容量推导、Python `pair_configuration`/
  `mega_ffn_pair` 测试包装，以及 host 测试；
- 当前分支头增加执行拦截：契约仍解析 22 项，但 binding 和 host tiling 会明确拒绝所有显式
  plan（包括 22 项单来源）；因此旧 kernel 不会收到显式计划；
- **不包含**设备侧双来源协议、`ProcessWave`、combine/token dispatch、kernel、测试 driver；
- 因此这个分支**不是 T0 基线**，也不能用来跑显式 22 项双来源设备测试。T0 必须继续使用未修改的
  `7825a29ce9411d223507da33194accb8df6a6057`；设备侧实现完成后再由蓝区另发精确 commit 和说明。
- 绿区 C++ 契约测试使用当前分支头 `16a252bfabe90d5910f1e7b70673dd71aa81b5d5`（包含 22 项
  解析保留和 `CheckExecution` 拒绝断言）；`5757e00` 是初始 host 提交。
