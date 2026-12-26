# 蓝绿交接：GLM-5.4 AFD stage-1 目标栈导入/注册 smoke（历史 0.35 路线）

> **历史文档：** 当前主线已改为 AFD 社区 0.34 栈的 GLM 原生回移；本交接只保留
> 旧 0.35 目标栈的历史归属，不能用于当前 0.34 执行。新交接见
> `docs/handoff-glm54-0.34-import-smoke.md`。
>
> 本交接所在私仓分支：`Pingzii/afd-a5-env` 分支
> `glm54-stage1-smoke-handoff`。
>
> 被测源码：`Pingzii/afd-plugin` 分支 `feat/glm54-stage1` @
> `20015b41b619f8856be43e4c00b986179189a005`（基础 AFD 起点 `4e3f76b9`）。
> 目标软件栈：vLLM `1d22502093e57b0b8edbe2a4ee9d5c5ad42c80c2`（v0.35）、
> vLLM-Ascend GLM 目标 `1670d2dcc22c4413a3aae93636fd9b42e9daf202`。
> 本轮只做目标栈的**导入、配置 hook、模型注册别名和准入 helper** smoke；
> **不构造模型、不加载 checkpoint、不加载权重、不启动服务、不运行设备 kernel**。

## 1. 目标

- 一句话目标：在固定 GLM 0.35 目标栈上，用精确 AFD commit 执行
  `tools/glm54_import_smoke.py`，确认 A/F 适配模块可导入、GLM 配置 hook 已安装、
  A/F 内部模型别名已注册且准入 helper 行为符合预期，并定位第一个失败阶段。
- 本次验证的问题：
  - 当前 AFD `4e3f76b` 衍生的 stage-1 分支在 vLLM 0.35 目标栈上的 import 兼容边界；
  - `AFDGlm54ModelConfig` 的 6 个 GLM 配置 hook 是否进入 `MODELS_CONFIG_MAP`；
  - `AFDGlmLoopForCausalLM` 与 `AFDGlm54SyncFFN` 是否可解析到类对象；
  - 未实现的 ConditionalGeneration/Mega 别名是否仍不被准入。
- 明确不做：
  - 不构造 `AFDGlm54ForCausalLM`、`AFDGlm54SyncFFN` 或其子层；
  - 不读取真实 checkpoint、不加载权重、不运行前向/loop/SFA/通信；
  - 不修改 vLLM、vLLM-Ascend、AFD 源码，不修改 CANN/torch/torch-npu；
  - 不做精度、性能、Graph、NPU kernel 或服务级验证；
  - 绿区不 push、不 upload、不向外回写。

## 2. 当前结论与限定

- 当前结论（可直接引用）：在蓝区 host 上，GLM-5.4 AFD stage-1 的 F-only shell、同步 F
  adapter、A 角色 adapter 源码、配置生命周期、别名注册、权重角色域和 103 次调用执行计划
  已完成 host 验证；相关套件 **167 passed + 1 skipped**。目标 vLLM 0.35 / vLLM-Ascend
  GLM 栈上的 import、构造、加载和通信**尚未验证**。
- 证据强度与限定：host 单测与 fake-target 边界；没有真实 vLLM 0.35 导入、没有 NPU
  构造/运行、没有 checkpoint。
- 重要风险：AFD 分支从 `4e3f76b` 开始，原验证基线是 vLLM 0.34 工作区；目标栈是
  vLLM 0.35。**0.35 port 尚未完成/验证**。本轮 import smoke 如在该栈失败，属于预期待
  定位的结果，不是先假定已通过。
- 更正记录：旧 GLM Mega PoC T0 的 PASS（AFD `7825a29`，vLLM `62d4bc3c` /
  vLLM-Ascend `7dcdb690`）只证明旧 0.34 T0 基线，**不适用于本轮 0.35 stage-1**；
  不得把 T0 结果登记为本轮 import/模型验证。
- 已失效、不得再引用：任何“GLM-5.4 A/F 已在目标 NPU 栈可运行”的说法；当前只有
  host 证据。

## 3. 现场状态（绿区续做前先核对）

- 蓝区工作区：`D:\Application\vllm_projects\AFD-dpsv4`；AFD stage-1 工作树在
  `.local/afd-plugin-stage1`，分支 `feat/glm54-stage1`，HEAD
  `20015b41b619f8856be43e4c00b986179189a005`，工作树干净。
- 目标栈端点：需绿区现场确认；`env/machines.json` 目前只记录旧 `glm54-t0` 0.34
  容器，**不要误用旧 T0 容器或旧 AFD snapshot**。
- 绿区现场必须记录（尚未知）：hostname、容器名/镜像、NPU 数量与型号、CANN、
  Python、torch、torch-npu、vLLM/vLLM-Ascend 实际源码 SHA、AFD checkout SHA。
- 期望基线（不一致先停止，不擅自升级/降级）：
  - Python 3.12
  - vLLM `1d22502093e57b0b8edbe2a4ee9d5c5ad42c80c2`（v0.35）
  - vLLM-Ascend `1670d2dcc22c4413a3aae93636fd9b42e9daf202`（GLM 目标栈）
  - torch `2.13.0+cpu`
  - torch-npu `2.13.0.post1+dev20261216`
  - CANN/驱动/固件：现场记录；当前蓝区没有 0.35 容器的确定记录
- 当前无服务、无 checkpoint 需求；本轮只允许新建独立 run 目录，不能覆盖旧结果。
- 关键未知：目标 0.35 容器是否已具备可 import 的 vLLM/vLLM-Ascend 构建；若没有，
  在“环境核对”阶段停止并报 `BLOCKED`，不要在本轮临时重建栈。

## 4. 已执行命令、结果与证据路径（蓝区）

| 命令/检查 | 结果 | 证据/路径 |
|---|---|---|
| GLM host 相关套件 | 167 passed + 1 skipped | 本交接第 2 节；config 43、weights 34、execution 6、F adapter 7、model_utils 45、external routing 26、package 7 |
| `tools/pre_commit/check_docs.py` | PASS | 蓝区本地输出 |
| `tests/unit/package/test_docs_contracts.py` | 10 passed | 蓝区本地输出 |
| `python -m py_compile tools/glm54_import_smoke.py` | PASS | 蓝区本地执行 |
| AFD source | `20015b41b619f8856be43e4c00b986179189a005` | `Pingzii/afd-plugin:feat/glm54-stage1` |
| 目标栈/checkpoint/NPU smoke | 未执行 | 本轮交给绿区 |

以上均为蓝区 host / 静态检查；不是 NPU 实测。

## 5. 已完成 / 未完成 / 未验证

- 已完成（蓝区 host）：
  - GLM 5.4 layout、103 次调用 manifest、权重角色域、F shell、同步 F adapter；
  - A 角色 adapter 源码与 A/F 内部别名注册；
  - GLM 0.35 配置生命周期、F/A 角色别名路由、worker 准入修复；
  - 首版准入收紧：`moe_layer_freq=1`、拒绝 sequence-parallel MoE；
  - 新增目标栈 import/注册 smoke 工具 `tools/glm54_import_smoke.py`
    （AFD 源码内路径）。
- 未完成：
  - 目标 vLLM 0.35 / vLLM-Ascend GLM 栈上的 import/注册 smoke；
  - A/F 模型构造、真实权重映射/加载、最小通信；
  - 真实 checkpoint 结构、量化配置、拓扑、资源预算和原生基线。
- 未验证或无法确认（及原因）：
  - AFD 0.34 基线在 0.35 上的兼容性（未 port/未在目标栈执行）；
  - `MODELS_CONFIG_MAP` 在真实插件加载时序下的最终覆盖结果；
  - `ModelRegistry` 懒加载路径指向目标模块/类（本轮 smoke 才开始查）；
  - A/F 真实构造、参数 shared/Bank 身份、SFA/KV/loop、前向数值；
  - 无 CANN/NPU/Graph/精度/性能证据。

## 6. 下一步（可执行）

### 6.1 绿区前置核对

1. 在绿区新建独立目录 `<run_dir>`（例如
   `/home/<user>/tmp/glm54-stage1-import-<timestamp>/`）；不要复用或覆盖旧 run。
2. 记录现场到 `<run_dir>/environment.log`：hostname、容器/镜像、NPU 数量/型号、
   Python、torch、torch-npu、CANN、vLLM/vLLM-Ascend 实际 SHA 和路径、AFD SHA。
3. 核对实际 vLLM/vLLM-Ascend 源码 SHA 与本节期望基线；**不一致就停止**，以
   `BLOCKED stage=environment` 回报。不要改栈版本。
4. 如果目标 0.35 容器/构建尚不存在，停止并报 `BLOCKED`；本轮不授权重建软件栈。

### 6.2 获取精确 AFD 源码

在独立目录中：

```bash
git clone --no-checkout https://github.com/Pingzii/afd-plugin.git afd-plugin-stage1
cd afd-plugin-stage1
git checkout --detach 20015b41b619f8856be43e4c00b986179189a005
git rev-parse HEAD
git status --short
```

通过标准：`HEAD` 必须等于
`20015b41b619f8856be43e4c00b986179189a005`；工作树无源码改动。不要切换旧 T0
checkout，也不要 checkout `glm54-mega-poc` 或旧 `7825a29`。

### 6.3 执行导入/注册 smoke

在目标 0.35 栈的 Python 环境中，把该精确 checkout 放到 `PYTHONPATH` 最前
（避免导入旧安装包），然后执行：

```bash
set -o pipefail
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python tools/glm54_import_smoke.py 2>&1 | tee <run_dir>/glm54_import_smoke.log
```

确认当前目录仍是 6.2 进入的 checkout 根目录；`PYTHONPATH` 直接指向该目录，不再
追加一层 `afd-plugin-stage1`。

工具按顺序检查并逐项打印；任一阶段 `FAIL` 后立即退出，不再执行后续阶段：

1. `environment`：导入 torch、torch_npu、vllm、vllm_ascend，打印版本、路径、
   `current_platform.device_type`；
2. `imports`：导入 `afd_plugin`、`afd_plugin.compat.patches.npu.glm54_config`、
   `glm54`、`glm54_a`；
3. `registration`：执行 `register_afd()`；
4. `config_map`：确认 6 个 GLM config hook 均指向 `AFDGlm54ModelConfig`；
5. `registry_classes`：解析 `AFDGlmLoopForCausalLM` 与 `AFDGlm54SyncFFN` 的
   `load_model_cls()`，并打印实际模块/类；
6. `admission_helper`：F/A 别名准入、ConditionalGeneration/Mega 拒绝。

通过标准：工具退出码 0，六个阶段全部 `PASS`，且输出中的 AFD 路径位于本次精确
checkout 下。`ModelRegistry.load_model_cls()` 只导入类，不构造模型。

### 6.4 停止/回报

- 如果 `environment` 不符、目标栈未就绪或任何阶段 `FAIL`：保留首次错误和
  traceback，停止，不要修改目标栈或在本地临时修 AFD。
- 如果六阶段全部 `PASS`：停止在导入/注册层，**不要继续构造模型、加载权重或启动
  服务**；等待 checkpoint 摘要、目标拓扑/资源预算和下一轮授权。
- 通过标准只覆盖 import/config-map/registry/helper；不覆盖构造、加载、设备执行。

### 6.5 回报行（用户带回蓝区）

```text
RESULT: task=glm54-stage1-import-smoke source_sha=20015b41b619f8856be43e4c00b986179189a005 stage=<all|environment|imports|registration|config_map|registry_classes|admission_helper> status=<PASS|FAIL|BLOCKED>
ENV: host=<name> container=<name> image=<id> npu=<count> soc=<soc> vllm=<sha/ver> vllm_ascend=<sha> afd_plugin=<sha> torch=<ver> torch_npu=<ver> cann=<ver>
EVIDENCE: <run_dir>/environment.log <run_dir>/glm54_import_smoke.log
```

若 `FAIL`，请用户附带该阶段的第一条错误（不超过约 20 行）；不要上传完整日志。证据
保存在绿区本地，由用户带回蓝区。

## 7. 坑与注意事项

- 当前 AFD 分支继承 `4e3f76b` 的 0.34 工作区基线，目标栈是 vLLM 0.35；不要把
  host 167 个通过用例写成目标栈通过，也不要提前判断 import 一定成功。
- 旧 `glm54-t0` 容器、旧 vLLM 0.34/vLLM-Ascend `7dcdb690`、旧 AFD `7825a29`
  仅属于 T0 证据，不能用于本轮。
- 本轮不加载 checkpoint；不要为了“先跑起来”改用合成模型/随机权重并把它当真实
  模型证据。
- 本轮不检查完整 worker 启动；`register_afd()` 的 config map 结果不等于真实
  ModelRunnerV2 worker 初始化通过。
- 准入仍要求 `moe_layer_freq=1` 且拒绝 sequence-parallel MoE；后续 checkpoint/
  拓扑核对时不要绕过这两项。
- 绿区不向任何外部位置推送/上传；不修改蓝区或上游仓库。

## 8. 文件与权限

- 被测源码：`Pingzii/afd-plugin:feat/glm54-stage1` @
  `20015b41b619f8856be43e4c00b986179189a005`；
  smoke 工具：`tools/glm54_import_smoke.py`。
- 蓝区工作文档：`status/current.md`、本交接文档。
- 目标参考源码（蓝区只读 worktree，不是运行环境）：
  `.local/vllm-1d225020` @ `1d22502093e57b0b8edbe2a4ee9d5c5ad42c80c2`；
  `.local/vllm-ascend-glm-private-1670d2dc` @
  `1670d2dcc22c4413a3aae93636fd9b42e9daf202`。
- 权限边界：绿区只读目标栈并运行 smoke；不 push/upload；不改 CANN/torch/
  torch-npu/vLLM/vLLM-Ascend；不构造/加载模型。
- 结果回传：绿区本地保存 `<run_dir>` 证据 → 用户带回短结果 → 蓝区更新本文件、
  `status/current.md` 与后续判断。
