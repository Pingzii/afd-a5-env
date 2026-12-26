# 蓝绿交接：GLM-5.4 AFD stage-1 社区 0.34 导入/注册 smoke

> 被测源码：
> - AFD：`Pingzii/afd-plugin` 分支 `feat/glm54-stage1` @
>   `6eaff4c155204f67ac48168ba7f8074b1a02ec8c`
> - vLLM-Ascend 基线：`7dcdb690caf879a17ab07382880d5773f5202e20`
> - 回移 patch：本私仓 `patches/vllm-ascend/glm54-034/0001-glm54-034-import.patch`；
>   由本地分支 `glm54-034-port` @
>   `3ba7e1cde5aacc9d4405b331be35e431495ee08b` 生成；供体 GLM
>   `glm54-main-2026-12-05` @ `9eb6c707d5c424593d47457dfd0add68556d8568`
> - vLLM 运行基线：`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`
>
> **实际运行身份：`7dcdb690` 基底 + 回移 patch（patch 源码 `3ba7e1cd`）**；
> 不是以 `3ba7e1cd` 为基底。
>
> 本轮只做 **0.34 原生 GLM 模块导入、配置 hook、模型别名注册和准入 helper**
> 的预检。patch 是原生 GLM 回移的**中间版本**，不证明原生 eager 数值正确，
> 不构造模型、不加载 checkpoint、不启动服务、不运行设备 kernel。

## 1. 目标

- 一句话目标：在现有社区 0.34 栈上应用回移 patch，确认 GLM-5.4 原生模块、
  GLM 配置 hook、模型注册和 AFD GLM A/F 内部别名可导入/可解析，并定位第一个失败阶段。
- 本次验证的问题：
  - 7dcdb690 + 回移 patch 在 vLLM 62d4bc3c 上能否导入 GLM 核心模块；
  - `Glm54ModelConfig` 与 AFD 6 个 GLM 配置 hook 是否覆盖 `MODELS_CONFIG_MAP`；
  - AFD 的 A/F 内部模型别名能否解析到类；
  - 未实现 ConditionalGeneration/Mega 别名是否仍不被准入。
- 明确不做：
  - 不构造 GLM/AFD 模型，不加载真实 checkpoint 或权重；
  - 不运行原生 eager prefill/decode、AFD 前向或最小通信；
  - 不修改 vLLM、vLLM-Ascend 版本、torch/torch-npu/CANN；
  - 不应用旧 0.35 目标栈（`1d225020` / `1670d2dc`）或旧 0.35 交接；
  - 绿区不 push、不 upload、不向外回写。

## 2. 当前结论与限定

- 当前主线已改为 AFD 社区 0.34 栈：vLLM `62d4bc3c`（v0.34.0）+
  vLLM-Ascend `7dcdb690`，保留既有 torch 2.10 / torch-npu 2.10.0.post7。
- 供体 GLM 为 `9eb6c707`；其 `.github/vllm-main-verified.commit` 为
  `c410543d`，与 7dcdb690 相同，但这只是 main 线标记，不等于已验证
  vLLM `62d4bc3c` release API。
- 本地 patch 已通过 `git apply --check`（针对干净 7dcdb690），包含 65 个文件、
  +18297/-60（新增 GLM layout/loop/model/attention/cache、TileLang/CUTLASS
  helper、配置注册等）；相关 Python 已 `py_compile`，内部 import/符号静态检查通过。
- 复核后的两项 P2 已关闭：AFD 公共校验拒绝 DBO/use_ubatching、MTP/speculative
  和 HiSparse；原生 validator 同样拒绝 use_ubatching；原生测试旧接口及 checkpoint
  loader fixture 已对齐当前供体/生产 API。复核记录的相关 host + 文档契约测试
  182 passed；蓝区本轮重跑相关 host + 文档契约 171 passed。
- 这是原生 GLM 回移的中间里程碑，不能称为原生 GLM 支持完成；仍需补 SFA/worker/
  KV 剩余集成、AFD 构造与真实权重/设备验证。
- 旧 0.35 目标栈及交接（AFD 20015b41/289e2c4d）仅保留历史归属，不用于本文件。

## 3. 绿区现场先核对

在绿区执行前记录到独立目录 `<run_dir>`：

```bash
python - <<'PY'
import importlib.metadata as md
for name in ("vllm", "vllm-ascend", "vllm-afd-plugin", "torch", "torch-npu"):
    try:
        print(name, md.version(name))
    except Exception as exc:
        print(name, "MISSING", exc)
import vllm, vllm_ascend
print("vllm", getattr(vllm, "__version__", None), vllm.__file__)
print("vllm_ascend", vllm_ascend.__file__)
PY
```

要求：

- vLLM 为 `0.34.0` 线、源码/安装基线为 `62d4bc3c`；
- vLLM-Ascend 为 `7dcdb690`，且 `<实际加载的 vllm-ascend checkout>` 工作树干净；
- 若 `vllm_ascend.__file__` 指向的 checkout 与准备打 patch 的目录不一致，**先停下**，
  不能 patch 另一份未实际加载的源码；不要使用 `/workspace` 与 `/home/.../AFD`
  中不确定哪份被加载的旧路径。
- 记录实际 CANN、torch、torch-npu、NPU 数量和容器/镜像。

## 4. 操作步骤

1. 在绿区获取本交接所在私仓分支（见分支头）和 patch；在独立目录保存 patch，
   不要覆盖旧日志。

2. 在**实际加载的** vllm-ascend checkout 中检查并应用 patch：

```bash
cd <实际 vllm-ascend checkout>
git status --short
git rev-parse HEAD
# 必须为 7dcdb690caf879a17ab07382880d5773f5202e20
git apply --check <patch_file>
git apply <patch_file>
git status --short
```

若 `git status --short` 在应用前非空，或 `git apply --check` 失败：停止，保存输出，
不要手工改目标文件；回到蓝区更新 patch。patch 只包含 Python/README 文件，
不涉及 C++ 重新编译；但要确保实际 import 的是被 patch 的源码 checkout
（可先用 `python -c "import vllm_ascend; print(vllm_ascend.__file__)"` 核对）。

3. 获取精确 AFD 分支并运行 smoke（保持此前修复：首失败退出、正确 `PYTHONPATH`、
   `pipefail`）：

```bash
cd <绿区 afd-plugin checkout>
git status --short
git fetch origin
git checkout feat/glm54-stage1
git pull --ff-only origin feat/glm54-stage1
git rev-parse HEAD
# 必须为 6eaff4c155204f67ac48168ba7f8074b1a02ec8c

set -o pipefail
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python tools/glm54_import_smoke.py 2>&1 | tee <run_dir>/glm54_import_smoke.log
```

工具按顺序检查并在首个 `FAIL` 停止：

1. `environment`：导入 torch、torch_npu、vllm、vllm_ascend；
2. `imports`：`afd_plugin`、GLM 配置模块、`glm54`、`glm54_a`；
3. `registration`：`register_afd()`；
4. `config_map`：6 个 GLM config hook；
5. `registry_classes`：`AFDGlmLoopForCausalLM`、`AFDGlm54SyncFFN` 类解析；
6. `admission_helper`：F/A 接受，ConditionalGeneration/Mega 拒绝。

通过标准：工具退出码 0，六阶段均 `PASS`，且 `vllm_ascend` 路径位于本次被 patch
的 checkout。通过仅证明导入/注册层，**不证明原生模型可构造或数值正确**。

4. 失败处理：保留首次 traceback；确认 patch 已应用和 `vllm_ascend.__file__` 指向
   正确 checkout。不要临时改目标栈版本或就地在绿区修 patch；回报首个失败阶段。
   失败后撤销 patch，恢复现场：

```bash
cd <实际 vllm-ascend checkout>
git apply -R <patch_file>
git status --short
```

5. 若全部 PASS：停止在导入/注册层，不要继续构造模型、加载 checkpoint 或启动服务。
   原生 eager prefill/decode 基线是下一阶段；需要先补回移集成并固定 checkpoint
   架构/quant 摘要、拓扑和资源预算。

## 5. 回报行

```text
RESULT: task=glm54-034-import-smoke afd_sha=6eaff4c155204f67ac48168ba7f8074b1a02ec8c ascend_sha=3ba7e1cde5aacc9d4405b331be35e431495ee08b stage=<all|environment|imports|registration|config_map|registry_classes|admission_helper> status=<PASS|FAIL|BLOCKED>
ENV: host=<name> container=<name> vllm=<ver/sha> vllm_ascend=<sha> afd_plugin=<sha> torch=<ver> torch_npu=<ver> cann=<ver>
EVIDENCE: <run_dir>/glm54_import_smoke.log
```

证据保存在绿区本地，由用户带回蓝区；不要上传完整日志。

## 6. 限制与下一步

- 当前 patch 是中间版本；GLM SFA/indexer/worker/patch 集成和 AFD A 角色运行时
  对齐尚未完成，原生 eager 或 AFD 模型验证仍 pending。
- 不加载真实 checkpoint；不要用随机模型或服务可启动结果替代原生数值基线。
- 不把旧 0.35 交付物或旧 T0 0.35 结果用于本路线。
- 后续顺序：先补回移集成和可应用 patch，再在绿区跑原生 GLM eager 基线；
  然后才做 AFD 同步 eager 的 A/F 构造、加载和最小通信。

## 7. 绿区执行结果（2026-12-26，125）

- **导入/注册预检里程碑已关闭。** 实际运行身份为 `7dcdb690` 基底 + 回移 patch
  （patch 源码 `3ba7e1cde5aacc9d4405b331be35e431495ee08b`）。下方结果行中的
  `ascend_sha=3ba7e1cd` 表示 patch 来源，不是运行基底；模型适配仍未完成。
- 结果：**PASS**，六阶段全部通过。
  - `environment`：vLLM `0.34.0`、vLLM-Ascend `7dcdb690`、torch `2.10.0+cpu`、
    torch-npu `2.10.0.post7`、`device_type=npu`；
  - `imports` / `registration` / `config_map` / `registry_classes` /
    `admission_helper`：全部 PASS；
  - 结果行：`RESULT: task=glm54-034-import-smoke afd_sha=6eaff4c155204f67ac48168ba7f8074b1a02ec8c ascend_sha=3ba7e1cde5aacc9d4405b331be35e431495ee08b stage=all status=PASS`。
- 现场：141.61.101.125（8 × Ascend950DT），容器 `glm54-t0-afd`
  （镜像 `quay.nju.edu.cn/ascend/vllm-ascend:nightly-releases-v0.34.0-a5-openeuler`），
  Python 3.12.13 / CANN 9.3.0.P257。
- 实际加载路径：vLLM `/vllm-workspace/vllm/vllm/__init__.py`、vLLM-Ascend
  `/vllm-workspace/vllm-ascend/vllm_ascend/__init__.py`、AFD
  `/home/s00988495_e2ea/green/t0-baseline-7825a29/afd-plugin/afd_plugin/__init__.py`。
- patch：SHA256 `10518127f01b4ab4cbb0e5c52cfa57ee97c5bd853d130ecbad3fc9331b80bf0c`，
  65 文件、`+18297/-60`；`git apply --check`、`git apply`、`git apply --check -R` 均 OK。
  **成功路径未回滚，patch 当前仍保持应用状态。**
- 未执行：模型构造、checkpoint 加载、服务启动、设备 kernel、Graph、精度或性能；
  该结果仅证明导入/注册层。
- 证据（125 本地）：
  `/home/s00988495_e2ea/green/glm54-034-import-smoke-20261226_1145/glm54_import_smoke.log`
  及同目录 `preflight.log`、`patch_apply.log`、`postcheck.log`。
- 下一步仍为：补齐 SFA/worker/KV 剩余集成，固定 checkpoint 架构/config/quant 摘要、
  目标拓扑和资源预算，再跑原生 GLM eager prefill/decode 基线。
