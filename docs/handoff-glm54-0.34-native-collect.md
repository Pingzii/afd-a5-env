# 蓝绿交接：GLM-5.4 原生 eager 只读采集（社区 0.34）

> 本交接所在私仓分支：`Pingzii/afd-a5-env` 分支 `glm54-034-native-collect`。
>
> 被测源码：
> - AFD：`Pingzii/afd-plugin:feat/glm54-stage1` @
>   `6eaff4c155204f67ac48168ba7f8074b1a02ec8c`
> - vLLM-Ascend 运行身份：**`7dcdb690` 基底 + 回移 patch**
>   （patch 源码 `3ba7e1cde5aacc9d4405b331be35e431495ee08b`，
>   SHA256 `10518127f01b4ab4cbb0e5c52cfa57ee97c5bd853d130ecbad3fc9331b80bf0c`）
> - vLLM：`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`
> - GLM 供体：`glm54-main-2026-12-05` @ `9eb6c707d5c424593d47457dfd0add68556d8568`
>
> 本轮只做**现场只读采集与资源确认**。不构造/加载模型，不启动服务，不运行设备 kernel，
> 不修改 vLLM、vLLM-Ascend、AFD 或容器环境，不应用或撤销 patch，不 push/upload。

## 1. 目的

导入/注册预检已于 2026-12-26 通过并关闭；原生 GLM eager 还缺真实现场事实。本轮先确认：

1. 真实 checkpoint 的绝对路径；
2. 本轮可使用的 NPU 列表与资源约束；
3. checkpoint 的架构、层数、维度、量化和文件信息（只读导出）；
4. 实际设备/容器和当前源码加载身份。

拿到这些信息后，蓝区才能冻结原生 eager 的拓扑、KV/内存预算和下一份运行交接；
不要在本轮直接假设或填写这些参数。

## 2. 绿区先确认：最少现场输入

请先向用户/调度侧确认并回报，不要猜测：

```text
MODEL_PATH=<真实 checkpoint 绝对路径>
NPU_ASSIGNED=<本轮允许使用的物理卡编号列表；例如 0,1 或全部 0-7>
NPU_EXCLUSIVE=<yes/no/unknown>
RESOURCE_CONSTRAINT=<独占/共享、可用 HBM/进程内存上限、其他调度限制>
```

如果 `MODEL_PATH`、卡列表或资源约束有任何一项无法确认：停止并回报 `BLOCKED`，
不要把 `/mnt/weight/...`、上一轮路径或“8 卡机器”推断为本轮可用资源。

## 3. 只读采集步骤

使用独立目录 `<run_dir>` 保存输出，不覆盖既有结果。以下命令均只读：

### 3.1 环境与源码身份

```bash
hostname
date -Is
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

记录：

- 容器名/镜像、Python、CANN、torch、torch-npu、设备类型；
- vLLM、vLLM-Ascend、AFD 的实际加载路径和 git HEAD；
- vllm-ascend 的 `git status --short`（当前应保留回移 patch 的未提交内容）；
- 不要 checkout/切分支/改 `VLLM_PLUGINS`，本轮不启动 vLLM 进程。

### 3.2 NPU 列表与资源

```bash
npu-smi info 2>&1 | tee <run_dir>/npu-smi.txt
ls -l /dev/davinci* 2>&1 | tee <run_dir>/devices.txt
```

记录实际可用卡编号、单卡/整体 HBM、当前占用，以及用户确认的 NPU 分配列表和资源约束。
机器总共有 8 卡不等于本轮可使用 8 卡；以调度/独占确认为准。

### 3.3 checkpoint 元数据

只读检查 `MODEL_PATH`：

```bash
ls -lah "$MODEL_PATH" | tee <run_dir>/checkpoint_ls.txt
find "$MODEL_PATH" -maxdepth 1 -type f -printf '%f\t%s\n' | sort > <run_dir>/checkpoint_manifest.tsv
```

读取但不修改 `config.json`、量化描述和模型文件；不要加载权重：

```bash
python - <<'PY' "$MODEL_PATH"
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
for name in ("config.json", "quant_model_description.json"):
    path = root / name
    if path.exists():
        print(f"=== {name} ===")
        print(json.dumps(json.loads(path.read_text()), ensure_ascii=False, indent=2))
    else:
        print(f"=== {name}: MISSING ===")
PY
```

只读导出并保存：

- 架构入口 `architectures`、`model_type`、`text_config`/视觉字段是否存在；
- 物理层/展开层/loop prelude/layers/coda/cycles/window；
- hidden/rank/head/indexer/rope 配置；
- `quantization_config`、scale 文件/格式、是否有 `quant_model_description.json`；
- `num_nextn_predict_layers`/MTP 字段是否存在（记录即可，MTP 仍排除）；
- checkpoint 文件名、大小、是否分片、是否有视觉塔权重。

不要补写缺失字段，不要因测试里的 78/106 层或 FP8 样例值而回填。

### 3.4 可用插件 entry points（只读）

本轮不需要启动 vLLM；只记录声明，便于后续原生基线用 `VLLM_PLUGINS` 隔离 AFD：

```bash
python - <<'PY' > <run_dir>/vllm_plugin_entry_points.txt
from importlib.metadata import entry_points
for group in ("vllm.platform_plugins", "vllm.general_plugins"):
    print(f"=== {group} ===")
    for ep in entry_points(group=group):
        print(f"{ep.name} = {ep.value}")
PY
```

当前预期可看到 Ascend 的 `ascend`、`ascend_kv_connector`、`ascend_model_loader`、
`ascend_service_profiling`、`ascend_model`，以及 AFD 的 `afd`；以现场实际值为准。
本步骤只读记录，不改配置、不加载插件。

## 4. 回报格式

```text
COLLECT_RESULT: status=<PASS|BLOCKED|FAIL>
MODEL_PATH=<绝对路径或 BLOCKED>
NPU_ASSIGNED=<卡列表或 BLOCKED>
RESOURCE_CONSTRAINT=<一句话>
ENV: host=<name> container=<name> image=<name> python=<ver> torch=<ver> torch_npu=<ver> cann=<ver>
SOURCES: vllm=<path>/<sha> vllm_ascend=<path>/<head> afd=<path>/<head>
CHECKPOINT: arch=<...> model_type=<...> physical_layers=<...> logical_slots=<...> quant=<...>
EVIDENCE: <run_dir>/
```

同时保存：

- `checkpoint_ls.txt`、`checkpoint_manifest.tsv`；
- `config.json`/量化文件导出（只读采集副本或摘要）；
- `npu-smi.txt`、`devices.txt`、`vllm_plugin_entry_points.txt`；
- 简短的环境/加载路径记录；不要把完整大日志上传到私仓。

## 5. 本轮明确不做

- 不构造 `Glm54ForCausalLM`/`Glm54ForConditionalGeneration`；
- 不加载权重、不创建 vLLM engine、不启动服务；
- 不跑 NPU/CANN kernel、不跑 prefill/decode、不跑 Graph；
- 不修改源码、patch、插件或 `VLLM_PLUGINS` 环境；
- 不切换到 `7825a29`，不应用/撤销已应用 patch；
- 不执行 HiSparse、DCP/PCP、MTP、DBO/ubatching、QLI/QSFA 或 AFD 通信。

拿到本交接的只读结果后，蓝区再确定原生 eager 的架构入口、拓扑、KV/内存预算和运行交接。
