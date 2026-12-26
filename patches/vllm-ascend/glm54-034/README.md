# GLM-5.4 native Ascend support backport (community 0.34 baseline)

Target: `vllm-ascend` at `7dcdb690caf879a17ab07382880d5773f5202e20`
(vLLM runtime base `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`).

This is an **intermediate** native GLM backport for module import/registration
smoke. It is not yet a complete GLM-5.4 runtime port and is not evidence for
native eager numerics.

## Sources

- vLLM-Ascend base: `7dcdb690caf879a17ab07382880d5773f5202e20`
- GLM donor snapshot: tag `glm54-main-2026-12-05` @
  `9eb6c707d5c424593d47457dfd0add68556d8568`
- Initial GLM support commit: `471d573efc3b50fc2a868b8c4eb55ab7bcf6b922`
  (parent `9915d8acf49d7e9ca995391203f7a8b4c456269d`)
- Patch source branch: local `glm54-034-port` @
  `84b503d16e4d8fc10961a40f50ba0c5311dd4c7b`
- AFD source: `Pingzii/afd-plugin:feat/glm54-stage1` @
  `5a289c2db5369151417c9a61cf5772a381aa47b9`

The donor tag's `.github/vllm-main-verified.commit` is `c410543d`, matching
7dcdb690. That is a main-line marker, not proof of API compatibility with the
vLLM 0.34 release `62d4bc3c`; target smoke must verify on the actual stack.

## Apply

From the actual vllm-ascend checkout that Python imports:

```bash
git status --short
git rev-parse HEAD
# must be 7dcdb690caf879a17ab07382880d5773f5202e20
git apply --check /path/to/0001-glm54-034-import.patch
git apply /path/to/0001-glm54-034-import.patch
```

The patch is Python/README-only; no C++ rebuild is part of this step.
Confirm `python -c "import vllm_ascend; print(vllm_ascend.__file__)"` points
into the patched checkout.

## Revert

```bash
git apply -R /path/to/0001-glm54-034-import.patch
git status --short
```

## Scope

- Included: GLM layout/config/model/loop/cache/attention, helper modules,
  model/config registration, and 0.34-specific indexer/KV-cache adaptations.
- Not included yet: complete SFA/worker/patch integration, native eager
  baseline, AFD model construction, checkpoint load, or NPU execution.
- Do not run this patch on the old 0.35 target stack or mix it with the old
  `glm54-stage1-smoke-handoff` instructions.
