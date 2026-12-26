# GLM-5.4 native backport: frozen community 0.34 candidate

This directory carries two **alternative full patches** against the same
vLLM-Ascend base. Do not stack them.

| Artifact | Source commit | Role |
| --- | --- | --- |
| `0001-glm54-034-import.patch` | `3ba7e1cde5aacc9d4405b331be35e431495ee08b` | Historical import/registration smoke, still applied on the last reported green environment |
| `0001-glm54-034-native.patch` | `031c27224296e48d5e0ce527558c750b8a2bf0d9` | Native eager candidate with MXFP8 allowlist, exclusion/scale mapping, and coda test fixes |

The frozen native patch is **not runtime-qualified**. G0 has established only
a very narrow native TP8/EP1/L4096 capacity possibility; G1 is not authorized
by this delivery. Full-model AFD G2/G3 on the current eight devices is paused.

## Identity

- vLLM-Ascend base: `7dcdb690caf879a17ab07382880d5773f5202e20`.
- vLLM runtime: `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` (0.34.0).
- GLM donor: `glm54-main-2026-12-05` at
  `9eb6c707d5c424593d47457dfd0add68556d8568`.
- Native patch SHA256:
  `c577afb2d526e8a717ee47d7ce9d582caa4a15a37d72a86910930bd48fe55332`.
- Historical import patch SHA256:
  `10518127f01b4ab4cbb0e5c52cfa57ee97c5bd853d130ecbad3fc9331b80bf0c`.
- Exact source tree and blue-side checks: `native-manifest.json`.

The donor/base main-line marker `c410543d` does not establish release API or
runtime compatibility. The source diff has 65 files, +18515/-60; 63 changed
Python files passed syntax parsing. It contains no C++ source delta, but
native kernels, CANN/runtime compatibility, weight loading, and numerics
still need the target environment.

## Apply, replace, and revert

Follow the [patch-only green handoff](../../../docs/handoff-glm54-0.34-native-patch.md).
It checks the exact source base and patch hashes, replaces the old patch
rather than stacking, and preserves a rollback to the old patch.

Blue validation used a separate temporary Git index, leaving source worktrees
unchanged. Applying the new patch to the base produced exactly source tree
`a839f20a28c24b60356091bd25bb157185728e5a`; reverse returned to the base.
Old reverse/new apply was also checked against the frozen historical patch.
These are patch/source checks, not target-stack imports or NPU tests.

## Scope and gates

The artifact includes the current port's layout/config/model/loop/cache/SFA,
worker integration, quantization compatibility and helper modules. Included
helper files do not enlarge this run's support scope: text only, native eager,
no Graph/DBO/MTP/HiSparse/PCP/DCP/QLI-QSFA optimization or AFD communication.

The [G0 capacity result](../../../docs/handoff-glm54-0.34-mxfp8-budget.md#g0-accepted-result-2026-12-26)
and [native scope](../../../docs/glm54-034-native-eager-scope.md) describe the
remaining health, scheduling, memory and numerical gates. G1 remains pending
after patch application; this delivery supplies no automatic model launch.
