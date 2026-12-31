# Syncing this fork with upstream

Read this before merging upstream `master` into the fork, and before adding fork code to a file upstream owns. The last sync's full log is `PLAN-upstream-sync-2026-12.md`.

## Where the merge work comes from

Measured on the December 2026 sync (base `18ab62a8e`, 6 weeks, 1353 upstream commits):

- The fork changed 589 files. The 365 files only the fork touched (86K lines: new kernels, `server-loop-guard.cpp`, `llama-weight-tier.cpp`, `fattn-banded.cu`, the PLAN files...) merged with no work at all.
- All the work was in the 224 files both sides changed (52K fork lines). The worst, fork lines / upstream lines:

| file | fork | upstream | why it hurt |
|---|---|---|---|
| `tools/server/server-context.cpp` | 4567 | 1490 | hydra, loop guard, ctx growth, adaptive draft inlined in upstream's main loop |
| `src/llama-context.cpp` | 1946 | 1146 | hot store, adaptive ubatch, ctx growth inlined |
| `common/speculative.cpp` | 1513 | 1051 | MTP chain, catch-up merge, DSpark tweaks inlined |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | 1400 | 3787 | upstream split the file; fork edits had to be re-found |
| `src/llama-graph.cpp` | 960 | 1363 | tier FFN inside build_moe_ffn |
| `ggml/src/ggml-backend.cpp` | 955 | 496 | scheduler changes inside upstream's split/copy code |
| `src/models/dflash.cpp`, `dspark.cpp`, `inkling2.cpp`, `lilicorr.cpp`, `dflash2.cpp` | ~4000 | ~3900 | early ports of upstream PRs, then upstream merged its own final version |
| `tests/test-backend-ops.cpp` | 1359 | 14191 | fork tests in a file upstream then split up |
| `gguf-py/gguf/constants.py`, `src/llama-arch.*` | whole file | | committed with CRLF: every line conflicted |

After that sync the fork's larger blocks moved into `.inc` files (rule 1): the fork lines in the 8 hottest upstream files went from 10,675 to 4,105 (`server-context.cpp` 4,357 -> 1,374, `llama-context.cpp` 2,103 -> 703, `llama-kv-cache.cpp` 952 -> 146).

Three causes, in order of cost: fork code written inline in upstream's busiest files; early ports of upstream PRs; upstream refactors (file splits and moves) landing on top of the first two.

## Rules for new fork work

1. **New code goes in a fork-owned file; the upstream file gets a hook.** A one-line call into `server-hydra.cpp` conflicts at most on that line; 300 lines inside `update_slots()` conflict every time upstream touches the loop. This also applies to growing an existing inline feature: move it out when you touch it.

   Where the code needs types that only exist inside the upstream `.cpp` (`server_slot` and `server_context_impl` live in `server-context.cpp`), use the in-place include: the fork's block lives in `<file>-<feature>.inc` next to it, and the upstream file keeps one line, `#include "<file>-<feature>.inc" // fork: <what>`, exactly where the code was (at file scope, inside a struct body, or among statements). It changes nothing for the compiler. Since 2026-12-20 these hold the fork's larger blocks: `tools/server/server-context-*.inc` (loop guard, control and GPU lease, hydra, slot state and RAM store, ctx growth, mtmd pack, adaptive drafting), `src/llama-context-*.inc`, `src/llama-kv-cache-*.inc`, `src/llama-graph-draft.inc`, `src/llama-memory-hybrid-idx-table.inc`, `src/llama-kv-cache-slots.inc` (in part like PR 35869), `ggml/src/ggml-backend-sched-prefetch.inc`, `ggml/src/ggml-cuda/ggml-cuda-{nvml,devlaunch}.inc`, `ggml/src/ggml-cpu/ops-fa-gqa-decode.inc`, `common/arg-fork-*.inc`. In a merge, an upstream change never lands in a `.inc`; but upstream code the fork refactored stays in the upstream file on purpose (`handle_results`, `graph_reserve_impl`), so its upstream changes stay visible. What is still inline is the fork's short edits inside upstream functions: keep those short.
2. **Mark every edit in an upstream file with a `// fork:` comment** on or next to the changed line, so the next merger can find all hook sites with one grep and knows which side a line belongs to.
3. **Ports of upstream PRs**: the commit subject ends with the PR number, `(#NNNNN)` (already the habit). Keep the port as close to the PR as possible. Fork changes on top go in separate commits titled `fork: ... on top of #NNNNN`, so they can be re-applied to upstream's final version instead of being merged against it.
4. **Fork tests** go in fork-owned files where the test layout allows it; otherwise in one block at the end of the upstream file, under a `// fork tests` comment. Note: the fork's fusion tests (depth mix, situ, clip rows, conv chain, rel-bias and banded FA, top-k rows, internal saxpy) were dropped in the December sync and are not back yet.
5. **LF line endings only.** Windows tools (PowerShell `Set-Content`, some editors) write CRLF, and `core.autocrlf` is off here. A local rule that touches no upstream file: put `* text=auto eol=lf` in `.git/info/attributes`, which every worktree of this clone shares.
6. **Sync more often.** Upstream refactors stack, so the cost grows faster than the gap: every 2-3 weeks is much cheaper than every 6.

## Procedure

1. Worktree from `master`, tag the old master (`pre-sync-YYYY-MM`), `git merge upstream/master --no-ff --no-commit`, and start `PLAN-upstream-sync-YYYY-MM.md` with every decision.
2. Before resolving anything: list the fork's ports of upstream PRs (`git log --no-merges --format=%s <base>..master | grep '(#[0-9]*)'`) and check which ones upstream merged (`git log upstream/master --oneline --grep='#NNNNN'`). For those, take upstream's file, then re-apply only the `fork:` commits on top.
3. A file that conflicts as a whole is a line-ending problem: re-merge it with `git merge-file` on LF copies of base, ours and theirs.
4. A file upstream deleted or moved (`clip.cpp`, `tools/ui`, `test-backend-ops.cpp` in Dec 2026) shows as modify/delete: port the fork's diff (`git diff <base> pre-sync -- old/path`) into the new location by hand.
5. Before committing, scan every staged file for markers; `git diff --name-only --diff-filter=U` misses files that were staged with markers:
   `git diff --cached --name-only | while read f; do [ -f "$f" ] && grep -l -m1 '^<<<<<<< ' "$f"; done`
6. After code re-attached to an upstream function, read the whole function: it inherits upstream's types and variables (Dec 2026: a `char *` dst indexed as floats broke every ternary CPU matmul).
7. Checks, in this order:
   - build every target, not just `llama-server`
   - `test-backend-ops test -b CUDA0 -o MUL_MAT` (and MUL_MAT_ID, FLASH_ATTN_EXT, GATED_DELTA_NET, ...): it compares CUDA against the CPU, so it catches CPU path bugs too. `GGML_CUDA_FORCE_CUBLAS` / `FORCE_MMQ` are compile-time options, not env vars.
   - `ctest -L main` (on the CPU and on CUDA), then the WSL build with `-DLLAMA_FATAL_WARNINGS=ON` (see the fork CI notes)
   - every flag the README names still exists in `common/arg.cpp`
   - a real model with Kyle's launch line (the hot store, MTP and growth paths only run there)
8. Web UI: build from source (`-DLLAMA_BUILD_UI=ON -DLLAMA_USE_PREBUILT_UI=OFF`, Node on `PATH`; with Node 22 also `npm_config_legacy_peer_deps=true`), run `svelte-check` in the staged copy under the build folder, and move the fallback release pin in `scripts/ui-assets.cmake` to the release of this sync.
9. Update the README's fork section: the upstream commit and release at its top, and take out what upstream does itself by now.
