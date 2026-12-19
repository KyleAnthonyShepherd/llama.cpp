# Upstream sync 2026-12

Branch `upstream-sync-2026-12` (worktree `I:\Kyle_Shepherd\opt-llama-sync-dec`), from master after the Bonsai 2.5 merge (84b1f2663). Tag `pre-sync-2026-12` = master before the Bonsai merge (073776db5). Merges upstream/master 055a5ff6d (2026-12-19), 1353 commits on top of the last sync's base 18ab62a8e (2026-11-06). 153 files conflicted.

## Big upstream changes met in the merge

- Web UI moved from `tools/ui` to `ui/apps/chat` ("Llama Chat", #32032).
- `tests/test-backend-ops.cpp` split into one file per op group (#35075).
- `tools/mtmd/clip.cpp` / `clip.h` removed, code moved into mtmd (#31865).
- Upstream merged its own PTQ1_0 (type 143, same block layout as PrismML's).
- Upstream merged Inkling 2, DSpark, DFlash2, LiliCorr (the fork had early ports of the PRs).
- GDN: rollback by replay instead of state snapshots (#31669); the gdn op takes pending k/v/gb and a replay count.

## Decisions

- GDN: take upstream's replay design. The fork's snapshot ring (`ggml_gated_delta_net_rows`, K snapshot slots) and PrismML's raw-gate fusion are dropped where they conflict with it; upstream now fuses the GDN prologue itself (#33868).
- PTQ1_0: one block definition (upstream's, same layout).

## Log

- CUDA: common.cuh = upstream's split; fork additions ported into common.cuh (NO_MMA macros, CC macros), common-arch.cuh (NO_MMA helpers), common-math.cuh (dp4a_us), quantize-types.cuh (PQ2_0/PTQ1_0 traits), common-context.cuh (pool stats/reserve/trim, devlaunch flags, graph key uint64), graph.cuh (devlaunch graph state).
- Weight scales: upstream replaced the per-tensor `*_s` fields with `llama_weight_scales` (map, applied inside `build_lora_mm(w, cur)`); fork callers drop their `_s` arguments.
- Inkling 2: upstream's inkling2.cpp taken whole (it has its own CUDA fusions for conv, depth mix, loop controller and the relative bias, #33060, #33726). The fork keeps `layer_weights()` for the looped layers (hot store). The banded FA op stays in ggml but inkling2 no longer calls it.
- DSpark/DFlash: upstream's files, plus the fork's draw cap (af6d05727) and PrismML's log-SNR conditioning and confidence-head check in dflash.cpp.
- qwen35: GDN raw gates dropped; MTP draft chain (`--spec-draft-chain`) kept, now with upstream's d2t trimmed vocab in the normal MTP head (chain asserts no d2t).
- delta-net-base.cpp: upstream's file.
- src/llama-arch.h/.cpp were committed with CRLF in the fork (5440d5448); re-merged LF-normalized.
- llama-memory-recurrent: fork's cells-on-demand layout (tails vector, alloc_tensors, seq_reserve) kept; upstream's replay rows (spk/spv/spgb, wider r) allocated in alloc_tensors and carried through seq_reserve (n_planes()).
- llama-graph.cpp build_moe_ffn: upstream's expert builder (MoE cache, scale map, amax) is the base; the fork's expert-tier FFN (hot / cold / fetched parts summed once) runs when every expert weight is served by the tier and its scale is per expert or absent; otherwise upstream's path, which still goes through the tier hook in build_lora_mm_id. Recurrent graph inputs: upstream's (rows mode dropped).
- Compute buffer sharing between a draft and its target (#34202) is off while the fork's adaptive ubatch, hot store or weight tier is on (they swap schedulers or move VRAM at run time).
- create_memory moved into the model classes upstream (#35070); the fork's sizing (recurrent cells = n_seq_alloc, SWA sized for n_ubatch_max, kv_size_max for --ctx-max) re-applied in llama_model::create_memory/create_memory_attn and the glm5-next, deepseek4, dflash overrides. Fork's shared host weight views for looped layers dropped: upstream's per-split host weight copies (#33256) fix the same bug.
- mmvf.cu: upstream's (templated dst, new should_use signature); unsloth's small-batch MMVF tuning (#415, rows per block, small-rows rule) dropped.
- CUDA flash attention: upstream's files (its indexed bias serves Inkling's relative bias). Re-applied the fork's no-KV-split rule for large batches (2d37de8ae, 1660 Ti OOM) and ggml_cuda_flash_attn_ext_uses_mma (vision head 72 padding). Dropped: unsloth's fattn-rel fusion (fattn-rel.cu removed), vec mask skip, small-batch FA tuning (#415).
- mmvq.cu: upstream's file + PQ2_0/PTQ1_0 dispatch, the fork's sm_86 column table and GGML_CUDA_MMVQ_MAX_COLS, the Bonsai planar PTQ1_0 path. Dropped: the in-kernel PTQ1_0 multi-column dot and rows-per-lane tweak (7fa4b8a15, the planar kernel covers up to 5 columns), PrismML GB10 mmvq tables.
- quantize.cu: upstream's (F32/BF16 templated) + planar q8_1, fused swiglu / rms quantize. mmq.cuh: upstream's + PQ2_0/PTQ1_0 tables; GB10 double-buffered y off.
- dp4a MMQ config: upstream's tiles, the fork's small-batch (J <= 16) 64x8x32 tiles kept (3d5a832a4), Q2_K upstream's (re-quant to Q8_0 layout).
- ggml-cuda.cu: rebuilt from upstream's file (fusion code now in fusion.cu, mul_mat dispatch in mm.cu) with the fork diff re-applied: NVML free VRAM + learned WDDM refusal line, VMM pool stats/reserve/trim/grow (GPU lease) on upstream's halving address reservation, device graph launch, graph key, Hopper Q1 path (mm.cu), moe weighted reduction alloc dep (fusion.cu), the fork's fusions (situ, clip rows, depth mix, conv chain, elem fuse) in fusion.cu. Dropped: PrismML's GB10 virtual-RMS producer, the fork's MUL_MAT_ID -1 handling (upstream has it), device type attribute query (upstream caches it).
- speculative.cpp: upstream's MTP device h rows (dev_rows) only run when the fork's MTP chain and merged catch-up are off (LLAMA_MTP_NO_MERGE=1); DSpark keeps the fork's full-block decode for a markov context with upstream's fit check; DFlash feature source reads upstream's dflash.target_feature_tap and the fork's key, --spec-feature-source still overrides.
- mtmd: upstream removed clip.cpp/clip.h (#31865): weights in mtmd_model, one scheduler in mtmd_backends shared by the subcontexts. The fork's mmproj memory features are re-implemented there: --mmproj-weights-host (weights loaded into the CPU buffer type, op offload runs the matmuls on the GPU), --mmproj-compute-lazy (mtmd_backends::compute_release drops the scheduler and trims the pool after warmup and after each encode), the VRAM estimate (mtmd_subcontext::estimate_vram / encode_vram_need[_max]), --mmproj-cpu-fallback (encode on a CPU-only scheduler), encode stats, mtmd_weights_to_device/to_host for a packed run (in mtmd_context), head 72 -> 80 FA padding (mtmd_graph::build_attn). Inkling 2 vision: upstream's.
- server slot selection: upstream's server_slot_sched; the fork adds is_head (hydra head slots are never picked for other tasks), the tie-break toward the slot with fewer extra tokens, and the --ctx-max grow before a prompt cache restore (update_prompt_cache; a disk restore is not grown for).
- tests/test-backend-ops.cpp: upstream split it (#35075); PQ2_0 added to the type lists and the Bonsai matmul shapes to gemm.cpp. The fork's fusion tests (depth mix, situ, clip rows, conv chain, rel-bias FA, banded FA, top_k rows, internal saxpy) were not carried over.
- Web UI: the fork's changes ported to ui/apps/chat. Upstream's agentic loop is now a harness library (ui/lib/harness): the loop guard note rides its event queue as a pass-through event, the agentic store splits the reply there, and prepareTurn rebuilds the history so the next tool turn's request matches the server's cache. A hat's tools run the agentic loop even with agent mode off. Imports moved from `$lib/...` to `#lib/....ts`. Fork Hat/Hydra chips sit in the row under the chat form; the prefill boxes keep the form out of its new single-row layout.
- UI build: upstream's lock file is written by npm 11 (Node 24). With Node 22's npm 10, `npm ci` refuses it; `npm_config_legacy_peer_deps=true` installs it as locked. UI fallback pin moved b12174 -> b13523.
- After the merge built: the fork's 4-row ternary CPU matmul was re-attached to upstream's chunk loop with upstream's `char *` dst column while it still indexed floats: every PQ2_0 / PTQ1_0 CPU matmul was wrong (found by test-backend-ops, CUDA vs CPU). Fixed; MUL_MAT 3144/3144.
- Scheduler: the fork's rule "no new split for a weight this backend already holds a copy of" dropped: it kept looped layers' host weights in one split, against upstream's per-split copies (#33256, test-backend-sched). Looped models (Inkling) upload those weights once per pass again during op offload; not measured.
- Removed dead fork code that used upstream-removed APIs: GDN state rows (build_rs_cache_view, build_rs_write_rows, s_write_rows), raw GDN gates, cparams.warmup check, fork banded copy of the iswa_rel inputs.
- test-llama-context `grow`: moshi (new upstream arch, one sliding window over the whole cache) never fills its cache, so it does not grow: skipped for that shape.

## Checks run (2026-12-19, laptop)

- Full build of every target (MSVC, CUDA sm_86). Web UI built from source (svelte-check: app sources clean).
- ctest -L main: all pass on the CPU. On CUDA, test-llama-context still fails: see open items.
- test-backend-ops CUDA0 vs CPU: MUL_MAT 3144/3144, MUL_MAT_ID, FLASH_ATTN_EXT, GATED_DELTA_NET, SSM_CONV, GET_ROWS, CPY, SET_ROWS, RMS_NORM, TOP_K, CONCAT all pass. Not run: the other ops.
- llama-server: stories15M on CUDA (completion, UI served, prefill boxes and hydra chip shown). Gemma 4 26B-A4B with Kyle's line (-ehs -1, -epf 2, -ubg 256, fetch auto, MTP n2 + trimmed vocab): code 72.7 t/s (draft acceptance 0.87), 9.8K prompt 1492 t/s prefill, cache grew to 9984, text coherent.

## Open items

- CUDA only, test-llama-context: `grow` logits differ from the full-size cache by 0.007-0.08 on mpt, olmo, olmo2, olmoe, paddleocr (CPU: exact), and minimax-01 / qwen4exp reallocate a same-size graph after the growth (abort under GGML_SCHED_DEBUG_REALLOC=1). The Gemma run shows 7 same-size reallocs over a 10K prompt too. Not known whether this predates the merge (the old test binary cannot read the new test models).
- Not checked: the Qwen 35B / Qwen4 / Inkling / Bonsai lines on real models, hydra, loop guard, images with the mmproj flags, the home server (sm_75, NO_MMA), the WSL fatal-warnings build.
- gguf-py/gguf/constants.py: committed with CRLF in the fork, so the whole file conflicted and was staged with markers by mistake; found before the commit and re-merged LF-normalized. LlamaFileType PQ2_0/PTQ1_0 now match llama.h (141/143; the fork's Python had 128/129).
