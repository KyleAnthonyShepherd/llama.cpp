# PLAN - Inkling 2 Mini on opt-llama (November 2026)

Started 2026-11-22. Worktree `I:\Kyle_Shepherd\opt-llama-inkling`, branch `inkling2-mini` from master e198af39c. Build dir `build-cuda` in the worktree (laptop flags, sm_86). The main folder, its `build-cuda` and Kyle's running server are not touched.

## 1. The model

`thinkingmachines/Inkling-2-Mini`, released 2026-11-20, Apache 2.0. Text + image in, text out.

- 26.4B total, 3.4B active per token (8 of 128 experts, no shared expert, expert FFN 1152). Hidden 2304, vocab 201,024 (200,058 used), final logit softcap 30.
- **Looped**: 24 stored layers in 4 blocks of 6. Layers 6-17 (the two middle blocks) run 3 times with the same weights, so a token passes 48 layer visits. A low-rank gate (rank 64) mixes the previous pass into each loop layer. About 5.4B effective active params per token.
- Attention: GQA 24 q / 8 kv heads, head dim 128. 20 local layers (window 1024), 4 global layers (5, 11, 17, 23). No RoPE on the main model: a learned relative-position bias (d_rel 16, extent 1024) with L2 clips, attention sinks, short convs (kernel 4) on K, V and the attention / MLP outputs, attention residuals across each block of 6.
- Vision: ViT, 23 layers, hidden 1024, patch 20, 2x2 merge, CLS token, learned pos embd + 2D RoPE.
- MTP / "DSpark" block drafter: 3 layers, shipped separately (`mtp.safetensors`).
- Chat template: `<|message_user|>` / `<|message_model|>` / `<|content_thinking|>` blocks, tool calls as `<|content_invoke_tool_json|>`, reasoning effort as a system line "Thinking effort level: N" (default 0.9 = high).
- Recommended sampling: temp 1.0, top-p 1.0, top-k 0, min-p 0. The card warns about long reasoning loops: set output token limits.

## 2. Native checkpoint vs GGUF sizes

- Native HF repo: **20.2 GB** (19.5 GB main shard + 0.64 GB MTP). The routed experts are **NVFP4** (4-bit E2M1, one FP8 E4M3 scale per 16 weights, plus a per-tensor FP32 scale: ~4.5 bits per weight) in layers 0-19 and **MXFP8** (8-bit E4M3, one E8M0 scale per 32 weights: ~8.25 bits) in layers 20-23. Everything else stays BF16: embeddings and LM head (2 x 201k x 2304), attention projections, router, convs, norms, the vision encoder.
- Unsloth GGUFs (`unsloth/Inkling-2-Mini-GGUF`): UD-IQ1_S 7.76, IQ1_M 8.02, IQ2_XXS 8.49, Q2_K_XL 9.14, IQ3_XXS 11.7, Q3_K_XL 13.6, IQ4_XS 15.7, Q4_K_M 16.6, **Q4_K_XL 17.6**, Q8_K_XL 22.9 GB. mmproj 0.64 GB (F16/BF16), DSpark drafter Q8_0 0.40 GB.
- UD-Q8_K_XL (22.9 GB) is bigger than native because it keeps the NVFP4 experts as they are and upcasts the MXFP8 experts to BF16 (unsloth: KLD 0 vs native). It is the reference the other quants are measured against.
- UD-Q4_K_XL is smaller than Q8 but not smaller than native: the 4-bit experts become ~4.5-bit k-quants (no gain over NVFP4), the MXFP8 layers go to Q8_0, and the BF16 parts (embeddings, attention) are requantized. KLD 0.0107, top-1 98.0%.
- Root GGUFs use unsloth's earlier looped tensor layout (their fork only). `Mainline_Support/` has the same bytes with upstream's `inkling2_loop` names (rename `.gguf_file` to `.gguf`). We use `Mainline_Support`.

## 3. Upstream vs unsloth fork

- **Upstream** (ggml-org) has it all since 2026-11-21: #32217 (Inkling 2 text + vision), #32294 / #32381 (chat parser, image placement), #32429 (attention mask), #32657 (gate_up scales), **#32694 (Inkling 2 Mini, `inkling2_loop`)**, **#32704 (loop slots share after the scale pass: without it, perplexity ~130 instead of 7.65)**, #32799 (tokenizer ignore_merges), #32807 (partial expert copy off for looped layers with `--n-cpu-moe`).
- **unsloth/llama.cpp** master is CI config only: its builds are an upstream tag plus a list of pinned PRs (`scripts/unsloth/pr-set.json`). The Inkling ones on top of upstream:
  - #395: also load their earlier looped layout (the root GGUFs). Not needed with `Mainline_Support` files.
  - #396: device placement by the layers that hold weights, host weight views per visit (and their scales; without it `--cpu-moe` gave KLD 2.96 on their build).
  - #385: chunk the dense relative-bias attention over query rows (memory).
  - #378 / #386: banded attention for the relative bias (CUDA kernels, quantized K/V), 4-5k lines.
  - #405 (= ggml-org#32218, open): DSpark block drafting.
  - #400, #401, #402: CUDA speedups (short rows in mul_mat_vec_f, fused row L2 clip, fused SiTU gate).
- So "unsloth runs it better" means faster kernels and the DSpark drafter, not different maths: unsloth's own numbers put mainline UD-Q8_K_XL at PPL 7.653 vs 7.651 on their build (KLD 0.0006).

## 4. What this branch does

1. Cherry-pick the upstream commits above (not a full upstream sync: upstream moved the web UI from `tools/ui` to `ui/apps/chat` since our 11-06 base, 62 files conflict).
   - Skipped #32669 (`.scale` tensors applied in `build_lora_mm`, touches all models): Inkling passes its scales by hand without it.
   - The vision part of #32217 / #32294 targets upstream's new mtmd file split (`mtmd-model.cpp`, `mtmd-subcontext.cpp`, ...). Ported by hand into our `clip.cpp` / `clip-impl.h` / `clip-model.h` (same code, `clip_` names).
2. Fork fix: **`-epf` prefetch with shared weights**. The scheduler uploads a host weight once per graph and the later splits read the same device copy. The prefetch points that copy at a slot only for its own split, so the loop's passes 2 and 3 would read an unfilled buffer. A weight whose copy a later split also reads is no longer prefetched (`ggml_backend_sched_compute_splits`).
3. Checked, no change needed: the hot store finds expert tensors by `blk.N` name, so only the 24 physical layers get slots; the tier memo is keyed by router selection, so the three visits are safe.
4. Fork fix: the router picks of the loop visits (cache slots 24-47) were recorded under their slot index, which has no hot store slots, so the hot set followed pass 1 only and the hit-rate log counted passes 2-3 as misses. `build_moe_ffn` now records them under the first layer with the same router tensor.
5. unsloth CUDA PRs taken as working-tree changes: #400 (mul_mat_vec_f packs short rows), #401 (fused row L2 clip), #402 (fused SiTU gate). The binaries before them are in `build-cuda/bin/Release-base` for A/B runs.

6. Also needed once the model loaded:
   - `graph_max_nodes`: `LLM_ARCH_INKLING2_LOOP` added next to `INKLING2` (upstream moved this to a per-model `graph_nodes_per_tensor()`; without it the graph context overflowed).
   - unsloth #396 (d96a8345a, applied by hand): device placement counts the layers that hold weights, and **the later visits of a shared host weight get views of it**. Without it the scheduler keeps one device copy per expert tensor for the whole graph, so with `-cmoe` the 12 loop layers' copies (~570 MB each) are alive at once: a 6.6 GB compute buffer at `-ub 128`. With it: 829 MiB at `-c 2048 -ub 512`. Its second commit (scales for the views) is for #32669's scale lookup, which we did not take.
   - The hot store tier looks weights up by tensor: `tier_key()` maps a whole-tensor view to its source, so the views of passes 2-3 still use the hot slots.
7. Vision ported by hand (see 4.1); `parsers.h` keeps the gemma4 workaround declaration that the first conflict resolution dropped.

## 5. Checks (2026-11-22, laptop, UD-Q4_K_XL from `Mainline_Support`)

- test-backend-ops CUDA0: FLASH_ATTN_EXT 4144/4144 (incl. upstream's per-head mask cases), MUL_MAT_ID 1251/1251, MUL_MAT 2617/2617, SSM_CONV, GET_ROWS, SOFT_MAX, SITU_FUSE 3/3, CLIP_ROWS_FUSE 18/18.
- Perplexity on `docs/*.md` (c 2048, 4 chunks): `-ehs 0 -epf 0` 3.6767, `-epf 2` 3.6767 (same, 17.2 vs 20.4 s per pass), `-ub 32` 3.6679 (ubatch noise). 8 chunks: 3.1010. Not ~130, so #32704 is in.
- Chat: reasoning split into `reasoning_content`, `reasoning_effort` kwarg works, coherent text.
- Vision: `tools/mtmd/test-1.jpeg` read correctly (NYT 1969 front page, the headline and edition lines), 238 prompt tokens, encode 166 ms.
- **Default fit is wrong for this model**: with `-ehs -1` the fit sees a 3.2 GB prompt compute buffer (2 prefetch slots of 722 MB, the largest expert tensor being a Q8_0 gate_up of layers 20-23, plus the dense relative bias) and puts no layer, or only 15, on the GPU: 5.2 t/s.
- Best laptop flags so far: `-c 16384 -ngl 99 -cmoe -ehs 16..20 -epf 1 -ub 512 -ubg 16 -fit off -t 8`:

| config | gen t/s (700 tok) |
|---|---|
| fit, `-ehs -1 -epf 2 -ubg 512` (dense on CPU) | 5.2 |
| all dense on GPU, `-ehs 2`, `-t 6` | 8.7 |
| `-ehs 8` | 10.6-11.2 |
| `-ehs 16` | 11.8-13.4 |
| `-ehs 20` | 13.3-13.9 |
| `-ehs 16`, CUDA without #400-402 | 11.4-12.5 |
| `-ehs 2`, `-t 4` / `-t 8` | 8.3-8.6 / 10.2-10.7 |

- Long prompt (~9k tokens, `-ehs 20`): 85 t/s prompt; the prompt buffer needed 2541 MiB, so all 20 hot slots were lent to it and regrown after.

## 7. Bandwidth vs Qwen3.6-35B-A3B, quants, profile (2026-11-23)

Read from the GGUFs (`toolbag` scratch scripts, unsloth Qwen3.6-35B-A3B MTP UD-Q4_K_S vs Inkling UD-Q4_K_XL):

| | Qwen3.6-35B-A3B | Inkling 2 Mini | ratio |
|---|---|---|---|
| routed expert | 3 x 2048 x 512 = 3.15M params, 1.77 MB | 3 x 2304 x 1152 = 7.96M, 4.48 MB (NVFP4), 8.46 MB (Q8_0, layers 20-23) | 2.53x params |
| MoE layer visits / token | 40 (+1 MTP) | 48 (24 + 2 x 12 loop) | 1.2x |
| bits / weight (experts) | 4.54 (Q4_K + some Q6_K) | 4.83 (NVFP4 4.5 + Q8_0 tail) | 1.06x |
| routed expert bytes / token | 0.587 GB | 1.847 GB | 3.15x |
| shared expert / token | 0.137 GB (on GPU) | none | |

Unsloth quants, routed expert bytes per token (visits counted), all from the `Mainline_Support` headers: IQ1_S 0.86 GB, IQ1_M 0.90, IQ2_XXS 0.94, Q2_K_XL 1.03, IQ3_XXS 1.30, Q3_K_XL 1.61, IQ4_XS 1.74, Q4_K_M 1.78, Q4_K_XL 1.85, Q8_K_XL 2.09. IQ4_XS / Q4_K_M / Q4_K_XL keep native NVFP4 for layers 0-19 and differ in layers 20-23 and the dense parts; IQ3_XXS and below replace NVFP4 with IQ2/IQ3/Q2_0 in many layers.

Decode profile (Nsight, `-ehs 16`, 13 t/s, ~77 ms per token): CPU expert splits ~30 ms (hot store hit rate ~55%, cold ~0.83 GB/token, ~28 GB/s; the laptop reads 36-38 GB/s with 4+ threads), GPU Q8_0 matvecs 8.8 ms (the dense weights are read 48 times per token too), hot NVFP4 experts 3.9 ms, ~5,800 small kernels ~10 ms, gaps (97 CPU/GPU hand-offs, graph launches) ~22 ms. 6,190 GPU kernels per token, 12,178 graph nodes.

- CPU NVFP4 kernel: AVX2 vec_dot is shuffle-port bound (~14 port-5 uops per 64 weights, 8.6 GB/s per thread in cache). A zmm VNNI version was slower (7.2 GB/s), a ymm VNNI variant +8%; bench in `toolbag/bench/nvfp4/nvbench.c`. A repacked 8x8 layout would cut the shuffles 2x, but `ggml_mul_mat_id_cold` (hot store tier) and mmap loading both need the plain layout. Upside is at most ~30 -> ~23 ms of the CPU half. Not done; reverted.
- Fit: `-ehs -1` without `-ubg` now sets `--ubatch-gen 32` (common_fit_apply). Before: fit sized for the 3.2 GB prompt buffer and put no dense layer on the GPU (5.2 t/s). After: 25/25 layers, 12 hot slots, 14.2 t/s with the plain `-ehs -1 -epf 2`.
- Large batches: `grow_ubatch()` steps down from `-ub` by halves when the buffers do not fit (it stayed at 32 before). 9k-token prompt with `-epf 2`: 512 fails, 256 runs, 59 t/s.
- Graph dedupe (unsloth c729a87dd): 12,178 -> 11,178 nodes, PPL identical (3.6767), but no speed gain (interleaved A/B, 4 runs each: 14.4 vs 13.9 t/s mean). Not kept.
- So the GPU half (~45 ms of ~77) is per-step cost (launches, hand-offs, matvecs re-reading the dense weights per visit), not per-token arithmetic. A speculative step of k tokens pays it once: DSpark is the biggest decode lever left. Banded attention helps prompt speed and the prompt buffer (3.2 GB at `-ub 512`, 16k ctx), not decode.
- `GGML_SPLIT_TIMES=1` (PROBE in `ggml_backend_sched_compute_splits`, temporary): syncs after each split and prints ms per graph per backend every 200 graphs.

## 6. Where the time goes, next steps

Per token the experts read 48 visits x 8 x 8.0M = 3.1B weights (Qwen3.6-35B-A3B: 40 x 8 x 3.1M = 1.0B), ~1.85 GB of NVFP4 + Q8_0 from RAM. At 8.7 t/s that is ~16 GB/s, well under DDR4, and it scales with threads, so the CPU expert matmul is compute bound:

- CPU NVFP4 `vec_dot` is AVX2 only, decodes 4 UE4M3 scales one by one per 64 weights, and has no repack. Microbench (test-backend-ops perf, CPU, 8 of 128 experts, 2304x2304, n=1): nvfp4 564 us, q4_K 296-316 us, q4_0 385 us, iq4_nl 420 us. **An AVX512-VNNI NVFP4 path (and maybe a repack) is the first target**: it keeps the native weights byte for byte.
- Prompt: the dense relative bias (n_kv x n_ubatch x 24 heads, F32) sizes the prompt buffer; unsloth #378/#386 (banded attention, CUDA kernels) replaces it. Large.
- Fit: teach the fit that the expert tensors can stay on the CPU and the prefetch slots are optional, so `-ehs -1` lands on the manual config above.
- DSpark drafter (#405 / ggml-org#32218, 0.4 GB Q8_0 file): speculative decode; with experts on the CPU a verify batch reads more distinct experts, so measure before porting.

## 8. Banded attention, the prompt gap, DSpark (2026-11-23)

Active parameters per token (from the GGUFs, embeddings excluded): Qwen3.6-35B-A3B 3.01B (routed experts 1.03B, shared expert 0.13B, attention/GDN 1.32B, LM head 0.51B). Inkling 2 Mini 2.68B counting each weight once, **4.92B counting the loop** (routed 3.06B, attention/conv 1.38B, LM head 0.46B). Both pick 8 experts per layer: Inkling from 128, Qwen from 256 plus one shared expert.

**Banded attention** (commit 164ab0c0f): `GGML_OP_FLASH_ATTN_EXT_BANDED` from unsloth (#378/#386, the Inkling 2 kernels in `fattn-banded.cu`; the Inkling 1 fused-MMA path is not ported, every banded op runs on the kernels of that file). A sequence stored as cells c0 + pos is viewed in place. Beyond unsloth: a ring (the SWA cache once a prompt passes its 4352 cells) gathers its K/V rows and mask columns in position order (`get_n_kv_pos_sorted`, `self_banded_idxs`), so the 40 SWA visits stay banded. Without that the dense fallback took ~12 s of a 25 s prompt window (get_rows of the bias 8 s, permute copies 2.3 s, dense FA 1 s). Env switches for A/B: `LLAMA_INKLING2_NO_BANDED=1`, `LLAMA_INKLING2_NO_GATHER=1`.

- test-backend-ops: 93 banded cases pass on CUDA (incl. Inkling 2 Mini shapes, F16 and Q8_0 caches), FLASH_ATTN_EXT 4146 pass.
- PPL `-c 2048`, 4 chunks: banded 3.6764, dense 3.6767. `-c 4096`, 2 chunks (SWA wraps): CPU F32 reference 2.8576, GPU banded+gather 2.8604, banded without gather 2.8547, dense 2.8503. The dense path rounds bias + mask to F16, so it is the farthest from the F32 reference.

**Prompt speed, 10.6k-token prompt, `-t 8 -c 16384 -ehs -1 -epf 2`:**

| build | `-ub 512` | `-ub 2048` |
|---|---|---|
| before (dense bias) | 59 t/s (no room for ub 512, stepped to 256, experts on CPU) | - |
| banded, SWA dense when wrapped | 150 | 224 |
| banded + gather | 159-165 | 346-353 |

`-ub 4096` does not fit 6 GB (3.1 GB compute buffer + 2 x 688 MB prefetch slots) and steps down to 2048.

**The gap to Qwen (~1000 t/s at `-ub 4096 -epf 2`):** prefill is upload-bound now. Each ubatch streams every CPU-resident expert over PCIe Gen4 x8 (~10 GB/s): Inkling 27.5 GiB per ubatch (layers 6-17 go up three times), Qwen ~15 GiB; and Inkling tops out at ub 2048 where Qwen runs 4096. Per token that is ~3.7x the bytes. Profile at ub 2048: ~2.9 s of uploads + ~2.9 s of kernels per ubatch with little overlap. Levers not done: overlap the prefetch uploads with the kernels, shrink the ub 4096 compute buffer, size the SWA cache for the large ubatch (tried: `n_swa*n_seq_max + n_ubatch_max` = 8192 cells cost hot slots and gather time, 256 t/s at ub 2048, reverted).

**DSpark** (commits f2b023608 = upstream #32016 refactor, then ggml-org#32218 at e4b1cb531: 6a6e7a907, d18f312a5 and the init commit): drafter `Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf_file` (0.50 GB). Fork fixes on top (uncommitted at the time of writing): the state input skips an unallocated tensor, the DSpark head keeps every block row (the fork's out_ids trim for plain DFlash broke it).

| `-ehs -1 -epf 2`, 500 tokens | t/s | acceptance |
|---|---|---|
| no draft, greedy code prompt | 13.7-14.7 | - |
| DSpark n_max 1 | 12.1-12.9 | 68% |
| DSpark n_max 2 | 11.5-12.3 | 56% |
| DSpark n_max 3 | 11.0-11.6 | 50% |
| DSpark n_max 3, story at temp 1.0 | 7.5 (vs 14.2) | 21% |

Why it loses here: `GGML_SPLIT_TIMES=1` per step, single token CPU 35 + GPU 31 ms; DSpark n_max 1 (2-token verify + 2 draft graphs) CPU ~74 + GPU ~56 ms. Consecutive tokens pick nearly disjoint experts (8 of 128), so the CPU expert half scales with the tokens verified, and that half dominates on this laptop. Qwen's MTP pays off because its CPU expert bytes per token are a third of Inkling's. DSpark should help where the experts live in VRAM.

**Prefetch of the looped layers (2026-11-23):** already in place - all 96 expert splits of a prompt graph are prefetched (the #396 views make every visit a separate host weight). The missing overlap was elsewhere: once per ubatch the hot-store heat reader copied the 8 selected ids of every token on its own, 2048 tokens x 48 visits = 98,304 synchronous 32-byte reads (~1.5 s, GPU and link idle; 6.3 s idle in an 18 s capture). One read per layer of the strided span: idle 0.45 s, the link ~80% busy. 10.6k-token prompt at `-b 2048 -ub 2048`: 353 -> 431 t/s (`-ub 512` stays ~160, upload bound). The same reader serves Qwen3.6-35B-A3B on master. Next for decode: `PLAN-inkling2-handoffs.md`.

## 9. Fewer CPU/GPU hand-offs in decode (2026-11-23, `PLAN-inkling2-handoffs.md`)

What changed (uncommitted at the time of writing):

1. **Merge once per layer visit** (`build_moe_ffn`, `llama_expert_tier_build_part`): with the hot store tier, the hot part (GPU slots) and the cold part (CPU experts) each run the whole expert FFN (gate_up, `.scale`, SiTU, down) and are added once, before the down `.scale` and the router weights. Exact, since each draw is non-zero in only one part and act(0) = 0. Only for SILU / SITU / GELU / RELU / RELU_SQR, no expert biases, no LoRA, no MoE cache, not the amax archs; else the per-matmul merge as before. `LLAMA_EXPERT_TIER_PER_MATMUL=1` forces the old merge for A/B.
2. **Scheduler**: a node that reads a weight on another backend no longer starts a new split when the split's backend holds a copy of that weight already. Without it the second cold matmul started its own CPU split because it reads the GPU cold mask a second time (3 splits per visit instead of 2).
3. **Fused CPU SiTU** (`ggml_cpu_try_fuse_ops`, `ggml_vec_situ_f32`): the same 10-node chain the CUDA fusion matches, one CPU node, AVX512 / AVX2. tanh = 1 - 2/(exp(2x) + 1) with odd Taylor terms below |x| = 0.25: max relative error 4e-7, mean 2e-8 (numpy check over [-10, 10] and 1e-8..1).
4. **Overlap** (`ggml_backend_sched_overlap_head`): a GPU split followed by a CPU split is launched in two parts: the nodes the CPU split's inputs need, then (after those inputs are copied) the rest, which runs beside the CPU split. Here the rest is the router weights and the whole hot chain. `GGML_SCHED_NO_OVERLAP=1` turns it off.

Decode graph: **194 -> 98 splits** (2 per visit, `GGML_SCHED_DEBUG=2`). CPU split inputs per visit: normed x, the ids, the cold mask; the GPU split gets the cold output (72 KB) and the two `.scale` host weights.

Why the plan's estimate (~0.11 ms per hand-off, 14 -> 16 t/s) did not hold: merge alone (no CPU fusion) was *slower*. `GGML_SPLIT_TIMES` per token: before CPU 38.0 + GPU 31.1 ms, merge only CPU 44.5 + GPU 31.6 (29.3 in a second run). A temporary CPU per-op probe showed the cold SiTU chain at ~56 us per visit (scalar tanhf/sigmoid ~10.7 us per op, 3 per visit), 2.7 ms per token, while the 48 saved round trips (96 splits) saved only ~1.8 ms of GPU time (~0.04 ms each). The 22 ms of "gaps" in the earlier Nsight profile is mostly the GPU waiting for the CPU matmuls, not hand-off overhead.

Speed, Inkling greedy `req_code.json`, `-t 8 -c 16384 -ehs -1 -epf 2`, interleaved (the laptop ran hotter than at the start of the day, when the same base gave 13.7-14.5):

| build | runs (t/s) | mean |
|---|---|---|
| before | 12.42, 12.95, 12.59, 12.18 | 12.54 |
| all four changes | 13.91, 12.68, 13.37, 13.22 | 13.30 (+6%) |
| overlap off | 13.08, 13.00, 13.49, 13.32 | 13.22 |
| overlap on vs off, 4 more pairs | 15.17 / 13.19, 13.10 / 13.07, 13.17 / 13.00, 12.96 / 12.80 | on wins 6 of 8 pairs, ~+1% |

Nsight (`--cuda-graph-trace=node`, 8 s): with overlap 316 ms of kernels run inside the CPU windows (~0.085 ms per visit), 0 without. The gain is smaller than that: the split launch costs a second graph launch and breaks the topk-moe fusion in the first part.

Numerics. The model's perplexity moves a lot with ulp-level changes, so PPL alone cannot show exactness here: fused vs unfused CPU SiTU (1e-7 relative) moves 512-ctx PPL by 0.0026. KLD vs stock (`-ehs 0`, `-ub 32`, 512 ctx, 4 chunks of the docs text, so the tier engages):

| path | KLD | same top |
|---|---|---|
| old per-matmul merge, all experts cold | 0.0030 | 97.8% |
| new merge, all experts cold | 0.0027 | 97.7% |
| old per-matmul merge, hot store live | 0.0030 | 98.2% |
| new merge, hot store live | 0.0030 | 97.5% |

PPL 2048 ctx, 4 chunks, `-ub 32` on the concatenated `docs/*.md`: stock 3.6925, old tier all cold 3.6925, new all cold 3.6679 (no CPU fusion) / 3.6721 (fused); hot store live (`-ehs 16`): old 3.6875, new 3.6808. Greedy text cannot be compared either: the hot store makes runs differ even with `LLAMA_EXPERT_SWAP=sync`.

Other checks: test-backend-ops CUDA0 MUL_MAT_ID 1251/1251 (one failure of the bf16 `skip=1` n=129 case in 5 suite runs, not reproduced in 3 single runs or 4 more suite runs, base and new), SITU_FUSE 3/3 (also with `GGML_CPU_DISABLE_FUSION=1`). Long prompt (`req_long.json`, `-b 2048 -ub 2048`): 426 / 399 t/s before, 423 / 405 after.

Qwen3.6-35B-A3B (unsloth UD-Q4_K_S, MTP n_max 1, `-ehs -1 -epf 2 -fitt 256 -fa on`), same builds: before 41.4, 36.9, 35.2 t/s (mean 37.8, mean draft length 1.84 / 1.79 / 1.78); after 40.3, 39.1, 41.4 (mean 40.3, length 1.86 / 1.87 / 1.86). +6.5% in t/s, ~+3% per verify step.

Knobs (plan section B, new build, 2 rounds each): `-t 8` 11.79 / 13.30, `-t 8 --poll 100` 13.14 / 13.39, `-t 6 --poll 100` 12.74 / 13.17, `-t 10 --poll 100` 12.77 / 12.72 t/s. `--poll 100` at `-t 8` is the best so far but within the noise; fewer or more threads do not help.

Not done from the handoffs plan: pinned host buffers for split inputs, device copies of the `.scale` tensors (two host-weight uploads per visit remain), a host copy of the cold mask (one more D2H copy per visit). Each is a few us per visit; the CPU expert matmuls (~30 ms per token) still dominate.

## 10. Kyle's Qwen launch flags on Inkling (2026-11-23)

Flags matched to Kyle's Qwen3.6-35B-A3B command (no MTP, mmproj, hydra, loop guard): `-c 4096 --ctx-max 262144 -fa on -ehs -1 -fitt 256 -np 1 -b 8192 -ub 4096 -ubg 512 -epf 2 --expert-heat-decay 0.995 --ctx-checkpoints 8`. Bench: `toolbag/bench/inkling2/run_matched.sh` (code x2, then the 10.6k prompt followed by the code request on one server).

Inkling keeps about the same share of its experts on the GPU as Qwen (12/128 = 9.4% vs 28/256 = 10.9%) and its dense weights are smaller (1266 vs 1961 MiB). What it lost was VRAM elsewhere: `-c 16384` and 4 auto slots (SWA cache 4352 cells = 680 MiB, global 512 MiB) and the default 1 GB fit margin.

Three fork bugs that Qwen never hits (no SWA, uniform expert types), fixed (uncommitted at the time of writing):
- **The memory was sized for the gen ubatch.** With `-ubg`, `create_memory` got `cparams.n_ubatch` (512), so the SWA cache had 1024 + 512 cells and a 4096 ubatch could not be placed. The server read that as a full context, grew n_ctx to 85k-127k until cudaMalloc failed, then fell back to ub 512: 30 t/s on the 10.6k prompt. Now `n_ubatch_max`.
- **A growable context grew the SWA cache later.** At `-c 4096` the SWA cache is capped at 4096 cells and grows to 5120 with the base. It moves in one buffer, so the growth measured a 1240 MiB peak, and `ctx_grow_need` held that back from the hot store for good (4 slots after a long prompt, 8 t/s). With `--ctx-max` the SWA cache now starts at full size (`kv_size_max` through `llama_kv_cache_iswa` and `llama_memory_hybrid_iswa`).
- **Prefetch slots were sized for the largest weight.** The Q8_0 `gate_up` of layers 20-23 (688.5 MiB) set both slots; the NVFP4 ones are 364.5. The slots now take the smallest size with at most 1 in 8 weights wider; a wider one spans neighbouring slots and gives up its overlap (`ggml_backend_sched_pf_need`). Frees 648 MiB during prompts, which is what lets `-ub 4096` fit.

Results, same build, one round each (decode swings +-1 t/s with thermals):

| flags | hot slots | code gen t/s | 10.6k prompt t/s | gen at 10.6k ctx | code after the long prompt |
|---|---|---|---|---|---|
| old: `-t 8 -c 16384 -epf 2` (ub 2048 for the long run) | 12 (9) | 12.2 / 12.9 | 399 | 9.8 | 11.4 |
| matched, `-ubg 512 -ub 4096` | 13 | 14.4 / 12.6 | 478 | 9.8 | 11.9 |
| matched, `-ubg 32 -ub 4096` | 21 | 15.8 / 14.6 | 484 | 10.7 | 13.2 |
| matched, `-ubg 32 -ub 2048` | 23 | 13.8 / 14.9 | 392 | 11.3 | 12.8 |

`-ubg 512` costs Inkling ~740 MiB of compute buffer (780 vs 43 MiB at 32) = 6-8 hot slots; Qwen needs 512 for its MTP draft batches, Inkling has no MTP. Best here: Kyle's flags with `-ubg 32`. Still open: a 50-token prompt takes ~4 s in every configuration. Likely cause, not checked: 400 picks is >= 2 per expert, so the prefetch rule uploads all 27.5 GiB of experts for the ubatch instead of running the few tokens on the CPU.

## 11. Short prompts and the tools template (2026-11-23)

**Tools broke the chat.** The Inkling templates call `tojson(sort_keys=true, separators=(",", ":"))` on the tool specs, and the jinja engine threw "tojson sort_keys=true not implemented", so every request with tools (the web UI with MCP) failed with a 500. `value_to_json` now sorts the keys at every level like Python's `json.dumps` (byte order of UTF-8 = code point order); tests in `test-jinja` (nested, and insertion order kept without the flag). A `get_weather` request now returns a proper tool call.

**Where a short prompt's time goes.** Section 10's guess (the whole-expert upload) was wrong below 128 tokens: those batches run every expert on the CPU. The server splits a prompt at its checkpoints (start of the last user message, and 4 tokens before the end), so a 43-token prompt is three batches (10 + 29 + 4), each one a CPU pass over the picked cold experts (~0.15 s floor + ~15 ms per token, warm). Three avoidable costs:
- **Cold first request** (3.6-4.5 s for 43 tokens, 1.05 s warm): the mmapped expert pages are in the file cache (PrefetchVirtualMemory) but each 4 KB page takes a soft fault on first touch, ~3.4M of them; the load-time hot store plant ran at 2.76 GiB/s for the same reason. Now `llama_expert_hotstore::prefault_host` touches the host expert pages from 8 threads before the plant: 14.7 GiB in ~1.0 s, plant 875 -> 270 ms, first request 1.8-2.1 s. Skipped when the experts exceed 90% of RAM.
- **The ubatch switch.** Any batch over `-ubg` grew the ubatch to 4096, which shrinks the hot store (to 2 slots for 4096) and refills it after. A hot store resize frees the buffer and re-uploads every kept slot from host memory, so a switch costs ~0.6 s both ways whatever its size (32 -> 64 alone took 388 ms for one evicted slot). A causal prompt batch the hot store serves now stays on the small ubatch and runs as several small ubatches through the tier (one more CPU pass each, ~0.15 s). Not for non-causal batches or all-output (verify) batches.
- **The tier limit.** The rule of `PLAN-ngram-mod-expert-cache.md` 16.2 (tier limit up to the op-offload threshold) had been lost; the server widens the tier to the threshold (128) again when `--expert-tier-max-tokens` is not given. Prompt chunks of 33-128 tokens use the hot slots.

Results, interleaved, `-ubg 32` Kyle flags (old = `--expert-tier-max-tokens 32`, the previous behaviour):

| | old | new |
|---|---|---|
| 43-token prompt, first request | 3.6-4.5 s | 1.8-2.1 s (prefault) |
| 43-token prompt, warm | 1.07-1.10 s | 1.07-1.15 s (no switch either way) |
| 50-token code prompt | 2.5 / 3.8 s | 1.9 / 1.8 s |
| 50-token prompt after the 10.6k prompt | 3.6 s | 2.4 s |
| 149-token tools prompt, warm | 4.0 s | 4.0 s (uploads, unchanged) |
| 10.6k prompt | 564 t/s | 575 t/s |

Routing the 149-token prompt through the tier instead (`--expert-tier-max-tokens 256`) is no faster warm (4.0 s) and slower cold, so 128 stays. Qwen3.6-35B-A3B with Kyle's flags (`-ubg 512`, MTP, hydra 4), 2 rounds: 44-token prompt after the long one 0.86 -> 0.75 s, cold short prompt slightly faster, long prompt (~1010 t/s), gen and draft acceptance unchanged; prefault 17.1 GiB in 1.6 s.

Still open:
- The first request decodes at ~11 t/s (18-19 warm) and its prompt is ~0.7 s slower: the hot store starts from a static plant (experts 0..S-1) until the heat has seen a prompt. Fix: persist the heat between runs and plant from it at load.
- A 129-500-token prompt chunk uploads all experts of every visit (26 GB, looped layers three times): ~3.8 s. Cheaper hot store resizes (VMM-backed store, slice-major, so a shrink unmaps the tail and keeps the rest) would make the large-ubatch switch ~0.5 s cheaper; the upload itself is PCIe-bound.
- `--mtmd-pack` is not supported for `inkling2_loop` (the server turns it off).

## 12. Profile vs Qwen3.6-35B-A3B, expert traces, MTP (2026-11-23)

Kyle's Inkling flags (`-ubg 32`, 21 hot slots), laptop. Tools in `toolbag/bench/inkling2/`: `sel_analyze.py` / `sel_policy.py` / `sel_predict.py` (replay of `LLAMA_EXPERT_SEL_DUMP` traces), `nsys_run.sh` + `nsys_kernels.py`, `req_story06.json` / `req_code06.json` (Kyle's sampling: temp 0.6, top-k 20, top-p 0.95).

**12.1 The premise.** Inkling's expert store is only 14% smaller than Qwen's (14.7 vs 17.1 GiB): fewer experts (128 vs 256) but each 2.5x bigger. So the same VRAM holds the same share (Inkling 21/128 = 16%, Qwen 35/256 = 14%) and the hit rates match (~57-60% both). Expert bytes per token: Inkling 1.85 GB (48 visits), Qwen 0.57 GB; cold bytes per token 0.74 vs 0.22 GB (3.4x). Decode sends almost nothing over PCIe (~8 MB/token: split inputs and hot store swaps): the cold experts run on the CPU from RAM. Same build, plain decode: Qwen 36.6 t/s, Inkling 15-18 t/s.

**12.2 One Inkling token** (Nsight + `GGML_SPLIT_TIMES`, ~61 ms): GPU 35.6 ms (kernels ~25 ms: dense Q8_0 matvecs 6.1, LM head 1.9, hot experts 5.1, ~6,000 small kernels ~12) then CPU cold experts 25 ms (0.74 GB at ~30 GB/s, the laptop reads 37). GPU busy 37% of the window. The `GGML_SPLIT_TIMES` probe now prints per graph kind (scheduler, nodes, splits).

**12.3 VRAM at decode** (5130 MiB free after Windows): hot store 2471, dense 1346, SWA KV 800 (5120 cells = 1024 + the 4096 ubatch; decode needs ~1056 cells = ~165 MiB), global KV 128, compute 43. The SWA cells kept for the prompt ubatch are ~635 MiB = 5 hot slots idle during decode. `-ctk q8_0 -ctv q8_0` gave only +2 slots (fit margin) and looked slower in one round: not measured enough.

**12.4 Router traces** (1197 decode tokens, story + code; Qwen trace the same way):
- Loop passes share experts: the 3 passes of a looped layer pick 12.8-14.9 distinct of 24 (pairs overlap 4.0-5.4 of 8; random 0.5). Layer 17 less (18.8).
- Consecutive tokens overlap 3.6 of 8 per visit (lag 2: 3.1, lag 64: 2.1). Two tokens touch 77% distinct picks, four 59%. Qwen: 2.9 of 8 (random 0.25), 82% / 66%. The note in section 8 ("nearly disjoint picks") was wrong.
- Top 16 experts of a layer hold 44% of its picks, top 32 65% (Qwen top 32 of 256: 51%).
- Cold picks are hard to predict before the router runs: the previous pass covers 40% of a pass's cold bytes at 48% precision. Prefetching them to L3 during the GPU phase is not worth it.

**12.5 Hot store policy replay** (`sel_policy.py`, same 2472 MiB budget; RAM = cold reads + swap uploads):

| policy | hit | cold GB/token | RAM GB/token |
|---|---|---|---|
| now: same slots per layer, decay 0.995, resync every 50 | 53.8% | 0.846 | 0.854 |
| same slots, decay 0.98, resync every 8 | 62.3% | 0.687 | 0.718 |
| pool by heat/byte, decay 0.98, resync every 8 | 69.4% | 0.607 | 0.633 |
| pool by heat/byte, decay 0.98, resync every token | 71.8% | 0.564 | 0.611 |
| pool, +628 MiB (SWA cells freed), decay 0.995, sync 50 | 66.9% | 0.654 | 0.662 |

The pool the oracle builds puts ~45 slots in each looped layer, 3-13 in the other NVFP4 layers and 1-2 in the Q8_0 layers 20-23 (visited once, 8.46 MB per expert). Uploading a cold pick at once for the later passes costs more RAM than it saves. Live (`LLAMA_EXPERT_SYNC=N` probe, `LLAMA_EXPERT_HITRATE`, 2 rounds of story06): hit 57.0% now, 60.0% with decay 0.98 + sync 8, 64.3% with that and `--expert-pool shared` (whose Q8_0 group still keeps 21 slots per layer). Decode t/s swung +-1.5 between rounds with thermals, which hides a ~5% change.

**12.6 DSpark step costs** (n_max 1, temp 0.6 story): drafter graph 12.5 ms, inject 0.3 ms, target verify of 2 tokens 96 ms (GPU 44 + CPU 53) vs 61 ms for one token. Acceptance 35% (story), 41-58% (code at 0.6), 46-70% (greedy code).
- The drafter ran its Markov chain over the whole 8-token block: 7 x a 200,058 x 256 BF16 matvec at 0.94 ms (109 GB/s), plus the LM head over 10 rows (1.85 ms). `LLAMA_DSPARK_DRAWS=N` (probe in `build_dspark_markov_head`) stops the chain after N draws: 12.5 -> 6.6 ms at N = 1. The server reads only n_max draws, so output is unchanged. To do properly: pass n_max to the draft graph.
- The verify's CPU half doubles: the cold op ran NVFP4 `vec_dot` per (row, token), so each extra token paid the shuffle-bound decode again. `ggml_vec_dot_nvfp4_q8_0_x2` (AVX2) decodes a row once for two tokens, used by `ggml_compute_forward_mul_mat_id_cold` for NVFP4 (`GGML_CPU_NO_NVFP4_X2=1` turns it off). Bit-identical (PPL 6.4561 both, `LLAMA_EXPERT_SYNC=0` for a fixed hot set), perplexity at `-ub 32` 103 -> 81 s. Verify CPU half -6 to -14% (50.3 vs 53.4-58.4 ms). It stays ~2x one token: the two tokens' cold experts are mostly different and RAM bound.
- Greedy code, both fixes, 2 rounds: plain 17.0 / 16.7 t/s, n_max 1 15.8 / 16.2 (acceptance 46% / 70%), n_max 2 12.3 / 10.8 (35% / 27%). Break-even needs acceptance ~45-50% at n_max 1: per step the drafter (6.6 ms) plus the extra verify cost (+7 ms GPU, +~25 ms CPU) has to be paid back. Qwen's MTP wins because its cold CPU half is ~7 ms and its acceptance ~86%.

**12.7 What others report** (2026-11-23): mainline DSpark (ggml-org#32218, which this branch carries) is an open draft being rewritten. Prose acceptance is low everywhere (ggml-org#32773 on a 16 GB card: French 9-18%, English 18-21%, reasoning 30-55%, code 60-81%); that PR adds adaptive pausing (`LLAMA_SPEC_ADAPT`) and q4_0 draft KV. Unsloth's docs: their older padded-vocab drafter at depth 2 gave 1.24x greedy / 1.15x temp 1 on B200 vs 1.09x / 1.03x for the mainline-format drafter we use; their #405 loads both layouts. Their newer CUDA PRs (#411 short-conv chain, #412 tanh-mul-add / router norm / add+rms_norm, #413 rel bias in vector FA, #414 depth-mix, #415 small-batch MMVF / vector FA, #416 quantize src1 once, #417 MoE vector 4 rows per block, #418 concat) target the ~12 ms/token of small kernels; unsloth reports 1.2-1.6x decode where everything is on the GPU. Not ported.

**12.8 Next, best first:**
1. Port unsloth #411-#418 (~3k lines, mostly new kernels + tests): the GPU half is per-token work that no hot store change touches.
2. Hot store: budget per layout group by visits per token (loop layers ~75%, Q8_0 tail ~8%), shared pool, decay ~0.98 and resync every ~8 tokens by default for looped models.
3. SWA cache: give the prompt-ubatch cells back to the hot store during decode (or measure q8_0 KV properly).
4. DSpark: draws cap from n_max, adaptive off-switch at low acceptance, try unsloth's older drafter (0.40 GB download + #405 loader). Expect gains on code only.

## 13. Section 12's list, done (2026-11-23, uncommitted)

Kyle's Inkling flags throughout (`-ubg 32 -ehs -1 -epf 2`, mmproj in host memory); the old binaries for A/B are `build-cuda/bin/Release-pre12` (section 12 state: x2 kernel and probes, nothing below).

**13.1 Hot store by visits** (`llama-context.cpp`, `llama-expert-hotstore.*`, `--expert-pool`, `--expert-sync`). The context counts the visits per token of each physical layer (layers whose router tensor repeats). `--expert-pool auto` (new default) pools the slots when layers repeat; each layout group gets the share of the VRAM its layers' visits have (Inkling: NVFP4 layers 0-19 = 44 of 48 visits, Q8_0 layers 20-23 = 4). The pool then hands the slots to the hottest (layer, expert) pairs as before. `--expert-sync 0` (default) re-syncs every 8 tokens when layers repeat, else every 50 as before; `-1` never re-syncs (fixed hot set for A/B). Qwen and other models without repeated layers are unchanged.

**13.2 SWA cells follow the ubatch** (`llama_memory_i::set_ubatch_cells` / `ubatch_cells_bytes`, `llama_kv_cache::compact_resize`, iswa and hybrid-iswa). The SWA cache is window + ubatch; it now has that size for the current ubatch, not the largest. At context creation (gen ubatch 32) it shrinks 5120 -> 1280 cells (800 -> 200 MiB); `set_n_ubatch` grows it before a large ubatch (its bytes count in what the hot store gives up) and shrinks it after, before the hot store refit. A shrink keeps the cells some sequence can still attend to (not SWA-masked for `seq_pos_max + 1`, the same rule `find_slot` and the state writer use), moves them to the front (one read per run of cells, one write per tensor), then resizes. 1280 is the window plus a 32-token ubatch padded to 256; below that the FA kernels' 256-cell stride would not hold. Also works in the fit's no_alloc dry run, so the fit sees the small cache and gives the hot store the room. `LLAMA_SWA_KEEP_FULL=1` keeps the old fixed size (A/B only).
- Exactness: the compaction kept 1023 cells after the 10.6k prompt (window 1024, the next token sees 1023 + itself). Each mode is deterministic run to run (greedy text identical), shrink vs full differ at token ~17 with chosen-token logprobs within ~0.02. A 977-token prompt where nothing moves (pure resize, no compaction) shows the same size of difference (max 0.10 over 40 tokens), so it comes from the attention running over 1280 instead of 5120 cells, not from the move.
- Long prompt (10.6k, `--expert-sync -1`): grow 1280 -> 5120 before the 4096 ubatch, back after; hot slots after the prompt 22 (was 17); prompt t/s unchanged (567-575).

**13.3 Drafter cap** (`llama_set_n_draws`, `cparams.n_draws`, part of graph reuse): the DSpark speculative loop sets it to n_max; the Markov chain stops there. Draft graph 12.5 -> 6.6 ms at n_max 1. Replaces the `LLAMA_DSPARK_DRAWS` probe.

**13.4 2-token NVFP4 CPU kernel**: section 12.6, kept.

**13.5 unsloth CUDA PRs**, taken as working-tree changes: #411 (short-conv chain), #412 (tanh-mul-add/sub, router weight normalization, add + rms_norm), #413 (gathered rel bias inside the vector FA, masked-KV chunk skip), #414 (depth mix), #415 (small-batch MMVF / vector FA on Turing+), #417 (MoE vector kernel 4 rows per block, Turing-Ada). Skipped: #416 (src1 quantize cache; conflicts with the fork's quantize fusions, at most ~0.4 ms/token) and #418 (only enabled on Blackwell). Fork adaptations: our `ggml_cuda_should_use_mmvf` signature, `__all_sync` for `ggml_cuda_all`, #412's add+rms_norm kernel renamed `add_rms_norm_vec_f32` (the fork has its own `add_rms_norm_f32`), the depth-mix block placed after the fork's GB10 fusions, test constructor without `q_head_padding`. test-backend-ops CUDA0: ADD_RMS_NORM_FUSE 15/15, CONV_CHAIN_FUSE 44/44, DEPTH_MIX_FUSE 115/115, FA_REL_BIAS_FUSE 91/91, ROW_NORM_DIV_FUSE 25/25, TANH_MUL_ADDSUB_FUSE 36/36, SITU_FUSE 3/3, CLIP_ROWS_FUSE 18/18, MUL_MAT 2668/2668, MUL_MAT_ID 1257/1257, FLASH_ATTN_EXT 4258/4258, FLASH_ATTN_EXT_BANDED 91/91, CONCAT 211/211, RMS_NORM 61/61.

**13.6 The older drafter**: unsloth's root `dspark-Inkling-2-Mini-Q8_0.gguf` is now the mainline file (same sha256 as ours); the old fused layout is `dspark-Inkling-2-Mini-Q8_0_Old.gguf` (0.40 GB, saved in `models/inkling2-mini/unsloth-root/`). Loading it needs unsloth #405's own loader, graph and draft loop (~650 lines on newer upstream plumbing: `embd_state_row`, `t_sampling_all`). Before porting, both drafters ran on #405's own tree (worktree `I:\Kyle_Shepherd\opt-llama-u405`, CPU build), n_max 3, 200 tokens: acceptance greedy code 46.2% / 45.2% (old / mainline), code at 0.6 43.2% / 43.2%, story at 0.6 32.5% / 32.5%; decode 3.7 vs 4.7 t/s (old path slower). Same model in an older layout: not ported. Low prose acceptance is the drafter's, not ours.

**13.7 Adaptive pause** (`--spec-draft-adapt F`, DSpark): EMA (0.15) of accepted / proposed per sequence; after 8 drafts below F, drafting pauses for 64 draft calls, then restarts with a fresh rate. From ggml-org#32773, with its reported bug fixed (the rate is taken against the proposals actually returned). Injection of target features keeps running while paused (`process()`), so the drafter is current when it restarts.

**13.8 Results**, decode t/s, 2 rounds, interleaved:

| | hot slots | story at 0.6 | code at 0.6 |
|---|---|---|---|
| old (Release-pre12) | 21 | 16.71 / 14.34 | 12.33 / 12.75 |
| new, Kyle's flags | 26 | 17.58 / 18.17 | 15.47 / 15.77 |

Attribution, one round each (+-1 t/s), with `LLAMA_EXPERT_HITRATE`:

| new build, flags | slots | hit | story | code |
|---|---|---|---|---|
| `--expert-pool layer --expert-sync 50 LLAMA_SWA_KEEP_FULL=1` (CUDA ports only) | 21 | 51.6% | 17.47 | 9.93 |
| `--expert-pool layer --expert-sync 50` (+ SWA) | 26 | 57.5% | 16.88 | 13.46 |
| defaults (+ pool, sync 8) | 26 | 68.1% | 17.50 | 15.13 |
| defaults + `--expert-heat-decay 0.98` | 26 | 71.2% | 18.01 | 17.07 |

The replay (section 12.5) predicted 69-72% for pool + decay 0.98 + fast resync; live 71.2%. Kyle's `--expert-heat-decay 0.995` is the one flag worth changing for Inkling (0.98).

DSpark on the new build, `--expert-heat-decay 0.98`, n_max 1, 2 rounds (the drafter and its KV cost 3 hot slots: 23 instead of 26):

| | code at 0.6 | greedy code | story at 0.6 |
|---|---|---|---|
| plain | 19.10 / 17.69 | 17.40 / 17.16 | 17.91 / 18.00 |
| DSpark n_max 1 | 19.87 / 19.70 (acc 72% / 67%) | 19.41 / 18.57 (75% / 69%) | 17.45 / 17.39 (48% / 50%) |
| + `--spec-draft-adapt 0.5` | 16.81 / 17.92 | 17.17 / 17.37 | 15.28 / 15.92 |

DSpark now wins on code (+7-10%) and loses ~3% on prose. The pause makes things worse: a paused token still pays the injection of target features and the 3 lost hot slots, so it is slower than plain decode, and at n_max 1 the EMA of 0/1 outcomes dips under 0.5 often even at 75% acceptance. `--spec-draft-adapt` stays off by default. n_max 2 was not retried (section 12.6: the second draft token is rarely accepted).

**13.9 Checks.** Qwen3.6-35B-A3B (Kyle's flags, MTP, hydra 4), old vs new, 2 rounds: code 43.52 / 44.36 / 41.42 / 41.77 vs 44.21 / 39.79 / 44.99 / 41.68 t/s (mean 42.8 vs 42.7), 8.8k prompt 980 / 948 vs 950 / 1018 t/s, acceptance 0.83-0.88 both: no change (it has no repeated layers, so only the CUDA ports reach it). PPL (`-c 512 --chunks 4 -ub 32 -cmoe`, docs text): stock `-ehs 0` 6.4303, `-ehs 16 --expert-pool layer --expert-sync -1` 6.4561 (the same as section 12.6), pooled 6.4332 (the known 0.003-0.025 band of this model).

**13.10 Left / not done:**
- Kyle's command: `--expert-heat-decay 0.98` instead of 0.995 for Inkling (Qwen unaffected by this note). Nothing else changes; `--expert-pool` and `--expert-sync` default to the looped-model settings.
- The unsloth #405 worktree `I:\Kyle_Shepherd\opt-llama-u405` (CPU build) and `models/inkling2-mini/unsloth-root/dspark-Inkling-2-Mini-Q8_0_Old.gguf` can go.
- The Markov head's `markov_w2` matvec (200,058 x 256 BF16) still runs at ~109 GB/s (0.94 ms per draw): a short-row MMVF config would make it ~0.35 ms.
- Persisting the heat across runs (section 11) is still open; with pool + sync 8 the first reply warms up faster but starts from a static plant.
- The per-graph-kind `GGML_SPLIT_TIMES` probe is part of the WIP probe commit, drop with it.

## 14. geocrawler on the new build (2026-11-23)

geoui's transcription request through its own client (`toolbag/tests/hydra/run35.py`, 3 example pages in the prompt, cells scored against the template example pages), Kyle's Inkling command (`toolbag/tests/hydra/srvink.sh`, port 8091) with `--expert-heat-decay 0.98`, thinking on, `--budget 1500` (the 35B's best setting, section 14 of PLAN-loop-guard.md). Data in `toolbag/tests/hydra/data/phase2/q35/ink_new_b1500`.

| page | Inkling cells | Inkling s | 35B budget1500 cells | 35B s (mean) |
|---|---|---|---|---|
| boring 01 two-line | 95.1% | 217 | 95.2% | 91 |
| boring 02 four-blow | 97.4% | 258 | 98.3% | |
| boring 03 one-blow | 98.5% | 216 | 98.5% | |
| boring 04 gINT style | SKIP (see below) | 136 | 100% | |
| lab 01 summary | 100% | 243 | 100% | 99 |
| lab 02 sieve/hydrometer | 100% | 266 | 100% | |
| lab 03 consolidation | 92.4% | 238 | 95.4% | |

- Same accuracy as the 35B on 6 of 7 pages, at ~2.4x the time per page: ~8k prompt tokens (4 page images) at 180-215 t/s (~38 s), then ~3k tokens at ~16 t/s.
- Page 04 is one of geoui's own made-up example pages ("Example Engineering Group"); geoui's system prompt says to skip example pages, and Inkling did (`"title": "SKIP: example page"`), the 35B transcribed it. A test artifact, not a miss.
- geoui's Thinking Off sends `enable_thinking: false`, which the Inkling template ignores: it reads `reasoning_effort` (`"none"` = 0.0). Even at "none" Inkling writes a full transcription in its thinking on these pages (7k chars, no reply within 3000 tokens). The server's `reasoning_budget_tokens` does work on Inkling (thinking cut at the budget, then the JSON), so geoui's Thinking budget is the knob for this model.
- Without a budget and with no loop guard, page 01 at effort "none" ran past 8.8k tokens; keep a budget (or max_tokens) for Inkling in geoui.
- Image prompts run at ~200 t/s vs ~575 t/s for text (`--mtmd-pack` is off for `inkling2_loop`): ~15% of a page. Not looked at.

## 15. --mtmd-pack and the loop guard on Inkling (2026-11-23)

**--mtmd-pack** (0dc877e16): `inkling2` / `inkling2_loop` added to the server's list (plain table rows in, causal image decode). geoui's page request (4 page images, 9610 tokens): 20.2-20.9 s packed vs 45.8-54.4 s unpacked. First 21 greedy tokens equal, chosen-token logprobs within 0.16 (batch shape). geoui page 01 at budget 1500 over 3 seeds: packed 57.6 / 94.4 / 80.6%, unpacked 95.1 / 53.5 / 78.5% (the page is noisy for Inkling at temp 0.3, packing is not the cause). Harness `toolbag/tests/hydra/pack_check.py`.

**Loop guard** (`--loop-guard reflect`, no template file needed: the stock template renders a late system message in place; the startup probe passes). Two fixes:
- e8c0538e4, the real geoui runaway: the reasoning budget forces `<|end_message|><|message_model|>`, Inkling then opened a new `<|content_thinking|>` block, the budget re-armed, and the reply thought forever in 1500-token slices (41k tokens on page 01 seed 2). The guard never saw it (slow re-reading of the page, word novelty ~0.39). Now a forced end bans a one-token start tag for the rest of the reply; a natural end still re-arms. Same seed: 284 s, 3.6k thinking chars, complete JSON. (`test-reasoning-budget` is not built on Windows shared builds.)
- 2609c017a, the reflection: Inkling's template has no generation prompt, so the reflection's grammar started right after the system turn and the model copied the instructions ("NOTE: You are not the assistant. Do not do the task yourself") into the note it then received. The probe now reads the reply opening (`<|message_model|><|content_text|>`) from the template and prefills it when the generation prompt is empty.

Rig (`toolbag/tests/loop_guard/run.py`, reflect, Kyle's Inkling flags, decay 0.98):

| task | result |
|---|---|
| liar | trip in thinking at 2176 (novelty 0.06), sensible reflection, answered at 3094 tokens, follow-up cache 3247 tokens |
| count_the, autogram | no trip, answered (7068 / 1381 tokens) |
| img_dots | no trip, thought to the 6000 cap (counting reads as progress) |
| code (healthy), 12000 cap | reflect: trip at 4011, 4516 answer chars at the cap; log only: 6 would-be trips, 1253 answer chars at the cap |
| count_chars | HTTP 400 before generation: see below |

Not fixed: Inkling uses the GPT-4o pre-tokenizer regex, which has no hand-written splitter and goes through `std::regex`; MSVC's runs out of stack on a long run of letters (count_chars' 420-letter string, also hashes or base64), and the request fails with 400 on Windows. Upstream has no splitter for it either; Kimi-K2's (`unicode_regex_split_custom_kimi_k2`) is the closest to adapt.

## 16. GPT-4o pre-tokenizer, hydra heads on Inkling (2026-11-24)

**Tokenizer** (941c5345b): `unicode_regex_split_custom_gpt4o`, a hand-written splitter for the GPT-4o regex in the form llama-vocab gives std::regex (letters and marks outside a-z / outside A-Z as "upper" / "lower", the seven alternatives in order, with the regex's backtracking results). Used by gpt-4o, llama4, kanana2, talkie and inkling2. Same token ids as the std::regex path on docs/*.md + an edge-case file (72,075 tokens: mixed case, contractions, combining marks, CJK, emoji, non-ASCII digits and spaces, CRLF, control characters) and 3000 random strings over a tricky alphabet (67,826 tokens). A 5000-letter run now tokenizes; std::regex still fails on it. `LLAMA_GPT4O_PRETOK_STL=1` keeps the old path. The loop rig's count_chars now runs: the guard tripped at 2633 tokens (re-copying the string), answer at 3152, follow-up cache reused.

**Hydra heads** (Kyle's Inkling command + `--hydra-heads 4 --loop-guard reflect`; harness `toolbag/tests/hydra`):
- `hydra_check.py` (now compares thinking + answer, and sends `reasoning_effort: "none"`): 4 heads in one request, root reused on the next call, per-head streaming, error cases all as on Qwen. Greedy heads vs separate requests: `hydra_diverge.py` shows head 0 equal for all 78 tokens, the others part at near ties (top-2 gaps 0.015 / 0.24 / 0.48) after logprob drift of 0.04-0.26, the batch-shape size seen before. Image root: same picture; hydra 26 s vs 52 s for 4 separate requests.
- `heads_bench.py`, 300 tokens per head: K=1 17.7 t/s, K=2 22.7 total (1.28x), K=4 27.4 total (1.55x, 6.8 per head). No head step left the hot store (the tier served every 4-token step).
- `pages_check.py` (geoui triage, 4 Micron CME pages; new `--extra`): Inkling thinks past the 300-token cap even at effort "none", so the replies were empty until a budget was added. With `{"reasoning_budget_tokens": 200, "max_tokens": 600}`: hydra 54.8 s for 4 pages (13.7 s/page) vs 95.3 s single (1.74x); hydra 4/4 boring numbers right, single 3/4 (p173 called not a boring log).
- With heads the SWA cache does not shrink: on the unified KV it is window x every sequence (5 x 1024 cells), already above the gen target, so the hot store loads 21 slots instead of 26. A rule that counts only the root's window plus the heads' tails would give them back.
- geoui on Inkling needs `reasoning_effort` next to `enable_thinking` and a thinking budget on its triage / transcription requests (Inkling thinks past short caps otherwise).

## 17. SWA window per running sequence, a real thinking switch (2026-11-24)

**SWA window** (dfa7df92f): a unified SWA cache was sized window x every sequence id (5 x 1024 cells with `--hydra-heads 4`). The hybrid memory now sizes it with its recurrent state cells (`llama_kv_cache_iswa::set_seq_window`, called from `seq_reserve` and at construction): 1 window at idle and for normal requests (1280 cells in decode, 4096 for a long prompt), root + heads while a hydra request runs (4096 cells here, capped by the base context), back to 1 when the server gives the heads' state cells back. A shrink that cannot drop cells still in a window keeps the larger cache. Inkling with `--hydra-heads 4` loads 26 hot slots (was 21). hydra_check / errors as before; heads still part from separate requests only at near ties (gaps 0.034 / 0.057 / 0.127, drift <= 0.09); heads_bench K=1 18.1, K=4 28.9 t/s total (was 17.7 / 27.4); triage 4 pages hydra 54.0 s vs single 102.6 s.

**Thinking off** (08384a43a). Inkling's template ignores `enable_thinking`, and even `reasoning_effort` "none" thinks (7k chars on a page). What works, in three parts:
- the reasoning budget sampler: budget 0 with a one-token start tag bans the tag from the first token (`never`); the server gives a request budget 0 when thinking is off, no budget is set, and the generation prompt has no start tag (so Qwen, whose thinking-off prompt holds `<think></think>`, is untouched);
- the Inkling parser: thinking off builds a full grammar of text and tool blocks. The ban alone left the model writing "391391391..." (more answer blocks, no end) or plain thinking text after its own header, which the lazy tool trigger took for a tool name (HTTP 500);
- `models/templates/Inkling-2-Mini.jinja`: the effort line is 0 when thinking is off (with the source's 0.9 the model wants to think and fights the ban). With thinking on the render is the source's.

Tried first and dropped: a template that ends the prompt with `<|message_model|><|content_text|>` (the reply cannot think, but it also cannot start with a tool call: Inkling then answered "I can check the weather" and stopped).

`toolbag/tests/hydra/think_off_check.py`: thinking off "391" in 5 tokens, no reasoning; on 48 tokens with reasoning; a follow-up after a thinking-off reply reuses the cache (30 cached, 10 new). Tools with thinking off: no HTTP 500, but Inkling answers in words and makes no call (3 of 3 seeds); with thinking on it calls the tool 3 of 3. The grammar allows the call; the model decides on tools in its thinking. For tool use keep thinking on, or `reasoning_effort: "none"` (a short thought).

geoui with thinking off (geoui's own request, `enable_thinking: false`, nothing else):
- triage, 4 Micron pages: 55 tokens per page, all 8 answers right (single and hydra), 11.4 s/page single, 20.9 s for 4 with heads (vs 13.7 s/page with a 200-token thinking budget);
- transcription, 7 pages: 85.6% of cells at 137 s/page, 0 thinking chars (boring 58.3 / 98.3 / 88.2 / 96.2, lab 77.9 / 93.5 / 86.6). Thinking on at budget 1500: ~97% on the 6 pages it transcribed, 225 s/page. The 35B thinking off: 94.5% at 43 s/page.

Kyle's Inkling command: add `--chat-template-file I:/Kyle_Shepherd/opt-llama-inkling/models/templates/Inkling-2-Mini.jinja` (thinking off then needs no client change: geoui's `enable_thinking: false`, `reasoning_effort: "none"` at the top level, or `--reasoning off`).

## 18. Strata review follow-ups: L3 prefetch recall, the ~10 ms, the fetch lane, a tier bug at 128 (2026-11-24, uncommitted)

Strata (niko1221/strata 0.2.21) reviewed for ideas the fork lacks; memory note `strata-review`. Two gaps: next-layer-router L3 prefetch (`STRATA_L3_PF`) and splitting a batch's cold experts between PCIe and CPU (`launch_ink_moe_hybrid` M=2..16, `STRATA_PREFILL_CPU_SHARE`). Strata's hot-tier policy replayed on `sel_ink_story.bin` loses to ours (48-54% vs 69-70% hit); decay faster than 0.98 does not lower RAM bytes.

**18.1 L3 prefetch recall** (PROBE `LLAMA_EXPERT_X_DUMP=<file>` in `llama-graph.cpp` / `llama-context.cpp`: router input + picks per visit; replay `toolbag/bench/inkling2/x_predict.py`). Predictor for visit v+1 = router of v+1's layer on visit v's router input (the CPU split has it). Router replica reproduces 100% of picks. Live hot store replayed (Inkling pool d=0.98 sync 8, 26 slots; Qwen uniform d=0.995 sync 50, 33 slots), story06 + code06, ~1200 decode tokens:

| | top-8 overlap | cold picks / visit | prefetch n cold / visit | MB / visit | precise | covers cold bytes |
|---|---|---|---|---|---|---|
| Inkling | 75.8% | 2.07 | 2 / 3 / 4 | 9.6 / 14.5 / 19.3 | 54 / 46 / 40% | 48 / 62 / 71% |
| Qwen 35B | 82.6% | 3.55 | 4 / 6 / 8 | 7.2 / 10.7 / 14.3 | 61 / 49 / 39% | 69 / 82 / 89% |

Section 12.4's predictors (previous token / previous pass) covered ~40%. The CPU idles ~35 ms per Inkling token during the GPU phase and one visit's cold set fits the 24 MB L3: worth building (prefetch thread reading the predicted experts after each cold op, stopped by the next CPU split). Not built yet.

**18.2 The ~10 ms of non-kernel GPU time** (`toolbag/bench/inkling2/nsys_gaps.py`, fresh captures `nsys_cur` node trace / `nsys_curg` graph trace, Kyle's flags + decay 0.98). Per token (~56 ms): kernels 25.6 ms, GPU idle 28.1 ms, of which host code (CPU experts etc.) 15.3, inside `cudaGraphLaunch` 5.5, `cudaMemcpyAsync` 3.8, `cudaStreamSynchronize` 3.5. The launching thread makes ~97 graph launches (63 us each without node tracing), ~340 copies (16 us each; 112 tiny pageable H2D = the two `.scale` host weights per visit, 72 D2H to pinned, 48 D2H pageable) and ~700 stream syncs per token. So the gap is per-split host overhead, not PCIe. Cheap cuts: device copies of the `.scale` tensors, pinned split inputs, fewer redundant syncs; the full fix is Strata's one-graph-per-token doorbell.

**18.3 Fetch lane** (`LLAMA_EXPERT_FETCH=N`, `llama-expert-tier.*`, `llama-expert-hotstore.cpp`, `build_moe_ffn`). For a tier batch of >= 2 tokens (`LLAMA_EXPERT_FETCH_MIN_TOKENS`) a CPU plan op (`ggml_custom`, first node of the CPU split) counts each cold expert's rows, moves the most-picked ones to the GPU while the PCIe time stays under the CPU's remaining time (CPU cost = bytes / `_CPU_GBS` 30 + rows x bytes x `_ROW_US_MB` 7.8 us/MB, link `_PCIE_GBS` 9.5), queues their uploads into N staging slots per expert tensor (type, shape, role) on the compute stream, and outputs the staging ids + the reduced cold mask. The cold part skips the fetched experts, a third GPU part computes them, the three are summed (exact: each draw is non-zero in one part). Staging is paid from the hot store budget (Inkling 16 slots = 197 MiB, Qwen 40 MiB). Needs pinned weights (`-lm none`): from mmap the uploads block the CPU split (plan op 8 ms vs 0.15 ms per visit).
- KLD vs stock (`-ehs 0 -ub 32`, 4 chunks): fetch 0.0035 / same top 98.2%, no fetch 0.0033 / 98.5%. Qwen PPL in band (3.606-3.639 vs 3.607-3.629), repeat runs identical.
- Perplexity pass time, `-lm none`, fixed hot set: Inkling 32-token batches 14.2 -> 8.0 s (1.77x; N=32 is slower, 10.2, the cost model barely uses the extra slots and the store loses 42 more); 64 tokens 13.3 -> 5.7-6.0 (full upload 22.6). Qwen 32 tokens 4.59 -> 3.25 (1.41x), 96 tokens 4.08 -> 2.42 (1.69x).
- Server, Kyle's flags + `-lm none`, 2 rounds: 104-token tool-result prompt 30 -> 45 t/s (3.5 -> 2.3 s), 50-token code prompt 37 -> 45 t/s; decode unchanged (fetch 16 18.9-19.4 t/s vs pinned 18.8-19.9; base mmap 18.6-21.7 with a cold first round). Decode itself (1 token) never uses the lane; DSpark verify / hydra steps not measured.
- 128-512-token batches looked 1.45-4x faster than the full upload, but those runs hit 18.4 and are not trusted yet.

**18.4 Tier bug at >= 128-token batches (pre-existing on this branch, master not affected).** With `--expert-tier-max-tokens 512` and no fetch, tier batches of 128+ tokens give wrong, run-to-run different PPL (Inkling 4-14 at 128, 489 at 256; Qwen chunk 2 5.5 / 8.4), 127 and below are deterministic and right. Qwen: correct at 128 with `--no-op-offload` or `LLAMA_EXPERT_TIER_PER_MATMUL=1` (merged path + op offload at its 128 threshold). Inkling: still wrong at 128 with `--no-op-offload` and with per-matmul (one run of two). Ruled out: CPU threads (`-t 1`), CPU fusion, the NVFP4 x2 kernel, CUDA fusion, CUDA graphs, sched overlap, swap mode, `-epf`, ubatch switching, hot store size. The server widened the tier to the op-offload threshold (128), so an exact 128-token chunk hit it: it now widens to threshold - 1 (`server-context.cpp`). Root cause open; fix before raising the tier limit for the fetch lane.

Next: root-cause 18.4, then let the fetch lane take 128-500-token chunks (the 3.8 s full upload); build the L3 prefetch (18.1); measure the lane on DSpark verify and hydra; promote `LLAMA_EXPERT_FETCH` to a flag if Kyle wants it (needs `-lm none` in his command).

## 19. The three follow-up agents, merged (2026-11-25)

Reports: `PLAN-l3-prefetch.md` section 6, `PLAN-host-overhead.md` sections 6-7, `PLAN-fetch-lane.md` section 6; review and next steps in `PLAN-open-threads.md` (phase 0 report in its section 7).

- **L3 prefetch: dropped.** Tiger Lake-H's L3 does not keep streamed reads (prefetched matvec only 1.1-1.3x); end to end -9 to -23%. Code kept as `toolbag/bench/l3pf/l3pf-side-thread.patch`. An L2 prefetch from SMT siblings is open (open threads, thread 3).
- **Host overhead part A: merged.** Async split copies + one event per split (the scheduler had no events without pipeline parallelism), device `.scale`, host cold masks, graph uids for overlap parts, one heat read. Syncs 706 -> ~57 per Inkling token, KLD byte-identical; Inkling decode +3%, Qwen flat. Part B (done flag, pre-queue) lost 2-11% and was not merged.
- **Fetch lane: merged.**
  - Section 18.4's "tier bug" was a missing `sync_pending = true` after the output copies; fixed here, and on branch `fix-output-sync` for master (not reproduced on master).
  - The upload worker makes mmap as good as `-lm none`, so pinning is not needed.
  - The lane starts at 16-token batches and serves up to 512 (`LLAMA_EXPERT_FETCH_TIER`).
  - Qwen: `LLAMA_EXPERT_FETCH=48` gives 1.5-1.8x on 125-512-token prompts for -3% decode.
  - Inkling stays off for chat: 592 MiB of staging costs ~13% decode. That staging tax is open-threads thread 1.
