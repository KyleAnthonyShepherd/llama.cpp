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
