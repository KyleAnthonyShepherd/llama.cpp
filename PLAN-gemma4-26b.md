# Gemma 4 26B-A4B on the laptop

Goal: run `unsloth/gemma-4-26B-A4B-it-qat-GGUF` (UD-Q4_K_XL) fast on the RTX 3060 Laptop 6 GB, using the fork's Qwen 3.6 35B / Inkling / LFM3 / Bonsai work.

Worktree `I:\Kyle_Shepherd\opt-llama-gemma4`, branch `gemma4` from master f83eff3a8. Build `build-cuda` (sm_86, same CPU flags as the main build, fork UI with Node 22). Scripts and logs: `I:\Kyle_Shepherd\toolbag\tests\gemma4` (every run under `with_gpu_lock.sh`, port 8096).

## 1. Model facts

Files in `I:\Kyle_Shepherd\models\gemma4-26b\`:

- `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` (13.27 GiB). The QAT "UD-Q4_K_XL" is almost all Q4_0 (QAT was trained for Q4_0): fused `ffn_gate_up_exps` 8168 MiB + `ffn_down_exps` 4084 MiB, tied `token_embd` Q4_0 396 MiB, dense ~1.3 GiB.
- `mtp-gemma-4-26B-A4B-it-qat-Q8_0.gguf` (440 MiB): `gemma4-assistant` drafter, 4 layers of width 1024, shares the target KV cache (no KV of its own), Q8_0 LM head 1024 x 262144.

Architecture: 30 layers, n_embd 2816, 128 experts top-8 (n_ff_exp 704) plus a dense GELU MLP (n_ff 2112) in every layer, 25 SWA layers (window 1024, head 256, 8 KV heads) and 5 global layers (head 512, 2 KV heads, K = V input), vocab 262144, final logit softcap 30. One expert = 3.35 MB, experts per token 8 x 30 = 240 = ~0.8 GB.

## 2. What carried over without changes

Master already has Gemma 4 and the assistant drafter from the upstream sync. The generic fork machinery engages on it:

- expert hot store / tier (GELU is in the fused tier list, per-expert `ffn_down_exps.scale` is applied after the hot + cold sum), `-epf`, `-ubg`, fetch lane (`--expert-fetch auto`), host-overhead part A, device launcher.
- CUDA FA has head size 512; Q4_0 MMVQ is in the sm_86 table.
- Not applicable: Bonsai ternary / prism Hadamard (arch whitelist, no ternary weights), Inkling banded relative-bias attention (Gemma SWA is a plain window), LFM3 short conv, DSpark (no Gemma drafter in that format).

## 3. Fork bugs found and fixed (uncommitted on `gemma4`)

1. `-md <gemma4 assistant>` aborted at load (`llm_graph_input_embd_h::set_input`: no state embedding). The type inference only knows drafts with `nextn.eh_proj`; the assistant has none, so it ran as a plain draft model. Fix: `common_speculative_types_from_gguf` returns draft-mtp for arch `gemma4-assistant` (upstream has the same gap; workaround there is `--spec-type draft-mtp`).
2. With the drafter, a prompt longer than the starting `-c` failed ("exceeds the available context size"): `--ctx-max` growth resizes the draft context in lockstep, and `llama_kv_cache::resize()` refused a cache that shares the target's cells. Worse, the shared cache holds copies of the target's layer structs, so any target relayout (ctx growth, `-ubg` SWA follow, spill) left the draft reading freed K/V. Fix: a cache whose layers are all shared re-links them from the source before every batch and on resize (it follows the source size), and attention masks built by `build_attn_inp_attn_mask` carry `llama_kv_cache::get_layout_id()` so a graph built on old K/V views is not reused.
3. Cherry-picked upstream #32232 (Gemma 4 tool call before the thought channel closes).

## 4. Measurements (laptop, 2026-11-27)

Requests (toolbag/tests/gemma4): req_code (greedy, 500 tok), req_story (temp 1, ~600 tok), req_long (9.8k-token prompt). Thinking off (`enable_thinking: false`).

Baseline with Kyle's Qwen flags (`-c 4096 --ctx-max 262144 -fa on -ehs -1 -fitt 256 -b 8192 -ub 4096 -ubg 512 -epf 2 --expert-heat-decay 0.995 --expert-fetch auto`), no MTP: code 49-52 t/s, story 43, long prompt 1540 t/s prefill, 30 t/s gen after it. 28 hot slots (2680 MiB, ~22% of the experts).

MTP drafter (n_max 1/2/3): code 66 / 71 / 71, story 45.6 / 44.6 / 38.4.

ABBA A/B on top of MTP n_max 2 (per-process, means of 4 code / 2 story runs; the laptop drifts, so only the pairs count):

| change | code | story | keep |
|---|---|---|---|
| GGML_SCHED_DEVLAUNCH=1 | +2.8% | +4.7% | yes |
| --spec-draft-vocab-dynamic 16384 | +3.8% | +5.3% | yes |
| -ctk q8_0 -ctv q8_0 | -5.0% | -3.1% | no |
| --expert-heat-decay 0.98 --expert-sync 8 | -4.4% | +17% | see below |
| -ubg 32 (32 hot slots instead of 28) | +4.9% | +7.7% | yes |
| -bs (backend sampling) | +5.1% | +13% | yes |

New base = all "yes" rows: code ~77 t/s, story ~46-50 t/s.

On the new base: decay 0.98 vs 0.995 code -6% / story +9%; n_max 2 vs 1 code +8% / story -8%; n_max 3 vs 2 code flat / story -6%.

Long-context decode (30 t/s after the 9.8k prompt vs ~50): not attention (FA 1.9 vs 0.7 ms per token in nsys) and not a broken store. The summary routes to other experts than the code the store was planted on: hit rate 75% -> 51%, cold experts per token 61 -> 118 (`LLAMA_EXPERT_HITRATE=1`). Decay 0.98 lifts it to 61%, + `--expert-sync 8` to 67%.

More A/B on the new base: `--spec-adaptive-width` flat at n_max 2, at n_max 3 code +3% / story -11% (no). Decay 0.99 vs 0.995: code -1.6%, story +9.6% (take 0.99: real chats change topic, the repeated code request flatters slow decay).

Medium prompts and `-ubg` (243-token prompt, MTP base):

| -ubg | hot slots | code t/s | 243-tok prompt |
|---|---|---|---|
| 512 | 28 | 63-68 | 226 t/s |
| 256 | 29 | 66-74 | 240-277 t/s |
| 128 | 29 | ~75 | ~87 t/s |
| 32 | 32 | 67-77 | 86-113 t/s |

A batch above max(-ubg, 127) grows to -ub 4096, and that switch re-plants the hot store both ways (~1.2 s per turn). With -ubg 256 the SWA cache still pads to 1280 cells (window 1024 + ubatch), so it costs only 3 slots against -ubg 32 and tool results / short pastes up to 256 tokens never switch. `--checkpoint-min-step` 128 vs 512 makes no difference there.

Final line (laptop), `toolbag/tests/gemma4/run_final.sh` with -ubg 256:

```
GGML_SCHED_DEVLAUNCH=1 llama-server -m gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf \
  -md mtp-gemma-4-26B-A4B-it-qat-Q8_0.gguf --spec-draft-n-max 2 --spec-draft-vocab-dynamic 16384 \
  -c 4096 --ctx-max 262144 --flash-attn on -ehs -1 -fitt 256 -np 1 --jinja --ctx-checkpoints 8 --checkpoint-min-step 128 \
  -b 8192 -ub 4096 -ubg 256 -epf 2 --expert-heat-decay 0.99 --expert-fetch auto -bs \
  --slot-ram-limit 32000 -n -1 --reasoning-format deepseek
```

Result vs Kyle's Qwen flags on Gemma without MTP: code 49-52 -> 66-77 t/s, story 43 -> 48-56 t/s, after a 9.8k prompt 30 -> 39 t/s, 9.8k prefill ~1450 t/s, 243-token prompt ~250 t/s. Thinking on (code, 1200 tok) 63 t/s at 79% draft acceptance. Tool calls parse with thinking on and off. Greedy MTP text = plain text up to char 1783 of 1838 (batch-shape ulp drift, as on Qwen).

## 5. Open items

1. Long-context and topic-change decode is bound by cold experts (118 per token at 51% hit). Ideas: re-plant the hot store from the prompt's own routing after a long prefill (the 9.8k prompt routes like the reply), and a VMM hot store so a ubatch switch does not re-upload every slot (also an Inkling item).
2. Shutdown `abort()` (std::terminate from a llama.dll static destructor at exit) on every server stop, also Qwen and Inkling on master: pre-existing, likely a joinable std::thread at DLL teardown.
3. CPU cold op on Q4_0 uses the stock AVX2/VNNI vec_dot. Inkling's AVX-512 NVFP4 kernel made its cold op memory-bound; a Q4_0 x2 / AVX-512 kernel might do the same here. Profile the CPU split first (toolbag/tests/followups/probes.patch).
4. Home server (GTX 1660 Ti 6 GB, no FA MMA on Turing for head 512?) not tried: check FA head 512 on sm_75 and `-ubg` there.
5. Upstream items not taken: #32342 (multi-seq Gemma 4 prefill, only for hydra / -np > 1), #31915 (Gemma 4 parser refactor), b94959a64 (CUDA duplicate expert ids), a8fad21e9 (MTP hidden state on device; the fork has its own chain).
6. Done 2026-11-27: branch gemma4 merged into master (bd93af1c7), main build-cuda rebuilt.
7. Gemma with thinking on at budget 1500 scores below thinking off on geoui (section 6): try no budget or 3000, or `THINK_GUIDE` (run35.py --guide 1).

## 6. geocrawler transcription (2026-11-27)

geoui's transcription request through its own client (`toolbag/tests/hydra/run35.py`, 3 example pages + the page, 7 template pages, seeds 1 and 2), Gemma launcher `toolbag/tests/hydra/srvgem.sh` (section 4 line + mmproj F16, port 8097). Data `toolbag/tests/hydra/data/phase2/q35/gem3_b1500` and `gem3_off`.

| setting | boring logs | lab sheets | all | s/page |
|---|---|---|---|---|
| Qwen 35B, thinking on, budget 1500 | 98.0% | 98.5% | 98.2% | 94 |
| Qwen 35B, thinking off | 94.5% | - | 94.5% | 43 |
| Inkling, thinking on, budget 1500 (page 04 skipped as an example page) | 97.0% | 97.5% | 97.2% | 225 |
| Inkling, thinking off | 85.2% | 86.0% | 85.6% | 137 |
| Gemma 4, thinking on, budget 1500 | 84.4% | 90.0% | 86.8% | 63 |
| Gemma 4, thinking off | 94.8% | 88.5% | 92.1% | 36 |

Inkling and the 35B rows are the runs from PLAN-inkling2-mini.md section 14/17 (older builds; Inkling is ~1.3x faster now, Qwen ~1.2x). Gemma: 4-image prompt ~8.1k tokens at ~330 t/s (~25 s), then ~57 t/s generation at ~90% draft acceptance (JSON drafts well). Thinking off is Gemma's best mode here: the 35B's thinking-off accuracy on boring logs at 0.8x its time; lab sheets 77-100% (01 misses 5 cells on one seed, 03 invents 3 cells on both seeds). Thinking on fills the 1500-token budget (~3.8k chars) and loses cells on 01/04 boring and 02 sieve.

Two fork bugs on the way (uncommitted at writing):
- `clip_graph::build_attn`, head-72 pad (19aa6cff7): the view back to 72 columns was 3D, so a batch of 2 images kept only the first and the residual add in `build_vit` aborted (`ggml_can_repeat`). Gemma 4's vision tower is head 72 (1152 / 16); two pages that resize to the same input size are batched. View is 4D now.
- `clip_graph_gemma4v` pooler (same as upstream): it transposed the flat `[n_embd, n_patches*B]` output, so with B > 1 the batch index landed inside the patch grid and image 2's embeddings were garbage. Reshaped to `[n_embd, n_patches, B]` before the transpose. Check: batched vs single encode of the same two pages, cosine 0.9996 / 0.9999 (batch-shape rounding).
- `mtmd_image_tokens::can_batch_with` also wants equal preprocessed pixel sizes (a pooling encoder gives one token grid for several sizes, one graph serves one size).

## 7. Why Inkling 2 Mini runs at half the speed (2026-11-27)

The three models are about the same size on disk (14-20 GiB) but not per token. Inkling is a looped model: blocks 6-17 run 3 times (`loop.start 6`, `loop.end 18`, `loop.count 3`), so a token makes 48 layer passes, and its experts are wider (2304 x 1152, NVFP4 4.5 MB; blocks 20-23 Q8_0 8.5 MB). The weight sharing saves disk and RAM, not bandwidth.

| per decoded token | Qwen3.6 35B | Gemma 4 26B | Inkling 2 Mini |
|---|---|---|---|
| layer passes | 40 | 30 | 48 |
| expert bytes touched | 0.57 GB | 0.80 GB | 1.85 GB |
| hot store hit | ~60% | ~75% | ~60-70% |
| cold expert bytes (CPU, from RAM) | 0.22 GB | 0.20 GB | 0.74 GB |
| GPU kernels | ~17 ms (MTP step) | ~12 ms | ~26 ms, ~5,700 kernels |
| speculative decoding | MTP head | MTP drafter | none that pays |
| decode now | ~43 t/s | ~75 t/s (code) | ~22 t/s |

On a 6 GB card most experts live in RAM, and the CPU reads the cold ones at the shared ~40 GB/s DRAM limit: Inkling's 0.74 GB is ~3.5x the others' cold bytes, so its CPU part is ~25 ms per token against ~7 ms. The GPU part is also ~2x longer (48 passes of attention + dense + tiny kernels, 97 graph launches at ~64 us). The loop passes pick different experts (40-48% of picks repeat, only ~13% of the cold bytes), so the hot store cannot turn the reuse into hits. Qwen and Gemma also have a working MTP head (+1.4-1.5x on code); for Inkling a 2-token verify roughly doubles the cold CPU work, which is why DSpark does not pay. Prefill has the same shape: each ubatch uploads ~27.5 GiB of experts (loop layers 3x) vs ~15 GiB for Qwen.

Levers that follow: fewer cold bytes per token (an NVFP4 or Q4 quant of blocks 20-23 saves ~0.13 GB/token; a hot store that weights the looped layers 3x already exists), fewer small kernels per pass (fusion, the device launcher), and anything that makes a 2-token verify cheaper on the CPU before speculation can help.
