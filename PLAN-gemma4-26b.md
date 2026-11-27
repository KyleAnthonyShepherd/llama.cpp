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
6. The fork fixes in section 3 are not in Kyle's main build-cuda: there, use `--spec-type draft-mtp` and keep prompts under `-c` with the drafter, or merge branch gemma4.
