# PLAN - fewer CPU/GPU hand-offs in Inkling 2 Mini decode (November 2026)

A plan for another agent. Goal: raise Inkling 2 Mini generation on the laptop from ~14 t/s by cutting the
CPU/GPU round trips of the expert hot store (`-ehs`), without changing the output. Background on the model and the
branch: `PLAN-inkling2-mini.md` in this folder (sections 4-8).

## 0. Ground rules

- Work in the worktree `I:\Kyle_Shepherd\opt-llama-inkling`, branch `inkling2-mini`. Read `AGENTS.md` first.
- Do not commit or push without Kyle's explicit approval for each commit; commit trailers use `Assisted-by:`, not
  `Co-authored-by:`. No PRs.
- Kyle often runs his own `llama-server` from `I:\Kyle_Shepherd\opt-llama\build-cuda` on port 8080. Never stop it.
  The bench uses port 8095 and stops only the PID it started; if you must stop a stray server, filter by a path
  under `I:\Kyle_Shepherd\opt-llama-inkling\`.
- Build from PowerShell (the Bash tool truncates commands over ~7.7 KB; write long files with the Write tool):

  ```powershell
  $env:PATH = "I:\Kyle_Shepherd\tools\node22;" + $env:PATH
  Set-Location I:\Kyle_Shepherd\opt-llama-inkling
  cmake --build build-cuda --config Release -j 16 --target llama-server llama-perplexity test-backend-ops
  ```

  A build that changes `ggml.h` recompiles every CUDA file (~30 min). A stray server holding `llama.dll` makes
  the link fail with LNK1104.
- Python under Bash: `python -I`. Windows Python does not see Git Bash's `/tmp`.

## 1. The numbers to beat

Laptop: RTX 3060 6 GB (sm_86, PCIe Gen4 x8), i9-11900H, DDR4 ~37 GB/s. Model
`I:/Kyle_Shepherd/models/inkling2-mini/Inkling-2-Mini-UD-Q4_K_XL.gguf`. Flags `-t 8 -c 16384 -ehs -1 -epf 2`
(fit picks 25/25 dense layers on the GPU, 12 hot expert slots, `--ubatch-gen 32`).

- Generation 12.9-14.7 t/s (700-token story at temp 1, or 500-token greedy code). Laptop thermals swing it
  by +-1 t/s across a long session: always A/B interleaved, 2+ runs each, same flags.
- `GGML_SPLIT_TIMES=1` (temporary probe in `ggml_backend_sched_compute_splits`, commit `59b119603`, syncs after
  every split): per token **CPU ~35 ms, GPU ~31 ms**, both serial. The probe's own syncs add a little.
- Nsight (decode, earlier): ~6,200 GPU kernels per token, hot NVFP4 experts 3.9 ms, Q8_0 dense matvecs 8.8 ms,
  ~5,800 small kernels ~10 ms, **~22 ms of gaps** where the GPU waits.

## 2. What a decode graph looks like now

`GGML_SCHED_DEBUG=2` on a 4-token request (`req_hi.json`), last graph: **194 splits**, 4 per layer visit
(48 visits: layers 6-17 run three times). One visit (layer 1), node names from the dump:

| split | backend | work |
|---|---|---|
| (prev) | CUDA0 | attention, router (`ffn_moe_logits`, argsort, topk, weights), **hot gate_up** `MUL_MAT_ID` on the hot slots (`leaf_63`, 34 MB) |
| #6 | CPU | **cold gate_up** `MUL_MAT_ID` (`blk.1.ffn_gate_up_exps`, 364 MB, the cold op skips hot ids); inputs: normed x (9 KB), topk ids |
| #7 | CUDA0 | `ADD` hot + cold rows, per-expert `.scale` (GET_ROWS + MUL), SiTU (scale/tanh/sigmoid/mul chain), **hot down** `MUL_MAT_ID` (`leaf_62`, 17 MB) |
| #8 | CPU | **cold down** `MUL_MAT_ID` (`blk.1.ffn_down_exps`, 182 MB); input: SiTU output (36 KB) |
| #9 | CUDA0 | `ADD` hot + cold rows, down `.scale`, router weights, 8-way sum, post conv, residual, next layer ... |

So each visit makes **two** round trips (192 hand-offs per token). Each one costs a host sync on the GPU
result, a small device-to-host copy, a wake-up of the CPU threadpool, the CPU matmul, a host-to-device copy, and a
graph launch. 22 ms of gaps / 192 = ~0.11 ms per hand-off, the same order as the CPU work in one split.

The merge comes from `llama_expert_tier_build` (`src/llama-expert-tier.cpp`), called from
`build_lora_mm_id` (`src/llama-graph.cpp` ~1926). It builds one dual-path matmul per expert weight: hot slots
on the GPU (cold ids map to -1, rows 0) plus `ggml_mul_mat_id_cold` on the CPU (hot ids skipped, rows 0), then
`ADD`. `build_moe_ffn` (`src/llama-graph.cpp`) calls it twice (gate_up, down) with the activation in between,
so the merge forces the activation onto one side.

## 3. Ideas, best first

### A. Merge once per visit: whole expert FFN on each side (main change)

Each side computes its experts' full chain (gate_up -> `.scale` -> SiTU -> down -> `.scale`), and the GPU
adds the two partial outputs once, before the router weighting. Rows of the other side's experts are 0
through the whole chain because SiTU(0) = 0, x0 = 0 and scale x 0 = 0. That holds for this model (no expert biases:
`up_exps_b` / `gate_up_exps_b` are null here). **Assert it**: with expert biases, or an activation with
f(0) != 0, keep the per-matmul merge.

- Expected: 4 splits per visit -> 2 (96 hand-offs per token instead of 192). If a hand-off is ~0.11 ms, that saves
  ~10 ms of ~70 ms, which would mean ~14 -> ~16 t/s. Estimate only: measure it.
- Second gain: the hot chain no longer waits on the CPU. Queue the GPU hot chain before the CPU split starts, so
  the 3.9 ms of hot experts (and the router weighting of the hot part) overlap the CPU cold chain. That
  needs the scheduler to launch the GPU split async before running the CPU split. Check the split order
  `ggml_backend_sched` produces once the graph allows it; the hot and cold chains must be independent nodes.
- Where: `build_moe_ffn` (the `ffn_gate_up_exps` path Inkling uses: `gate_up_exps` + `.scale` tensors +
  `LLM_FFN_SITU`), a new tier entry that returns both partial outputs or builds both chains, and the heat
  fold (`il_w`) and `moe_sel_experts` must keep working. The CPU needs the `.scale` tensors: today they are
  copied to the GPU (`blk.N.ffn_gate_up_exps.scale (reshaped)` is a CUDA split input); on the CPU side read
  the host copy.
- The SiTU fusion from unsloth #402 is CUDA-only: the CPU chain runs plain ops (fine, 8 rows x 2304).
- The same tier code serves Qwen3.6-35B-A3B on master (`-ehs`), where the activation between gate/up and down
  is SiLU (f(0) = 0, no expert biases). Measure it there too; it is likely a gain for Kyle's daily model.

### B. Cheap knobs to try first (an hour, no code)

- `--poll 100` (default 50): the CPU threadpool spins between splits instead of sleeping. Compare gaps
  and t/s, and check CPU temperature/clock does not eat the gain.
- `-t 6`, `-t 8`, `-t 10` with `--poll 100`: fewer threads wake faster; the cold matmuls are bandwidth bound
  at ~4 threads already (`toolbag/bench/nvfp4/membw.c` measured 36-38 GB/s from 4 threads).
- CUDA graphs per GPU split: check `GGML_CUDA_USE_GRAPHS` is in effect for these splits (nsys shows
  `cudaGraphLaunch` vs thousands of `cudaLaunchKernel`). If the 96 small GPU splits launch kernel by kernel,
  that alone may be several ms.

### C. Shrink what each hand-off moves and waits for (after A)

- The router top-k ids and the normed x go GPU -> CPU every visit. With A only one round trip is left: x + ids
  down, the cold partial output (9 KB) up. Check that copies are async and that the scheduler does not
  `synchronize` the whole GPU stream where an event would do (`ggml_backend_sched_copy_input`).
- Pinned host buffers for the split inputs/outputs (the CPU backend's compute buffer is pageable; a 9 KB
  pageable copy is a staged copy plus a sync).

### D. Not worth it here (measured or estimated)

- Speculative decoding (DSpark): verify of k tokens reads ~k x the cold experts (disjoint picks), see
  `PLAN-inkling2-mini.md` section 8. It loses on this laptop.
- Uploading the 8 picked cold experts per token to the GPU instead of computing them on the CPU:
  ~0.83 GB per token at ~10 GB/s = ~80 ms, worse than the ~30 ms CPU matmuls.
- A repacked NVFP4 CPU kernel: shuffle-port bound, at most ~30 -> ~23 ms, and blocked by the cold op and mmap.

## 4. How to measure

Bench scripts live in `I:\Kyle_Shepherd\toolbag\bench\inkling2\` (see the header of `srv.sh`):

```bash
B=/i/Kyle_Shepherd/opt-llama-inkling/build-cuda/bin/Release
bash /i/Kyle_Shepherd/toolbag/bench/inkling2/srv.sh base req_code.json 2 $B -t 8 -c 16384 -ehs -1 -epf 2
GGML_SPLIT_TIMES=1 bash /i/Kyle_Shepherd/toolbag/bench/inkling2/srv.sh probe req_code.json 1 $B -t 8 -c 16384 -ehs -1 -epf 2
GGML_SCHED_DEBUG=2 bash /i/Kyle_Shepherd/toolbag/bench/inkling2/srv.sh dump req_hi.json 1 $B -t 8 -c 16384 -ehs -1 -epf 2
```

Logs land in `toolbag/bench/inkling2/out/`. For the probe, grep `PROBE split times` (it prints every 200 graphs,
per backend, ms per graph and splits per graph). For A/B, copy `bin/Release` to `bin/Release-<name>` and alternate
the two folders in one loop.

Nsight: `"C:/Program Files/NVIDIA Corporation/Nsight Systems 2026.1.3/target-windows-x64/nsys.exe" profile
-t cuda --cuda-graph-trace=node --delay <s> --duration <s> -o <name> ./llama-server.exe ...` (`osrt` is not
available on Windows; `--duration` kills the server, which is expected). Then
`nsys export --type sqlite` and `python -I toolbag/bench/inkling2/nsys_overlap.py <name>.sqlite` for GPU busy /
idle / gap sizes.

## 5. Done means

- Decode graph: 2 splits per visit (`GGML_SCHED_DEBUG=1`, count `## SPLIT`), or a measured reason why not.
- Same output: greedy `req_code.json` text identical with and without the change, or differing only at a
  near-tie token (the hot store already makes runs non-deterministic: check with `-ehs 0 -cmoe` as well). PPL
  (`llama-perplexity -f <docs text> -c 2048 --chunks 4 -ngl 99 -cmoe -ehs 0 -epf 0 -t 8 -fit off`) must stay at
  3.676 +- 0.001 on the tier path too: run it once with `-ehs 16` as well.
- Interleaved A/B, 4 runs each, reported in a new section of `PLAN-inkling2-mini.md` (t/s, probe ms per
  token, splits per graph). Qwen3.6-35B-A3B on the same build if A touches the shared tier code.
- `test-backend-ops -o MUL_MAT_ID -b CUDA0` still passes; prompts (`req_long.json`, `-b 2048 -ub 2048`,
  ~430 t/s now) do not regress.
