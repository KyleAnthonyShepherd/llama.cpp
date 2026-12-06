# PLAN - Ternary-Bonsai-2-27B on the laptop (RTX 3060 Laptop 6 GB, i9-11900H, 64 GB)

Goal: fastest decode (and reasonable prefill) for `prism-ml/Ternary-Bonsai-2-27B-gguf` on this
machine, from the `Ternary` branch. Everything below is sized from measurements taken on this
laptop on 2026-09-17 (plugged in, cooling pad on), unless marked *estimate*.

---

## 1. What the model is

From the PTQ1_0 GGUF header (read remotely, `phase0/gguf-remote-types.py`-style range fetch):

- `qwen35` hybrid, 64 blocks: 48 GDN (linear-attention) blocks + 16 full-attention blocks
  (`full_attention_interval = 4`), n_embd 5120, FFN 17408, 24 q heads / 4 kv heads x 256.
- Vocab 248320. Hadamard weight fold on 401 matmuls (block 1024, explicit signs), so every
  folded matmul pays an FWHT on its input activation (shared between weights with one input).
- 5.53 GiB total. Every matmul weight is PTQ1_0 (ternary g128, 1.75 bpw); `ssm_alpha/beta` BF16.
- Per block ~81 MiB (GDN) / ~78 MiB (attention). FFN gate+up+down is ~56 MiB of that.
- `token_embd` (265 MiB) stays on the CPU by default and costs one row per token.
  `output.weight` (265 MiB) is a full 1271 M-weight matmul per token.
- No MTP / nextn tensors in the GGUF.

Memory per sequence (*estimate*, verify in the load log):

| item | size |
|---|---|
| GPU weights (all but `token_embd`) | ~5395 MiB |
| recurrent state (48 GDN layers, f32) | ~150 MiB (x4 with spec rollback slots) |
| KV, 16 attn layers, per 1k ctx | 64 MiB f16 / 34 MiB q8_0 |
| CUDA compute buffer | 180-510 MiB (depends on `n_outputs_max`, `-ub`) |

Usable VRAM is ~5.6 GiB at best (6144 - 211 MiB desktop apps - CUDA context). **So the full
model does not fit with any context, and the question is where the last ~300-600 MiB go.**

## 2. Measurements (one 4096 x 14336 matmul, `test-backend-ops perf`)

GPU (CUDA0, sm_86):

| type | n=1 | n=2 | n=4 | n=8 | n=512 |
|---|---|---|---|---|---|
| q4_0 | 136 us (244 GB/s) | 143 | 212 | 300 | 23.9 TFLOPS |
| pq2_0 | 87 us (180 GB/s) | 89 | 156 | 250 | 26.7 TFLOPS |
| **ptq1_0** | **70 us (183 GB/s)** | **130** | **224** | **420** | **13.3 TFLOPS** |

CPU (8 threads, no repack - test-backend-ops uses a plain CPU buffer):

| type | native build (no VNNI) | `-DGGML_AVX512=ON -DGGML_AVX512_VNNI=ON -DGGML_AVX512_VBMI=ON` |
|---|---|---|
| q4_0 | 770 us | 662 us (~40 GB/s, bandwidth bound) |
| q8_0 | 1361 us | 1292 us |
| pq2_0 | 4803 us | **1621 us (3x)** |
| **ptq1_0** | **10826 us** | **9830 us (generic scalar - no x86 SIMD kernel exists)** |

Cost per million weights, decode (n=1):

| where / format | us per M weights | per 81 MiB block |
|---|---|---|
| GPU ptq1_0 | 1.2 | 0.46 ms |
| CPU q4_0 | 11.3 | 4.3 ms |
| CPU pq2_0 (VNNI) | 27.6 | 10.6 ms |
| CPU ptq1_0 | 167 | **64 ms** |

Findings:

1. **A single PTQ1_0 layer on the CPU costs more than the whole GPU part of the model.**
   Full-GPU matmul time is ~31 ms/token (*estimate*: 25.9 G weights x 1.2 us). One CPU
   PTQ1_0 block adds 64 ms, and `output.weight` on the CPU would add 212 ms. Stock `-ngl` /
   `--fit` spill of this file is therefore a trap.
2. MSVC `GGML_NATIVE` detects AVX-512 but never sets VNNI/VBMI (`ggml-cpu/cmake/FindSIMD.cmake`,
   `GGML_AVX512_VNNI:BOOL=OFF` in the cache), so the PQ2_0 VNNI kernels are compiled out.
3. On the GPU, PTQ1_0 decodes at 183 GB/s where q4_0 reaches 244 GB/s: ~25% headroom.
4. PTQ1_0 does not amortize over columns (n=2 costs 1.9x n=1, PQ2_0 costs 1.03x). **Any
   speculative decoding is a loss on PTQ1_0 until this is fixed** - with n=2 at 1.86x, a
   single extra draft token needs >86% acceptance to break even.
5. PTQ1_0 prefill is half the speed of PQ2_0 (13 vs 27 TFLOPS).
6. The desktop holds 211 MiB of VRAM on the dGPU (Signal, Edge WebView, Epic, Claude, ...).
   The driver has logged 146 s of SW thermal slowdown historically.

## 3. The split, in value order

Every MiB freed from the GPU costs decode time somewhere. Cheapest first:

1. **Free VRAM that does nothing** (zero cost): move desktop apps off the dGPU (Windows
   Graphics settings -> Power saving per app, or hybrid/MSHybrid mode), `-fitt` down from
   the 1024 MiB default margin, no `--mmproj`. ~200 + ~700 MiB.
2. **Shrink the compute buffer**: small `n_outputs_max` (the server already uses 4, the
   27B plan measured 513 -> 184 MiB) and `-ub 256`. Measure what `-ub` costs prefill.
3. **KV**: `-ctk q8_0 -ctv q8_0`, size `-c` to the job. For long contexts put the KV on the
   CPU (`--no-kv-offload`): its cost scales with the *filled* context, not the allocation,
   and on 16 layers it is ~2x cheaper per MiB freed than weights even when full.
4. **Only then weights**, as a contiguous run of the *first* blocks (fewest graph splits,
   and it is what the fitter already does), **never as PTQ1_0 on the CPU**:
   - near term: store those blocks as **Q4_0 with d = PTQ1_0 scale, q = trit + 8**. That is
     exact (every ternary block of 128 is 4 Q4_0 blocks of 32 with the same scale). Note:
     `llama-quantize` to Q4_0 is *not* exact - its signed-max scale maps +1 to 7/8 on half
     the blocks - so this needs a small converter (C, using `dequantize_row_ptq1_0`).
     4.3 ms per block instead of 64 ms.
   - prefer blocks whose weights are only FFN: move `ffn_*` of block 0..k first, keep attn/GDN
     on the GPU, only if the extra 2 splits per block measure cheaper than whole blocks.

*Estimate* for a 300 MiB shortfall after steps 1-3: ~4 blocks as Q4_0 on the CPU = +17 ms,
so ~48 ms/token (~21 t/s) versus ~31 ms (~32 t/s) if it all fit. Stock behaviour (4 PTQ1_0
blocks on the CPU) would be ~290 ms/token (~3.4 t/s).

## 4. Work items

| # | item | effort | expected gain |
|---|---|---|---|
| A | Build with `-DGGML_NATIVE=OFF -DGGML_AVX512=ON -DGGML_AVX512_VNNI=ON -DGGML_AVX512_VBMI=ON` (keep `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86`) | none | 3x on PQ2_0 CPU, +15% q4_0 |
| B | Measure the real VRAM ledger and pick `-fitt`, `-ub`, `-c`, KV type (Phase 0) | none | decides everything below |
| C | Exact PTQ1_0 -> Q4_0 converter for the CPU-resident blocks (hybrid GGUF) | small | ~15x on the CPU share |
| D | Profile the PTQ1_0 mmvq kernel on sm_86 with Nsight Compute (installed) and tune (rows per block, trit-decode LUT placement) | medium | up to ~25% decode |
| E | PTQ1_0 multi-column mmvq that decodes trits once for n=2..8 | medium | prerequisite for any spec decoding |
| F | Prefill: try `GGML_CUDA_PTQ1_0_MMQ_MAX_BATCH` caps (falls back from the PTQ1_0 MMQ path) | none | up to 2x pp if the fallback is faster |
| G | AVX-512 VBMI kernel for PTQ1_0 or PQ2_0 near memory bandwidth (~3 ms/block) | medium-high | ~1.4x on the CPU share over C |
| H | Per-layer KV placement (KV of some attn layers on the CPU, not all-or-nothing) | medium | long-context headroom |
| I | Overlap the CPU share with GPU work (row-split FFN, GPU rows async while the CPU computes its rows - the expert-tier hot/cold graph is the template). First check whether `ggml_backend_sched` already overlaps a CPU split with queued CUDA work | high / research | hides the CPU share entirely |

Not in scope: Vulkan (Ternary keeps upstream Vulkan, no PTQ1_0 port). MTP: the GGUF ships no
nextn head. Spec decoding in general waits on E.

## 5. Phase 0 results (2026-09-18, AVX-512 VNNI build, PQ2_0 download running in the background)

Ledger (`-v` load log): 5130 MiB free at load (desktop apps held ~409 MiB). Everything on the
GPU would be 6190 MiB. Recurrent state 149.6 MiB, KV q8_0 @ 4096 = 136 MiB. The CUDA compute
buffer is dominated by logits for a whole ubatch (vocab 248320): 623 MiB @ `-ub 512`,
133 MiB @ 128, 38-72 MiB @ 32.

Decode, `llama-completion`, greedy, all at `-c 4096 -ctk q8_0 -ctv q8_0 -fa on -t 8`:

| config | CPU blocks | tg t/s |
|---|---|---|
| stock file, fitter, `-ub 512` | 18 PTQ1_0 | 0.79 |
| stock file, fitter, `-ub 32` | 12 PTQ1_0 | 1.18 |
| hybrid `cpu12q4` (blocks 0-11 exact Q4_0), `-ngl 53` | 12 Q4_0 | 7.94 |
| same, `-lm none` (pinned host buffer) | 12 Q4_0 | 8.39 |
| same, `--no-op-offload` (38 -> 2 graph splits) | 12 Q4_0 | 8.85 |
| hybrid `cpu16q4`, `-ngl 49`, no op offload | 16 Q4_0 | 7.30 |

Fit of the last rows: **6.0 ms per CPU block** (~204 MB of Q4_0, close to RAM bandwidth) and
**~41 ms of fixed GPU time** - so the all-GPU ceiling is ~24 t/s, not 32.

`llama-bench` on `cpu12q4`, `-ngl 53 -lm none`:

| ub | op offload | pp512 | tg32 |
|---|---|---|---|
| 32 | on | 75.1 | 8.31 |
| 128 | on | **169.1** | 8.22 |
| 32 | off | 23.7 | 8.07 |
| 128 | off | 25.0 | 8.64 |

Op offload is worth ~7x on prefill, so it stays on. It also misfires on decode: CUDA's
`get_op_batch_size` falls back to `ggml_nrows(op)`, and for the GDN op (output carries the
state) and the gated-norm MUL (`[128, 48 heads, 1 token]`) that is >= 32 at one token. So each
CPU GDN layer bounces 3 times to the GPU and copies its 3 MB state across PCIe (~6 ms/token at
12 CPU blocks).

nsys, decode on `cpu12q4` (~39 ms GPU per token): ~93% of it is the PTQ1_0 `mul_mat_vec_q`.

| matmul | per call | effective BW | per token |
|---|---|---|---|
| ffn gate+up (fused) | 240 us | ~163 GB/s | ~12.4 ms |
| ffn down (K = 17408) | 163 us | **~120 GB/s** | ~8.5 ms |
| attn / GDN projections | 55 us avg | ~150-210 GB/s | ~8.6 ms |
| GDN op + state gather / copy | | | ~2-3 ms |

q4_0 reaches 244 GB/s on this card, so the PTQ1_0 mmvq has up to ~2x headroom, worst on the
down projection. `ncu` needs GPU counter access (ERR_NVGPUCTRPERM) - enable it in the NVIDIA
Control Panel (Developer -> Manage GPU Performance Counters) or run elevated.

Best measured config so far (8.2-8.6 t/s tg, 169 t/s pp512):

```
llama-server -m Bonsai-2-27B-PTQ1_0-cpu12q4.gguf -ngl 53 -fa on -c 4096 -ctk q8_0 -ctv q8_0 -b 512 -ub 128 -t 8 -lm none
```

### Next, by expected gain per effort

1. Free the ~400 MiB the desktop holds on the dGPU (apps -> Power saving in Windows Graphics
   settings). ~5 fewer CPU blocks = ~-30 ms/token (~8.5 -> ~11 t/s). Zero code.
2. PTQ1_0 mmvq on sm_86 (down projection first): up to ~2x on the ~36 ms GPU matmul time.
3. Fix the op-offload batch size for GDN / per-head ops (small ggml-cuda change): ~-6 ms/token.
4. AVX-512 VBMI kernel for a 2-bit ternary layout on the CPU: 6.0 -> ~2.5 ms per CPU block.

## 6. PTQ1_0 mmvq on sm_86 (2026-09-18)

Desktop VRAM: per-app "Power saving" GPU preference set for the 12 apps on the dGPU (backup
`I:\Kyle_Shepherd\models\UserGpuPreferences-backup-2026-09-18.reg`). After re-login they still
all attach to the dGPU (Chromium / shell open a context on every adapter): 409 -> 368 MiB only.

Kernel changes (`vecdotq.cuh`, `mmvq.cu`, CUDA only, HIP keeps its path):

1. Two lanes per 128-trit block (VDR 4 -> 2). Lane p takes qs ints {2p, 2p+1}, qs int 4+p and
   qh trit pair p. The Q8_1 block index stays compile-time (it does not depend on p) - a runtime
   index spilled `sumi` to local memory and made the first try 2x slower at n=2.
2. Dot the raw digits {0,1,2} and take the -1 off once per Q8_1 block via `ds.y` (as Q4_0
   does with its -8), instead of an emulated `__vsub4` per 4 trits.
3. Always use the small-K geometry (nwarps rows per lane) for PTQ1_0 on NVIDIA: at K = 17408
   one row per lane had too few loads in flight (142 -> 91 us). nwarps 2 or 8 were worse.

`test-backend-ops perf`, Bonsai shapes (new cases in `make_test_cases_perf`), n=1:

| m x k | before | after |
|---|---|---|
| 10240 x 5120 | 81.7 us (140 GB/s) | 59.7 us (192 GB/s) |
| 17408 x 5120 | 136.0 us (143 GB/s) | 100.7 us (194 GB/s) |
| 5120 x 17408 (ffn down) | 188.8 us (103 GB/s) | **93.0 us (210 GB/s)** |
| 5120 x 6144 | 46.2 us (149 GB/s) | 34.3 us (201 GB/s) |
| 248320 x 5120 (output) | 2507 us (111 GB/s) | 1739 us (160 GB/s) |

n=2 / n=4 also 25-35% faster, but still scale ~linearly (PQ2_0 is flat at n=2).

In the model (nsys, `cpu12q4`, `-ub 128`): GPU per token 35.4 -> 25.8 ms (-27%), token period
123.4 -> 112.1 ms. PTQ1_0 matmuls are ~18.3 ms/token for ~4.65 GB, ~254 GB/s effective (q4_0
class, ~75% of the 336 GB/s peak). Unprofiled `llama-completion` runs vary +-5 ms run to run on
the CPU side, which hides the gain in single runs.

What is left, per token: ~86 ms on the CPU (12 Q4_0 blocks + the op-offload bounces), ~26 ms
GPU. The CPU side is now >3/4 of the time, so next: op-offload fix (item 3 above), then the
AVX-512 ternary CPU kernel, and n>1 PTQ1_0 scaling only if speculative decoding comes back.

## 7. CPU side: PQ2_0 blocks, 4-row dot, op-offload fix (2026-09-18)

- CPU-resident blocks as exact PQ2_0 (`llama-ternary-repack ... pq2_0`): 1155 MiB for 12
  blocks vs 2447 MiB as Q4_0.
- `ggml_vec_dot_pq2_0_q8_0`: AVX-512 VBMI+VNNI single-row path (vpmultishiftqb decode) - 1.9x
  over the old VNNI path, but still ~40 cycles per 128 block. Measured with a standalone MSVC
  harness: every instruction is ~1/cycle, the loop is just too long per row.
- `ggml_vec_dot_pq2_0_q8_0_x4`: 4 plain-layout rows at once, same math as the
  `ggml_gemv_pq2_0_4x8_q8_0` repack GEMV (y loads, sum(y), y scale shared by 4 rows), called
  from `ggml_compute_forward_mul_mat_one_chunk` for PQ2_0. In the model: 967 -> ~570 us per
  PQ2_0 matmul, ~32 GB/s, near RAM bandwidth.
- The repack buffer itself (`--no-host`) is as fast for decode but loses op offload: pp512 33
  t/s instead of ~190. With `_x4` the plain pinned layout gets both.
- Bug fix: `--no-host` crashed on Hadamard-folded models. The rotation and sign tensors were
  allocated in the weight's buffer type, which is `CPU_REPACK` for a repacked weight and can not
  hold plain F32. They now go to the default CPU buffer type.
- Op offload: host weights under 1 MiB no longer pin an op or trigger an offload, the expand
  passes place it next to its neighbors. GATED_DELTA_NET keeps the weight rule, and CUDA now
  counts its batch as tokens (its rows include the state snapshots). Decode graph splits 38 -> 2.

`llama-bench`, `cpu12pq2`, `-ngl 53 -ub 128 -b 512 -fa 1 -ctk q8_0 -ctv q8_0 -t 8`:

| step | pp512 | tg64 |
|---|---|---|
| cpu12q4, before this section | 169-189 | 7.8-8.6 |
| cpu12pq2, `--no-host` (repack) | 33 | 11.4 |
| cpu12pq2 + `_x4` | 189 | 10.8 |
| + op-offload fix | **200** | **12.6** |

Current best:

```
llama-server -m Bonsai-2-27B-PTQ1_0-cpu12pq2.gguf -ngl 53 -fa on -c 4096 -ctk q8_0 -ctv q8_0 -b 512 -ub 128 -t 8
```

Per token now: ~26 ms GPU + ~38 ms PQ2_0 matmuls on the CPU + ~16 ms of other CPU ops and
syncs. Next candidates: fewer CPU blocks (every freed 80 MiB of VRAM is ~3 ms), and the ~16 ms
of non-matmul CPU time.

## 8. Non-matmul CPU time, and the power limit (2026-09-18)

Per-op profile over ~340 decode tokens (temporary thread-0 timer in `ggml_graph_compute_thread`,
not committed): non-matmul CPU work is ~8 ms/token, not ~16. Thread wake-up is negligible.

| op | before | after |
|---|---|---|
| CONCAT (conv state + new column, 160 KB) | 133 us | 30 us |
| GET_ROWS (recurrent state gather, one 3 MB row) | 65 us avg | 32 us avg |

Both were single-threaded at decode: CONCAT split threads over dim 2 only and GET_ROWS over
rows only, and a decode step has one sequence / one state row. CONCAT now splits over all dst
rows and copies contiguous runs with memcpy; GET_ROWS splits a long row in column chunks.
~2 ms/token saved. The rows-indexed GDN state read (no gather) only exists on the ring path
(needs `n_rs_seq > 0` and Metal), so it does not apply here.

The bigger effect is the CPU power limit: under sustained all-core load the i9-11900H drops
from ~137% of base clock to ~97% (~2.4 GHz) after ~15 s and stays there. Short benchmarks run at
boost, long generations do not (77 ms/token right after a pause, ~92 ms/token over 600 tokens).
At base clock the PQ2_0 matmuls are compute-bound, so threads trade against clock:

| threads | 600-token decode |
|---|---|
| 4 | 120.3 ms/token |
| 6 | **86.0 ms/token** |
| 8 | 94.0 ms/token |

Use `-t 6`. A higher power mode in the laptop vendor's tool (a system setting, left to the
user) would lift PL1 and help directly.

## 9. Serving: fewer CPU blocks, and the 4-row kernel limit (2026-09-18)

`llama-server` reserves logits for n_parallel outputs only (compute buffer 63 MiB at `-ub 128`
vs 133 MiB in llama-completion / llama-bench). But `-np` defaults to auto = 4 slots, and each
slot gets its own recurrent state: 598 MiB instead of 150. **`-np 1` for a single user.**

400-token generation through the server API, `-np 1 -ub 128 -c 4096 -ctk q8_0 -ctv q8_0 -t 6`:

| file | `-ngl` | VRAM used | gen |
|---|---|---|---|
| cpu12pq2 | 53 | 5238 MiB | 10.6 t/s |
| cpu9pq2 | 56 | 5490 MiB | 14.0 t/s |
| cpu8pq2 | 57 | 5576 MiB | 15.2 t/s |
| cpu6pq2 | 59 | 5746 MiB | 17.6 t/s |
| cpu5pq2 | 60 | 5830 MiB | 19.1 t/s |
| cpu4pq2 | 61 | 5916 MiB | **20.4 t/s** |
| cpu3pq2 | 62 | 5880 MiB (!) | 11.5 t/s - WDDM paged VRAM to system memory |

cpu4 is the edge with ~230 MiB spare; cpu5 leaves ~310 MiB for the desktop to grow. `-t 6` and
`-t 8` are within noise at cpu5 (54.2 vs 52.4 ms/token).

4-row PQ2_0 kernel at base clock: three variants tried in a standalone MSVC harness (whole-row
loads + vpermt2q + vpmultishiftqb decode; vpmultishiftqb crumb spread; float work per 128 block
instead of per q8_0 block). None beat the committed kernel (17-19 cycles per 128-weight row-block):
it is bound by the two 512-bit ports, with the decode shuffles on p5 and dot / float on p0.
The next step would be Q8_K activations (one scale per 256) to drop most per-32 float work, ~1.3x
on the CPU matmuls, worth ~5 ms/token at 4-5 CPU blocks. Not done.

## 10. Per-layer KV placement: `--kv-cpu-layers N` (2026-09-18)

`llama_model_params::kv_cpu_layers` / `--kv-cpu-layers N`: the KV cache of the first N layers
that have one (the 16 full-attention layers here) is allocated in host memory. Everything else is
unchanged; the scheduler streams the filled part of those caches to the GPU for attention each
step (prefill and decode), because attention stays with its query on the GPU.

Server, `-np 1 -c 32768 -ctk q8_0 -ctv q8_0 -ub 128 -t 6`, 128 generated tokens after a prompt:

| layout | filled | gen |
|---|---|---|
| cpu6, `-ngl 59`, 16 KV layers in host memory | ~0 | 56.7 ms/token |
| same | 8.6k | 97.2 ms/token |
| same | 16.5k | 131.1 ms/token (prefill 185 t/s) |
| cpu11, `-ngl 54`, 8 KV layers in host memory | 16.5k | 159 ms/token (at the VRAM cliff) |
| cpu17, `-ngl 48`, all KV on the GPU | 16.5k | 235 ms/token |

So host KV costs **~4.5 ms per 1k filled tokens** (all 16 layers, ~0.28 ms per 1k tokens per
layer; PCIe ~13 GB/s) - and it follows the *filled* context, not the allocation. At 16.5k it
beats pushing weights to the CPU by 1.8x.

Tried and not kept: running decode attention on the CPU next to the host KV. Even with a new
grouped-query CPU decode path (committed: q8_0, head 256, 4x6 heads, 16k KV 9.7 -> 3.6 ms per
layer, 2.7x) it is ~150 ms/token at 16.5k vs ~81 ms streamed. It would need a CPU attention
kernel near RAM bandwidth (~1 ms/layer at 16k) to win.

Notes:
- At `-c 32768` the CUDA compute buffer is 235 MiB (63 MiB at 4k): it reserves room for one
  layer's streamed K/V in the prefill graph. That is why cpu6, not cpu5, fits with host KV.
- Upstream's `--no-kv-offload` pins attention to the CPU only on the non-flash-attention path.

## 11. Adaptive context growth (design, not implemented)

Many workloads do not know their context up front. Today the layout (which blocks are on the
CPU, how big the KV cache is) is fixed at load. Goal: start fast (few CPU blocks, small KV) and
give ground only as the context actually fills.

### 11.1 Why not swap the whole file

The naive version - reload with the next `cpuNpq2` file when the context outgrows the current
layout - works in principle but has real costs:

1. **State is lost unless explicitly carried.** The KV cache, the recurrent state (48 GDN
   layers, 150 MiB) and the context checkpoints all live in the context being torn down. A
   hybrid model cannot recompute part of its recurrent state: without a save/restore it has to
   re-prefill the whole conversation (16k tokens = ~90 s). Carrying it means
   `llama_state_seq_get_data` / `_set_data` (or the fork's RAM slot store) around the reload -
   ~1.3 GB at 32k, fine, but it is one more path to get right, including checkpoints.
2. **Reload latency.** 6-8 GB to map and ~5.5 GB to upload to the GPU: a few seconds with a warm
   page cache, much more cold. It must happen between tokens, so streaming clients stall, and
   every slot pauses.
3. **Disk and page cache.** One ~6-8 GB file per layout. Two layouts mapped during the swap
   double the page cache footprint; with several variants the cache stops holding them.
4. **VRAM churn on Windows.** Tearing down and re-creating ~5.5 GB of allocations under WDDM,
   right at the edge of the spill cliff (section 9): free-memory reports lag, and a layout that
   fit before may spill after.
5. **Thrashing.** Contexts shrink too (new chat, cleared cache). Without hysteresis it reloads
   back and forth; with hysteresis it sits in a slow layout after the context is gone.
6. **Different numbers after the swap.** A layer that moves between GPU (PTQ1_0 kernel) and CPU
   (PQ2_0) computes the same weights with different rounding. Not wrong, but a run is no longer
   reproducible across the swap point.

Everything the swap achieves can be done inside one process, without losing state.

### 11.2 In-process levers, cheapest first

**L1 - grow the KV cache on the GPU while VRAM is free.** The fork already has this
(`--ctx-max`, `--ctx-grow-factor`, `--ctx-grow-headroom`, `llama_kv_cache::resize`). Start with
a small cache and the best weight layout (cpu4/cpu5).

**L2 - spill KV layers to host memory as the cache grows.** When a resize does not fit in VRAM,
reallocate some layers' grown K/V in host memory instead of failing (the same placement
`--kv-cpu-layers` does statically). `resize()` already reallocates per layer and copies the old
cells; it only needs to pick the buffer type per layer (host for the first k layers, k grown as
needed), using the fork's VRAM-fit check (`ggml_backend_set_vram_strict`,
`ggml_cuda_fits_in_vram`) rather than the WDDM report. Graphs are rebuilt after a resize anyway,
and the scheduler handles the streaming. Cost is known: ~0.28 ms per 1k filled tokens per
spilled layer.

**L3 - migrate weight blocks (dual residency).** Keep a host PQ2_0 copy of every block (all 64
blocks = ~6.2 GB RAM) plus PTQ1_0 in VRAM for the resident set. Evicting a block frees ~80 MiB
at once by switching that layer's graph to its host tensors; re-admitting it uploads ~70 MiB
from the mapped PTQ1_0 file (~6 ms). Needs per-layer VRAM buffers (today one buffer per buffer
type) and a loader that holds both variants (two GGUFs, or one GGUF with both tensor sets). No
state is touched. This is the dense-model version of the expert hot store.

### 11.3 Policy

Price every freed MiB of VRAM:

- a weight block on the CPU: ~4.5-6 ms/token per ~80 MiB, fixed, independent of the context;
- a KV layer in host memory: ~0.28 ms/token per 1k *filled* tokens, frees 2.2 KiB per
  *allocated* token (q8_0).

With a sized cache (allocation ~= fill, which is what L1's headroom gives) the two are close per
MiB at full fill, and KV wins whenever the cache is not full - and the measurement at 16.5k
favours KV by 1.8x. So: grow KV on the GPU (L1) -> spill KV layers (L2) -> only then move weight
blocks (L3), and prefer moving whichever is cheaper at the current fill. Shrink in reverse when
idle (the fork's refit-while-idle pattern), with hysteresis. Before a big prompt, grow once to
the known size instead of step by step (the server knows the prompt length before prefill).

### 11.4 Work items

| step | what | effort |
|---|---|---|
| a | `resize()` places grown layers in host memory when the VRAM-fit check fails (L2) | small |
| b | spill order and count from the policy above, logged per resize | small |
| c | move host layers back to the GPU on shrink / idle, with hysteresis | small |
| d | faster host-KV attention: CPU flash attention near RAM bandwidth, or reading pinned host KV straight from the GPU kernel instead of copying | medium |
| e | per-layer VRAM buffers + dual-residency loader + graph switch per layer (L3) | large |

With a, b and c, a single `cpu4pq2`/`cpu5pq2` file serves any context length: short chats run at
~19-20 t/s, long ones degrade by ~4.5 ms/token per 1k tokens instead of needing a reload.

## 12. Vision: `--mmproj-compute-lazy` (2026-09-19)

Bonsai mmproj-Q8_0: weights 600 MiB (kept in RAM with `--mmproj-weights-host`), encoder compute
buffer 288 MiB reserved by the warmup for the largest image, plus ~80 MiB for the encoder's own
CUDA backend (pool, cuBLAS). The warmup reserve does not shrink with `--image-max-tokens`.

`--mmproj-compute-lazy` (commit `148f4dd56`, cherry-picked to branch `mmproj-compute-lazy` off
master) frees the encoder scheduler and GPU backend after the warmup and after every encode and
re-creates them at the next encode, where a fresh scheduler sizes buffers to the actual image.
Encode transient above the LLM (llama-mtmd-cli, 1000x1000 image): +368 MiB non-lazy, +186 MiB
lazy (+99 at `--image-max-tokens 512`, +67 at 256).

The practical VRAM ceiling on this laptop is ~5.95 GB, and a spill does not recover: once an
encode pushes over it, text generation stays slow for the rest of the session.

Server, 1000x1000 image then text, `-np 1 -c 4096`:

| layout | text before | image turn | text after |
|---|---|---|---|
| cpu5/60, host weights | 19.6 t/s | 79 s | 8.7 t/s (spilled) |
| cpu5/60, host + lazy | 19.5 t/s | 68 s | 11.3 t/s (spilled) |
| cpu5/60, host + lazy + max 512 tokens | 19.6 t/s | 30 s | 11.3 t/s (spilled) |
| cpu6/59, host weights | 18.1 t/s | 70 s | 8.6 t/s (spilled) |
| **cpu6/59, host + lazy** | **18.1 t/s** | **21 s** | **17.7 t/s** |

Vision command (cpu6, lazy):

```
llama-server -m Bonsai-2-27B-PTQ1_0-cpu6pq2.gguf -ngl 59 --mmproj Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf --mmproj-weights-host --mmproj-compute-lazy -np 1 -fa on -c 4096 -ctk q8_0 -ctv q8_0 -b 512 -ub 128 -t 6
```

Qwen3.6-35B-A3B MoE on the master branch with the fitter: lazy frees ~273 MiB at idle, no
spill either way. Under the fitter that VRAM stays unused (it still reserves the projector's
worst case, which the lazy transient for a maximum-size image equals); using it needs the hot
store to take it and give it back around an encode (`PLAN-adaptive-mmproj.md`).

Open: at cpu5 even the +99 MiB transient spilled, so something else grows on an image turn
(likely the LLM compute graph for embedding input). Measure `sched_reserve` for an image batch.

## 13. KV spill on growth (2026-09-19, `PLAN-kv-host-streaming.md` item A)

With `--ctx-max`, `llama_kv_cache::resize()` places the cache before it moves it: a device keeps
all of its layers or none of them, and it keeps them while the free VRAM after the move is at
least `--kv-spill-margin MiB` (default 128). A shrink, or `llama_kv_unspill()` (the server calls
it when idle and before each prefill), moves them back, not within 60 s of a spill and only with
2x the margin free. resize() reads the cells both sizes share into host memory first, so the old
buffers go back before the new ones are taken - the device holds one copy of the cache, not two -
and a layer the device still refuses is placed in host memory. If the compute buffers cannot be
reserved after the move, the cache goes to host memory before they fall back there themselves.
One log line per resize: `kv resize 4096 -> 4864 cells, 1/16 layers in host memory, VRAM free 155 MiB`.

**The free figure has to be NVML, not `cudaMemGetInfo`.** On WDDM the CUDA figure is what is left
of the process' memory budget: it reads 0 as soon as the process is at its budget even while the
card has memory free (5130 MiB free at start, cpu6/59 at `-c 4096` asks for ~5230, so it reads 0
right after load while nvidia-smi shows 5.8 of 6.1 GB used). Every layer then looks like it does
not fit, and the first growth moved the whole cache to host memory - `--ctx-max` cost ~20% of the
decode rate at a context that used to stay on the GPU. `ggml_cuda_free_vram()` asks NVML (what
nvidia-smi reports, over all processes) and falls back to the driver figure; the strict VRAM check
and the placement both use it.

**All or nothing per device.** A mixed layout keeps the device layers *and* makes the scheduler
stage the host ones in a VRAM buffer of its own, so on a nearly full card it costs more than it
frees. At 8960 cells, 8.6k filled: 7 of 16 layers in host memory 123 ms/token, all 16 on the
device 62, all 16 in host memory 61.

Server, cpu6/59, `-c 4096 --ctx-max 32768`, one session, gen ms/token:

| prompt | cache | placement | gen |
|---|---|---|---|
| 4.7k | 4864 | GPU (1 layer refused) | 57.8 |
| 3.4k | 4096 (no growth) | GPU | 58.2 |
| 8.6k | 8960 | host | 85.9 |
| 16.5k | 16896 | host | 128.4 |

VRAM stayed at 5.87 GB or below. A fresh load at `-c 8960` with the cache on the GPU decodes at
70.9 at 8.6k filled, but *growing* into that state and keeping it there does not hold: the cache
takes the last VRAM and the compute buffers land in system memory (310 ms/token), which is what
the margin and the reserve guard are for.

Measured before the placement was rewritten (per-layer spill, `cudaMemGetInfo`, margin 256), kept
because it shows what a roomier card does - cpu11/54 has ~270 MiB free at load:

| layout | 2k | 8.6k | 16.5k | static layout at 16.5k |
|---|---|---|---|---|
| cpu5/60 | 55.0 | 96.0 (16/16 host) | **215** (compute buffer in sysmem) | - |
| cpu6/59 | 57.6 | 97.6 (16/16) | 131.2 (16/16) | 131.1 (`--kv-cpu-layers 16`) |
| cpu11/54 | 76.7 | 101.4 (11/16) | 142.8 (15/16) | - |
| cpu11/54, margin 64 | 76.3 | 90.3 (5/16) | 120.2 (10/16) | 121.1 (`--kv-cpu-layers 10`) |

Measuring this needs care: a server started within a few seconds of the previous one exiting runs
at a fraction of the rate (prefill 37 t/s against 206, decode 128 ms against 58) until the driver
has taken the old process' VRAM back. Wait for `nvidia-smi` to drop to idle between runs, and
repeat anything that looks like a cliff.

## 13b. Vision: the encode borrows the cache's VRAM (2026-09-20)

An image encode wants a few hundred MiB of VRAM while it runs (+186 MiB for 1000x1000 with
`--mmproj-compute-lazy`, section 12). Holding that open permanently is what the spill margin did:
with an mmproj loaded the cache moved to host memory one growth step earlier than without it, and
stayed there for the session. Now `llama_kv_spill()` moves the cache to host memory just before
`mtmd_batch_encode()` when the device has less than 384 MiB free, and `llama_kv_unspill(force)`
moves it straight back after - force skips the 60 s hold-off and the room-to-spare rule, since
this is the other half of a spill the server made itself.

The margin is 96 MiB, which is what separates the two outcomes on this card. Keeping a 4864-cell
cache on the GPU leaves 125 MiB free and runs; a 6656-cell one leaves 91 MiB and pages.

cpu6/59 with the mmproj, `-c 4096 --ctx-max 32768`, image first then growing text turns:

| turn | cache | placement | result |
|---|---|---|---|
| image (cold) | 4096 | spilled for the encode, back after | 8.7 s (27.5 s before) |
| text 4.7k | 4864 | GPU | 17.0 t/s (13.5 with margin 128) |
| image (same) | 4864 | spilled, back after | 2.2 s |
| text 6k | 6656 | host | 12.6 t/s (8.0 on the GPU - the cliff) |

Text without the mmproj at the same margin: 16.9 / 11.5 / 8.7 t/s at 4.7k / 8.6k / 16.5k.

## 14. Pinned host KV; zero-copy dropped (item B3)

Host KV layers (`--kv-cpu-layers` and spilled) are now allocated in the GPU's pinned host buffer
type (`CUDA_Host`) instead of plain CPU memory. The scheduler's per-step copy then DMAs from pinned
memory: **cpu6/59, 16 host layers, 16.5k: 131 -> 112 ms/token** (112.0, 111.8), prefill 185 -> 190 t/s.

Zero-copy was tried and dropped. A scheduler hook let the CUDA flash-attention node read host K/V in
place (no split input copy):
- vec kernel (decode): 918 ms/token. It has one block per Q head, so each KV row crosses PCIe 6x
  (GQA 6), with a read pattern made for VRAM.
- MMA kernel forced for host K/V (converts to F16 in one coalesced pass): 115.9 / 117.6 ms/token,
  slower than the pinned copy (112.0).
- It saves no VRAM. The CUDA compute buffer at `-c 32768` is 235 MiB **with the KV on the GPU too**:
  it is the F16 K/V conversion space of the flash-attention node (`ggml_cuda_flash_attn_ext_get_alloc_size`,
  ~4 KiB per cell), not staging. Section 10's note was wrong.

## 15. AVX-512 VNNI CPU decode attention (item C)

New `ggml_compute_forward_flash_attn_ext_gqa_chunk_q8_0` (x86, AVX-512 F/BW/DQ/VNNI; q8_0 K and V,
head sizes multiple of 64, DV <= 256): Q quantized once per call; scores as `dpbusd(q+128, k) -
128*sum(k)` with the correction shared by all heads, 16 rows reduced at once by a transposed sum;
vectorized softmax (`ggml_v_expf`); V block scales folded into the weights; DV in chunks of 64 with
named accumulators (MSVC keeps arrays of vectors in memory: the first version did a load + FMA +
store per FMA).

`test-backend-ops perf -b CPU`, head 256, 4 KV heads x 6, one query, 16 threads:

| KV | old gqa path | new |
|---|---|---|
| 4k | - | 0.37 ms |
| 16k | 4.0-4.2 ms (3.6 at boost) | **1.43-1.50 ms** |
| 32k | - | 2.7-2.9 ms |

Compute bound, not memory bound (4k in L3 has the same per-row cost; prefetch changes nothing).
Tiger Lake runs 512-bit FP on port 0 only: ~100 port-0 ops per row for scores (dpbusd, cvt, mul, fma
per head and block pair), ~112 for V. Target was 1.2 ms. Greedy `-ngl 0` output identical to the
old path.

In-model, decode attention of all 16 host layers pinned to the CPU (6 threads), cpu6/59, 16.5k:
117.4 / 119.5 ms/token vs 111.8 streamed from pinned memory. Before this kernel it was ~150.
Not kept (a 6-thread CPU at base clock does 16 layers in ~60 ms; the pinned copy takes ~55 ms).
Worth it only split with the GPU (item D).

## 16. Where a 16.5k decode goes (nsys, item B2 groundwork)

cpu6/59, 16 host KV layers (pinned), 16.5k filled, `llama-completion -n 64 --ignore-eos` under
`nsys profile -t cuda` (121 ms/token profiled, 112 unprofiled). Decode graphs appear in
`CUPTI_ACTIVITY_KIND_GRAPH_TRACE`, not `..._KERNEL`.

| per token | ms |
|---|---|
| GPU compute | 32 |
| host -> device copies (561 MB, 12.0 GB/s) | 47 |
| copies overlapped with compute | 0 |
| GPU idle (CPU weight blocks, per-layer syncs) | 42 |

- Async copies on the compute stream (skip the scheduler's full sync before a host -> device input
  copy): 111.5 vs 112 ms/token. Not kept.
- The plan's prefetch cannot overlap as written: layer L's KV store (a CPU split: k_cur/v_cur go to
  the CPU, set_rows, back) runs right before layer L's attention, and the copy has to follow the store.
  Nothing computes in between. Overlap needs the old cells prefetched earlier (during layer L-1) on a
  second stream into a second staging buffer (+36 MiB at 16.5k, +70 MiB at 32k: over the cliff on
  cpu6/59, so cpu7/58), and the new row written on the GPU into that staging copy as well as into
  host memory. That is explicit staging in the graph, not the scheduler's implicit input copy.
  Ceiling ~32 ms/token.

## 17. Phase 0 - original checklist

1. System prep: NVIDIA Control Panel -> *CUDA - Sysmem Fallback Policy* = *Prefer No Sysmem
   Fallback* (otherwise an overcommit silently pages VRAM over PCIe); move the desktop apps
   off the dGPU; plugged in, Windows *Best performance*.
2. Build A. Check `system_info` shows `AVX512_VNNI = 1`.
3. Full load attempt, read the ledger:
   `llama-cli -m Ternary-Bonsai-2-27B-PTQ1_0.gguf -fa on -c 4096 -ctk q8_0 -ctv q8_0 -fitt 256 -t 8 -n 64 -p hi`
   Record `CUDA0 model buffer`, KV, `llama_memory_recurrent`, `CUDA0 compute`, graph splits,
   and the `-ngl` the fitter chose.
4. `llama-bench` tg128 / pp512 at the fitter's choice, then +/-1 block, `-ub 128/256/512`.
5. Same with the C hybrid file, once it exists.
6. Watch `nvidia-smi -q -d PERFORMANCE` during tg for thermal / power slowdown.

## 18. Ternary-Bonsai-2.5-27B, and the PrismML kernels we do not have (2026-11-30)

Files: `prism-ml/Ternary-Bonsai-2.5-27B-GGUF` (PTQ1_0-mtp, PQ2_0-mtp, mmproj-Q8_0) in HF_HOME. Harness and raw results: `I:\Kyle_Shepherd\toolbag\bench\bonsai25` (`bench.py`, `matrix1/2.out`, `kernels.txt`). Hybrids: `I:\Kyle_Shepherd\models\bonsai\Bonsai-2.5-27B-mtp-cpuNpq2.gguf`, N = 4-10. Reference build: detached worktree `I:\Kyle_Shepherd\opt-llama-prism` (prismml/prism 43f31f400, same flags as build-cuda). master and build-cuda were not changed.

### 18.1 What changed in the model

Same arch, 64 blocks, Hadamard fold and PTQ1_0 / PQ2_0 formats, so it loads on our build with no code change and answers correctly. New: one MTP block (blk.64, Q4_0, 228 MiB). **`-ngl` is now `66 - N`** (it was `65 - N`), because the MTP block counts as a layer. Without `--spec-type draft-mtp` the block is not loaded. Only two easy chat questions were checked, not quality.

### 18.2 Kernels, ours vs PrismML (this laptop, `test-backend-ops perf`)

GPU, means of 2 runs per build (ABBA). PQ2_0 is equal in both builds (control):

| PTQ1_0 m x k | n=1 ours / theirs | n=2 | n=4 |
|---|---|---|---|
| 10240 x 5120 | 60 / 54 us | 102 / 57 | 176 / 73 |
| 17408 x 5120 | 101 / 90 | 172 / 96 | 298 / 121 |
| 5120 x 17408 | 93 / 91 | 150 / 105 | 264 / 161 |

Cause: the planar activation layout and 2D kernel in `mmvq-ptq1_0.cuh` (5244ceade1, 668256445 for sm_86). It replaces our section 6 work.

CPU, one pass per build (test-backend-ops printed some cases more than once):

| 17408 x 5120 | n=1 ours / theirs | n=2 | n=4 |
|---|---|---|---|
| PTQ1_0 | 15029 / 934-1035 us | 27131 / 1840-1900 | 52631 / 3571-3672 |
| PQ2_0 | 742 / 707-713 | 1482 / ~800 | 2791 / 1743-1810 |

Causes: AVX-512 VNNI PTQ1_0 dot (30bc022181), and a PQ2_0 tile in `llamafile/sgemm.cpp` that unpacks a row once for all columns. Our 4-row kernel (section 7) does one column at a time, and wins nothing over theirs at n=1.

### 18.3 Whole model (`-c 4096`, q8_0 KV, `-ub 128 -t 6 -np 1`, 300 tokens, the cpu5 ours row 400)

t/s, range over greedy and sampled. Runs were sequential, not interleaved, and the laptop drifts by about 10% (our cpu4 gave 20.5-20.9, then 18.3-19.9), so only large gaps count.

| build and layout | code | prose |
|---|---|---|
| Bonsai 2, ours, cpu5 hybrid (400 tokens) | 17.7-17.9 | 17.3-17.4 |
| 2.5, ours, cpu5 / cpu4 hybrid | 16.9-17.1 / 19.4-20.9 | 16.8-17.1 / 18.3-20.8 |
| 2.5, theirs, cpu5 / cpu4 hybrid | 18.2-20.0 / 21.9 | 18.3-18.4 / 21.3-21.4 |
| **2.5, theirs, stock PTQ1_0 file, `-ngl 62`** | 20.6-20.8 | 20.2-20.5 |
| 2.5, theirs, stock PTQ1_0 file, `-ngl 61` | 17.0-17.1 | 17.0-17.1 |
| MTP n_max 1, cpu10 hybrid, ours | 12.4-13.5 | 10.7-10.8 |
| MTP n_max 1, cpu10 hybrid, theirs | 19.4-20.0 | 15.0-16.2 |
| MTP n_max 1, cpu9 hybrid, theirs | 19.8-21.6 | 14.8 |
| MTP n_max 1, cpu7 hybrid, `-ot blk\.64\.=CPU`, theirs | 20.6-20.9 | 17.3-18.3 |
| MTP n_max 1, stock file, `-ngl 56`, theirs | 10.0-11.7 | 10.3-10.7 |

- **The stock file works with their CPU kernel**: at 4 CPU blocks it is about 5% slower than the hybrid. It falls behind with more CPU blocks, and most with MTP, because PTQ1_0 has no multi-column CPU kernel.
- **MTP does not pay here yet.** Acceptance is good (code 0.84-0.89, prose 0.56-0.68), but MTP needs about 425 MiB: head 228, one extra copy of the recurrent state 150 per draft token, KV and compute about 48. That puts 3-6 more blocks on the CPU. Best MTP is about equal to no MTP on code and slower on prose. Head on the CPU plus their kernels is the best trade found.
- Out of memory in the PrismML build: n_max 2 at cpu10, cpu8 with the head on the GPU, cpu6 with the head on the CPU. Not tried: n_max 2 at a looser split, our kernels plus theirs together, MTP with context growth, vision, long context beyond 8.3k, quality.

### 18.4 Context growth

The "different model file per context size" scheme is section 11.1. It was rejected, not built. Section 13 (KV spill in one process) is what runs. Retested on 2.5: our build, cpu6, `-ngl 60 -c 4096 --ctx-max 32768`, 8259-token prompt. The cache grew 4096 -> 8448 cells with 1/16 layers in host memory in the 3 runs with resize logs. Decode was 15.4 (32 tokens), 14.7 and 14.6 t/s (128 tokens). **One more run fell to 3.4 t/s (293 ms/token).** It had no resize log. The figure matches the section 13 cliff (310 ms/token, compute buffers in system memory), but the cause was not proven. `--kv-cpu-layers 16` (static, `-c 32768`) gave 10.9 t/s. So the spill margin is not always enough.

With their PTQ1_0 CPU kernel, L3 (section 11.2) gets simpler: the mapped PTQ1_0 file is itself the host copy of every block, so no second file, no PQ2_0 set and no repack step. Evicting a block means using the mapped tensor; taking it back means uploading it. It still needs per-layer VRAM buffers and a graph switch, and rounding still differs between CPU and GPU (11.1 item 6).

### 18.5 Other ideas, from the web and PrismML commits (not measured here)

- 872dab5ef6: PTQ1_0 MMQ scales once per 128-block, +3.6% prefill (RTX 4070). 3aed882793: `ncols2 = 2` flash attention at GQA 6, +7% prefill at 32k and +15% at 98k (RTX 4070). Neither is bit-identical.
- `LLAMA_MTP_PREFILL_LEAN=1` (05648dc1e1): overlaps the MTP catch-up with the next prompt batch. Only matters if MTP is used.
- KV below q8_0 (`pq2_0m`, q5_1, q4_0 with `--kv-mean-center`) is what most 8-10 GB users run. q4_0 is already rejected on quality, so it would need a quality test first.
- ATSInfer (arXiv 2607.10183v2, RTX 3060 6 GB + i7-11800H, close to this laptop): tensor-level placement by measured ms saved per MiB, with a cost for each CPU/GPU switch, and weight copies overlapped with compute. Up to 3.29x decode over llama.cpp, but the dense-only numbers were not readable. The placement idea is a cheap `-ot` experiment; its gain for about 5 CPU blocks is unknown.
- FairyFuse (arXiv 2604.20913): masked AVX-512 add/sub. Different weight format and a 48-core Xeon, and its 29.6x is against a 1-thread FP32 baseline. Not worth porting.

### 18.6 Recommended order

1. Port the two CPU pieces (PTQ1_0 AVX-512 dot, PQ2_0 `sgemm` tile). Small and isolated. They make the single stock file usable and cut the cost of extra columns on PQ2_0 CPU blocks.
2. Port the planar PTQ1_0 GPU kernel for sm_86. It is large (about 900 lines plus the activation layout) and arrived in a 60-file commit, so port the kernel only, not the commit. It replaces section 6.
3. Retest MTP with both, head on the CPU, n_max 1.
4. Find the intermittent growth cliff (log free VRAM and where the compute buffers land), then decide on single-file L3.

## 19. Kernels ported, and weight streaming (2026-11-30, branch `bonsai25-kernels`)

Worktree `I:\Kyle_Shepherd\opt-llama-bonsai25`, off master a5a1c0cb5, **not committed**. `build-cuda` there is the final build. This replaces 18.6 items 1-3. The numbers below come from runs that `guard.py` marked clean, unless noted. Another agent's kernel tests overlapped the first full-model runs; those results are in `bench/bonsai25/contaminated-2026-11-30` and are not used. The section 18 runs had no guard, so the 3.4 t/s growth run in 18.4 may also have been another process.

### 19.1 Kernels

- **CPU PTQ1_0**: AVX-512 and AVX2 dot from 30bc022181, plus a 4-row x 1-4 column AVX-512 kernel (ours) that decodes the weights once for all columns.
- **CPU PQ2_0**: our 4-row kernel now takes 1-4 columns. PrismML's fast path for widths that are a multiple of 256 (all the widths we timed) uses Q8_K activations (one scale per 256 values instead of 32), so the 18.2 speeds are not at equal precision. It was not ported; both kernels stay on Q8_0.
- **GPU PTQ1_0**: PrismML's dedicated planar 2D kernel (`mmvq-ptq1_0.cuh`), without its L2 prefetch and batch-invariant mode, for plain 2D matmuls of up to 5 columns on Turing and newer. Planar activations hold an exact integer sum, block_q8_1 holds d*sum, so one check selects both the layout and the kernel. Only sm_86 was built and measured: the 1660 Ti server is untested.
- **GPU PTQ1_0 prefill**: bdc23b56b (branch-free MMQ tile loader, Ampere tile sizes).

us, 17408 x 5120 unless noted, best of 2 (GPU) or 3 (CPU) interleaved rounds:

| kernel | columns | before | now |
|---|---|---|---|
| CPU PTQ1_0 | 1 / 2 / 4 | 14632 / 26879 / 53172 | 722 / 1039 / 2024 |
| CPU PQ2_0 | 2 / 4 | 1481 / 2866 | 1053 / 1775 |
| GPU PTQ1_0 | 1 / 2 / 4 | 98 / 168 / 291 | 89 / 94 / 119 |
| GPU PTQ1_0, 4096 x 14336 | 5 / 8 / 512 | 192 / 401 / 4349 | 127 / 155 / 2269 |

The 8 and 512 column rows are MMQ. At 8 columns the planar kernel took 236 us against 155 for MMQ (no guard on that test), so the limit of 5 is our own measurement; 6 and 7 were not compared. CPU PTQ1_0 is now as fast as PQ2_0: **no more hybrid files, use the stock PTQ1_0 file at any `-ngl`**.

### 19.2 `--stream-weights N` (from ATSInfer, arXiv 2607.10183v2)

For dense models the paper hides weight uploads behind compute. Its latency model adds up the op times: the CPU and GPU do not compute at the same time, and no op is split. Of its parts, only overlapped uploads are built here. Its placement solver, per-step schedule and load-aware re-planning are not: N is fixed at load and the layers are evenly spaced.

- N `ffn_down` weights of evenly spaced GPU layers go to pinned host memory, also with mmap. They get `GGML_TENSOR_FLAG_STREAM`, so their matmul runs on the GPU at every batch size. ffn_down because a split between gate and up breaks their fusion.
- They use the `-epf` slots (2 x 18.6 MiB, second CUDA stream), now also for `MUL_MAT`. Their Hadamard tensors stay in VRAM. Each weight adds one graph split.
- The first weight of the next graph is uploaded at the end of the current one: +4% (27.6 against 26.5 t/s, ABBA, 2 of 4 runs flagged for the Claude app, +4.9% on the clean pair).
- One GPU only. Without prefetch or with `--no-op-offload` the weights are computed on the CPU (the `--no-op-offload` case was run and works).

Full model, stock file, `-c 4096`, q8_0 KV, `-ub 128 -t 6 -np 1`, 300 tokens, t/s over code and prose, greedy and sampled:

| layout | t/s |
|---|---|
| no streaming, `-ngl 62`, 4 runs | 20.1-22.1 |
| **`-ngl 66 --stream-weights 20`, final upload scheme** | **27.0-28.2** |
| `-ngl 65 --stream-weights 16`, before early upload | 27.0-27.2 |
| `-ngl 66 --stream-weights 24`, before early upload | 23.6-24.2 |
| MTP n_max 1, no streaming, head on the CPU, `-ngl 59` | 17.2-20.2 code, 15.2-16.9 prose |
| MTP n_max 1, streaming, 3 layouts | 24.1-24.6 code, 20.3-22.3 prose |

PCIe is the limit now (20 weights = 372 MiB = ~32 ms of ~36 ms per token): use the smallest N that fits. **MTP still loses**, because its VRAM means more weights to stream. Out of memory: MTP 1 with the head on the CPU at `-ngl 66` and 32 weights, MTP 2 at `-ngl 66` and 40.

```
llama-server -m Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf -ngl 66 --stream-weights 20 -fa on -c 4096 -ctk q8_0 -ctv q8_0 -b 512 -ub 128 -t 6 -np 1
```

### 19.3 Context growth: streaming loses once the KV cache spills

`-c 4096 --ctx-max 32768`, 8259-token prompt, 128 tokens, 2 runs each:

| layout | short prompts | at 8.3k |
|---|---|---|
| `-ngl 60` (6 CPU blocks), no streaming | 15.8-18.0 | **15.8-16.0**, 1/16 KV layers in host memory |
| `-ngl 66 --stream-weights 28` | 19.5-20.0 | **10.2-12.2**, 16/16 KV layers in host memory |

The cache first grew on the GPU with ~180 MiB free. About 0.3 s later all 16 layers moved to host memory, so KV and weights then both used PCIe. The logs do not say what triggered the move; the likely cause is the compute buffer reserve of section 13. None of these 4 runs showed the 3.4 t/s cliff. Prefill at 8.3k is 344-379 t/s, against 185-214 in the four section 18 growth runs: the same layout without streaming, on the old kernels.

### 19.4 Checks

- Greedy output (120 tokens, one prompt, `-ngl 61`) is byte-identical with 0, 4 and 18 streamed weights. This was not compared with the old kernels: the GPU kernel adds in another order, so it can differ in rounding.
- `test-backend-ops` MUL_MAT, MUL_MAT_ID and MUL_MAT_VEC_FUSION on CUDA0 and CPU: all pass, with new PTQ1_0 / PQ2_0 cases at K = 5120 and 17408, 1-8 and 64 columns, 131 rows, and the fused gate. `test-quantize-fns` passes.
- Not done: the full ctest suite, perplexity / KLD, vision, AVX2-only and Turing builds, prompts beyond 8.3k. MoE with `-epf`: see 19.6.

### 19.5 Next

1. Make streaming and growth work together: pick N together with the KV size, or stream more weights as the cache grows instead of spilling the KV cache. That needs weights that can move at run time (L3, section 11.2; the mapped stock file is already the host copy).
2. Compute on the CPU and GPU at the same time (row split of one matmul): neither this nor ATSInfer does it. It needs a sync per split op, and with no CPU blocks left at short context there is little CPU time to win back. It only makes sense where CPU blocks remain, so measure first.
3. Before merging: the KLD check, the server build, and 35B speed on an idle machine (19.6).

### 19.6 Qwen 35B check (2026-11-30)

`qwen35.sh` / `qwen35.py`, UD-Q4_K_S, old = master (`build-lease`), new = this branch.

- **Output**: `-ehs 0 -cmoe`, no MTP, `-ub 4096 -epf 2`, greedy. The 7505-token prompt (96 tokens) and the code prompt (300 tokens) are byte-identical. Both builds allocate the same 2 x 144 MiB prefetch slots. No CUDA errors or asserts in any log.
- **Speed is not settled**. Usual flags but no mmproj or loop guard (MTP, hot store, `-ubg 512`), old / new / new / old: prompt 907 / 975 / 1033 / 1023 t/s, code 32.6 / 36.1 / 32.1 / 32.4 t/s. No sign of a slowdown there. In the exact runs code was 28.5 (old, clean) against 25.0 t/s (new, flagged). The last five of the six runs, all the speed runs included, overlapped six Claude Code processes that used one core each, from about 15:42. Repeat on an idle machine.
- With MTP and the hot store the output differs between runs of one build too, so those runs only show that this path works, not that it is exact.

### 19.7 How far from the limit (estimates, except where marked measured)

- No part of the model is freed and replaced. The resident weights stay in VRAM. Two 18.6 MiB slots take turns, and the same N weights are uploaded again for every token. The layers are not tuned: N is set by hand and they are evenly spaced from the layer count alone (N = 20: 1, 4, 8, 11, ... 59, 62). Speeds are never measured at startup. One upload takes ~1.6 ms, and the GPU takes ~1.5 ms for the ~3.2 layers between two streamed ones. The streamed weights are spread over the model, so PCIe limits the whole token, not its end. To stream only the last blocks behind all the earlier compute, the buffer would have to hold them all, which saves nothing.
- Free window: GPU time with all 64 blocks on the GPU is ~29-31 ms (25.8 ms measured with 52 blocks, section 6, scaled and with the new kernels), so PCIe at 12 GB/s can hide ~350 MB. That is about 4 blocks, and N = 20 (390 MB) already uses it. At 4k we are at ~36 ms, so at most ~20% is left.
- Beyond the window, a block (85 MB) costs ~7 ms over PCIe, or ~4-5.5 ms on the CPU (from `-ngl` steps, with drift). So the CPU is the better place for it. **CPU blocks and uploads do not overlap today** (checked in the code): `-ngl` puts the CPU blocks first, the first streamed weight is already in its slot from the end of the last graph, and the second upload starts only after the first streamed matmul is launched. So PCIe is mostly idle during the CPU blocks. To overlap them, spread the CPU work between the streamed layers, one tensor at a time (for example some `ffn_down` on the CPU with `-ot`: ~19.5 MB, ~1 ms, against ~1.6 ms per upload). This adds syncs and activation copies. With two slots at most one or two uploads can be ahead. Tested in 19.8.
- The CPU kernel is not at 40 GB/s. PTQ1_0 is ~27 GB/s in test-backend-ops (19.5 MB in 722 us, measured). That matrix fits in the 24 MB L3, so this is compute speed, not DRAM speed. From the block cost above it is ~15-21 GB/s in the model, with the block's other CPU work included.
- PCIe uploads also read DRAM (~12 GB/s), so both paths share the ~40 GB/s working figure. A firm DRAM limit was not measured. With N = 20 and no CPU blocks the average is ~11 GB/s (390 MB per ~36 ms). The 27 + 12 = 39 GB/s sum (or 15-21 + 12 = 27-33 with the in-model figure) only counts while both paths run at once. At 40 GB/s, DRAM limits a token of ~30 ms only above ~1.2 GB read per token. At 8.3k it is ~0.56 GB. The KV adds ~35 MB per 1k tokens, so the crossover is roughly 27k, later if the GPU time grows with the context. While the GPU computes, most of the DRAM bandwidth is idle: only a row split (CPU and GPU on the same op) could use it, at the cost of syncs.
- (Superseded by 19.8: 31 weights, ~604 MB, were streamed, not 560 MB. Measured: 53 ms all streamed, 52.6 ms with 2 CPU blocks first.) 8.3k is not at the limit. Best measured before 19.8: 62-63 ms (`-ngl 60`). Keeping the KV on the GPU leaves ~560 MB off the GPU (slots included): ~47 ms if all of it is streamed, ~42 ms with 2 CPU blocks first (10 ms, then ~32 ms of streaming, no overlap), if the GPU time does not grow much with the context.

### 19.8 CPU work spread between the streamed layers (2026-11-30)

`spread.py`, `spread.out`, `spread2.out` in `bench/bonsai25`. S+C = S streamed `ffn_down` weights plus C other `ffn_down` matmuls on the CPU (`-ot`), spread between them, `-ngl 66`. Each one takes 18.6 MiB out of VRAM either way, so configs with the same total free the same weight VRAM (0+20 also has no slots). No code change. All 8.3k runs and all six first-round 4k runs are clean in guard.py.

4k (`-c 4096`, total 20, ms/token over 4 prompts): **20+0 35-36 (2 runs)**, 16+4 37, 12+8 40, 8+12 42-45, 0+20 51-53. **No gain at 4k.** An extra 18+2 run (36.7-37.0) was flagged (search indexer), and its 20+0 reference overlapped another llama-server, so neither is used.

8.3k (`-c 8960`, the whole KV on the GPU, total 31, 8259-token prompt, 128 tokens):

| config | long prompt, ms per run | mean | short prompts, mean |
|---|---|---|---|
| **23+8** | 48.7, 50.8 | **49.8 (20.1 t/s)** | 47.5 |
| 25+6 | 49.4, 51.4, 51.4 | 50.7 | 48.2 |
| 21+10 | 48.9, 51.1, 54.4 | 51.5 | 47.3 |
| `-ngl 64` (2 CPU blocks first), 23 streamed | 52.6 | 52.6 | 52.2 |
| 17+14 | 53.0 | 53.0 | 48.4 |
| 31+0 (streaming only) | 53.0, 53.3 | 53.1 | 53.2 |
| `-ngl 59` (7 CPU blocks first, no streaming) | 70.2 | 70.2 | 67.5 |

- The best mixes are ~3-6% faster than streaming only on the long prompt and ~10% on the short ones. 23+8, 25+6 and 21+10 are within noise of each other. 31+0 and the two CPU-blocks-first rows only ran in round 1. The second round was ~2 ms slower on the two mixes that ran in both, so the long-prompt gain may be understated.
- The fixed `-c 8960` layout, with the KV on the GPU, gives most of the gain: 31+0 is at 53 ms, against 62-63 ms for growth with `-ngl 60` and 82-98 ms for growth with 28 streamed weights (19.3). 23+8 is ~25% faster in t/s than the 16 t/s of 19.3. They are different layouts: 19.3 grew from 4k.
- The optimum is where the balance estimate puts it. Uploads at 1.6 ms each and compute at ~30 ms GPU + ~1.1 ms per CPU matmul (0+20 at 4k: 52 - 30 = 22 ms for 20): 31+0 = 50 / 30, 25+6 = 41 / 37, 23+8 = 37 / 39, 21+10 = 34 / 41, 17+14 = 28 / 45 (uploads / compute, ms). This fits overlap, but it does not prove it: no timeline was recorded.
- 23+8 is still ~8-12 ms above the 39 ms that perfect overlap would give. Not profiled. Likely causes: syncs and activation copies at each CPU matmul, the GPU time growing with the context, and **the scheduler keeps only one upload ahead, whatever the number of slots** (the next upload is issued after the launch of the current streamed matmul), so PCIe can go idle while the host waits for a CPU matmul. This also means that `-epf 3` (19.2, 22 weights) did not look further ahead.

8.3k layout, 23+8 (the KV stays on the GPU: use it with a fixed `-c`, not `--ctx-max`):

```
llama-server -m Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf -ngl 66 --stream-weights 23 -ot 'blk\.(3|11|19|27|35|44|52|60)\.ffn_down\.weight=CPU' -fa on -c 8960 -ctk q8_0 -ctv q8_0 -b 512 -ub 128 -t 6 -np 1
```

Next: upload up to (slots - 1) weights ahead and profile one 23+8 token with nsys. Each extra slot takes 18.6 MiB, so one more tensor leaves VRAM (~1.1-1.6 ms). Then derive S and C at load from the VRAM and the measured upload, GPU and CPU times.

### 19.9 Deeper upload lookahead and kernel copies: built, measured, dropped (2026-11-30)

All the runs of 19.9 - 19.11 that went through guard.py were flagged. In all of them one foreign Claude process used one core (pid 40852, started 16:02). Every arm of a comparison had that load. Other flags are named where they apply.

- **Deeper lookahead**: queue each upload as soon as the split that last read its slot is launched (the upload waits on the GPU), so two uploads are queued with two slots. Output identical (`lookcheck.py`), but slower in every layout: 8.3k 23+8 48.4 -> 58.5 ms, 31+0 55.1 -> 56.3, 4k 20+0 36.3 -> 38.8 (2 runs per arm, mirrored order).
- **Why, part 1 (measured, `copytrace.py`, nsys)**: the weight uploads and the small copies share one copy engine, as ATSInfer says. The small uploads (median 20 KiB, 5 us each, 19 per token at 23+8) waited 2.1 ms per token before and 11.7 ms with the deeper queue. The token got 10.0 ms longer.
- **Kernel copies** for small uploads, and for downloads up to 2 MiB (the fork already had them up to 256 KiB), remove that wait: 58.5 -> 51.5 ms with the deeper queue. With one upload ahead they change nothing that can be measured (4k, 8.3k, 16K, 32K). Deeper + kernel copies is still 1-3 ms slower than one upload ahead. The rest is not explained.
- Both were removed. Copy of the lookahead: `bench/bonsai25/ggml-backend.deep-lookahead.cpp`.
- Where a 23+8 token goes (`idle.py`, one upload ahead + kernel copies, `-c 4096`, nsys): 45.5 ms = GPU and uploads both busy 23.5, only GPU 5.3, only uploads 13.6 (the GPU waits for the CPU or for an upload), neither 3.1. GPU work 28.8 ms, uploads 37.1 ms. The totals are balanced (28.8 + 8 CPU matmuls = ~37.6). The ~8 ms above that are waits at single steps.

### 19.10 16K and 32K: keep the KV in VRAM (2026-11-30)

`big.py`, fixed `-c`, long prompt, 128 tokens. S+C as in 19.8, +F = layers of those C with the whole FFN (gate and up too) on the CPU. All 16 runs fit.

| `-c 16896`, 15804 tokens | ms | | `-c 32768`, 31159 tokens | ms |
|---|---|---|---|---|
| **31+16** (2 runs) | 57.3, 60.2 | | **40+24+8** (2 runs) | 103.5, 105.1 |
| 23+24 | 67.6 | | 32+32+8 | 104.5 |
| 39+8 | 71.0 | | KV in host memory, 22+0 | 145.2 |
| KV in host memory, 17+0 | 89.5 | | KV in host memory, 14+8 | 146.7 |
| KV in host memory, 10+8 | 94.8 | | KV in host memory, 6 CPU blocks, no streaming | 167.6 |
| KV in host memory, 6 CPU blocks, no streaming | 115.3 | | | |
| 12 CPU blocks first, no streaming | 117.3 | | | |

- Moving weights out beats moving the KV out: 2.0x at 16K and 1.6x at 32K against the KV in host memory with 6 CPU blocks.
- But not for an empty cache. At `-c 32768` a short prompt takes ~95-98 ms with 40+24+8 (the weights are out for nothing) and 44 ms with the KV in host memory and 22+0. So the cache has to grow with the fill.
- **The balance formula** (T tensors out, u ms per upload, c ms per CPU matmul, G ms GPU work): `C = (T*u - G)/(u + c)`. With u 1.63, c 1.1 and G ~30 ms it gives ~1 of 20 at 4k (best measured 0), 7.5 of 31 at 8.3k (best 8) and 17 of 47 at 16K (best of three: 16; 8 off in either direction costs 9-12 ms). At 32K (~80 out, ~35 on the CPU) the two mixes were equal, and ~25 ms slower than the formula's time.

### 19.11 `--stream-weights auto` (2026-11-30)

`src/llama-weight-tier.{h,cpp}`, the dense counterpart of the hot store. It is opt-in, and `--stream-weights N` still works.

- **Weights**: the 64 ffn_down, plus the gate and up of 16 layers (with those the whole FFN goes to the CPU), 96 in all. All have a copy in pinned host memory (~1.8 GiB). The context puts as many as fit into VRAM.
- **Order out of VRAM**: bit-reversed layer numbers, so those that are out are spread over the model for every count, and no resident weight has to move.
- **VRAM**: CUDA rounds each allocation up to 2 MiB. One weight alone wastes ~1.4-1.6 MiB (~60 MiB for 44 weights, `granularity.py`), so they are allocated in threes (0.2 MiB wasted), with at most one smaller group. 288 MiB stay free.
- **Split**: u, c and G are measured at context creation with the real weights: uploads, 8 different weights in one graph on the CPU (larger than the L3) plus 0.25 ms for the round trip, and 65 against 1 GPU matmuls, scaled to the weight bytes that the GPU reads (+12%). Measured: u 1.60-1.66, c 0.89-1.23, G 26.6-26.7 ms (nsys 28.8). The 0.25 ms and the 12% are set by hand. The formula is applied again whenever the number of weights out changes.
- **Hooks**: `shrink_expert_hotstore`, `drop_expert_hotstore_slots`, `refit_expert_hotstore` and `free_expert_hotstore_bytes` work on the weights when there is no hot store. So KV growth, compute buffers and the draft context use it without new growth code. The KV goes to host memory only when no weight is left to move out (not reached in the tests).
- **Shrink**: ggml-alloc never makes the compute buffers smaller. After a shrink from 31k the weights came back 10-12 short of the start. Now a shrink frees the CUDA scratch pool and makes a new scheduler before the weights come back (64 back of 69 at the start).

`auto.py`: one server, `-c 4096 --ctx-max 40960`, greedy, 160 tokens per request, ms per token. base = `-ngl 60 --ctx-max`, the old way (1 run). auto2 and auto3 were built before the shrink fix.

| step | base | auto2 | auto3 | auto4 | auto5 |
|---|---|---|---|---|---|
| short | 63.5 | 44.8 | 41.8 | 46.0 | 44.5 |
| 3.4k | 65.2 | 45.7 | 43.1 | 47.1 | 45.9 |
| 8.3k | 66.3 | 59.2 | 55.3 | 55.1 | 60.7 |
| 15.8k | 119.3 | 72.4 | 69.8 | 71.5 | 85.3 |
| 31k | 164.6 | 116.2 | **158.7** | 119.6 | **160.7** |
| short again | 65.6 | 52.5 | 51.5 | 48.8 | 46.2 |

- auto is faster than base in all steps of all four runs. The KV stayed in VRAM (0/16 layers in host memory) up to 31488 cells. base moved it all out from 15.8k. A grow took 120-420 ms.
- **Not explained: 31k took 116-120 ms in two runs and 159-161 ms in two.** Both slow runs had 43+41 (10 whole-FFN layers), the fast ones 41+45 and 45+39. The simple timing model in `layout.py` gives all three the same time (~102 ms). In auto5 the 8.3k and 15.8k (31+23) steps were slow too, and Firefox was flagged once. So it can be the split or the load on the machine. Next: force one exact split and repeat it on an idle machine. Until then the margin stays at 288 MiB. auto uses ~100 MiB less VRAM than the hand-tuned runs, so a smaller margin could keep ~5 more weights in VRAM.
- Against the hand-tuned layouts: 36 ms (4k), 48-51 (8.3k), 58.8 (16K) and 104 (32K). Other programs held 220-310 MiB of VRAM at the start of the auto runs, against ~120-240 in the hand-tuned ones. With the larger margin this leaves more weights out of VRAM (25-29 instead of 20 at 4k). A first auto run while PrusaSlicer used the GPU and 1.7 cores (auto1: 506 MiB in use, 40 weights out at 4k) is not used here.

**Checks** (final build):
- `tiercheck.py`: 5 greedy requests (short, 3.4k, 8.2k, short, 8.2k), auto with `LLAMA_DEBUG_WEIGHT_TIER_NO_CPU=1`, against a fixed `--stream-weights 64`. All 5 texts are byte-identical while the weights move at each growth and shrink. Before the shrink fix it passed too. Without the switch, CPU matmuls can round differently, so auto is not compared bit for bit.
- `lookcheck.py`: all 9 runs identical (fixed N of 1-30, 2-4 slots, 23+8). Its "old / new lookahead" arms are the same code now.
- Not run on the final build: `test-backend-ops` (the CUDA and CPU kernels did not change since 19.4), the 35B (its hot store path has new `if (weight_tier)` checks, and 19.6 was before this), MTP with auto, the 1660 Ti, KLD. Vision with auto: 19.13.

### 19.12 Next

1. Find the 31k cause: force exact splits (a debug override of S and C), repeat each on an idle machine, then take an nsys trace of a slow one. Then try a smaller margin.
2. Split the waits at single steps (19.9, ~8 ms at 23+8): the GPU idles while the CPU works on a matmul. Splitting its rows between the CPU and the GPU would use that time.
3. Before merging: the 35B with `-epf` again, MTP with auto, KLD, the server build.

### 19.13 Vision with `--stream-weights auto` (2026-11-30)

`vision.py`: one server (`-c 4096 --ctx-max 40960`), Ternary-Bonsai-2.5-27B-mmproj-Q8_0 (600 MiB of weights). Text, a 640x488 photo (329 prompt tokens), text, a 1500x1500 drawing (2235), text, 8.3k of text + the photo, text, and text after 4 s idle. 120 tokens per reply, thinking off, NVML used memory sampled at up to 20 Hz (the whole card). `none` = the same server without mmproj, with text prompts of about the same length instead of the images (322 and 2040 tokens). Every run was flagged for Claude process 40852 (one core), none5 also for Firefox. Other programs held 405-497 MiB of the card before each server started.

**What was wrong**
- `llama_expert_hotstore_free_bytes()` returned -1 for the weights, so `vram_step_aside::restore()` did not put them back after the encode. They came back before the reply, but only after the image tokens were processed (6.4 s at the big image). Now it and the refit return the number of weights in VRAM.
- It took 192 MiB more than the encode asked for. Now exactly what is asked.
- After the first image 3-4 weights (66 -> 62) stayed out for good: less than the 288 MiB margin was free by then (the CUDA scratch had grown), and the refit wanted the whole margin back. Replies after it took 50-54 ms per token. Now the weights go back to the number before the encode as long as 192 MiB stay free. Growth and shrink clear that number, and so does every refit.
- With the projector in VRAM (the defaults): first an abort at load (no VRAM left for it). With room made for its size + 128 MiB it started, but its 331 MiB compute buffer still did not fit. The load only logged that, and the server died at the first image. It was also slow: 37 weights in VRAM, 70 ms per token. **Now `--stream-weights auto` turns on `--mmproj-weights-host` and `--mmproj-compute-lazy` itself, and logs it.** This also overrides `--no-mmproj-weights-host` and `--no-mmproj-compute-lazy`. Not fixed: the same crash is still possible without auto, when VRAM is tight and the projector stays in VRAM.

**After the fixes** (none4, none5 / lazy4, lazy5 with both options on the command line / res3 without them, on the final build):

| reply after | none, ms per token | with mmproj | res3 |
|---|---|---|---|
| text 1 (no image yet) | 43.8, 45.3 | 46.7, 45.1 | 44.6 |
| small image | 44.8, 44.8 | 47.1, 46.0 | 45.4 |
| text 2 | 44.4, 45.0 | 46.3, 46.2 | 44.6 |
| big image | 44.4, 46.0 | 47.3, 46.0 | 46.6 |
| text 3 | 43.3, 44.8 | 46.9, 45.7 | 44.7 |
| 8.3k + image | 55.2, 60.5 | 57.5, 57.6 | 54.2 |
| text 4 | 55.4, 47.5 | 46.5, 46.5 | 47.0 |
| after 4 s idle | 53.7, 46.4 | 48.7, 48.7 | 47.0 |

- **The projector takes no measurable VRAM while the model generates.** Used memory during the replies: none 5827-5920 MiB, lazy4/5 5854-5908, res3 5852-5918. One exception: 5959 during the reply to the big image in res3 (it fell back to 5918 in the next step, cause not known). In res3 all 69 weights are in VRAM before the first image and after the first two. With the long prompt it is 57 before and after that image.
- **An encode borrows VRAM for a moment.** Photo: 63 MiB used, 4 weights out (69 -> 65) and back, encode 0.26 s, restore 19 ms. Big image: 437 MiB used, 23 weights out (69 -> 46) and back, 1.44 s, restore 66 ms. Peak of the card during an image request: 5986-5993 MiB. That is above the ~5.95 GB that section 12 gives as the practical ceiling, but no slow replies followed. The KV cache did not move in any run.
- The replies about the photo named the New York Times and its date, and the reply about the drawing counted 12 boxes with the right labels.
- `tiercheck.py` passes after the changes of the weight code. The server change that turns on the two options came after it and does not touch that code.
- Not tested: several images in one request, `--mtmd-pack`, MTP with images, images with the KV at 16k+, the 1660 Ti server.

### 19.14 Geocrawler pages, and the driver's refusal line (2026-12-02)

**The driver started refusing VRAM.** After a reboot on 2026-12-01 (Kyle had stutters and the iGPU at 100% the evening before), cudaMalloc returns "out of memory" while NVML still shows ~350-380 MiB free. Before, the same server went to 5.99 GB of the card without errors (19.13). The process budget that the driver reports (cudaMemGetInfo) is no help: it read 1076 MiB at load, then 0 while ~340 MiB more was still granted. It binds now because other programs hold little of the card (70-220 MiB against 400-500 before the reboot). Effect in the first runs: the weight tier and the clip warmup and compute buffers failed, image encodes ran on the CPU (9-12 s each), and the tier tried again at every step (886 failures in one vision run).

**Fix** (`ggml-cuda.cu`): `ggml_cuda_device_malloc` notes every out-of-memory. If the card had more free than was asked, it keeps `free - size` back from then on: `ggml_cuda_free_vram` returns NVML free minus that, and logs it once ("keeping 320 MiB free from now on"). Using the driver's budget figure instead cut the weights to 38 (59 ms per token). With the learned line: `vision.py` probe3 has 2 refusals, both at load, all encodes on the GPU, correct answers, 47-48 ms per token after images (45-47 in 19.13). 75 weights fit at load (39.5 ms), then 56-59 after the first image, since the 288 MiB margin now sits on top of the learned line. Not done: a smaller margin when the line is known.

**Geocrawler** (`toolbag/tests/hydra`, `bon_geo.sh` / `srvbon.sh`): the 7 geoui pages (4 boring logs, 3 lab sheets), seeds 1 and 2, thinking on with budget 1500 and off. Server: PTQ1_0-mtp file, MTP off, `-ngl 66 --stream-weights auto -c 4096 --ctx-max 262144`, q8_0 KV, `-b 512 -ub 128 -t 6`, the Q8_0 mmproj (auto turns on host weights + lazy compute). Guard: only the server itself and Defender (1 core, 4 samples). All 28 replies were complete JSON; no reflections or resumes. 14.3 t/s generation on average (2.3k tokens per reply), prompt 154 t/s on average.

Cells right (boring logs / lab sheets / all) and seconds per page, against the runs in PLAN-gemma4-26b.md section 6:

| model | thinking | boring | lab | all | s per page |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B | on, 1500 | 98.0 | 98.5 | 98.2 | 94 |
| Qwen3.6-35B-A3B | off | 94.5 | 99.4 | 96.6 | 44 |
| **Ternary-Bonsai-2.5-27B** | on, 1500 | 94.9 | 99.0 | **96.7** | 212 |
| **Ternary-Bonsai-2.5-27B** | off | 94.7 | 97.2 | **95.7** | 127 |
| Inkling 2 Mini | on, 1500 | 97.0 | 97.5 | 97.2 | 225 (page 04 skipped) |
| Inkling 2 Mini | off | 85.2 | 86.0 | 85.6 | 137 |
| Gemma 4 26B-A4B | on, 1500 | 84.4 | 90.0 | 86.8 | 63 |
| Gemma 4 26B-A4B | off | 94.8 | 88.5 | 92.1 | 36 |

- Qwen 35B thinking off on the lab sheets was run on 2026-12-02 (tag `lab_off`, master build, `q35_lab_off.sh`): 100 / 100 / 98.3 on both seeds, 37-56 s per page. Its boring-log value and time are the older `think_off` run.
- Bonsai is near the Qwen 35B on accuracy: best on the lab sheets with thinking on (99.0). With thinking off it is 1 point below the 35B (95.7 against 96.6) at ~3x the time. Its weak page is boring 01 (90-91 in both modes, headers 16-19/22), like the others.
- It is 2.3-3x slower than the Qwen 35B per page: dense 27B, ~48-70 ms per token here against ~28 for the 35B, and prefill at `-ub 128`. Thinking off gives up 1 point for 40% less time.
- The page-01 smoke runs before the fix (69.4%) had the images encoded on the CPU, and are not used.
- **Other models and the refusal line** (`refuse_check.sh`, one page each, master and inkling builds without the fix): Qwen 35B (6 pages) and Inkling had no refusals; their hot stores leave 770-860 MiB free on the card, far above the ~330 MiB line. Gemma had one: the 160 MiB compute buffer of its MTP drafter at load, the same refusal as in every start on 2026-11-27, before the reboot. It is reserved again later; MTP worked (96% of drafts accepted). So only `--stream-weights auto` fills the card close enough to hit the line. The fix is in `ggml-cuda.cu` and would apply to all of them once merged.
