#pragma once

#include "ggml.h"
#include "ggml-backend.h"

// Default max tokens per batch for which the tiered path is used.
//
// A cold draw has hot id -1, which every MUL_MAT_ID path skips, so the hot ids hold no duplicates
// and MMQ/MMF serve any batch. 32 stays below the 128-token op-offload threshold: above ~32 tokens
// the tier takes the MoE away from op-offload and pins it to the CPU (PLAN-ngram-mod-expert-cache.md
// sections 1.3 and 16). llama_expert_tier_widen lowers the limit to the MMVQ bound for a weight type
// that has no MMQ path on the device. --expert-tier-max-tokens overrides it.
constexpr int64_t LLAMA_EXPERT_TIER_MAX_TOKENS_DEFAULT = 32;

// current limit, and the setter the context calls at init
void llama_expert_tier_set_max_tokens(int32_t n);

// Expert tier hook: drop-in replacement for ggml_mul_mat_id on expert weight
// tensors that have a registered GPU hot store. Pure stock ggml ops, no
// custom kernel, no per-model code.
//
// How it works (matches oldtricks.md Trick 4 sentinel + LUT design):
//   registered src w (full expert tensor on CPU/mmap) -> {dst_hot (S+1 slots
//   on GPU), per-layer LUTs and masks}. When build_lora_mm_id is called with
//   w, the hook remaps real expert ids through hot_lut/cold_lut, runs two
//   mul_mat_id ops (hot on GPU slots, cold on the full CPU tensor), scales
//   and masks each per routed expert, sums them. Result is byte-identical
//   in shape to a stock mul_mat_id output and feeds straight back into the
//   caller's downstream ops (bias add, activation, second build_lora_mm_id
//   call for down, routing-weight mul).
//
// A cold expert has hot id -1, so the hot mul_mat_id skips it and its rows
// are 0. The cold op computes only the cold experts and leaves 0 at the hot
// ones. Each draw is non-zero in exactly one of the two, so their sum is the
// stock result, before any bias add or activation.

// register one expert weight tensor -> its GPU hot tensor and per-layer LUTs.
// Called by llama_expert_hotstore::allocate() after creating dst_hot and
// the LUT/mask tensors. Multiple entries per layer share the same luts[i].
void llama_expert_tier_register(ggml_tensor * src,
                                ggml_tensor * dst_hot,
                                ggml_tensor * hot_lut,
                                ggml_tensor * cold_mask,
                                int il);

// device copy of a per-expert scale, for the parts that run on the GPU
void          llama_expert_tier_register_scale(ggml_tensor * host, ggml_tensor * dev);
// the device copy of w_s, or w_s itself if it has none
ggml_tensor * llama_expert_tier_scale_dev(ggml_tensor * w_s);

// drop the entire table (called by hotstore destructor)
void llama_expert_tier_clear();

// forget the per-graph cache. Must be called whenever the graph's ggml_context is thrown
// away, because the cached tensors live in it - llm_graph_result::reset() does that.
void llama_expert_tier_reset_graph();

// cheap check: is `w` registered? (used so callers can short-circuit lora)
bool llama_expert_tier_has(ggml_tensor * w);

// drop-in hook called from build_lora_mm_id. Returns the combined
// hot+cold output tensor when `w` is registered; returns nullptr to let the
// caller fall back to stock ggml_mul_mat_id.
//   ctx   : graph context (ctx0 of the calling llm_graph_context)
//   w     : expert weight tensor, ne = [in, out, n_experts], 3d, ne[3]==1
//   cur   : activation, ne = [in, 1, n_tokens], 3d
//   ids   : selected_experts, ne = [n_expert_used, n_tokens], 2d i32, REAL ids
//   w_s   : per-expert quant scale, ne = [n_experts], f32; nullptr if none
ggml_tensor * llama_expert_tier_build(ggml_context * ctx,
                                      ggml_tensor * w,
                                      ggml_tensor * cur,
                                      ggml_tensor * ids,
                                      ggml_tensor * w_s);

// true if llama_expert_tier_build would engage for `w` at this batch size
bool llama_expert_tier_serves(ggml_tensor * w, int64_t n_tokens);

// parts of the tiered matmul
enum llama_expert_tier_part {
    LLAMA_EXPERT_TIER_COLD  = 0, // CPU, the cold experts (minus the fetched ones when a fetch plan exists)
    LLAMA_EXPERT_TIER_HOT   = 1, // GPU hot store slots
    LLAMA_EXPERT_TIER_FETCH = 2, // GPU, the cold experts the fetch plan uploaded into hot slots for this visit
};

// one part of the tiered matmul. The rows of the other parts' experts are 0. w_s scales this part only.
// A caller can run its whole expert FFN on each part and add the results once, if the rows stay 0 through it
// (no expert biases, act(0) = 0).
ggml_tensor * llama_expert_tier_build_part(ggml_context * ctx,
                                           ggml_tensor * w,
                                           ggml_tensor * cur,
                                           ggml_tensor * ids,
                                           ggml_tensor * w_s,
                                           llama_expert_tier_part part);

// Fetch lane (--expert-fetch): for a batch of at least 16 tokens, a CPU op reads the picks, counts the rows of each
// cold expert and uploads the ones that cost the CPU more than the PCIe link into hot store slots of the visit's layer,
// from a worker thread on its own stream, while the CPU computes the rest. The GPU computes the fetched experts after,
// and they stay resident. The cost model's rates start from a probe at load and follow the measured times.
struct llama_expert_hotstore;
// below this batch size the lane is off (decode, speculative verify, hydra steps)
constexpr int64_t LLAMA_EXPERT_FETCH_MIN_TOKENS = 16;
// -1 auto, 0 off, N = at most N uploads per visit. Call before the store allocates
void llama_expert_tier_set_fetch(int32_t n);
// rate of a large upload of expert slices (the hot store plant), the full upload's rate in the cost model
void llama_expert_tier_set_bulk_rate(double bps);
bool llama_expert_tier_fetch_on(void);
// called by the store once its slots and LUTs exist
void llama_expert_tier_register_fetch(llama_expert_hotstore * store, ggml_backend_t backend, double probe_bps, bool pinned);

// the plan of one MoE visit, or nullptr when the fetch lane is off or does not apply. ws = the visit's
// expert weights (nullptr entries are skipped). The cold and fetch parts built after it use the plan.
ggml_tensor * llama_expert_tier_build_plan(ggml_context * ctx,
                                           ggml_tensor * const * ws,
                                           int n_ws,
                                           ggml_tensor * ids,
                                           int64_t n_tokens);

// call after the cold part is built and before the fetch part. Adds a CPU op behind `cold` that waits for this visit's
// uploads, and returns it (nullptr when there is no plan)
ggml_tensor * llama_expert_tier_build_fetch_wait(ggml_context * ctx, ggml_tensor * cold);

// fetch lane totals for the log
void llama_expert_tier_fetch_log(void);