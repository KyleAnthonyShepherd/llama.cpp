#pragma once

// this is a staging header for new llama.cpp API
// breaking changes and C++ are allowed. everything here should be considered WIP
// try as much as possible to not include this header in the rest of the codebase

#include "llama.h"
#include "llama-arch.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

//
// llama architecture queries
//

// all the LLM architectures known to the library
LLAMA_API std::vector<llm_arch> llama_arch_all();

// the canonical name of an architecture (e.g. "llama"), or "unknown"
LLAMA_API const char * llama_arch_name(llm_arch arch);

// the architecture with the given canonical name, or LLM_ARCH_UNKNOWN
LLAMA_API llm_arch llama_arch_from_string(const std::string & name);

// the arch-resolved GGUF key of a KV id, e.g. LLM_KV_CONTEXT_LENGTH -> "llama.context_length"
LLAMA_API std::string llama_arch_kv_name(llm_arch arch, llm_kv key);

LLAMA_API bool llama_arch_supports_sm_tensor(llm_arch arch);

LLAMA_API bool llama_arch_supports_mixed_batch(llm_arch arch);

// FIXME temporary function for better error messages
LLAMA_API bool llama_arch_supports_save(llm_arch arch);

LLAMA_API bool llama_uses_kv_rows(const struct llama_context * ctx);

// Make the layer inputs enabled with llama_set_embeddings_layer_inp() read the input of the layer's attention
// instead of the layer input. Returns false if the model has no such tap (only hyper-connection models do).
LLAMA_API bool llama_set_embeddings_layer_inp_attn(struct llama_context * ctx, bool value);

// Reserve a new compute graph. It is valid until the next call to llama_graph_reserve.
LLAMA_API struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);

// Get the default ggml_type for a given ftype.
LLAMA_API ggml_type llama_ftype_get_default_type(llama_ftype ftype);

struct quantize_state_impl;

LLAMA_API quantize_state_impl * llama_quant_init(
        const llama_model * model,
        const llama_model_quantize_params * params);

LLAMA_API void llama_quant_free(const quantize_state_impl * qs);

// Descriptor for constructing a mock model for quantization testing.
struct llama_quant_model_desc {
    const char * architecture;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_expert;
    uint32_t n_embd_head_k;
    uint32_t n_embd_head_v;
};

// Create a mock model from a metadata descriptor (for testing).
// The returned model must be freed with llama_model_free().
LLAMA_API llama_model * llama_quant_model_from_metadata(const llama_quant_model_desc * desc);

// Returns true if this tensor should be quantized (based on name, dims, params).
LLAMA_API bool llama_quant_tensor_allows_quantization(
        const quantize_state_impl * qs,
        const ggml_tensor * tensor);

// The type that target_bpw_type() uses for this tensor
// It will be removed as part of the quantization refactor (https://github.com/ggml-org/llama.cpp/issues/34801)
LLAMA_API ggml_type llama_quant_get_fallback_type(const ggml_tensor * tensor, ggml_type type);

// Compute quantization type assignments for a list of tensors.
// All tensors should be quantizable (use llama_quant_tensor_allows_quantization to filter).
// result_types: caller-allocated array of n_tensors elements, filled with assigned types.
LLAMA_API void llama_quant_compute_types(
        quantize_state_impl * qs,
        llama_ftype ftype,
        ggml_tensor ** tensors,
        ggml_type * result_types,
        size_t n_tensors);

//
// device memory querying
//

// "memory" as in physical memory for a buffer type, in bytes
struct llama_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

struct llama_device_memory_data {
    int64_t total;
    int64_t free;
    llama_memory_breakdown_data mb;
    size_t model_lazy = 0; // part of mb.model that is read on demand from the mapped file and not loaded (host only)
    uint32_t moe_borrow_n_tokens = 0; // see llama_model_moe_cache_borrow_n_tokens (devices only)
    size_t moe_borrow = 0; // see llama_get_moe_cache_borrow_size (devices only)
    bool compute_shareable = false; // see llama_get_compute_shareable
};

// TODO: convert to C-style data structure
using llama_memory_breakdown = std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data>;

LLAMA_API int32_t llama_model_n_expert     (const struct llama_model * model);
LLAMA_API int32_t llama_model_n_expert_used(const struct llama_model * model);
LLAMA_API int32_t llama_model_n_devices(const struct llama_model * model);

// Tokens per batch above which the expert hot store is bypassed and the stock
// mul_mat_id runs instead. A speculative verify batch is 1 + draft width, so a
// wide draft can hold the whole run above this.
LLAMA_API int32_t llama_expert_tier_max_tokens(void);

// Raise that limit towards n_tokens, as far as the device kernels of every expert weight in the hot store allow
// (MMVQ, which has no id compaction). Call it once the hot store exists. Returns the limit now
LLAMA_API int32_t llama_expert_tier_widen(int32_t n_tokens);

// With the expert fetch lane on (--expert-fetch): the largest batch the tier may serve (512). A grown ubatch above the
// split size (llama_expert_tier_set_split_max) takes the lane only up to the crossover the lane's cost model finds. 0 when off.
LLAMA_API int32_t llama_expert_tier_fetch_lane(void);

// Largest batch that stays on the small generation ubatch (-ubg) and runs as several tier ubatches; a larger one
// grows the ubatch first. Default (0): the tier limit. The fetch lane serves a grown ubatch up to its own limit.
LLAMA_API void    llama_expert_tier_set_split_max(int32_t n_tokens);
LLAMA_API int32_t llama_expert_tier_split_max(void);

// Decode batches this context sent past that limit.
LLAMA_API int64_t llama_expert_tier_n_bypassed(const struct llama_context * ctx);

// Distinct cold experts the last decode touched, summed over layers, and the batch it ran on.
// The cold matmul groups its rows by expert, so this - not tokens x n_expert_used - is what the
// batch cost on the host bus. False when there is no filled hot store to measure against.
LLAMA_API bool llama_expert_cold_last(const struct llama_context * ctx, int32_t * cold_distinct, int32_t * n_tokens);

// Re-slot the expert hot store to the VRAM that is free right now, up to the slot count it
// was asked for at load. llama_set_n_ctx() already does this for its own context after it
// shrinks, but it cannot see a sibling context on the same device that is about to be
// resized in lockstep - call this once they have all settled to pick up what they released.
// Returns the resident slot count, or -1 when the context has no hot store. A dense model with --stream-weights auto has
// FFN weights instead of slots, this and llama_expert_hotstore_free_bytes() work on them and return how many are in VRAM.
LLAMA_API int32_t llama_expert_hotstore_refit(struct llama_context * ctx);

// K/V slots, the rows of a cache in host memory that the device keeps: how many bytes of rows the steps since the last call
// read from the device and from host memory. false if the context has none now. It waits for the device
LLAMA_API bool llama_kv_slots_stats(struct llama_context * ctx, uint64_t * n_device, uint64_t * n_host);

// Adaptive ubatch (n_ubatch_gen > 0): drop the large ubatch's compute buffers to the small ubatch's
// size, so that something else can have the VRAM for a while (an image encode). The hot store does
// not take the VRAM back. Pair it with llama_ubatch_restore(), before llama_expert_hotstore_refit().
// Release a draft context before its target, restore it after. Returns whether the size changed.
LLAMA_API bool llama_ubatch_release(struct llama_context * ctx);

// After a load: take the compute buffers down to those of a generation step if the first reply would do that. A draft context
// before its target
LLAMA_API void llama_ubatch_settle(struct llama_context * ctx);
LLAMA_API bool llama_ubatch_restore(struct llama_context * ctx);

// Move KV layers that a growing cache spilled to host memory (see llama_model_params::kv_spill_margin)
// back to the GPU while they fit, at the current size. A shrink does this already; call it when
// idle to pick up VRAM freed elsewhere. Not within 60 s of a spill, and only with room to spare,
// unless force is set - which is what the other half of llama_kv_spill() passes.
// Returns whether any layer moved.
LLAMA_API bool llama_kv_unspill(struct llama_context * ctx, bool force);

// Move the KV cache to host memory when the device has less than need_bytes free, so that something
// else can have the VRAM for a while (an image encode). Pair it with llama_kv_unspill(ctx, true).
// Returns whether any layer moved.
LLAMA_API bool llama_kv_spill(struct llama_context * ctx, size_t need_bytes);

// Free VRAM as llama_kv_spill() counts it: the least any GPU of ctx has.
LLAMA_API size_t llama_vram_free(const struct llama_context * ctx);

// Unmap the unused memory of the scratch pools of every GPU backend of ctx, so that another process can have it.
// Waits for the backends. Returns the bytes unmapped.
LLAMA_API size_t llama_pool_trim(struct llama_context * ctx);

// Lend the device memory of the model's weights to another process (PLAN-gpu-lease.md section 10). Only for models loaded
// after llama_set_weights_evictable(true). Between the two calls nothing may be decoded, by any context of the model.
// Call evict once for each context (it also drops the context's captured graphs). Returns the bytes freed; the
// weights wait in host memory. restore: false when the device had no room for timeout_ms, call it again then.
LLAMA_API void   llama_set_weights_evictable(bool on);
LLAMA_API size_t llama_weights_evict(struct llama_context * ctx);
LLAMA_API bool   llama_weights_restore(struct llama_context * ctx, int64_t timeout_ms);

// VRAM to keep free for a tenant outside the contexts of model that takes it for a while (an image
// encode). A growing KV cache keeps it free on top of kv_spill_margin, and so does the expert hot
// store when it refits. Nothing is freed by the call itself.
LLAMA_API void llama_model_set_vram_reserve(struct llama_model * model, size_t n_bytes);

// Per-sequence state (recurrent memory) exists only for llama_seq_cells() sequences at once, even with more sequence
// ids (llama_context_params::n_seq_alloc). llama_seq_reserve() makes cells for n_seq sequences, or gives cells back
// when n_seq is smaller (only possible while at most n_seq sequences hold memory), and sizes the compute buffers to
// match. A growth takes VRAM from the expert hot store. llama_seq_cells() is 0 when the memory has no such limit
LLAMA_API bool     llama_seq_reserve(struct llama_context * ctx, uint32_t n_seq);
LLAMA_API uint32_t llama_seq_cells(const struct llama_context * ctx);

// Free device memory a resize of ctx to n_ctx_seq_new cells needs at its peak, on top of what
// its memory already holds. 0 when nothing has to be found.
LLAMA_API size_t llama_resize_peak_bytes(const struct llama_context * ctx, uint32_t n_ctx_seq_new);

// Hand VRAM back from ctx's expert hot store until n_bytes of the device are free, for a caller
// that has to fit something this context does not know about - a sibling context's KV cache,
// for instance. Returns the slot count the store is left at, or -1 when it has no store.
LLAMA_API int32_t llama_expert_hotstore_free_bytes(struct llama_context * ctx, size_t n_bytes);
// bytes of the host tensors that are read on demand from the mapped file (--lazy-mode), whatever the load mode
LLAMA_API size_t llama_model_lazy_size(const struct llama_model * model);

LLAMA_API ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i);

LLAMA_API llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx);

// RAM that the system can give without swapping: MemAvailable, or less under a cgroup memory limit, 0 if unknown
LLAMA_API size_t llama_get_memory_available();

// the ubatches of up to this many tokens leave the compute buffer of dev to the MoE cache of the model, which keeps experts in it until a larger ubatch runs
// 0 if dev does not lend its compute buffer
LLAMA_API uint32_t llama_model_moe_cache_borrow_n_tokens(const struct llama_model * model, ggml_backend_dev_t dev);

// size of the experts that the MoE cache of the context keeps in the compute buffer of dev while only small ubatches run, 0 if none
// for a model that is loaded without allocations: of those that it would keep there
LLAMA_API size_t llama_get_moe_cache_borrow_size(const struct llama_context * ctx, ggml_backend_dev_t dev);

// whether the context and one that is paired with it (llama_context_params::ctx_other) on the same devices use the same compute buffers
// e.g. a draft context and its target, false if the MoE cache keeps experts in them
LLAMA_API bool llama_get_compute_shareable(const struct llama_context * ctx);

// the MoE cache layers that a device keeps in its compute buffer while only small ubatches run
// Useful for testing purposes.
struct llama_test_moe_cache_borrow_info {
    int32_t  n_layers; // 0 if none
    uint32_t n_tokens; // the ubatches of up to this many tokens keep them
    int64_t  n_fill;   // times they were filled
};

LLAMA_API llama_test_moe_cache_borrow_info llama_test_get_moe_cache_borrow_info(const struct llama_context * ctx, ggml_backend_dev_t dev);

LLAMA_API std::vector<ggml_tensor *> llama_memory_get_tensors(const llama_memory_t mem);

// the backend buffers that a state write of this memory would touch - empty caches report none
LLAMA_API std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem);

// sequence state layout and RoPE settings, independent of the tokens in the context
// callers must also check the model weights and adapters
LLAMA_API uint64_t llama_state_seq_compat_id(const llama_context * ctx);

// Turn the KV cache attention rotation on or off for the contexts created from this model.
// Useful for testing purposes.
LLAMA_API void llama_model_set_attn_rot(struct llama_model * model, bool value);

// span id of an entry, 0 (default) = no span
// a span is one run of entries in one sequence, a batch with spans must fit in one ubatch
// with mean, cls or last pooling, each span is pooled instead of each sequence
// note: spans cannot overlap
// to pool overlapping or disjoint ranges, cut them into spans, then join the results:
//   mean       = sum(n_tokens(span) * mean(span)) / sum(n_tokens(span)), before normalization
//   cls / last = result of the first / last span
LLAMA_API bool llama_batch_ext_set_pool_span(struct llama_batch_ext * batch, int32_t idx, int32_t span);

// Run the next decodes of a DECODER_MTP context as a draft chain over the last n_chain ubatch rows
// (0 = off): the earlier rows only write their K/V (the catch-up of accepted tokens), then the chain
// rows are drafted one after another in one graph, the first from its token and embd, each later
// one from the greedy token and hidden state of the row before. Returns false if the context or
// model does not support it.
LLAMA_API bool llama_set_mtp_chain(struct llama_context * ctx, int32_t n_chain);

// Tokens drafted by the last chain decode, one per chain row
LLAMA_API const llama_token * llama_get_mtp_chain(struct llama_context * ctx, int32_t * n_tokens);
// role of a span, read by a decision head (clef, vllm-decision2)
// See https://github.com/ggml-org/llama.cpp/pull/29831 for details
// An option belongs to the last question before it
enum llama_pool_span_type {
    LLAMA_POOL_SPAN_TYPE_DEFAULT                  = 0, // pooled with the context pooling type
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_NOUL   = 1, // text of a question
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_CHOICE = 2,
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_SCORE  = 3,
    LLAMA_POOL_SPAN_TYPE_DECISION_OPTION          = 4, // text of an option
};
LLAMA_API bool llama_batch_ext_set_pool_span_type(struct llama_batch_ext * batch, int32_t span, enum llama_pool_span_type type);

// result of a span of the last batch, nullptr if none
// n_embd_out pooled values, or 1 score for an option span of a decision head
LLAMA_API float * llama_get_embeddings_pool_span(struct llama_context * ctx, int32_t span);

// max spans accepted in one ubatch: 64 when pooling, 1024 for decision heads
LLAMA_API uint32_t llama_n_spans_max(const struct llama_context * ctx);

// entries packed after a shared prefix in one sequence, contexts without memory only
// 0 (default) is seen by all, scope k > 0 is hidden from other scopes in full attn layers
LLAMA_API bool llama_batch_ext_set_attn_scope(struct llama_batch_ext * batch, int32_t idx, int32_t scope);

// Label of option i of a decision model ("<arch>.decision.labels"), nullptr past the last one
LLAMA_API const char * llama_model_decision_label(const struct llama_model * model, uint32_t i);

// Calibration table of a decision model ("<arch>.decision.calibration.<name>"): raw, calibrated, raw, calibrated, ...; empty if none
LLAMA_API std::vector<float> llama_model_decision_calibration(const struct llama_model * model, const char * name);

//
// model/context data extraction
//

// returns true if the draft model carries a DSpark Markov head. Both lineages declare
// general.architecture = dflash, so this is how to tell them apart.
LLAMA_API bool            llama_model_has_dspark_markov_head(const struct llama_model * model);

// retrieves the whole token embedding matrix in F32 format (n_embd * n_vocab)
// returns total number of elements or 0 on error
// if out is nullptr, returns the number of tokens without writing to out
// caller must allocate enough memory for out before calling
LLAMA_API uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out);

// the input embeddings of n tokens as F32, n_embd_inp floats per token (zero past n_embd), the same values the
// token path of the graph reads. returns false if that path transforms the rows (Hadamard-latent table, embedding
// scale). A model graph can still treat token input differently after the lookup (Gemma scales it), check the arch
LLAMA_API bool llama_model_get_tok_embd_rows_inp(const struct llama_model * model, const llama_token * tokens, int32_t n, float * out);

// same as above, but only the rows of the given tokens, in order (n_tokens * n_embd elements)
// returns the number of elements written or 0 on error
LLAMA_API uint32_t llama_model_get_tok_embd_rows(const struct llama_model * model, const llama_token * tokens, uint32_t n_tokens, float * out);

// weights of the loaded model with this name, writing to them changes the model
// can be more than one, e.g. tied embeddings loaded in 2 buffers
// It will be removed as part of the quantization refactor (https://github.com/ggml-org/llama.cpp/issues/34801)
LLAMA_API std::vector<ggml_tensor *> llama_quant_get_tensors(const llama_model * model, const char * name);

// realtime models: number of tokens the output lags behind the audio input, used by mtmd; 0 if not applicable
LLAMA_API uint32_t llama_model_n_tokens_delay(const struct llama_model * model);

// each sequence is paired with an unconditional one at n_seq_max / 2 + seq_id, in a unified KV cache
LLAMA_API bool llama_model_classifier_free_guidance(const struct llama_model * model);
