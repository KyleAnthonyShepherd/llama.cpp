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

LLAMA_API void llama_quant_free(quantize_state_impl * qs);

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

// Adaptive ubatch (n_ubatch_gen > 0): drop the large ubatch's compute buffers to the small ubatch's
// size, so that something else can have the VRAM for a while (an image encode). The hot store does
// not take the VRAM back. Pair it with llama_ubatch_restore(), before llama_expert_hotstore_refit().
// Release a draft context before its target, restore it after. Returns whether the size changed.
LLAMA_API bool llama_ubatch_release(struct llama_context * ctx);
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

LLAMA_API ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i);

LLAMA_API llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx);

// the backend buffers that a state write of this memory would touch - empty caches report none
LLAMA_API std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem);

// Turn the KV cache attention rotation on or off for the contexts created from this model.
// Useful for testing purposes.
LLAMA_API void llama_model_set_attn_rot(struct llama_model * model, bool value);

// Set whether the context outputs nextn embeddings or not
// If masked == true,  output the embeddings only for the tokens with batch.logits != 0
// If masked == false, output the embeddings for all tokens in the batch regardless of batch.logits
LLAMA_API void llama_set_embeddings_nextn(struct llama_context * ctx, bool value, bool masked);

// Select which appended NextN block the DECODER_MTP graph runs (offset past
// the trunk: il = n_layer() + offset). Used by the speculative NextN driver to
// chain multiple trained NextN heads. Default 0 (first head).
LLAMA_API void llama_set_nextn_layer_offset(struct llama_context * ctx, int32_t offset);

// Run the next decodes of a DECODER_MTP context as a draft chain over the last n_chain ubatch rows
// (0 = off): the earlier rows only write their K/V (the catch-up of accepted tokens), then the chain
// rows are drafted one after another in one graph, the first from its token and embd, each later
// one from the greedy token and hidden state of the row before. Returns false if the context or
// model does not support it.
LLAMA_API bool llama_set_mtp_chain(struct llama_context * ctx, int32_t n_chain);

// Tokens drafted by the last chain decode, one per chain row
LLAMA_API const llama_token * llama_get_mtp_chain(struct llama_context * ctx, int32_t * n_tokens);
// Marks the entries that a decision head (clef, vllm-decision2) reads, the default is 0
// See https://github.com/ggml-org/llama.cpp/pull/29831 for details
// A run of entries with the same value is one span, spans must be separated by entries with value 0
// An option belongs to the last question before it
enum llama_decision_order {
    LLAMA_DECISION_ORDER_NONE            = 0, // not read by the head
    LLAMA_DECISION_ORDER_QUESTION_NOUL   = 1, // text of a question
    LLAMA_DECISION_ORDER_QUESTION_CHOICE = 2,
    LLAMA_DECISION_ORDER_QUESTION_SCORE  = 3,
    LLAMA_DECISION_ORDER_OPTION          = 4, // text of an option
};
// The embeddings output has one value per entry: row i is the score of option i
LLAMA_API bool llama_batch_ext_set_decision_order(struct llama_batch_ext * batch, int32_t idx, enum llama_decision_order order);

// Label of option i of a decision model ("<arch>.decision.labels"), nullptr past the last one
LLAMA_API const char * llama_model_decision_label(const struct llama_model * model, uint32_t i);

// mirrors:
// LLAMA_API float * llama_get_embeddings(struct llama_context * ctx);
LLAMA_API float * llama_get_embeddings_nextn(struct llama_context * ctx);

// LLAMA_API float * llama_get_embeddings_ith(struct llama_context * ctx, int32_t i);
LLAMA_API float * llama_get_embeddings_nextn_ith(struct llama_context * ctx, int32_t i);

// Set whether the context outputs the input embeddings of a specific layer
LLAMA_API void llama_set_embeddings_layer_inp(struct llama_context * ctx, uint32_t lid, bool value);

// Hyper-connection models (qwen4exp): output the attention input mix of each layer instead of the mean of the
// residual streams. A DFlash draft reads the source it was trained on.
LLAMA_API void llama_set_layer_inp_attn_mix(struct llama_context * ctx, bool value);

// mirrors:
// LLAMA_API float * llama_get_embeddings(struct llama_context * ctx);
LLAMA_API float * llama_get_embeddings_layer_inp(struct llama_context * ctx, uint32_t lid);

// Write the enabled layer inputs to a device buffer [n_layer_inp*n_embd, n_batch] instead of host memory.
// Row r holds the token at batch index r, layers in ascending layer id order.
LLAMA_API void llama_set_embeddings_layer_inp_dev(struct llama_context * ctx, bool value);

// Whether decode accepts entries added with llama_batch_ext_add_embd_row()
// (needs a DFlash/DSpark decoder context whose ctx_other has a layer input device buffer).
LLAMA_API bool llama_supports_embd_row(const struct llama_context * ctx);

// Add an entry whose embedding is row `row` of the layer input device buffer of ctx_other.
// All entries of the batch must be of this kind. Positions are set with llama_batch_ext_set_pos(), n_pos_per_embd of them.
// Returns the batch index (>= 0), or the llama_batch_ext_add() error codes.
LLAMA_API int32_t llama_batch_ext_add_embd_row(struct llama_batch_ext * batch, llama_seq_id seq_id, int32_t row);

LLAMA_API llama_context * llama_get_ctx_other(struct llama_context * ctx);

//
// model/context data extraction
//

LLAMA_API int32_t llama_model_dflash_selector_top_k(const struct llama_model * model);

// returns pointer to the target-model layer indices
LLAMA_API const int32_t * llama_model_target_layer_ids  (const struct llama_model * model);
// returns the number of extracted layers from target model
LLAMA_API uint32_t        llama_model_target_layer_ids_n(const struct llama_model * model);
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

// realtime models: number of tokens the output lags behind the audio input, used by mtmd; 0 if not applicable
LLAMA_API uint32_t llama_model_n_tokens_delay(const struct llama_model * model);

// each sequence is paired with an unconditional one at n_seq_max / 2 + seq_id, in a unified KV cache
LLAMA_API bool llama_model_classifier_free_guidance(const struct llama_model * model);
