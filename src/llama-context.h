#pragma once

#include "llama.h"
#include "llama-ext.h"
#include "llama-cparams.h"
#include "llama-graph.h"
#include "llama-adapter.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-expert-heatmap.h"
#include "llama-expert-hotstore.h"
#include "llama-weight-tier.h"
#include "llama-moe-cache.h"

#include "ggml-cpp.h"
#include "ggml-opt.h"

#include <array>
#include <map>
#include <vector>

struct llama_model;
class llama_batch_allocr;
class llama_moe_cache;

class llama_io_read_i;
class llama_io_write_i;

// "memory" as in abstract memory for the context
struct llama_memory_i;
struct llama_memory_context_i;

// stores copy of the memory in device buffer. used for fast state save/load
struct llama_memory_buffer {
    int n_tensors = 0;
    size_t total_size = 0;

    ggml_backend_buffer_ptr buf;

    ggml_context_ptr ctx;

    std::vector<ggml_tensor *> org;
    std::vector<ggml_tensor *> cpy;
};

using llama_memory_buffers = std::map<ggml_backend_buffer_type_t, llama_memory_buffer>;

struct llama_context {
    // init scheduler and compute buffers, reserve worst-case graphs
    llama_context(
            const llama_model & model,
                  llama_context_params params);

    ~llama_context();

    // reserve a new backend scheduler (if needed)
    // for example, when:
    //   - changing loras
    //   - changing samplers
    //   - changing attention type
    //   - etc.
    void sched_reserve();

    void synchronize();

    const llama_model   & get_model()   const;
    const llama_cparams & get_cparams() const;

    bool uses_kv_rows() const { return kv_rows_active; }

    ggml_backend_sched_t get_sched() const;

    uint32_t n_ctx()     const;
    uint32_t n_ctx_seq() const;
    uint32_t n_ctx_max() const;
    uint32_t n_batch()   const;
    uint32_t n_ubatch()  const;
    uint32_t n_seq_max() const;

    // sequences the worst-case graph is reserved for, see llama_seq_reserve()
    uint32_t n_seqs_reserve() const;
    uint32_t n_outputs_reserve() const;

    uint32_t n_threads()       const;
    uint32_t n_threads_batch() const;

    llama_memory_t get_memory() const;

    int64_t get_expert_tier_n_bypassed() const;

    bool get_expert_cold_last(int32_t * cold_distinct, int32_t * n_tokens) const;

    // give the expert hot store's VRAM back so a KV cache of n_ctx_seq_new cells fits;
    // false when nothing was dropped
    bool shrink_expert_hotstore(size_t n_bytes);
    int32_t free_expert_hotstore_bytes(size_t n_bytes);
    bool drop_expert_hotstore_slots(int n);

    // the hot store was rebuilt: a reused graph would still read its old tensors
    void expert_hotstore_resized();
    uint32_t hotstore_epoch_seen = 0; // see g_expert_hotstore_epoch

    size_t compute_growth_bytes();

    // GPU bytes the compute buffers would hold at n_ubatch_new, measured without allocating. scratch, if set,
    // gets what the largest GPU op of that graph takes from the backend's scratch pool
    size_t compute_bytes_at(uint32_t n_ubatch_new, size_t * scratch = nullptr);

    // the GPU backend of this context and the scratch the large ubatch was measured to want, see set_n_ubatch()
    ggml_backend_t backend_gpu() const;
    size_t scratch_large = 0;

    // map the scratch a step at the current sizes can take before it starts and keep some VRAM free, giving back hot
    // slots if it does not fit
    void ensure_scratch(uint32_t n_tokens);
    size_t   scratch_need     = 0; // measured at the two sizes below
    uint32_t scratch_n_ubatch = 0;
    uint32_t scratch_n_ctx    = 0;

    // unmap what the scratch pools of the GPU backends do not use, see llama_pool_trim()
    size_t pool_trim();

    // fork: for llama_weights_evict()
    const std::vector<ggml_backend_t> & lease_backends() const { return backend_ptrs; }

    // a CUDA graph found no VRAM for its executable: give back one hot slot, so the graphs are made again
    void graph_oom_relief();

    // a graph larger than the reserved one found no VRAM for its compute buffers: make room, build it again and allocate it
    bool alloc_graph_retry(llm_graph_result * res, const llm_graph_params & gparams, ggml_cgraph *& gf);
    bool free_vram_for_graph(int attempt);
    bool graph_fake_oom(uint32_t n_tokens);

    // a target gives the VRAM of its large ubatch to its draft
    bool lend_ubatch();
    bool ubatch_lent = false; // the hot store was not refit since, the next generation step does it

    // make the small allocations of the GPU backend that a step cannot fail on
    void backend_prewarm();

    // move the KV cache back from host memory, hot slots of this context or its target pay for it
    void kv_back_before_slots();
    uint32_t kv_back_n_ctx = 0; // what it was last tried with
    size_t   kv_back_have  = 0;
    int      kv_back_failed = 0; // tries at this size that took slots for nothing, two at most

    // size the compute buffers for n_ubatch_new; a growth takes VRAM from the expert hot store first, a shrink
    // gives it back unless refit is false. false when the buffers stay at the old size
    bool set_n_ubatch(uint32_t n_ubatch_new, bool refit = true);

    // adaptive ubatch: drop the large ubatch's compute buffers for a while and take them back, see llama_ubatch_release()
    bool release_ubatch();
    bool restore_ubatch();

    // with a cache in host memory for good: the buffers of a generation step now, not in the middle of the first reply
    void settle_ubatch();
    bool vram_probed = false; // see llama_dev_probe_vram()

    // switch to the largest ubatch that fits, from n_ubatch_max down by halves; false if none above n_ubatch_gen fits
    // n_tokens: of the batch that asks, 0 = not known. A long prompt can move the KV cache out for it
    bool grow_ubatch(uint32_t n_tokens = 0);

    // The ubatch below n_ubatch_gen that takes a generation step in one pass: one token per active sequence plus its draft.
    // Used only while a KV cache of this context or its target is in host memory: the difference in buffers can bring it
    // back, while a few hot slots more are not worth the switch at every turn, see kv_out()
    bool     kv_out() const;
    uint32_t ubatch_for(uint32_t n_tokens) const;
    bool     ubatch_prompt = true; // the last batch was not a generation step
    static constexpr uint32_t N_STEPS_UBATCH_GEN = 192;
    uint32_t n_steps_ubatch_gen = 0; // generation steps since the ubatch is n_ubatch_gen
    uint32_t n_ubatch_failed = 0; // smallest large ubatch that did not fit since the last generation step

    // smallest free memory of the GPUs this context uses, SIZE_MAX without a GPU
    size_t vram_free() const;

    // move the KV cache to host memory when the device has less than need_bytes free; see llama_kv_spill()
    bool spill_kv(size_t need_bytes);

    // move KV layers spilled to host memory back to the GPU while they fit; see llama_kv_unspill()
    bool unspill_kv(bool force);

    // re-slot the expert hot store to the VRAM free right now, up to hot_s_max.
    // `reserve` re-reserves the compute graph when the store changed - a reserved graph
    // holds pointers into the store's tensors, which the re-slot frees
    int32_t refit_expert_hotstore(bool reserve);

    // reserve the worst-case graph for the current sizes; false on failure
    bool reserve_worst_case_graph();

    // return true if the memory was updated
    bool memory_update(bool optimize);

    enum llama_pooling_type pooling_type() const;

    float * get_logits();
    float * get_logits_ith(int32_t i);

    float * get_embeddings();
    float * get_embeddings_ith(int32_t i);
    float * get_embeddings_seq(llama_seq_id seq_id);
    float * get_embeddings_span(int32_t span);

    float * get_embeddings_nextn();
    float * get_embeddings_nextn_ith(int32_t i);

    float * get_embeddings_layer_inp(uint32_t lid);

    ggml_tensor * get_layer_inp_dev() const { return layer_inp_dev; }
    ggml_tensor * get_h_nextn_dev()   const { return h_nextn_dev; }

    llama_token * get_sampled_tokens() const;
    llama_token   get_sampled_token_ith(int32_t idx);

    float * get_sampled_logits_ith(int32_t idx);
    size_t  get_sampled_logits_count(int32_t idx);

    float * get_sampled_probs_ith(int32_t idx);
    size_t  get_sampled_probs_count(int32_t idx);

    const llama_token * get_sampled_candidates_ith(int32_t idx);
    size_t get_sampled_candidates_count(int32_t idx);

    bool get_causal_attn() const;

    void attach_threadpool(
            ggml_threadpool_t threadpool,
            ggml_threadpool_t threadpool_batch);

    void detach_threadpool();

    void set_n_threads(int32_t n_threads, int32_t n_threads_batch);

    void set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data);

    void set_embeddings (bool value);
    void set_embeddings_nextn(bool value, bool masked);
    void set_embeddings_layer_inp(uint32_t lid, bool enable);
    void set_embeddings_layer_inp_dev(bool value);
    bool set_embeddings_layer_inp_attn(bool value);

    // whether decode accepts entries whose embd is a row of ctx_other's layer input device buffer
    bool supports_embd_row() const;

    // h_nextn device buffer, see llama_set_embeddings_nextn_dev()
    bool set_embeddings_nextn_dev(bool value);
    bool get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out);
    bool set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data);

    // state rows read from the h_nextn device buffer of ctx_src, see llama_set_ctx_state_src()
    bool set_ctx_state_src(llama_context * ctx_src);
    bool supports_state_row() const;
    void set_nextn_layer_offset(int32_t offset);
    bool set_mtp_chain(int32_t n_chain);
    const llama_token * get_mtp_chain(int32_t * n_tokens);
    void set_causal_attn(bool value);
    void set_n_draws(int32_t n_draws);
    void set_warmup(bool value);

    // resize the KV cache to n_ctx_new cells; see llama_set_n_ctx() in llama.h for the
    // return code semantics
    int32_t set_n_ctx(uint32_t n_ctx_new);

    // state cells for n sequences, see llama_seq_reserve() in llama-ext.h
    bool seq_reserve(uint32_t n);

    void set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end);

    // process a single ubatch with a specific graph type
    // if memory_context is provided, it will be applied first to the context's memory
    // ret contains the status of the graph computation
    // returns nullptr only if ret != GGML_STATUS_SUCCESS
    llm_graph_result * process_ubatch(
                const llama_ubatch & ubatch,
                    llm_graph_type   gtype,
            llama_memory_context_i * mctx,
                       ggml_status & ret);

    int encode(const llama_batch_ext & batch_inp);
    int decode(const llama_batch_ext & batch_inp);

    // compat version
    int encode(const llama_batch & batch_inp);
    int decode(const llama_batch & batch_inp);

    //
    // state save/load
    //

    size_t state_get_size();
    size_t state_get_data(      uint8_t * dst, size_t size);
    size_t state_set_data(const uint8_t * src, size_t size);

    size_t state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags);

    size_t state_seq_get_data(llama_seq_id seq_id,       uint8_t * dst, size_t size, llama_state_seq_flags flags);
    size_t state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags);

    bool state_load_file(
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    bool state_save_file(
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    size_t state_seq_load_file(
          llama_seq_id   seq_id,
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    size_t state_seq_save_file(
          llama_seq_id   seq_id,
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    //
    // perf
    //

    llama_perf_context_data perf_get_data() const;
    void perf_reset();

    llama_memory_breakdown memory_breakdown() const;

    llama_test_moe_cache_borrow_info moe_cache_borrow_info(ggml_backend_dev_t dev) const;

    size_t moe_cache_borrow_size(ggml_backend_dev_t dev) const;

    // whether this context allows sched_shared_parent, as the parent or as the child
    bool sched_shareable() const;

    //
    // training
    //

    void opt_init(struct llama_model * model, struct llama_opt_params lopt_params);

    // TODO: more flexible combinations of logical/physical batch size and context size
    void opt_epoch(
            ggml_opt_dataset_t      dataset,
            ggml_opt_result_t       result_train,
            ggml_opt_result_t       result_eval,
            int64_t                 idata_split,
            ggml_opt_epoch_callback callback_train,
            ggml_opt_epoch_callback callback_eval);

    void opt_epoch_iter(
            ggml_opt_dataset_t               dataset,
            ggml_opt_result_t                result,
            const std::vector<llama_token> & tokens,
            const std::vector<llama_token> & labels_sparse,
            llama_batch_ext                & batch,
            ggml_opt_epoch_callback          callback,
            bool                             train,
            int64_t                          idata_in_loop,
            int64_t                          ndata_in_loop,
            int64_t                          t_loop_start);

private:
    //
    // output
    //

    // Make sure enough space is available for outputs.
    // Returns max number of outputs for which space was reserved.
    uint32_t output_reserve(int32_t n_outputs);

    void output_reorder();

    // copy t_embd_span rows to embd_span, see llama_ubatch_get_spans()
    void output_embd_spans(const llama_ubatch & ubatch, ggml_tensor * t_embd_span);

    // map the output row index `i` to batch index
    int64_t output_resolve_row(int32_t i) const;

    // async-copy enabled layer-input tensors (per cparams.output_layer_inp)
    // from backend into host-side embd_layer_inp buffers
    bool extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens);

    // (re)allocate the device buffer for cparams.embeddings_layer_inp_dev
    void layer_inp_dev_alloc();

    // (re)allocate the device buffer for cparams.embeddings_nextn_dev, false if it does not fit
    bool h_nextn_dev_alloc();

    ggml_backend_t backend_from_dev(ggml_backend_dev_t dev) const;

    //
    // graph
    //

public:
    uint32_t graph_max_nodes(uint32_t n_tokens = 0) const;

    // can reuse the llm_graph_result instance of the context (for example to update a memory module)
    llm_graph_result * get_gf_res_reserve() const;

    // returns the result of ggml_backend_sched_graph_compute_async execution
    ggml_status graph_compute(ggml_cgraph * gf, bool batched);

    // reserve a graph with a dummy ubatch of the specified size
    ggml_cgraph * graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr);

    // inject = an ubatch of target features (DFlash) instead of tokens
    ggml_cgraph * graph_reserve_impl(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes, bool inject);

    bool set_sampler(llama_seq_id seq_id, llama_sampler * sampler);

private:
    llm_graph_result * get_gf_res_prev();

    llm_graph_params graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const;

    llm_graph_cb graph_get_cb() const;

    void vsub_init(uint32_t n_dynamic, uint32_t n_rank);
    void vsub_init_head(ggml_tensor * w, const llama_vocab_subset::head & head);

    // parameters defining the backend scheduler instance
    struct sched_params {
        size_t max_nodes  = 0;
        bool   parallel   = false;
        bool   op_offload = false;

        // a scheduler grows to fit larger graphs, max_nodes only sizes a new one
        bool can_reuse(const sched_params & other) const {
            return parallel   == other.parallel
                && op_offload == other.op_offload;
        }
    };

    // create a new backend scheduler with the given parameters, unless the current one can be reused
    void sched_new(const sched_params & params);

    // reserve a small ubatch graph on a new scheduler, returns the compute buffer size it needs on each device that can lend it to the MoE cache
    std::vector<std::pair<ggml_backend_t, size_t>> moe_cache_borrow_reserve(const llama_memory_context_i * mctx);

    // ctx_parent if the scheduler can allocate its graphs in the compute buffers of the parent, see ggml_backend_sched_new_child
    llama_context * sched_shared_parent() const;

    // wait until the parent and the other children, which share the compute buffers, are done with them
    void sched_sync_family();

    // ggml_backend_sched copy callback, copies only the experts used by MUL_MAT_ID and updates the MoE cache
    static bool sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data);

    // ggml_backend_sched realloc callback, counts and traces the graph reallocations of this context
    static void sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data);

    // disable auto fused ops (Flash Attention, Gated Delta Net) whose op lands on a device
    // that differs from the layer it belongs to (usually due to missing backend support)
    // returns true if auto flash attention was resolved to disabled
    bool resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs);

    // TODO: read/write lora adapters and cvec
    size_t state_write_data(llama_io_write_i & io);
    size_t state_read_data (llama_io_read_i  & io);

    size_t state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags);
    size_t state_seq_read_data (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

    //
    // members
    //

    const llama_model & model;

    llama_cparams cparams;
    bool kv_rows_active = false;

    llama_adapter_cvec_ptr  cvec;
    llama_adapter_loras_ptr loras;

    llama_cross cross; // TODO: tmp for handling cross-attention - need something better probably

    llama_memory_ptr memory;
    llama_memory_params params_mem = {}; // kept to recreate the memory if auto flash attention resolves to disabled
    llama_moe_cache_ptr moe_cache;

    // decode output (2-dimensional array: [n_outputs][n_vocab])
    buffer_view<float> logits = {nullptr, 0};

    // embeddings output (2-dimensional array: [n_outputs][n_embd])
    // populated only when pooling_type == LLAMA_POOLING_TYPE_NONE
    buffer_view<float> embd = {nullptr, 0};

    // hidden state required by the nextn layers (2-dimensional array: [n_outputs][n_embd])
    // populated only when cparams.embeddings_nextn is enabled and the model graph
    // sets llm_graph_result::t_h_nextn
    buffer_view<float> embd_nextn = {nullptr, 0};

    // tokens drafted by the last MTP chain decode (see set_mtp_chain)
    std::vector<llama_token> mtp_chain_out;

    // host buffers for output layer input embeddings, per layer
    // populated when cparams.output_layer_inp[il] is true
    std::vector<buffer_view<float>> embd_layer_inp;
    std::vector<int32_t> embd_batch_idxs; // extracted index -> original batch index

    struct sampling_info {
        // !samplers.empty() to check if any samplers are active
        std::map<llama_seq_id, llama_sampler *> samplers;

        buffer_view<float>       logits     = {nullptr, 0};
        buffer_view<llama_token> sampled    = {nullptr, 0};
        buffer_view<float>       probs      = {nullptr, 0};
        buffer_view<llama_token> candidates = {nullptr, 0};

        std::vector<uint32_t> logits_count;
        std::vector<uint32_t> probs_count;
        std::vector<uint32_t> candidates_count;

        // optimization
        std::vector<llama_token> token_ids_full_vocab;
    };

    sampling_info sampling;

    // sequence embeddings output (map of [n_embd] vectors)
    // populated only when pooling_type != LLAMA_POOLING_TYPE_NONE
    std::map<llama_seq_id, std::vector<float>> embd_seq;

    // span embeddings output, see llama_get_embeddings_pool_span()
    std::map<int32_t, std::vector<float>> embd_span;

    // reuse the batch_allocr to avoid unnecessary memory allocations
    std::unique_ptr<llama_batch_allocr> balloc;

    uint32_t n_input_tensors = 0; // number of tensors marked as input during the last graph reserve
    uint32_t n_outputs = 0; // number of actually-used outputs in the current ubatch or last logical batch

    std::vector<int32_t> output_ids; // map batch token positions to ids of the logits and embd buffers

    struct swap_info {
        uint32_t i0;
        uint32_t i1;
    };

    std::vector<swap_info> output_swaps;

    ggml_backend_sched_ptr sched;

    // the context passed as llama_context_params::ctx_other, e.g. the target of a draft context, it must outlive this context
    llama_context * ctx_parent = nullptr;

    // the scheduler is a child of the scheduler of ctx_parent and allocates its graphs in the compute buffers of the parent
    bool sched_child = false;

    // the contexts whose scheduler is a child of the scheduler of this context
    std::vector<llama_context *> ctx_children;

    sched_params sched_params_cur;

    bool sched_need_reserve = true;

    // whether the reserve graph has a logits tensor, set in sched_reserve()
    // true until then, because the first output_reserve() runs before any graph is reserved
    bool graph_has_logits = true;

    // state of sched_copy_experts, reset before each graph compute
    struct copy_experts_info {
        const ggml_tensor *  ids = nullptr;
        std::vector<int32_t> ids_data;
        std::vector<bool>    used;

        void reset() {
            ids = nullptr;
            ids_data.clear();
            used.clear();
        }
    };

    copy_experts_info copy_experts;

    // graph reallocations during inference where the backend assignments did not change, split by whether the
    // graph size is the same as the previously scheduled one (unexpected) or different
    int32_t n_reallocs_same = 0;
    int32_t n_reallocs_diff = 0;

    ggml_backend_t backend_cpu = nullptr;
    std::vector<ggml_backend_ptr> backends;

    // second instance of the GPU backend, its stream uploads prefetched expert weights
    ggml_backend_ptr backend_pf;

    // the context passed as ctx_other, whatever the arch does with it
    llama_context * ctx_sibling = nullptr;

    // the expert prefetch slots exist only while the compute buffers are sized for the large ubatch,
    // streamed weights need the slots at every batch size
    bool prefetch_active() const;

    // training
    ggml_opt_context_t opt_ctx = nullptr;

    ggml_threadpool_t threadpool       = nullptr;
    ggml_threadpool_t threadpool_batch = nullptr;

    ggml_abort_callback abort_callback      = nullptr;
    void *              abort_callback_data = nullptr;

    std::vector<std::pair<ggml_backend_t, ggml_backend_set_n_threads_t>> set_n_threads_fns;

    // pointers and buffer types used for the compute buffer of each backend
    std::vector<ggml_backend_t>             backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;
    std::vector<size_t>                     backend_buf_exp_size; // expected buffer sizes

    // Separate arenas give batches with and without outputs distinct CUDA graph cache keys.
    std::array<llm_graph_result_ptr, 2> gf_res_prev;
    llm_graph_result_ptr gf_res_reserve;

    llm_graph_result * gf_res_prev_active = nullptr;

    std::unique_ptr<llama_expert_heatmap> expert_heatmap;
    std::unique_ptr<llama_expert_hotstore> expert_hotstore;

    // dense models: FFN weights that move between VRAM and host memory (--stream-weights auto). The hot store functions
    // (shrink, drop, refit) work on it when there is no hot store
    std::unique_ptr<llama_weight_tier> weight_tier;

    // weights in VRAM before free_expert_hotstore_bytes() made room for something temporary, 0 after the next refit
    int weight_tier_lent = 0;

    void init_weight_tier();
    bool resize_weight_tier(int n);

    // what the last context growth had to find in VRAM, so refit_expert_hotstore() can leave
    // room for the next one instead of handing slots straight back. 0 until one is measured.
    size_t ctx_grow_need = 0;

    // hot slots given back for CUDA graphs that did not fit, see graph_oom_relief()
    int graph_oom_given = 0;
    int64_t graph_oom_built_at = 0; // the backend's count of made graphs at the last give-back
    size_t graph_oom_hold() const;

    // buffer type the hot store was allocated from; needed to re-allocate it smaller
    // when a growing KV cache wants the VRAM back (see set_n_ctx())
    ggml_backend_buffer_type_t expert_hotstore_buft = nullptr;

    // decode batches that were too wide for the tier, so the store held VRAM without
    // being read. a wide speculative draft keeps this at 100% for a whole run.
    int64_t expert_tier_n_bypassed = 0;

    // count only the accepted prefix of a draft in the heatmap (--expert-heat-defer)
    bool expert_heat_defer = true;

    // the batch waiting to be counted, and the first position it held. see expert_heat_update().
    llama_expert_sel expert_heat_held;
    llama_pos        expert_heat_held_pos = -1;
    bool             expert_heat_held_ok  = false;

    void expert_heat_update(const llm_graph_result * res, const llama_ubatch & ubatch);

    // what the last decode cost the host bus, see llama_expert_hotstore::count_cold().
    // -1 until the store is filled
    int32_t expert_cold_distinct = -1;
    int32_t expert_cold_n_tokens = 0;

    // host buffer for the model output (logits and embeddings)
    ggml_backend_buffer_ptr buf_output;

    // reduced draft LM head, nullptr = full LM head
    std::unique_ptr<llama_vocab_subset>  vsub;
    std::vector<ggml_context_ptr>        vsub_ctxs;
    std::vector<ggml_backend_buffer_ptr> vsub_bufs;
    // device buffer with enabled layer inputs, [n_layer_inp*n_embd, n_batch], row = batch index
    ggml_context_ptr        ctx_layer_inp_dev;
    ggml_backend_buffer_ptr buf_layer_inp_dev;
    ggml_tensor *           layer_inp_dev = nullptr;
    ggml_backend_dev_t      layer_inp_dev_dev = nullptr;
    ggml_backend_t          layer_inp_backend = nullptr;

    // ordering with the reader context (no host sync):
    //   written - recorded by this context after the batch, waited on by the reader
    //   read    - recorded by the reader after it consumed the rows, waited on by this context
    ggml_backend_event_ptr ev_layer_inp_written;
    ggml_backend_event_ptr ev_layer_inp_read;
    bool ev_layer_inp_read_recorded = false;

    // device buffer with the h_nextn rows, F32 [n_embd_nextn, n_batch + n_seq_max]:
    // row r < n_batch is the token at batch index r of the last decode, row n_batch + s is set by the host for seq s
    // ordered with the reader context like the layer input buffer
    ggml_context_ptr        ctx_h_nextn_dev;
    ggml_backend_buffer_ptr buf_h_nextn_dev;
    ggml_tensor *           h_nextn_dev = nullptr;
    ggml_backend_dev_t      h_nextn_dev_dev = nullptr;
    ggml_backend_t          h_nextn_backend = nullptr;
    ggml_backend_event_ptr  ev_h_nextn_written;
    ggml_backend_event_ptr  ev_h_nextn_read;
    bool ev_h_nextn_written_recorded = false;
    bool ev_h_nextn_read_recorded    = false;

    // keep copies of the per-sequence memory on the device
    std::map<llama_seq_id, llama_memory_buffers> mem_storage;

    bool has_evaluated_once = false;

    // env: LLAMA_GRAPH_REUSE_DISABLE
    bool graph_reuse_disable = false;

    // true after the prism.hadamard coverage check passes on a reserved graph
    bool hadamard_verified = false;

    // perf
    mutable int64_t t_start_us  = 0;
    mutable int64_t t_load_us   = 0;
    mutable int64_t t_p_eval_us = 0;
    mutable int64_t t_eval_us   = 0;

    mutable int64_t t_compute_start_us = 0;
    mutable int64_t n_queued_tokens    = 0;

    bool sync_pending = false; // work was queued on the backends since the last synchronize()

    mutable int32_t n_p_eval = 0; // number of tokens in eval calls for the prompt (with batch size > 1)
    mutable int32_t n_eval   = 0; // number of eval calls

    mutable int32_t n_reused = 0; // number of times the previous graph was reused
};
