#pragma once

#include "llama-memory-hybrid.h"

#include <array>
#include <limits>
#include <memory>
#include <vector>

//
// llama_memory_hybrid_idx
//

// llama_memory_hybrid plus a third cache with one indexer key per token, for block-sparse attention (qwen4exp QSA)
// the indexer is a side buffer over the attention cells: same size, padding, streams and slots, so cell j is one token in both

class llama_memory_hybrid_idx : public llama_memory_hybrid {
public:
    llama_memory_hybrid_idx(
        const llama_model & model,
                     bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   rs_replay,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
                            /* the indexer cache exists only if this is given */
    const layer_filter_cb & filter_idx);

    // Defined out of line because kpool_layout is incomplete here.
    ~llama_memory_hybrid_idx();

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    // the indexer cache has the same cells as the attention cache, so it resizes and spills with it
    bool   resize(uint32_t n_new) override;
    size_t resize_peak_bytes(uint32_t n_new) const override;

    bool spill_layers()    override;
    bool unspill_layers(bool force) override;
    size_t spilled_bytes(size_t budget) const override;
    bool spill_minor(size_t budget) override;
    bool main_in_host() const override;
    bool slots_stats(uint64_t & n_bank, uint64_t & n_cache) const override; // fork

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0)       override;

    //
    // llama_memory_hybrid_idx specific API
    //

    llama_kv_cache * get_mem_idx() const;   // nullptr when the model carries no indexer

    // The model's indexer pool size.
    uint32_t get_kpool() const { return hparams_idx.indexer_kpool; }

    // Whether pools are kpool consecutive cells in sequence order (qwen4exp) instead of kpool consecutive positions.
    bool get_kpool_by_order() const { return hparams_idx.indexer_kpool_by_order; }

    // Which cells of a sequence make up which pool of kpool consecutive positions (or cells, in order mode).
    // It is kept here because it outlives the batch: pools are fixed by the positions relative to the
    // sequence's first one, so a ubatch only ever appends to it. A sequence edit drops it from the stale
    // position on, or all of it for an edit at or before the first position, see mem_idx_stale.
    struct kpool_layout;

    const kpool_layout & kpool_layout_update();
    const kpool_layout & kpool_layout_get() const;

    // Most pools the layout can hold, the graph reserve is made for it.
    // A stream of N cells gives N / kpool pools while each cell has one sequence. Sequences that share cells
    // (seq_cp in a unified cache, tokens of several sequences) each list the shared pools: then it is per sequence.
    uint32_t kpool_n_max() const;

    // Set when kpool_n_max() grew: the context must reserve its worst-case graph again.
    bool kpool_reserve_stale() const { return kpool_stale; }
    void kpool_reserve_done() { kpool_stale = false; }

    // The pooled keys persist in the idx cache across batches. A sequence edit can regroup the pools
    // from some position on, which stales every pooled key at or after it. POS_CLEAN means none.
    using stale_pos_t = std::array<llama_pos, LLAMA_MAX_SEQ>;

    static constexpr llama_pos POS_CLEAN = std::numeric_limits<llama_pos>::max();

    static stale_pos_t stale_pos_clean() {
        stale_pos_t res;
        res.fill(POS_CLEAN);
        return res;
    }

    // fork: the pooled keys have a dense table of their own, the cache rows hold the raw keys only (indexer_kpool_row = 1)
    // see llama-memory-hybrid-idx-table.inc
    static constexpr uint32_t KPOOL_STALE_MAX = 256; // more stale pools than this are made again by a memory update

    bool               kpool_has_table()                const { return kpool_tab != nullptr; }
    uint32_t           kpool_table_id()                 const; // changes when the tensors do
    ggml_tensor      * kpool_table_get(int32_t il)      const; // nullptr without a table
    ggml_backend_dev_t kpool_raw_host_dev(int32_t il)   const; // the GPU that reads the raw keys of the layer from host memory, else nullptr
    int32_t            kpool_slot(int64_t cell)         const; // the slot of the pool whose last member is in this cell
    uint32_t           kpool_slot_pad()                 const;
    void               kpool_slot_take(int64_t cell);
    const std::vector<uint32_t> & kpool_slots_free()    const;
    const std::vector<uint32_t> & kpool_slots_free(uint32_t n_want); // looks for slots of dropped pools if there are fewer
    bool               kpool_repool_need();
    bool               kpool_table_apply(llama_context * lctx);

    const stale_pos_t & mem_idx_stale_get() const { return mem_idx_stale; }
    void mem_idx_stale_clear() { mem_idx_stale.fill(POS_CLEAN); }

private:
    // forget seq_id (all of it if seq_id < 0) in every cache at once, so a failed restore cannot leave the caches out of step
    // seq_id < 0 drops the whole context, as the caches themselves do on a failed restore
    void state_drop(llama_seq_id seq_id);

    // the indexer cache holds one key head per layer, so it needs its own hparams:
    // llama_kv_cache keeps a reference to what it is given
    llama_hparams hparams_idx;

    const std::unique_ptr<llama_kv_cache> mem_idx;

    // unique_ptr because kpool_layout is incomplete here
    std::unique_ptr<kpool_layout> kpool_lay;

    // fork: see llama-memory-hybrid-idx-table.inc
    struct kpool_table;
    std::unique_ptr<kpool_table> kpool_tab;
    bool kpool_tab_grow = false;

    void     kpool_table_init(const llama_model & model, bool no_alloc, bool offload, const layer_filter_cb & filter_idx);
    bool     kpool_table_alloc();
    uint32_t kpool_table_slots(uint32_t n_cells) const;
    size_t   kpool_table_bytes(uint32_t n_cells) const;
    bool     kpool_table_update(const std::vector<llama_ubatch> & ubatches);
    bool     kpool_table_seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst);
    void     kpool_table_breakdown(std::map<ggml_backend_buffer_type_t, size_t> & mb) const;
    void     kpool_slot_gc();
    bool     kpool_repool(llama_context * lctx);
    template <typename F> void kpool_stale_each(const F & fn) const;

    // seq_id < 0 stales every sequence, p0 < 0 stales the sequence from its first position
    void mem_idx_stale_set(llama_seq_id seq_id, llama_pos p0);

    // the position an edit at p0 stales the sequence from
    llama_pos mem_idx_stale_pos(llama_seq_id seq_id, llama_pos p0) const;

    stale_pos_t mem_idx_stale = stale_pos_clean();

    // true when the sequences pass the pool bound of unshared cells with these ubatches, kpool_n_max() grows then
    bool kpool_shared_update(const std::vector<llama_ubatch> & ubatches);

    bool kpool_shared = false; // kpool_n_max() is per sequence
    bool kpool_stale  = false;
};

class llama_memory_hybrid_idx_context : public llama_memory_hybrid_context {
public:
    class kpool_access {
    public:
        ggml_tensor * gather_key_gate(ggml_tensor * idxs) const;
        ggml_tensor * scatter_pooled(ggml_tensor * values, ggml_tensor * idxs) const;
        ggml_tensor * gather_pooled(ggml_tensor * idxs) const;

    private:
        friend class llama_memory_hybrid_idx_context;

        kpool_access(ggml_context * ctx, ggml_tensor * k, int64_t n_embd, ggml_tensor * table); // fork: table

        ggml_context * ctx;
        ggml_tensor  * key_gate;
        ggml_tensor  * pooled;
    };

    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    // used for errors
    explicit llama_memory_hybrid_idx_context(llama_memory_status status);

    // used to create a full-cache context
    explicit llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem);

    // used to create an update context
    llama_memory_hybrid_idx_context(
            llama_memory_hybrid_idx * mem,
                      llama_context * lctx,
                               bool   optimize);

    // used to create a batch processing context from a batch
    llama_memory_hybrid_idx_context(
            llama_memory_hybrid_idx * mem,
                    slot_info_vec_t   sinfos_attn,
                    slot_info_vec_t   sinfos_idx,
          std::vector<llama_ubatch>   ubatches);

    ~llama_memory_hybrid_idx_context(); // Defined out of line because kpool_state is incomplete here.

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status get_status() const override;

    //
    // llama_memory_hybrid_idx_context specific API
    //

    // nullptr with no indexer
    const llama_kv_cache_context * get_idx() const;

    // streams in the current slot info, the `ns` of get_k/get_v; 1 if unified
    uint32_t get_n_stream() const;

    // glm5-next and qwen4exp, complete pools of kpool cells per sequence, scored as whole pools.
    uint32_t get_n_kpool    () const; // Padded pool count, where the last pool is always unused.
    uint32_t get_n_kpool_new() const; // Pools to re-pool this ubatch, padded to a stable bound, never below 1.
    uint32_t get_n_kpool_new(const llama_ubatch & ubatch) const; // fork: at most what a batch of this size can have
    uint32_t get_kpool_layout() const; // fork: changes when the tensors of the index do
    const llama_memory_hybrid_idx * get_mem() const { return mem; } // fork
    kpool_access get_kpool_access(ggml_context * ctx, int32_t il, int64_t n_embd) const;
    // sel_mask (F32 [n_sel, 1, 1, n_tokens], can be null): 0 for the live selection slots, -inf for the dead ones
    // new_pool_old, new_pool_cur (I32 [kpool*n_new], fork, can be null): new_pool_idxs in two parts for raw keys in host
    // memory: the cells of earlier ubatches, -1 for others, and the tokens of this ubatch, n_tokens for others
    // new_pool_pos (I32 [4*n_new]): M-RoPE position of each new pool's first member, for pooled keys rotated at pooling time
    void set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
                         ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
                         const llama_ubatch * ubatch, ggml_tensor * new_pool_pos = nullptr,
                         ggml_tensor * new_pool_old = nullptr, ggml_tensor * new_pool_cur = nullptr) const;

private:
    llama_memory_hybrid_idx * mem = nullptr;

    // streams per ubatch, read from the slot infos before ctx_idx takes them
    // declared first, so it is initialised while sinfos_idx is still intact
    const std::vector<uint32_t> ns_ubatch;

    // the indexer cells of each ubatch, kept for pools in cache order (qwen4exp): token s*n + i of ubatch u
    // sits in cell idxs[s][i] of stream strm[s] of sinfos_kpool[u], and several cells can share a position
    const slot_info_vec_t sinfos_kpool;

    // null unless the model has an indexer
    const llama_memory_context_ptr ctx_idx;

    // update context only: the pool bound grew, see llama_memory_hybrid_idx::kpool_reserve_stale
    const bool reserve_stale = false;
    const bool repool        = false;   // fork: update context only, see llama_memory_hybrid_idx::kpool_repool_need
    llama_context * lctx     = nullptr; // fork: update context only

    bool kpool_full = false; // fork: made for the graph reserve

    // mirrors the base class's ubatch cursor, which is private there
    size_t i_cur = 0;

    // Which pools of the layout this ubatch must re-pool. The layout itself belongs to the memory.
    struct kpool_state;
    kpool_state kpool_build_sizes() const;
    void kpool_build_state(const llama_ubatch & ubatch);
    const kpool_state & kpool_cur() const;

    // unique_ptr because kpool_state is incomplete here.
    std::unique_ptr<kpool_state> kpool_st;

    // The ubatch kpool_st was built for, guards against reads before apply.
    size_t i_kpool = SIZE_MAX;

    // Whether this context tracks k-pool states.
    bool kpool_track() const;

    // Positions each sequence must re-pool from, cleared only after the first ubatch succeeds
    llama_memory_hybrid_idx::stale_pos_t mem_idx_stale_batch = llama_memory_hybrid_idx::stale_pos_clean();
};

// fork: the rows of a cache [n_embd_head, n_head, n_cells] that the lists [n_res, n_lists] name, a row < 0 gives zeros
// the GPU reads them from pinned host memory itself, no other row is copied
ggml_tensor * llama_build_kv_gather(ggml_context * ctx, ggml_backend_sched_t sched, ggml_backend_dev_t dev, ggml_tensor * kv, ggml_tensor * rows);

// fork: the mean [n_embd, n_pool] over the members of each pool, rows: [n_embd, kpool, n_pool]
ggml_tensor * llama_build_kpool_mean(ggml_context * ctx, ggml_tensor * rows);
