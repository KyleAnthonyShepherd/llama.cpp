#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

#include "ggml-cpp.h"

struct llama_model;
struct llama_expert_heatmap;
struct llama_expert_sel;

// stores per-layer sizing for the Mixture of Experts GPU hot store.
// one "slot" holds a single expert's weights for one layer.
struct llama_expert_hotstore {
    int n_layers;
    int n_experts;
    int hot_s;
    // the slot count the store was asked for at load, resize() never goes above it. All experts if
    // the count was fitted (-ehs -1): the fit assumed larger compute buffers than a generation step has.
    int hot_s_max;
    // VRAM that a refit leaves to other programs, 0 = the margin of the KV cache
    size_t vram_margin = 0;

    // No reserved slices. A cold draw lands on a real slot and its contribution is removed by
    // the mask llama_expert_tier_build() applies to the hot output, so no slot has to hold
    // zeros. That gives every slice back to an expert - the old landing pad cost n_expert_used
    // of them (29 experts instead of 37 in a 2688 MiB store).
    //
    // The cost is that a token's ids are no longer distinct (every cold draw names slot 0), so
    // the tier stays under the 4 token limit the MMQ/MMF id compaction imposes. See the TODO in
    // llama-expert-tier.h: fixing that kernel is what buys wide batches back.
    //
    // Hot tensor layout, hot_s slices, all resident experts.
    int n_expert_used;

    // bytes of a single expert slot per layer, summed over that layer's
    // expert weight tensors (gate/up/down, incl. chexps variants)
    std::vector<size_t> bytes_per_slot;

    // one hot tensor per expert weight tensor, shape {ne0, ne1, hot_s}
    struct entry {
        int          layer_idx;
        ggml_tensor* src; // model tensor holding all n_experts slices
        ggml_tensor* dst; // hot tensor holding hot_s slots, or its group's bank in shared mode
        int          bank = 0; // index into its group's banks (shared mode)
        ggml_tensor* scale = nullptr; // per-expert f32 scale of src, if the model has one
    };
    std::vector<entry> entries;

    // per-layer index into entries (built once in ctor, entries stable after)
    std::vector<std::vector<entry *>> entries_by_layer;

    // shared mode (--expert-pool shared): the layers whose expert tensors have the same types and
    // shapes form a layout group. The group has one bank of hot_s x n_layers_in_group slots per
    // expert tensor, and the bank holds the group's hottest (layer, expert) pairs.
    // hot_s stays the per-layer unit, so the sizing and the VRAM lending code see no change.
    bool shared = false;

    // visits per token of each layer (looped models run some layers several times), empty = 1 each.
    // In shared mode each group gets the share of the VRAM its layers' visits have.
    std::vector<int> layer_visits;

    struct pool_group {
        std::vector<int>           layers;
        int                        n_slots = 0;
        std::vector<ggml_tensor *> banks;        // same order as entries_by_layer of each layer
        std::vector<int>           owner_layer;  // per bank slot, -1 = empty
        std::vector<int>           owner_expert;
        std::vector<int>           dwell_count;
    };
    std::vector<pool_group> groups;

    // slot_map[il * n_experts + e] = bank slot of expert e of layer il, -1 = cold (shared mode)
    std::vector<int> slot_map;

    // slot_to_expert[il][p] = expert id held in slot p of layer il, or -1 if empty.
    // stable across re-syncs: an expert that stays hot keeps its slot.
    std::vector<std::vector<int>> slot_to_expert;

    // per-layer LUT and mask for in-graph routing.
    // hot_lut[e]   = n_expert_used + slot if e is hot, 0 if e is cold. f32 so the graph can add
    //                the draw position on top without a second gather, see
    //                llama_expert_tier_build(). Exact: every value is a small integer.
    // cold_mask[e] = 1.0f if e is cold, else 0.0f. Passed to mul_mat_id_cold, and reused in the
    //                graph to pick up the draw position for cold draws only.
    struct layer_lut {
        ggml_tensor * hot_lut   = nullptr; // f32[n_experts]
        ggml_tensor * cold_mask = nullptr; // f32[n_experts]
    };

    std::vector<layer_lut> luts; // size n_layers

    // bumped on every resync that swapped >0 slots; build_moe_ffn_tiered
    // compares to its own cached counter to know whether H2D is needed.
    int64_t luts_version = 0;

    // keeps the GPU buffer (and its no_alloc context) alive
    ggml_context_ptr        ctx;
    ggml_backend_buffer_ptr buf;

    // host buffer of the cold masks: only the CPU part reads them, so no copy per MoE visit
    ggml_context_ptr        ctx_host;
    ggml_backend_buffer_ptr buf_host;

    // optional backend of the store's device: copy_top_s() queues its uploads on it and waits once,
    // instead of waiting for each slice
    ggml_backend_t upload_backend = nullptr;

    // ranks the fetch lane's victim slots, set by the context
    const llama_expert_heatmap * heat = nullptr;

    // Fetch lane: the plan op of a tier batch makes the experts it uploads resident in slots of the visit's layer.
    // want = the cold experts to upload, most rows first; cnt[e] = rows of expert e in this visit. Writes the slot or
    // -1 per expert, returns how many got one. The host state and cold masks change at once; admit_flush() queues the
    // device LUT rows.
    // The visit's hot part is queued before the plan op, so it reads the old slot contents.
    int  admit(int il, const int32_t * cnt, const int32_t * want, int n_want, int32_t * slot);
    // queue the device LUT rows that admit() changed on `backend`, so the later visits of the graph read them
    void admit_flush(ggml_backend_t backend);
    int64_t admit_n = 0;

    // The admissions are for the prompt only: the first admit() of a prompt keeps the slot owners, and
    // admit_restore() puts them back when decode starts, so decode runs on the store it had before the prompt.
    // The copies run like resync swaps (background, slots cold until they land). Call it between graphs, with the
    // device idle.
    bool    admit_active = false;
    void    admit_restore();
    int64_t restore_n = 0;
    int64_t restore_t0_us = 0; // a put-back is in flight since then (LLAMA_EXPERT_DEBUG logs its time)
    int     small_run     = 0; // batches in a row below the lane's size, counted by the context
    // upload rate of single expert slices, measured once at the first allocate() with the lane on
    double probe_bps = 0.0;

    // VRAM one slot costs across every layer
    size_t bytes_per_slot_total() const;

    // VRAM the store holds on the device right now, 0 when it is off. resize() frees this
    // before it allocates, so it is available to a re-slot on top of what the device reports free
    size_t bytes_resident() const;

    // largest resident slot count whose store fits in `bytes`, clamped to [0, hot_s_max]
    int slots_that_fit(size_t bytes) const;

    // Re-slot the store to new_hot_s, clamped to [0, hot_s_max]. Shrinking hands VRAM back
    // to a growing KV cache; growing takes it back once the context shrinks again. Frees
    // the old buffer before allocating the new one - a shrink happens precisely when VRAM
    // is tight, so an allocate-then-free peak of old+new is what we cannot afford. That
    // costs a re-plant from host either way. Returns bytes released (0 when it grew).
    size_t resize(int new_hot_s, const llama_expert_heatmap & heatmap, ggml_backend_buffer_type_t gpu_buft);

    // true once the first copy of the top-S experts landed (once per session)
    bool is_filled = false;

    // re-sync cadence in tokens; 0 disables periodic re-sync
    int sync_period = 0;
    // tokens_total at the last sync (fill or re-sync) for boundary-cross check
    int64_t last_sync_tokens = 0;

    // hysteresis gate (Trick 6): a resident slot is only swapped when a cold
    // expert scores >= hyst * the incumbent AND the slot has dwelled long enough
    float hyst  = 0.0f; // 0 = gate off (swap freely)
    int   dwell = 0;    // minimum syncs a resident must keep; 0 = off
    // dwell_count[il][p] = syncs since slot p last changed (0 = fresh/empty)
    std::vector<std::vector<int>> dwell_count;

llama_expert_hotstore(const llama_model * model, int n_layers,
                      int n_experts, int n_expert_used, int hot_s, int sync_period = 0,
                      float hyst = 0.0f, int dwell = 0, bool shared = false);

    ~llama_expert_hotstore();

    // allocate the GPU hot store for `hot_s` slots. returns false (and
    // leaves the store disabled) on failure or shortage of VRAM.
    bool allocate(ggml_backend_buffer_type_t gpu_buft);

    // touch every page of the host expert weights from a few threads. A memory-mapped model is in the file cache
    // after the load (PrefetchVirtualMemory on Windows), but each page still takes a soft fault on its first access:
    // ~3.4M faults for Inkling 2 Mini, which otherwise land on the first prompt
    void prefault_host() const;

    // copy the top-S expert slices for every layer into the GPU hot store,
    // using the given heatmap for the ranking. one-shot (guarded by is_filled).
    void copy_top_s(const llama_expert_heatmap & heatmap);

    // static plant: fill slots 0..hot_s-1 with experts 0..hot_s-1 per layer,
    // build LUTs/masks accordingly, no heatmap, no resync. Diagnostic only:
    // isolates the dual-path graph from the heat/dynamic-copy path.
    void plant_static();

    // re-sync the hot store to the current heatmap ranking, swapping only
    // the experts that changed (stable slots; unchanged experts not re-copied).
    void resync_top_s(const llama_expert_heatmap & heatmap);

    // cadence-gated wrapper: re-sync only if tokens_total crossed sync_period;
    // multi_slot freezes the hot store (static slots, no swapping)
    void maybe_resync(const llama_expert_heatmap & heatmap, bool multi_slot);

    // returns the GPU slot index holding expert_id in layer il, or -1 if none
    int slot_of(int layer_idx, int expert_id) const;

    // diagnostic: count how many router-selected expert ids hit a hot slot.
    // reads the selected_experts tensors (call after synchronize).
    void log_hit_rate(const std::vector<std::pair<int, ggml_tensor *>> & moe_sel);

    // Distinct cold experts `sel` touches, summed over layers. This is what a batch costs on the
    // host bus: ggml_mul_mat_id_cold groups its rows by expert, so an expert selected by several
    // tokens of the batch is read once. Returns -1 before the store is filled.
    int count_cold(const llama_expert_sel & sel) const;

    // rebuild hot_lut/cold_mask from slot_to_expert for every layer
    // and H2D-copy them into the GPU tensors. bumps luts_version.
    // called from copy_top_s (initial fill) and resync_top_s (swaps).
    void update_luts();

    void log() const;

    // shared mode: one line per group with the hot experts of each layer
    void log_pool(const char * tag) const;

    // resync swaps so far: count, bytes, decode time they blocked (decisions, LUT upload, copies
    // unless they run in the background), and the background copy time
    int64_t              swap_n     = 0;
    size_t               swap_bytes = 0;
    int64_t              swap_us    = 0;
    std::atomic<int64_t> swap_bg_us{0};
    std::atomic<int64_t> swap_last_us{0};
    std::atomic<int>     swap_progress{0}; // jobs of the running swap thread done so far
    ggml_backend_t       swap_up = nullptr; // the swap thread's own stream on the store's device
    size_t               swap_published = 0;

    // Background swaps (default, LLAMA_EXPERT_SWAP=bg): a worker thread copies the slots of a resync
    // while decode goes on. Until poll_swaps() sees the copies done, those slots stay cold in the
    // LUTs, so no graph reads a slot that is being written. LLAMA_EXPERT_SWAP=batch queues the copies
    // on upload_backend and waits once; LLAMA_EXPERT_SWAP=sync is the old blocking copy per slice.
    // Call only after the decode's graph is done: it may upload the LUTs.
    void poll_swaps(bool wait, bool publish = true);

private:
    // copy expert ex of layer il into slot p of its hot tensors (the group's banks in shared mode),
    // queued on `backend` when given, else blocking. Returns bytes copied.
    size_t set_slot(int il, int ex, int p, ggml_backend_t backend);
    void   resync_pool(const llama_expert_heatmap & heatmap);

    enum swap_mode_t { SWAP_SYNC, SWAP_BATCH, SWAP_BG };
    swap_mode_t swap_mode = SWAP_BG;

    // backend for queued copies and LUT uploads, nullptr in sync mode (blocking copies)
    ggml_backend_t swap_backend() const;
    // copy (or queue) one resync swap, returns its bytes
    size_t queue_swap(int il, int ex, int p);
    // end of a resync with swaps: wait for or start the copies, upload the LUTs
    void swap_finish();

    // host copy of every layer's hot LUT [n_layers * n_experts], and the layers admit() changed
    std::vector<float>   lut_h;
    std::vector<uint8_t> lut_dirty;
    std::vector<int>     group_of_layer; // shared mode, -1 = no group
    // slot owners before the prompt: per-layer slot_to_expert, or per group (owner_layer, owner_expert)
    std::vector<std::vector<int>> snap_a;
    std::vector<std::vector<int>> snap_b;

    std::thread                     swap_thread;
    std::atomic<bool>               swap_done{true};
    std::vector<std::array<int, 3>> swap_pending; // (layer, expert, slot) being copied
    std::vector<uint8_t>            pending_map;  // [il * n_experts + e] = 1 while its copy is in flight
};
