// fork: compute buffers and draft step aside for an image encode
// Included by server-context.cpp at file scope, at the place this code used to be: not a standalone file.
// Kept out of server-context.cpp so that upstream merges do not conflict with it (see FORK-SYNC.md).

// The large ubatch of the adaptive mechanism holds its compute buffers between batches, and on a long context they
// can take more than the whole hot store (1.8 GiB for the target and 0.8 GiB for the MTP draft at -ub 4096 and 34k
// cells, 6 GB card). When the device is short of room for an encode, they go back to the small ubatch's size
// first and come back after it, before the hot store refits. The draft borrows from the target's store, so it
// steps aside first and comes back last
struct ubatch_step_aside {
    llama_context * tgt;
    llama_context * dft;
    bool tgt_released = false;
    bool dft_released = false;

    ubatch_step_aside(llama_context * ctx_tgt, llama_context * ctx_dft) : tgt(ctx_tgt), dft(ctx_dft != ctx_tgt ? ctx_dft : nullptr) {}

    // when fewer than n_bytes are free
    void release(size_t n_bytes) {
        if (n_bytes == 0 || llama_vram_free(tgt) >= n_bytes) {
            return;
        }
        dft_released = dft && llama_ubatch_release(dft);
        tgt_released = llama_ubatch_release(tgt);
    }

    void restore() {
        if (tgt_released) {
            llama_ubatch_restore(tgt);
        }
        if (dft_released) {
            llama_ubatch_restore(dft);
        }
    }

    bool released() const { return tgt_released || dft_released; }
};

// The tenants of the device that step aside for something this process does not track (an image encode, a GPU
// lease) and come back after it. In this order: the large ubatch's buffers, the expert hot store (back in a fraction
// of a second), the KV cache (a long one takes seconds). Back in the reverse order. See PLAN-mmproj-lazy-vram.md 7.4
struct vram_step_aside {
    llama_context * ctx;
    ubatch_step_aside ubatch;

    int  n_hot_room = -1; // hot store slots after the room was made, -1 = not asked
    bool kv_spilled = false;
    bool kv_back    = false;
    int  n_hot      = -1; // hot store slots after the restore

    vram_step_aside(llama_context * ctx_tgt, llama_context * ctx_dft) : ctx(ctx_tgt), ubatch(ctx_tgt, ctx_dft) {}

    // room: free bytes the device must have, 0 = nothing to do. The large ubatch steps aside only when fewer than
    // ubatch_room are free
    void release(size_t room, size_t ubatch_room) {
        if (room == 0) {
            return;
        }
        ubatch.release(ubatch_room);
        // the hot store is asked every time, because it also counts on the driver's budget and that can be used up
        // while the device still reports free memory
        n_hot_room = llama_expert_hotstore_free_bytes(ctx, room);
        kv_spilled = llama_kv_spill(ctx, room);
    }

    void restore() {
        kv_back = kv_spilled && llama_kv_unspill(ctx, true);
        ubatch.restore();
        n_hot   = n_hot_room >= 0 ? llama_expert_hotstore_refit(ctx) : -1;
    }

    // for a log line
    std::string moved() const {
        std::string s;
        if (ubatch.released()) {
            s += ", large ubatch released and back";
        }
        if (kv_spilled) {
            s += kv_back ? ", KV cache moved out and back" : ", KV cache moved out and NOT back";
        }
        if (n_hot != n_hot_room) {
            s += ", hot store refit";
        }
        return s;
    }
};
