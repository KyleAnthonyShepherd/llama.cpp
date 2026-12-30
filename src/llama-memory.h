#pragma once

#include "llama.h"
#include "llama-graph.h"

#include <map>
#include <memory>
#include <functional>
#include <vector>

struct llama_ubatch;

class llama_batch_allocr;

class llama_io_write_i;
class llama_io_read_i;

struct llama_memory_params {
    // kv cache
    ggml_type type_k;
    ggml_type type_v;

    // use full-size SWA cache
    bool swa_full;

    llama_context_type ctx_type;

    llama_memory_t mem_other;

    // only simulate the memory allocations
    bool no_alloc;
};

// the tensor contexts and backend buffers of a memory instance
// with no_alloc, dummy buffers are attached instead of allocating the tensor data, so the memory use can still be measured
struct llama_memory_bufs {
    explicit llama_memory_bufs(bool no_alloc) : no_alloc(no_alloc) {}

    // allocate the tensors of ctx on buft, or attach a dummy buffer if no_alloc is set
    // returns the buffer, for logging
    ggml_backend_buffer_t emplace(ggml_context_ptr ctx, ggml_backend_buffer_type_t buft, const char * name);

    // the memory used by the tensors: the buffer sizes, or the simulated sizes if no_alloc is set
    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // allocate a single ctx buffer - for the memory instances that keep their own buffer layout
    static ggml_backend_buffer_ptr alloc_buf(ggml_context * ctx, ggml_backend_buffer_type_t buft, bool no_alloc, const char * name);

    bool empty() const { return bufs.empty(); }

    auto begin()       { return bufs.begin(); }
    auto end()         { return bufs.end();   }
    auto begin() const { return bufs.begin(); }
    auto end()   const { return bufs.end();   }

    std::vector<std::pair<ggml_context_ptr, ggml_backend_buffer_ptr>> bufs;

    const bool no_alloc;
};

enum llama_memory_status {
    LLAMA_MEMORY_STATUS_SUCCESS = 0,
    LLAMA_MEMORY_STATUS_NO_UPDATE,
    LLAMA_MEMORY_STATUS_FAILED_PREPARE,
    LLAMA_MEMORY_STATUS_FAILED_COMPUTE,
};

// helper function for combining the status of two memory contexts
// useful for implementing hybrid memory types (e.g. iSWA)
llama_memory_status llama_memory_status_combine(llama_memory_status s0, llama_memory_status s1);

// helper function for checking if a memory status indicates a failure
bool llama_memory_status_is_fail(llama_memory_status status);

// the interface for managing the memory context during batch processing
// this interface is implemented per memory type. see:
//   - llama_kv_cache_context
//   - llama_kv_cache_iswa_context
//   ...
//
// the only method that should mutate the memory and the memory context is llama_memory_i::apply()
struct llama_memory_context_i {
    virtual ~llama_memory_context_i() = default;

    // consume the current ubatch from the context and proceed to the next one
    // return false if we are done
    virtual bool next() = 0;

    // apply the memory state for the current ubatch to the memory object
    // return false on failure
    virtual bool apply() = 0;

    // get the current ubatch
    virtual const llama_ubatch & get_ubatch() const = 0;

    // get the status of the memory context - used for error handling and checking if any updates would be applied
    virtual llama_memory_status get_status() const = 0;
};

using llama_memory_context_ptr = std::unique_ptr<llama_memory_context_i>;

// general concept of LLM memory
// the KV cache is a type of LLM memory, but there can be other types
struct llama_memory_i {
    // this callback is used to filter out layers that should not be included in the cache
    using layer_filter_cb = std::function<bool(int32_t il)>;

    // this callback is used to specify which layers should reuse memory from other layers
    // return negative value to indicate that the layer il should not reuse memory
    using layer_reuse_cb = std::function<int32_t(int32_t il)>;

    using layer_share_cb = std::function<int32_t(int32_t il)>;

    virtual ~llama_memory_i() = default;

    // split the input batch into a set of ubatches and verify that they can fit into the cache
    // return a context object containing the ubatches and memory state required to process them
    // check the llama_memory_context_i::get_status() for the result
    // embd_all: keep all the tokens of a sequence in one ubatch (all tokens are output, or the attention is non-causal)
    virtual llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) = 0;

    // simulate full cache, used for allocating worst-case compute buffers
    virtual llama_memory_context_ptr init_full() = 0;

    // prepare for any pending memory updates, such as shifts, copies, etc.
    // status == LLAMA_MEMORY_STATUS_NO_UPDATE if there is nothing to update
    virtual llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) = 0;

    // getters
    virtual bool get_can_shift() const = 0;

    //
    // ops
    //

    // set the memory's capacity to n_new (already padded by the caller), in either
    // direction. a shrink drops the cells above n_new, so the caller must free them first.
    // returns false if the resize is unsupported by this memory type/topology, or if
    // allocation failed - on failure the object must remain fully usable at its old size.
    // default: resize unsupported.
    virtual bool resize(uint32_t n_new) {
        GGML_UNUSED(n_new);

        return false;
    }

    // free device memory, on top of what this memory already holds, that a resize to n_new
    // needs at its peak. Callers use it to make room before asking, instead of reading the
    // allocator's return code - see llama_context::set_n_ctx().
    // default: nothing to resize, so nothing is needed.
    virtual size_t resize_peak_bytes(uint32_t n_new) const {
        GGML_UNUSED(n_new);

        return 0;
    }

    // move this memory's device layers to host memory (spill_layers), or move them back while
    // they fit (unspill_layers), at the current size. Both return whether any layer moved - the
    // caller must then re-reserve its graphs.
    // default: nothing can move.
    virtual bool spill_layers() {
        return false;
    }

    // bytes of the caches in host memory that spill_layers() or a resize put there and that fit in budget together, so
    // that unspill_layers() can bring them back. A cache comes back whole or not at all
    virtual size_t spilled_bytes(size_t budget) const {
        (void) budget;
        return 0;
    }

    // move the smaller caches to host memory if that makes room for the main one, which is there and does not fit in budget
    virtual bool spill_minor(size_t budget) {
        (void) budget;
        return false;
    }

    // the main cache is in host memory for good or for now, spill_layers() would only move the smaller ones
    virtual bool main_in_host() const {
        return false;
    }

    // K/V slots: bytes of rows that the steps since the last call read from the device and from host memory, false if there are none
    virtual bool slots_stats(uint64_t & n_bank, uint64_t & n_cache) const {
        GGML_UNUSED(n_bank);
        GGML_UNUSED(n_cache);

        return false;
    }

    virtual bool unspill_layers(bool force) {
        GGML_UNUSED(force);

        return false;
    }

    // cells for per-sequence state (recurrent memory): at most this many sequences can hold memory at once.
    // 0 = no such limit (a KV cache: any sequence id up to n_seq_max can use any cell)
    virtual uint32_t seq_cells() const {
        return 0;
    }

    // set the per-sequence state cells to n_new, keeping the used ones. false if unsupported or failed, and then the
    // memory stays as it was. The caller re-reserves its graphs after a change
    virtual bool seq_reserve(uint32_t n_new) {
        GGML_UNUSED(n_new);

        return seq_cells() == 0;
    }

    // free device memory seq_reserve(n_new) needs on top of what this memory holds now
    virtual size_t seq_reserve_bytes(uint32_t n_new) const {
        GGML_UNUSED(n_new);

        return 0;
    }

    // size a windowed (SWA) cache for ubatches of up to n_ubatch tokens: the window plus the ubatch. A large prompt
    // ubatch needs it all, decode only the window, so the caller sets it on every ubatch switch. A shrink keeps the
    // cells a sequence can still attend to. false if it failed, and then the memory stays as it was. The caller
    // re-reserves its graphs after a change
    virtual bool set_ubatch_cells(uint32_t n_ubatch) {
        GGML_UNUSED(n_ubatch);

        return true;
    }

    // free device memory set_ubatch_cells(n_ubatch) needs on top of what this memory holds now
    virtual size_t ubatch_cells_bytes(uint32_t n_ubatch) const {
        GGML_UNUSED(n_ubatch);

        return 0;
    }

    // if data == true, the data buffers will also be cleared together with the metadata
    virtual void clear(bool data) = 0;

    virtual bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) = 0;
    virtual void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) = 0;
    virtual void seq_keep(llama_seq_id seq_id) = 0;
    virtual void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) = 0;
    virtual void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) = 0;

    virtual llama_pos seq_pos_min(llama_seq_id seq_id) const = 0;
    virtual llama_pos seq_pos_max(llama_seq_id seq_id) const = 0;

    virtual std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const = 0;

    //
    // state write/read
    //

    virtual void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const = 0;
    virtual void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) = 0;
};

using llama_memory_ptr = std::unique_ptr<llama_memory_i>;
