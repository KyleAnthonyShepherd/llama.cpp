#include "llama-expert-hotstore.h"
#include "llama-expert-heatmap.h"
#include "llama-expert-tier.h"
#include "llama-impl.h"
#include "llama-model.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <map>
#include <regex>
#include <string>
#include <thread>
#include <tuple>

// matches the weight tensor of an expert tensor, e.g.:
//   blk.0.ffn_gate_exps.weight
//   blk.3.ffn_down_chexps.weight
// follows the same convention as LLM_FFN_EXPS_REGEX in common.h
static const std::regex g_re_exps_weight("blk\\.(\\d+)\\.ffn_(up|down|gate|gate_up)_(ch|)exps\\.weight");

llama_expert_hotstore::llama_expert_hotstore(
        const llama_model * model, int n_layers, int n_experts, int n_expert_used, int hot_s,
        int sync_period, float hyst, int dwell, bool shared) :
    n_layers(n_layers),
    n_experts(n_experts),
    hot_s(hot_s),
    hot_s_max(hot_s),
    n_expert_used(n_expert_used),
    bytes_per_slot(n_layers, 0),
    shared(shared),
    sync_period(sync_period),
    hyst(hyst),
    dwell(dwell) {
    if (n_layers <= 0) {
        return;
    }

    if (const char * m = getenv("LLAMA_EXPERT_SWAP")) {
        swap_mode = strcmp(m, "sync") == 0 ? SWAP_SYNC : strcmp(m, "batch") == 0 ? SWAP_BATCH : SWAP_BG;
    }
    pending_map.assign((size_t) n_layers * n_experts, 0);

    const auto & tensor_map = llama_internal_get_tensor_map(model);
    std::map<std::string, ggml_tensor *> by_name(tensor_map.begin(), tensor_map.end());
    for (const auto & [name, tensor] : tensor_map) {
        std::smatch m;
        if (std::regex_search(name, m, g_re_exps_weight)) {
            const int il = std::stoi(m[1].str());
            if (il >= 0 && il < n_layers && tensor->ne[2] > 0) {
                // a slot holds nbytes/n_experts of this tensor
                bytes_per_slot[il] += ggml_nbytes(tensor) / (size_t) tensor->ne[2];
                entries.push_back({il, tensor, nullptr});

                // per-expert scale of this weight, e.g. blk.3.ffn_down_exps.scale
                auto it = by_name.find(name.substr(0, name.size() - strlen("weight")) + "scale");
                if (it != by_name.end() && it->second->type == GGML_TYPE_F32 && it->second->ne[0] == tensor->ne[2] &&
                        ggml_nelements(it->second) == tensor->ne[2]) {
                    entries.back().scale = it->second;
                }
            }
        }
    }

    // entries is fixed from here on; build a per-layer index of stable
    // pointers so copy/resync do not iterate the whole entries vector.
    entries_by_layer.assign(n_layers, {});
    for (auto & e : entries) {
        entries_by_layer[e.layer_idx].push_back(&e);
    }

    if (shared) {
        // a layer's layout: its expert tensors by name (without the blk.N. prefix), with type and shape
        std::map<std::string, int> group_of_layout;
        for (int il = 0; il < n_layers; il++) {
            auto & es = entries_by_layer[il];
            if (es.empty()) {
                continue;
            }
            std::sort(es.begin(), es.end(), [](const entry * a, const entry * b) {
                return strcmp(a->src->name, b->src->name) < 0;
            });
            std::string layout;
            for (size_t i = 0; i < es.size(); i++) {
                const char * name = strchr(es[i]->src->name + 4, '.'); // skip "blk.N"
                layout += format("%s:%s:%lld:%lld;", name ? name : "", ggml_type_name(es[i]->src->type),
                        (long long) es[i]->src->ne[0], (long long) es[i]->src->ne[1]);
                es[i]->bank = (int) i;
            }
            auto it = group_of_layout.find(layout);
            if (it == group_of_layout.end()) {
                it = group_of_layout.emplace(layout, (int) groups.size()).first;
                groups.emplace_back();
            }
            groups[it->second].layers.push_back(il);
        }
    } else if (this->hot_s > 0) {
        slot_to_expert.assign(n_layers, std::vector<int>(this->hot_s, -1));
        dwell_count.assign(n_layers, std::vector<int>(this->hot_s, 0));
    }
}

void llama_expert_hotstore::prefault_host() const {
    // the looped layers of some models view one weight several times, so collect each host range once
    std::vector<std::pair<const char *, size_t>> ranges;
    for (const auto & e : entries) {
        if (!e.src || !e.src->data || !e.src->buffer || !ggml_backend_buffer_is_host(e.src->buffer)) {
            continue;
        }
        ranges.emplace_back((const char *) e.src->data, ggml_nbytes(e.src));
    }
    std::sort(ranges.begin(), ranges.end());
    ranges.erase(std::unique(ranges.begin(), ranges.end()), ranges.end());

    // chunks of 64 MiB, taken in turn by the threads
    const size_t chunk = 64ull << 20;
    std::vector<std::pair<const char *, size_t>> chunks;
    size_t total = 0;
    for (const auto & [p, n] : ranges) {
        for (size_t off = 0; off < n; off += chunk) {
            chunks.emplace_back(p + off, std::min(chunk, n - off));
        }
        total += n;
    }
    if (chunks.empty()) {
        return;
    }

    // a model streamed from disk would be read in whole
    if (ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) {
        size_t ram_free = 0, ram_total = 0;
        ggml_backend_dev_memory(cpu, &ram_free, &ram_total);
        if (ram_total > 0 && total > ram_total/10*9) {
            LLAMA_LOG_INFO("%s: %.1f GiB of host expert weights is more than 90%% of RAM, not prefaulting\n", __func__,
                    total/1024.0/1024.0/1024.0);
            return;
        }
    }

    const int64_t t_start_us = ggml_time_us();
    const int     n_threads  = (int) std::max(1u, std::min(8u, std::thread::hardware_concurrency()));

    std::atomic<size_t> next{0};
    std::atomic<size_t> sink{0};
    auto work = [&]() {
        size_t acc = 0;
        for (size_t i = next++; i < chunks.size(); i = next++) {
            const volatile char * p = chunks[i].first;
            for (size_t off = 0; off < chunks[i].second; off += 4096) {
                acc += (unsigned char) p[off];
            }
        }
        sink += acc;
    };
    std::vector<std::thread> threads;
    for (int i = 1; i < n_threads; i++) {
        threads.emplace_back(work);
    }
    work();
    for (auto & t : threads) {
        t.join();
    }

    LLAMA_LOG_INFO("%s: touched %.1f GiB of host expert weights in %.1f ms (%d threads)\n", __func__,
            total/1024.0/1024.0/1024.0, (ggml_time_us() - t_start_us)/1000.0, n_threads);
}

bool llama_expert_hotstore::allocate(ggml_backend_buffer_type_t gpu_buft) {
    if (hot_s <= 0 || entries.empty()) {
        return false;
    }
    if (hot_s > n_experts) {
        throw std::runtime_error(format("%s: hot store S=%d exceeds n_experts=%d",
            __func__, hot_s, n_experts));
    }

    // a no_alloc context just for the hot tensor metadata
    // (also holds the per-layer LUT/mask tensors created below)
    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * (3 * entries.size() + 4 * n_layers),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx = ggml_context_ptr(ggml_init(params));
    if (!ctx) {
        LLAMA_LOG_ERROR("%s: hot store: failed to create ggml context\n", __func__);
        return false;
    }

    // one hot tensor per model expert tensor, hot_s resident slots and nothing reserved -
    // a cold draw's contribution is masked away at the tier output (see the header)
    if (shared) {
        // the budget of hot_s slots per layer, split over the groups by visits: a slot of a layer visited
        // v times per token serves v draws, so it is worth v times the VRAM of a slot visited once
        size_t budget  = 0;
        double v_total = 0.0;
        for (const auto & g : groups) {
            for (int il : g.layers) {
                budget  += (size_t) hot_s * bytes_per_slot[il];
                v_total += il < (int) layer_visits.size() ? std::max(layer_visits[il], 1) : 1;
            }
        }
        group_of_layer.assign(n_layers, -1);
        for (auto & g : groups) {
            for (int il : g.layers) {
                group_of_layer[il] = (int) (&g - groups.data());
            }
            double v = 0.0;
            for (int il : g.layers) {
                v += il < (int) layer_visits.size() ? std::max(layer_visits[il], 1) : 1;
            }
            const size_t b = bytes_per_slot[g.layers[0]];
            const int n_max = (int) g.layers.size() * n_experts;
            g.n_slots = b > 0 ? (int) std::min<double>(n_max, std::floor(budget * (v / v_total) / b)) : 0;
            g.n_slots = std::max(g.n_slots, std::min(n_max, n_expert_used));
            g.banks.clear();
            for (const entry * e : entries_by_layer[g.layers[0]]) {
                g.banks.push_back(ggml_new_tensor_3d(ctx.get(), e->src->type, e->src->ne[0], e->src->ne[1], g.n_slots));
            }
            for (int il : g.layers) {
                for (entry * e : entries_by_layer[il]) {
                    e->dst = g.banks[e->bank];
                }
            }
            g.owner_layer.assign(g.n_slots, -1);
            g.owner_expert.assign(g.n_slots, -1);
            g.dwell_count.assign(g.n_slots, 0);
        }
        slot_map.assign((size_t) n_layers * n_experts, -1);
    } else {
        for (auto & e : entries) {
            e.dst = ggml_new_tensor_3d(ctx.get(), e.src->type, e.src->ne[0], e.src->ne[1], hot_s);
        }
    }

    // per-layer LUTs and masks for in-graph routing (oldtricks Trick 4).
    // PROBE (temporary): LLAMA_EXPERT_MASK_GPU=1 keeps the masks in VRAM (old layout) for A/B
    static const bool mask_gpu = getenv("LLAMA_EXPERT_MASK_GPU") != nullptr;
    if (!mask_gpu) {
        ggml_init_params params_host = {
            /*.mem_size   =*/ ggml_tensor_overhead() * n_layers,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ctx_host = ggml_context_ptr(ggml_init(params_host));
    }
    luts.assign(n_layers, layer_lut{});
    for (int il = 0; il < n_layers; il++) {
        luts[il].hot_lut   = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n_experts);
        luts[il].cold_mask = ggml_new_tensor_1d(mask_gpu ? ctx.get() : ctx_host.get(), GGML_TYPE_F32, n_experts);
    }

    // device copies of the per-expert scales: the GPU parts read them every visit, and from host memory
    // each read is an upload. The CPU part keeps reading the host tensor.
    // PROBE (temporary): LLAMA_EXPERT_SCALE_HOST=1 turns this off for A/B
    static const bool scale_host = getenv("LLAMA_EXPERT_SCALE_HOST") != nullptr;
    std::vector<std::pair<ggml_tensor *, ggml_tensor *>> scales;
    for (const auto & e : entries) {
        if (!scale_host && e.scale && e.scale->buffer && ggml_backend_buffer_is_host(e.scale->buffer)) {
            ggml_tensor * t = ggml_dup_tensor(ctx.get(), e.scale);
            ggml_format_name(t, "%s.dev", e.scale->name);
            scales.emplace_back(e.scale, t);
        }
    }

    // check whether the buffer would fit before committing any VRAM
    const size_t need = ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), gpu_buft);
    if (need == 0) {
        LLAMA_LOG_ERROR("%s: hot store: zero-sized buffer, disabled\n", __func__);
        ctx.reset();
        ctx_host.reset();
        return false;
    }

    size_t free_mem = 0, total_mem = 0;
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(gpu_buft);
    if (dev) {
        ggml_backend_dev_memory(dev, &free_mem, &total_mem);
    }
    if (dev && free_mem < need) {
        throw std::runtime_error(format("%s: not enough memory to allocate the GPU hot store of %d slots (%zu MiB needed, %zu MiB free on %s)", 
            __func__, hot_s, need / (1024 * 1024), free_mem / (1024 * 1024),
            ggml_backend_dev_name(dev)));
    }

    ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), gpu_buft);
    if (b == nullptr) {
        throw std::runtime_error(format("%s: unable to allocate hot store buffer of %d slots (%zu MiB)", 
            __func__, hot_s, need / (1024 * 1024)));
    }
    buf = ggml_backend_buffer_ptr(b);
    ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    // zero the whole buffer so the pad slots AND every not-yet-filled expert slot are zero.
    // copy_top_s/resync_top_s only write slots at or above n_expert_used, so the pad stays zero
    // for the lifetime of the store.
    ggml_backend_buffer_clear(buf.get(), 0);

    if (ctx_host) {
        buf_host = ggml_backend_buffer_ptr(ggml_backend_alloc_ctx_tensors_from_buft(ctx_host.get(), ggml_backend_cpu_buffer_type()));
        if (!buf_host) {
            throw std::runtime_error(format("%s: unable to allocate the cold masks", __func__));
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_buffer_clear(buf_host.get(), 0);
    }

    for (const auto & [host, dev] : scales) {
        ggml_backend_tensor_set(dev, host->data, 0, ggml_nbytes(host));
        llama_expert_tier_register_scale(host, dev);
    }

    // register each expert weight tensor with the tier hook so build_lora_mm_id
    // can find its GPU hot tensor and per-layer LUTs.
    for (const auto & e : entries) {
        const auto & L = luts[e.layer_idx];
        llama_expert_tier_register(e.src, e.dst, L.hot_lut, L.cold_mask, e.layer_idx);
    }

    lut_h.assign((size_t) n_layers * n_experts, -1.0f);
    lut_dirty.assign(n_layers, 0);
    // a new buffer was planted from the heat, so there is nothing to put back
    admit_active = false;

    // the fetch lane admits into the slots; it needs the host cold masks and a stream on the store's device
    if (upload_backend && ctx_host && llama_expert_tier_fetch_on()) {
        // upload rate of single expert slices from where the weights live, as the lane's cost model starts from it
        if (probe_bps <= 0.0) {
            const entry * e0 = entries_by_layer[entries.front().layer_idx].front();
            const int     n  = std::min<int>(16, (int) e0->dst->ne[2]);
            const size_t  sz = ggml_nbytes(e0->src) / (size_t) e0->src->ne[2];
            // the first pass pays the copy path's setup, so the best of three
            for (int pass = 0; pass < 3; pass++) {
                const int64_t t0 = ggml_time_us();
                for (int i = 0; i < n && e0->src->data; i++) {
                    ggml_backend_tensor_set_async(upload_backend, e0->dst, (const char *) e0->src->data + (size_t) i * sz, (size_t) i * sz, sz);
                }
                ggml_backend_synchronize(upload_backend);
                const int64_t dt = std::max<int64_t>(1, ggml_time_us() - t0);
                probe_bps = std::max(probe_bps, (double) n * sz / (dt * 1e-6));
            }
            LLAMA_LOG_INFO("%s: expert fetch lane: probe upload %.1f MiB at %.2f GB/s\n", __func__, n * sz / 1048576.0, probe_bps / 1e9);
        }
        ggml_backend_dev_t up_dev = ggml_backend_get_device(upload_backend);
        const ggml_tensor * w0 = entries.front().src;
        const bool pinned = w0->buffer && ggml_backend_dev_host_buffer_type(up_dev) == ggml_backend_buffer_get_type(w0->buffer);
        llama_expert_tier_register_fetch(this, upload_backend, probe_bps, pinned);
    }

    return true;
}

int llama_expert_hotstore::admit(int il, const int32_t * cnt, const int32_t * want, int n_want, int32_t * slot) {
    for (int i = 0; i < n_want; i++) {
        slot[i] = -1;
    }
    if (!buf || hot_s <= 0 || il < 0 || il >= n_layers || !luts[il].cold_mask || !ggml_backend_buffer_is_host(luts[il].cold_mask->buffer)) {
        return 0;
    }
    if (shared && (il >= (int) group_of_layer.size() || group_of_layer[il] < 0)) {
        return 0;
    }

    if (!admit_active) {
        if (shared) {
            snap_a.resize(groups.size());
            snap_b.resize(groups.size());
            for (size_t gi = 0; gi < groups.size(); gi++) {
                snap_a[gi] = groups[gi].owner_layer;
                snap_b[gi] = groups[gi].owner_expert;
            }
        } else {
            snap_a = slot_to_expert;
        }
        admit_active = true;
    }

    float * cm  = (float *) luts[il].cold_mask->data;
    const uint8_t * pend = pending_map.data() + (size_t) il * n_experts;

    // Victims, in this order: empty slots and the layer's residents this visit does not pick; the slots of the pool
    // group's other layers, least heat first; this visit's busy residents, fewest rows first (the hot part already
    // read them). admit_restore() puts the owners back when decode starts, so this order only has to suit the prompt.
    // A slot whose owner, or next owner, is still being copied in by a resync stays.
    struct victim {
        int     p;
        int     ol;    // owner layer, -1 = empty
        int     owner; // owner expert
        int32_t rows;  // rows of the owner in this visit, -1 for an empty slot or another layer's
        float   h;
    };
    std::vector<victim> own, other;
    auto add = [&](int p, int ol, int owner) {
        if (owner >= 0 && pending_map[(size_t) ol * n_experts + owner]) {
            return;
        }
        const float h = owner < 0 || !heat ? 0.0f : heat->get_score(ol, owner);
        if (owner < 0 || ol == il) {
            own.push_back({p, ol, owner, owner < 0 ? -1 : cnt[owner], h});
        } else {
            other.push_back({p, ol, owner, -1, h});
        }
    };
    pool_group * g = shared ? &groups[group_of_layer[il]] : nullptr;
    if (g) {
        for (int p = 0; p < g->n_slots; p++) {
            add(p, g->owner_layer[p], g->owner_expert[p]);
        }
    } else {
        for (int p = 0; p < hot_s; p++) {
            add(p, il, slot_to_expert[il][p]);
        }
    }
    std::sort(own.begin(), own.end(), [](const victim & a, const victim & b) {
        return a.rows != b.rows ? a.rows < b.rows : a.h < b.h;
    });
    std::sort(other.begin(), other.end(), [](const victim & a, const victim & b) { return a.h < b.h; });
    std::vector<victim> vic;
    for (const auto & v : own) {
        if (v.rows <= 0) {
            vic.push_back(v);
        }
    }
    vic.insert(vic.end(), other.begin(), other.end());
    for (const auto & v : own) {
        if (v.rows > 0) {
            vic.push_back(v);
        }
    }

    int n = 0;
    size_t iv = 0;
    for (int i = 0; i < n_want && iv < vic.size(); i++) {
        const int e = want[i];
        if (e < 0 || e >= n_experts || pend[e] || cm[e] == 0.0f) {
            continue;
        }
        const victim & v = vic[iv++];
        if (v.owner >= 0) {
            lut_h[(size_t) v.ol * n_experts + v.owner] = -1.0f;
            ((float *) luts[v.ol].cold_mask->data)[v.owner] = 1.0f;
            lut_dirty[v.ol] = 1;
        }
        lut_h[(size_t) il * n_experts + e] = (float) v.p;
        cm[e] = 0.0f;
        if (g) {
            if (v.owner >= 0) {
                slot_map[(size_t) v.ol * n_experts + v.owner] = -1;
            }
            g->owner_layer[v.p]  = il;
            g->owner_expert[v.p] = e;
            g->dwell_count[v.p]  = dwell; // the next resync may evict it again
            slot_map[(size_t) il * n_experts + e] = v.p;
        } else {
            slot_to_expert[il][v.p] = e;
            dwell_count[il][v.p]    = dwell;
        }
        slot[i] = v.p;
        n++;
    }
    if (n > 0) {
        lut_dirty[il] = 1;
        admit_n += n;
    }
    return n;
}

void llama_expert_hotstore::admit_restore() {
    if (!admit_active) {
        return;
    }
    admit_active = false;
    if (!buf || hot_s <= 0 || !is_filled) {
        return;
    }
    // the ranking of the copies in flight is part of what is put back
    poll_swaps(true, false);

    const size_t b0 = swap_bytes;
    // (heat, layer, expert, slot): queued hottest first, so the experts decode uses most are back first
    std::vector<std::tuple<float, int, int, int>> back;
    if (shared) {
        if (snap_a.size() != groups.size()) {
            return;
        }
        for (size_t gi = 0; gi < groups.size(); gi++) {
            auto & g = groups[gi];
            if (snap_a[gi].size() != (size_t) g.n_slots) {
                continue;
            }
            // first drop every changed slot's current owner, then plant the old one: an expert may have moved
            std::vector<int> changed;
            for (int p = 0; p < g.n_slots; p++) {
                if (g.owner_layer[p] != snap_a[gi][p] || g.owner_expert[p] != snap_b[gi][p]) {
                    changed.push_back(p);
                    if (g.owner_layer[p] >= 0) {
                        slot_map[(size_t) g.owner_layer[p] * n_experts + g.owner_expert[p]] = -1;
                    }
                }
            }
            for (int p : changed) {
                g.owner_layer[p]  = snap_a[gi][p];
                g.owner_expert[p] = snap_b[gi][p];
                if (g.owner_layer[p] >= 0) {
                    slot_map[(size_t) g.owner_layer[p] * n_experts + g.owner_expert[p]] = p;
                    back.emplace_back(heat ? heat->get_score(g.owner_layer[p], g.owner_expert[p]) : 0.0f, g.owner_layer[p], g.owner_expert[p], p);
                }
            }
        }
    } else {
        if (snap_a.size() != (size_t) n_layers) {
            return;
        }
        for (int il = 0; il < n_layers; il++) {
            auto & ste = slot_to_expert[il];
            if (snap_a[il].size() != ste.size()) {
                continue;
            }
            for (int p = 0; p < hot_s; p++) {
                if (ste[p] != snap_a[il][p]) {
                    ste[p] = snap_a[il][p];
                    if (ste[p] >= 0) {
                        back.emplace_back(heat ? heat->get_score(il, ste[p]) : 0.0f, il, ste[p], p);
                    }
                }
            }
        }
    }
    std::stable_sort(back.begin(), back.end(), [](const auto & a, const auto & b) { return std::get<0>(a) > std::get<0>(b); });
    for (const auto & [h, il, ex, p] : back) {
        swap_bytes += queue_swap(il, ex, p);
    }
    const int n = (int) back.size();
    restore_n += n;
    if (n > 0) {
        restore_t0_us = ggml_time_us();
        swap_finish();
    } else {
        update_luts();
    }
    if (getenv("LLAMA_EXPERT_DEBUG")) {
        LLAMA_LOG("=== Expert hot store: decode starts, %d slots put back as before the prompt, %.1f MiB ===\n", n,(swap_bytes - b0) / 1048576.0);
    }
}

void llama_expert_hotstore::admit_flush(ggml_backend_t backend) {
    for (int il = 0; il < n_layers && il < (int) lut_dirty.size(); il++) {
        if (lut_dirty[il]) {
            // a pageable source is staged by the driver at once, so lut_h may change after this returns
            ggml_backend_tensor_set_async(backend, luts[il].hot_lut, lut_h.data() + (size_t) il * n_experts, 0, n_experts * sizeof(float));
            lut_dirty[il] = 0;
        }
    }
}

llama_expert_hotstore::~llama_expert_hotstore() {
    // the backends may be gone already, so only wait for the copies
    poll_swaps(true, false);
    if (swap_up) {
        ggml_backend_free(swap_up);
    }
    if (shared && is_filled) {
        log_pool("final");
    }
    if (admit_n > 0) {
        LLAMA_LOG("expert hot store: %lld experts admitted by the fetch lane, %lld slots put back when decode started\n",
                (long long) admit_n, (long long) restore_n);
    }
    if (swap_n > 0) {
        LLAMA_LOG("expert hot store: %lld swaps, %.1f MiB, %.1f ms blocking decode (%.3f ms per swap), %.1f ms of background copies\n",
                (long long) swap_n, swap_bytes / (1024.0 * 1024.0), swap_us / 1e3, swap_us / 1e3 / swap_n, swap_bg_us.load() / 1e3);
    }
    llama_expert_tier_clear();
}

ggml_backend_t llama_expert_hotstore::swap_backend() const {
    return swap_mode == SWAP_SYNC ? nullptr : upload_backend;
}

size_t llama_expert_hotstore::queue_swap(int il, int ex, int p) {
    if (swap_mode == SWAP_BG && upload_backend) {
        swap_pending.push_back({il, ex, p});
        pending_map[(size_t) il * n_experts + ex] = 1;
        return bytes_per_slot[il];
    }
    return set_slot(il, ex, p, swap_backend());
}

void llama_expert_hotstore::swap_finish() {
    if (swap_pending.empty()) {
        if (swap_backend()) {
            ggml_backend_synchronize(swap_backend());
        }
        update_luts();
        return;
    }

    // the LUTs go up first with the new slots still cold, so the next graphs never read them
    update_luts();

    // the copies run on a stream of the worker's own beside the compute stream, queued in chunks: one blocking copy per
    // slice from pageable memory reached only ~3 GB/s
    if (!swap_up && upload_backend) {
        swap_up = ggml_backend_dev_init(ggml_backend_get_device(upload_backend), nullptr);
    }
    swap_done = false;
    swap_progress  = 0;
    swap_published = 0;
    swap_thread = std::thread([this, jobs = swap_pending]() {
        const int64_t t0 = ggml_time_us();
        const size_t chunk = 16;
        for (size_t i = 0; i < jobs.size(); i += chunk) {
            const size_t n = std::min(chunk, jobs.size() - i);
            for (size_t k = i; k < i + n; k++) {
                set_slot(jobs[k][0], jobs[k][1], jobs[k][2], swap_up);
            }
            if (swap_up) {
                ggml_backend_synchronize(swap_up);
            }
            swap_progress += (int) n;
        }
        swap_last_us = ggml_time_us() - t0;
        swap_bg_us += swap_last_us.load();
        swap_done = true;
    });
}

void llama_expert_hotstore::poll_swaps(bool wait, bool publish) {
    if (!swap_thread.joinable()) {
        return;
    }
    if (!wait && !swap_done.load()) {
        // publish the slots copied so far: a long put-back turns hot piece by piece
        const size_t k = std::min((size_t) swap_progress.load(), swap_pending.size());
        if (publish && k > swap_published) {
            for (size_t i = swap_published; i < k; i++) {
                pending_map[(size_t) swap_pending[i][0] * n_experts + swap_pending[i][1]] = 0;
            }
            swap_published = k;
            update_luts();
        }
        return;
    }
    swap_thread.join();
    for (const auto & j : swap_pending) {
        pending_map[(size_t) j[0] * n_experts + j[1]] = 0;
    }
    swap_pending.clear();
    if (publish) {
        update_luts();
    }
    if (restore_t0_us > 0) {
        if (getenv("LLAMA_EXPERT_DEBUG")) {
            LLAMA_LOG("=== Expert hot store: put-back copies took %.1f ms, slots hot again %.1f ms after decode started ===\n",
                    swap_last_us.load() / 1e3, (ggml_time_us() - restore_t0_us) / 1e3);
        }
        restore_t0_us = 0;
    }
}

// The group's top n (layer, expert) pairs by heat, hottest first. Every layer takes n_expert_used
// draws per token, so heat compares across layers. Ties go to the lower expert id, then the lower
// layer, so an empty heatmap spreads the slots evenly over the layers.
static std::vector<std::pair<int, int>> pool_top(const llama_expert_heatmap & heatmap,
        const std::vector<int> & layers, int n_experts, int n) {
    struct cand {
        float h;
        int   il;
        int   e;
    };
    std::vector<cand> all;
    all.reserve(layers.size() * n_experts);
    for (int il : layers) {
        for (int e = 0; e < n_experts; e++) {
            all.push_back({heatmap.get_score(il, e), il, e});
        }
    }
    n = std::min(n, (int) all.size());
    std::partial_sort(all.begin(), all.begin() + n, all.end(), [](const cand & a, const cand & b) {
        if (a.h != b.h) {
            return a.h > b.h;
        }
        return a.e != b.e ? a.e < b.e : a.il < b.il;
    });
    std::vector<std::pair<int, int>> top(n);
    for (int i = 0; i < n; i++) {
        top[i] = {all[i].il, all[i].e};
    }
    return top;
}

size_t llama_expert_hotstore::set_slot(int il, int ex, int p, ggml_backend_t backend) {
    size_t n = 0;
    for (entry * e : entries_by_layer[il]) {
        const size_t slot = ggml_nbytes(e->src) / (size_t) e->src->ne[2];
        const char * src = e->src->data ? (const char *) ggml_get_data(e->src) : nullptr;
        if (!src) {
            continue;
        }
        if (backend) {
            ggml_backend_tensor_set_async(backend, e->dst, src + (size_t) ex * slot, (size_t) p * slot, slot);
        } else {
            ggml_backend_tensor_set(e->dst, src + (size_t) ex * slot, (size_t) p * slot, slot);
        }
        n += slot;
    }
    return n;
}

void llama_expert_hotstore::copy_top_s(const llama_expert_heatmap & heatmap) {
    if (is_filled || hot_s <= 0 || entries.empty() || !buf) {
        return;
    }

    if (shared) {
        const int64_t t_plant_us = ggml_time_us();
        size_t        planted    = 0;

        std::fill(slot_map.begin(), slot_map.end(), -1);
        for (auto & g : groups) {
            const auto top = pool_top(heatmap, g.layers, n_experts, g.n_slots);
            std::fill(g.owner_layer.begin(), g.owner_layer.end(), -1);
            std::fill(g.owner_expert.begin(), g.owner_expert.end(), -1);
            for (int p = 0; p < (int) top.size(); p++) {
                const auto [il, ex] = top[p];
                g.owner_layer[p]  = il;
                g.owner_expert[p] = ex;
                g.dwell_count[p]  = dwell;
                slot_map[(size_t) il * n_experts + ex] = p;
                planted += set_slot(il, ex, p, upload_backend);
            }
        }
        if (upload_backend) {
            ggml_backend_synchronize(upload_backend);
        }

        last_sync_tokens = heatmap.tokens_total;
        is_filled = true;
        update_luts();

        const double plant_ms = (ggml_time_us() - t_plant_us) / 1e3;
        std::string sizes;
        for (const auto & g : groups) {
            sizes += format("%s%d x %d layers", sizes.empty() ? "" : ", ", g.n_slots, (int) g.layers.size());
        }
        LLAMA_LOG_INFO("%s: planted %d slots per layer in %zu groups (%s), %zu MiB host->device in %.1f ms (%.2f GiB/s)\n",
                __func__, hot_s, groups.size(), sizes.c_str(), planted / (1024 * 1024), plant_ms,
                plant_ms > 0.0 ? (double) planted / (1024.0*1024.0*1024.0) / (plant_ms / 1e3) : 0.0);
        if (getenv("LLAMA_EXPERT_DEBUG")) {
            log_pool("fill");
        }
        if (plant_ms > 0.0 && planted >= (256u << 20)) {
            llama_expert_tier_set_bulk_rate(planted / (plant_ms / 1e3));
        }
        return;
    }

    // Host -> device for every resident slot. resize() frees the old buffer before it
    // allocates the new one (a shrink happens precisely when VRAM is tight, so an old+new
    // peak is exactly what cannot be afforded), so the slices that survive a resize go with
    // it and have to be read again. There is no cheaper source to read them from: under -ehs
    // the expert weights already live in host RAM, so this IS the mirror.
    //
    // Timed because this is what makes grow/shrink thrash expensive, and it was invisible -
    // the resize log reported slots and MiB but never how long the re-plant took.
    const int64_t t_plant_us = ggml_time_us();
    size_t        planted    = 0;

    for (int il = 0; il < n_layers; il++) {
        const std::vector<int> top = heatmap.get_top_s(il, hot_s);
        auto & ste = slot_to_expert[il];
        auto & dc  = dwell_count[il];
        for (int p = 0; p < (int) top.size() && p < hot_s; p++) {
            ste[p] = top[p];
            dc[p]  = dwell; // initial fill is eligible to be corrected next sync
        }

        for (entry * e : entries_by_layer[il]) {
            const size_t slot = ggml_nbytes(e->src) / (size_t) e->src->ne[2];
            const char * src = e->src->data ? (const char *) ggml_get_data(e->src) : nullptr;
            if (!src) {
                continue;
            }
            for (int p = 0; p < hot_s; p++) {
                const int ex = ste[p];
                if (ex < 0) {
                    continue;
                }
                if (upload_backend) {
                    ggml_backend_tensor_set_async(upload_backend, e->dst, src + (size_t) ex * slot, (size_t) p * slot, slot);
                } else {
                    ggml_backend_tensor_set(e->dst, src + (size_t) ex * slot, (size_t) p * slot, slot);
                }
                planted += slot;
            }
        }
    }

    if (upload_backend) {
        ggml_backend_synchronize(upload_backend);
    }

    last_sync_tokens = heatmap.tokens_total;
    is_filled = true;
    update_luts();

    const double plant_ms = (ggml_time_us() - t_plant_us) / 1e3;

    LLAMA_LOG_INFO("%s: planted %d slots, %zu MiB host->device in %.1f ms (%.2f GiB/s)\n",
            __func__, hot_s, planted / (1024 * 1024), plant_ms,
            plant_ms > 0.0 ? (double) planted / (1024.0*1024.0*1024.0) / (plant_ms / 1e3) : 0.0);
    if (plant_ms > 0.0 && planted >= (256u << 20)) {
        llama_expert_tier_set_bulk_rate(planted / (plant_ms / 1e3));
    }
}

size_t llama_expert_hotstore::bytes_per_slot_total() const {
    size_t n = 0;
    for (size_t b : bytes_per_slot) {
        n += b;
    }
    return n;
}

size_t llama_expert_hotstore::bytes_resident() const {
    return buf ? ggml_backend_buffer_get_size(buf.get()) : 0;
}

int llama_expert_hotstore::slots_that_fit(size_t bytes) const {
    const size_t per_slot = bytes_per_slot_total();
    if (per_slot == 0) {
        return 0;
    }

    const int n = (int) (bytes / per_slot);

    return std::max(0, std::min(n, hot_s_max));
}

size_t llama_expert_hotstore::resize(int new_hot_s, const llama_expert_heatmap & heatmap,
                                     ggml_backend_buffer_type_t gpu_buft) {
    new_hot_s = std::min(new_hot_s, hot_s_max);

    if (new_hot_s == hot_s) {
        return 0;
    }

    // a store that never allocated (no CUDA backend, or allocate() failed) stays off
    if (!buf && hot_s > 0) {
        return 0;
    }

    const size_t released = buf ? ggml_backend_buffer_get_size(buf.get()) : 0;

    // the copies in flight write into the buffer about to go
    poll_swaps(true, false);

    // the graph holds pointers to dst/LUT tensors, so drop the registrations with them
    llama_expert_tier_clear();
    buf.reset();
    ctx.reset();
    buf_host.reset();
    ctx_host.reset();

    for (auto & e : entries) {
        e.dst = nullptr;
    }
    is_filled = false;

    if (new_hot_s <= 0) {
        hot_s = 0;
        LLAMA_LOG_INFO("%s: expert hot store disabled, released %zu MiB\n", __func__, released / (1024 * 1024));
        return released;
    }

    // allocate() weighs the request against what the device reports free at that instant,
    // which moves under us - compute buffers, fragmentation, a sibling context resizing
    // next. Missing the target must not cost every slot, so step down and try again.
    // The old buffer is already gone by here, so there is nothing to fall back to.
    bool ok = false;

    for (int want = new_hot_s; want > 0 && !ok; ) {
        hot_s = want;
        // shared mode: allocate() sizes the banks and clears their owners
        for (int il = 0; il < n_layers && !shared; il++) {
            slot_to_expert[il].assign(hot_s, -1);
            dwell_count[il].assign(hot_s, 0);
        }

        try {
            ok = allocate(gpu_buft);
        } catch (const std::exception & e) {
            LLAMA_LOG_WARN("%s: %s\n", __func__, e.what());
        }

        if (!ok) {
            ctx.reset();
            buf_host.reset();
            ctx_host.reset();

            // One slot at a time. Jumping straight to slots_that_fit() of what the device
            // reports free right now takes that one number as the truth, and anything else on
            // the card holding memory for a moment - another process, a sibling context between
            // its own free and its own alloc - then costs several slots that nothing gives back.
            // A failed attempt is cheap: allocate() weighs the request before it commits
            // anything, so walking down reaches the same answer without over-reacting to a dip.
            want = want - 1;
        }
    }

    if (!ok) {
        hot_s = 0;
        LLAMA_LOG_WARN("%s: could not re-allocate the hot store at %d slots, cache is now off\n", __func__, new_hot_s);
        return released;
    }
    copy_top_s(heatmap);

    const size_t kept = buf ? ggml_backend_buffer_get_size(buf.get()) : 0;
    LLAMA_LOG_INFO("%s: expert hot store %d slots, %zu MiB\n",
            __func__, hot_s, kept / (1024 * 1024));

    return released > kept ? released - kept : 0;
}

void llama_expert_hotstore::plant_static() {
    if (is_filled || hot_s <= 0 || entries.empty() || !buf) {
        return;
    }

    if (shared) {
        // layer k of a group takes the k-th run of hot_s slots
        std::fill(slot_map.begin(), slot_map.end(), -1);
        for (auto & g : groups) {
            for (int k = 0; k < (int) g.layers.size(); k++) {
                const int il = g.layers[k];
                for (int ex = 0; ex < hot_s && ex < n_experts && k * hot_s + ex < g.n_slots; ex++) {
                    const int p = k * hot_s + ex;
                    g.owner_layer[p]  = il;
                    g.owner_expert[p] = ex;
                    slot_map[(size_t) il * n_experts + ex] = p;
                    set_slot(il, ex, p, nullptr);
                }
            }
        }
        is_filled = true;
        update_luts();
        LLAMA_LOG("=== Expert hot store: STATIC plant of %d experts per layer ===\n", hot_s);
        return;
    }

    // plant experts 0..hot_s-1 into slots 0..hot_s-1, one shot, no heatmap
    for (int il = 0; il < n_layers; il++) {
        auto & ste = slot_to_expert[il];
        for (int p = 0; p < hot_s && p < n_experts; p++) {
            ste[p] = p;
        }
        for (entry * e : entries_by_layer[il]) {
            const size_t slot = ggml_nbytes(e->src) / (size_t) e->src->ne[2];
            const char * src = e->src->data ? (const char *) ggml_get_data(e->src) : nullptr;
            if (!src) continue;
            for (int p = 0; p < hot_s && p < n_experts; p++) {
                ggml_backend_tensor_set(e->dst, src + (size_t) p * slot, (size_t) p * slot, slot);
            }
        }
    }

    is_filled = true;
    update_luts();
    LLAMA_LOG("=== Expert hot store: STATIC plant of %d experts per layer ===\n", hot_s);
}

// Same gate as the per-layer resync, ranked over the whole group: the hottest pair not resident
// takes an empty slot, else the coldest resident that has dwelled enough, if it beats that one by hyst.
// Candidates come hottest first and residents coldest first, so the first miss ends the group.
void llama_expert_hotstore::resync_pool(const llama_expert_heatmap & heatmap) {
    const int64_t elapsed = heatmap.tokens_total - last_sync_tokens;
    int swapped = 0;
    for (auto & g : groups) {
        const auto top = pool_top(heatmap, g.layers, n_experts, g.n_slots);
        auto score = [&](int p) {
            return heatmap.get_score(g.owner_layer[p], g.owner_expert[p]);
        };

        std::vector<int> empty;
        std::vector<int> victims;
        for (int p = 0; p < g.n_slots; p++) {
            if (g.owner_layer[p] < 0) {
                empty.push_back(p);
            } else if (hyst <= 0.0f || g.dwell_count[p] >= dwell) {
                victims.push_back(p);
            }
        }
        std::sort(victims.begin(), victims.end(), [&](int a, int b) { return score(a) < score(b); });

        size_t i_empty  = 0;
        size_t i_victim = 0;
        for (const auto & [il, ex] : top) {
            if (slot_map[(size_t) il * n_experts + ex] >= 0) {
                continue;
            }
            int p = -1;
            if (i_empty < empty.size()) {
                p = empty[i_empty++];
            } else if (i_victim < victims.size()) {
                const float s_cold = heatmap.get_score(il, ex);
                const float s_inc  = score(victims[i_victim]);
                if (hyst <= 0.0f ? s_cold > s_inc : s_cold >= hyst * s_inc) {
                    p = victims[i_victim++];
                }
            }
            if (p < 0) {
                break;
            }
            if (g.owner_layer[p] >= 0) {
                slot_map[(size_t) g.owner_layer[p] * n_experts + g.owner_expert[p]] = -1;
            }
            swap_bytes += queue_swap(il, ex, p);
            g.owner_layer[p]  = il;
            g.owner_expert[p] = ex;
            g.dwell_count[p]  = (int) -elapsed; // fresh dwell: aging below brings it to 0
            slot_map[(size_t) il * n_experts + ex] = p;
            swapped++;
        }

        for (int p = 0; p < g.n_slots; p++) {
            if (g.owner_layer[p] >= 0) {
                g.dwell_count[p] += (int) std::max<int64_t>(elapsed, 0);
            }
        }
    }

    last_sync_tokens = heatmap.tokens_total;
    swap_n += swapped;
    if (swapped > 0) {
        swap_finish();
    }
}

void llama_expert_hotstore::log_pool(const char * tag) const {
    std::vector<int> n_hot(n_layers, 0);
    for (const auto & g : groups) {
        for (int p = 0; p < g.n_slots && p < (int) g.owner_layer.size(); p++) {
            if (g.owner_layer[p] >= 0) {
                n_hot[g.owner_layer[p]]++;
            }
        }
    }
    for (const auto & g : groups) {
        // layer list as ranges, e.g. 0-33,35-37
        std::string ls;
        for (size_t i = 0; i < g.layers.size(); ) {
            size_t j = i;
            while (j + 1 < g.layers.size() && g.layers[j + 1] == g.layers[j] + 1) {
                j++;
            }
            ls += (ls.empty() ? "" : ",") + (j > i ? format("%d-%d", g.layers[i], g.layers[j]) : format("%d", g.layers[i]));
            i = j + 1;
        }
        std::string counts;
        for (int il : g.layers) {
            counts += format(" %d", n_hot[il]);
        }
        LLAMA_LOG("expert pool %s layers %s:%s\n", tag, ls.c_str(), counts.c_str());
    }
}

void llama_expert_hotstore::resync_top_s(const llama_expert_heatmap & heatmap) {
    if (!is_filled || hot_s <= 0 || !buf) {
        return;
    }
    if (shared) {
        resync_pool(heatmap);
        return;
    }

    // tokens elapsed since the previous sync, used to age dwell counters
    const int64_t elapsed = heatmap.tokens_total - last_sync_tokens;
    int swapped = 0;
    for (int il = 0; il < n_layers; il++) {
        const std::vector<int> top = heatmap.get_top_s(il, hot_s);
        auto & ste = slot_to_expert[il];
        auto & dc  = dwell_count[il];

        // find a free slot index (guard: any resident displacement must
        // clear the hysteresis gate, unless the gate is off)
        auto find_slot = [&](int e_cold) -> int {
            // fill empty slots first (no gate on fill)
            for (int p = 0; p < hot_s; p++) {
                if (ste[p] < 0) {
                    return p;
                }
            }
            if (hyst <= 0.0f) {
                // gate off: displace the weakest resident
                int p_worst = -1;
                for (int p = 0; p < hot_s; p++) {
                    if (ste[p] >= 0 && (p_worst < 0 ||
                        heatmap.get_score(il, ste[p]) < heatmap.get_score(il, ste[p_worst]))) {
                        p_worst = p;
                    }
                }
                return p_worst;
            }
            // gate on: coldest resident that has dwelled enough AND is beaten
            // by hyst * this cold expert
            const float s_cold = heatmap.get_score(il, e_cold);
            int p_worst = -1;
            float worst_score = 1e9f;
            for (int p = 0; p < hot_s; p++) {
                if (ste[p] < 0) {
                    continue;
                }
                if (dc[p] < dwell) {
                    continue; // incumbent must keep its slot (Trick 6)
                }
                if (s_cold >= hyst * heatmap.get_score(il, ste[p])) {
                    const float s_inc = heatmap.get_score(il, ste[p]);
                    if (s_inc < worst_score) {
                        worst_score = s_inc;
                        p_worst     = p;
                    }
                }
            }
            return p_worst;
        };

        // resident experts -> candidate cold experts, most significant first
        std::vector<char> resident_set(n_experts, 0);
        for (int p = 0; p < hot_s; p++) {
            if (ste[p] >= 0) {
                resident_set[ste[p]] = 1;
            }
        }
        for (int e_cold : top) {
            if (e_cold < 0 || e_cold >= n_experts || resident_set[e_cold]) {
                continue;
            }
            const int p = find_slot(e_cold);
            if (p < 0) {
                break; // no slot free or displaceable under the gate
            }
            swap_bytes += queue_swap(il, e_cold, p);
            ste[p] = e_cold;
            dc[p]  = -elapsed; // fresh dwell: aging below brings it to 0
            swapped++;
        }

        for (int p = 0; p < hot_s; p++) {
            if (ste[p] >= 0) {
                dc[p] += (int) std::max<int64_t>(elapsed, 0);
            }
        }
    }

    last_sync_tokens = heatmap.tokens_total;
    swap_n += swapped;
    if (swapped > 0) {
        swap_finish();
    }
}

void llama_expert_hotstore::maybe_resync(const llama_expert_heatmap & heatmap, bool multi_slot) {
    // n_tokens>1 (multi-slot) freezes the hot store: no swapping during the batch
    if (multi_slot || sync_period <= 0 || heatmap.tokens_total <= 0) {
        return;
    }
    // the decode batches that get here have synchronized, so the LUTs can go up
    poll_swaps(false);
    if (heatmap.tokens_total / sync_period > last_sync_tokens / sync_period) {
        const int64_t t0 = ggml_time_us();
        const int64_t n0 = swap_n;
        const size_t  b0 = swap_bytes;

        // the ranking must see every earlier swap landed
        poll_swaps(true);
        resync_top_s(heatmap);

        const int64_t dt = ggml_time_us() - t0;
        swap_us += dt;
        if (getenv("LLAMA_EXPERT_DEBUG")) {
            const size_t b = swap_bytes - b0;
            LLAMA_LOG("=== Expert hot store: re-sync swapped %d expert slots, %.1f MiB in %.2f ms (%.2f GiB/s), background copies %.1f ms so far ===\n",
                    (int) (swap_n - n0), b / (1024.0 * 1024.0), dt / 1e3, dt > 0 ? b / (1024.0 * 1024.0 * 1024.0) / (dt / 1e6) : 0.0,
                    swap_bg_us.load() / 1e3);
            if (shared) {
                log_pool("resync");
            }
        }
    }
}

int llama_expert_hotstore::slot_of(int layer_idx, int expert_id) const {
    if (layer_idx < 0 || layer_idx >= n_layers || hot_s <= 0) {
        return -1;
    }
    if (expert_id >= 0 && expert_id < n_experts && pending_map[(size_t) layer_idx * n_experts + expert_id]) {
        return -1; // its copy is still in flight, the graph treats it as cold
    }
    if (shared) {
        return expert_id >= 0 && expert_id < n_experts && !slot_map.empty() ? slot_map[(size_t) layer_idx * n_experts + expert_id] : -1;
    }
    const auto & ste = slot_to_expert[layer_idx];
    for (int p = 0; p < hot_s; p++) {
        if (ste[p] == expert_id) {
            return p;
        }
    }
    return -1;
}

void llama_expert_hotstore::update_luts() {
    if (hot_s <= 0 || luts.empty() || !buf) {
        return;
    }

    // every layer's tables are kept until the queued copies are done, then waited for once
    std::vector<float> all_h((size_t) n_layers * n_experts * 2);
    ggml_backend_t backend = swap_backend();

    // diagnostic: keep every expert cold, so the whole MoE runs through mul_mat_id_cold and the
    // hot path contributes only zeros. Whatever still differs from stock is then the cold kernel
    // alone, not the hot/cold split. See PLAN-ngram-mod-expert-cache.md section 12.
    const bool cold_only = getenv("LLAMA_EXPERT_TIER_COLD_ONLY") != nullptr;

    for (int il = 0; il < n_layers; il++) {
        float * hot_lut_h   = all_h.data() + (size_t) il * n_experts * 2;
        float * cold_mask_h = hot_lut_h + n_experts;

        // defaults: everyone cold, hot id -1 (the hot matmul skips it)
        for (int e = 0; e < n_experts; e++) {
            hot_lut_h[e]   = -1.0f;
            cold_mask_h[e] = 1.0f;
        }

        if (shared) {
            // bank slot; f32 is exact for any bank size here
            for (int e = 0; e < n_experts && !cold_only; e++) {
                const int p = slot_map[(size_t) il * n_experts + e];
                if (p >= 0 && !pending_map[(size_t) il * n_experts + e]) {
                    hot_lut_h[e]   = (float) p;
                    cold_mask_h[e] = 0.0f;
                }
            }
        } else {
            const auto & ste = slot_to_expert[il];

            // residents override
            for (int p = 0; p < hot_s && !cold_only; p++) {
                const int e = ste[p];
                if (e < 0 || pending_map[(size_t) il * n_experts + e]) {
                    continue;
                }
                hot_lut_h[e]   = (float) p; // its slot
                cold_mask_h[e] = 0.0f;
            }
        }

        const size_t bytes_f32 = n_experts * sizeof(float);
        const bool   mask_host = ggml_backend_buffer_is_host(luts[il].cold_mask->buffer);
        if (lut_h.size() == all_h.size() / 2) {
            memcpy(lut_h.data() + (size_t) il * n_experts, hot_lut_h, bytes_f32);
            lut_dirty[il] = 0;
        }
        if (backend) {
            ggml_backend_tensor_set_async(backend, luts[il].hot_lut,   hot_lut_h,   0, bytes_f32);
            if (!mask_host) {
                ggml_backend_tensor_set_async(backend, luts[il].cold_mask, cold_mask_h, 0, bytes_f32);
            }
        } else {
            ggml_backend_tensor_set(luts[il].hot_lut, hot_lut_h, 0, bytes_f32);
            if (!mask_host) {
                ggml_backend_tensor_set(luts[il].cold_mask, cold_mask_h, 0, bytes_f32);
            }
        }
        if (mask_host) {
            // the CPU splits of the last graph are done, and the next graph reads it with the LUT above
            memcpy(luts[il].cold_mask->data, cold_mask_h, bytes_f32);
        }
    }
    if (backend) {
        ggml_backend_synchronize(backend);
    }

    luts_version++;
}

int llama_expert_hotstore::count_cold(const llama_expert_sel & sel) const {
    if (!is_filled || sel.layers.empty()) {
        return -1;
    }

    int cold = 0;
    std::vector<uint8_t> seen(n_experts);

    for (const auto & [il, ids] : sel.layers) {
        std::fill(seen.begin(), seen.end(), 0);
        for (const int32_t id : ids) {
            if (id < 0 || id >= n_experts || seen[id]) {
                continue;
            }
            seen[id] = 1;
            if (slot_of(il, id) < 0) {
                cold++;
            }
        }
    }

    return cold;
}

void llama_expert_hotstore::log_hit_rate(const std::vector<std::pair<int, ggml_tensor *>> & moe_sel) {
    if (moe_sel.empty() || !is_filled) {
        return;
    }
    size_t hits = 0, total = 0, distinct = 0, distinct_cold = 0;
    int    n_layers_seen = 0;
    int    n_tokens      = 0;
    std::vector<uint8_t> seen(n_experts);
    std::vector<int32_t> ids;
    for (const auto & kv : moe_sel) {
        const int il = kv.first;
        const int64_t n = llama_expert_read_sel_ids(kv.second, ids);
        if (n == 0) {
            continue;
        }
        std::fill(seen.begin(), seen.end(), 0);
        for (size_t i = 0; i < ids.size(); i++) {
            const int32_t id = ids[i];
            if (id >= 0 && id < n_experts) {
                total++;
                seen[id] = 1;
                if (slot_of(il, id) >= 0) {
                    hits++;
                }
            }
        }
        for (int e = 0; e < n_experts; e++) {
            if (seen[e]) {
                distinct++;
                if (slot_of(il, e) < 0) {
                    distinct_cold++;
                }
            }
        }
        n_tokens = (int) n;
        n_layers_seen++;
    }
    if (total > 0) {
        // union is the mean number of distinct experts one layer touches in this batch. it bounds
        // what a store of S slots can save: at most S/union of the expert reads, whatever the
        // ranking. it grows with the batch, so a wide draft shrinks the store's ceiling.
        // cold is the part of that union no slot holds, summed over layers - what the batch
        // actually costs on the host bus, and what the adaptive draft width regresses against.
        LLAMA_LOG("=== expert hot hit rate: %zu/%zu = %.1f%% (m=%d, union %.1f/%d) cold %zu ===\n",
                hits, total, 100.0f * (float) hits / (float) total,
                n_tokens, (float) distinct / (float) n_layers_seen, n_experts, distinct_cold);
    }
}

void llama_expert_hotstore::log() const {
    LLAMA_LOG("=== Expert hotstore sizing (S=%d) ===\n", hot_s);
    size_t total = 0;
    for (int il = 0; il < n_layers; il++) {
        total += bytes_per_slot[il];
        LLAMA_LOG("  layer %3d: bytes/slot = %zu\n", il, bytes_per_slot[il]);
    }
    LLAMA_LOG("  total bytes/slot across all layers = %zu (%zu MiB)\n",
        total, total / (1024 * 1024));
    if (shared) {
        LLAMA_LOG("  shared pool: %zu layout groups\n", groups.size());
        for (const auto & g : groups) {
            std::string ls;
            for (int il : g.layers) {
                ls += format("%s%d", ls.empty() ? "" : ",", il);
            }
            std::string types;
            for (const entry * e : entries_by_layer[g.layers[0]]) {
                types += format(" %s", ggml_type_name(e->src->type));
            }
            LLAMA_LOG("    %zu layers [%s]:%s, %zu bytes/slot, %d slots\n",
                g.layers.size(), ls.c_str(), types.c_str(), bytes_per_slot[g.layers[0]], g.n_slots);
        }
    }
    if (buf) {
        LLAMA_LOG("  GPU hot store allocated: %s, %zu bytes (%zu MiB) for %d slices (%d expert, no pad)\n",
            ggml_backend_buffer_name(buf.get()),
            ggml_backend_buffer_get_size(buf.get()),
            ggml_backend_buffer_get_size(buf.get()) / (1024 * 1024),
            hot_s, hot_s);
    } else if (hot_s > 0) {
        LLAMA_LOG("  hot store DISABLED (%d slots requested)\n", hot_s);
    }
}
