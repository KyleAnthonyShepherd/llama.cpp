// fork: --mtmd-pack: image runs and hydra image groups
// Included by server-context.cpp at file scope, at the place this code used to be: not a standalone file.
// Kept out of server-context.cpp so that upstream merges do not conflict with it (see FORK-SYNC.md).

// free VRAM that an allocation can take without paging: the device figure, and on Windows the driver's budget,
// which can be lower
static size_t vram_free_usable(llama_context * ctx) {
    size_t res = llama_vram_free(ctx);
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            size_t free = 0, total = 0;
            ggml_backend_dev_memory(dev, &free, &total);
            res = std::min(res, free);
        }
    }
    return res;
}

// end of a run of image chunks from idx, with only text between them, that fits in n_max tokens.
// returns idx when the run has fewer than two images. The text after the last image is not part of a run
static size_t find_mtmd_run(const server_slot & slot, size_t idx, size_t n_max) {
    const auto & input_tokens = slot.task->tokens;
    const size_t n_all = slot.task->n_tokens();

    size_t i       = idx;
    size_t end     = idx;
    int    n_media = 0;
    while (i < n_all) {
        const bool is_media = input_tokens[i] == LLAMA_TOKEN_NULL;
        size_t next = i;
        if (is_media) {
            const auto & chunk = input_tokens.find_chunk(i);
            if (mtmd_input_chunk_get_type(chunk.get()) != MTMD_INPUT_CHUNK_TYPE_IMAGE || mtmd_decode_use_non_causal(slot.mctx, chunk.get())) {
                break;
            }
            next += mtmd_input_chunk_get_n_tokens(chunk.get());
        } else {
            while (next < n_all && input_tokens[next] != LLAMA_TOKEN_NULL) {
                next++;
            }
            if (next == n_all) {
                break;
            }
        }
        if (next - idx > n_max) {
            break;
        }
        if (is_media) {
            end = next;
            n_media++;
        }
        i = next;
    }

    return n_media >= 2 ? end : idx;
}

// encode the images in [idx, idx_end) with one round of making room, then decode the range, the text between the
// images included, as one batch of embeddings. Text rows come from the token embedding table, so they are the same
// rows the token path reads. text_ids: the text goes in as token ids instead, in a batch that mixes them with the
// image embeddings, for models whose input needs the ids (the n-gram table of qwen4exp). returns 0 on success
static int process_mtmd_run(const server_slot & slot, size_t idx, size_t idx_end, size_t vram_keep, bool text_ids) {
    mtmd_context * mctx = slot.mctx;
    const auto & input_tokens = slot.task->tokens;
    const llama_model * model = llama_get_model(slot.ctx_tgt);
    const size_t n_embd = llama_model_n_embd_inp(model);
    const bool   mrope  = mtmd_decode_use_mrope(mctx);
    const size_t n_pos_per_embd = mrope ? 4 : 1;

    std::vector<mtmd::batch_ptr> mbatches;
    std::vector<const mtmd_input_chunk *> chunks;
    size_t need = 0;
    for (size_t i = idx; i < idx_end; ) {
        if (input_tokens[i] != LLAMA_TOKEN_NULL) {
            i++;
            continue;
        }
        const auto & chunk = input_tokens.find_chunk(i);
        mbatches.emplace_back(mtmd_batch_init(mctx));
        if (mtmd_batch_add_chunk(mbatches.back().get(), chunk.get()) != 0) {
            return -1;
        }
        need = std::max(need, mtmd_batch_encode_vram_need(mbatches.back().get()));
        chunks.push_back(chunk.get());
        i += mtmd_input_chunk_get_n_tokens(chunk.get());
    }

    // with the vision weights in host memory, every encode streams them to the device again. The run copies them
    // once instead, when there is room for them next to the largest encode. MTMD_PIN_WEIGHTS=0 turns this off
    static const bool pin_weights = !getenv("MTMD_PIN_WEIGHTS") || atoi(getenv("MTMD_PIN_WEIGHTS")) != 0;
    const size_t w_bytes = need > 0 && pin_weights ? mtmd_weights_device_bytes(mctx) : 0;

    // make room once for the largest encode of the run, see process_mtmd_chunk()
    const int64_t t_room = ggml_time_us();
    const size_t vram_free_0 = need > 0 ? llama_vram_free(slot.ctx_tgt) : 0;
    const size_t room = need + w_bytes + vram_keep;

    // the large ubatch steps aside when the encode itself is short of room; the weights alone do not ask for it
    vram_step_aside aside(slot.ctx_tgt, slot.ctx_dft);
    aside.release(need > 0 ? room : 0, need + vram_keep);

    const int64_t t_encode = ggml_time_us();
    // a copy that does not fit pages on Windows, and can push the encode itself to the CPU
    const bool on_device = w_bytes > 0 && vram_free_usable(slot.ctx_tgt) >= need + w_bytes + vram_keep && mtmd_weights_to_device(mctx);

    int32_t res = 0;
    size_t used = 0;
    bool on_cpu = false;
    for (auto & mb : mbatches) {
        res = mtmd_batch_encode(mb.get());
        bool cpu = false;
        used = std::max(used, mtmd_batch_encode_vram_used(mb.get(), &cpu));
        on_cpu = on_cpu || cpu;
        if (res != 0) {
            break;
        }
    }
    if (on_device) {
        mtmd_weights_to_host(mctx);
    }

    const int64_t t_restore = ggml_time_us();
    aside.restore();
    const int64_t t_decode = ggml_time_us();

    if (res != 0) {
        SLT_ERR(slot, "failed to encode an image of the run idx = [%zu, %zu), res = %d\n", idx, idx_end, res);
        return -1;
    }

    const size_t n = idx_end - idx;
    std::vector<float>       embd(n * n_embd);
    std::vector<llama_pos>   pos(n * n_pos_per_embd);
    std::vector<llama_token> text;
    std::vector<size_t>      text_rows;

    llama_pos p = slot.prompt.tokens.pos_next();
    size_t ic = 0;
    for (size_t i = idx; i < idx_end; ) {
        const size_t row = i - idx;
        if (input_tokens[i] != LLAMA_TOKEN_NULL) {
            text.push_back(input_tokens[i]);
            text_rows.push_back(row);
            // a text token takes the same position in every M-RoPE section, as in llama_batch_allocr
            for (size_t j = 0; j < n_pos_per_embd; j++) {
                pos[j*n + row] = p;
            }
            p++;
            i++;
            continue;
        }

        const mtmd_input_chunk * chunk = chunks[ic];
        const size_t nt = mtmd_input_chunk_get_n_tokens(chunk);
        const float * out = mtmd_batch_get_output_embd(mbatches[ic].get(), chunk);
        if (out == nullptr) {
            return -1;
        }
        std::memcpy(embd.data() + row*n_embd, out, nt*n_embd*sizeof(float));

        if (mrope) {
            std::vector<mtmd_decoder_pos> rel(nt);
            mtmd_helper_image_get_decoder_pos(mtmd_input_chunk_get_tokens_image(chunk), p, rel.data());
            for (size_t k = 0; k < nt; k++) {
                pos[0*n + row + k] = rel[k].t;
                pos[1*n + row + k] = rel[k].y;
                pos[2*n + row + k] = rel[k].x;
                pos[3*n + row + k] = rel[k].z;
            }
        } else {
            for (size_t k = 0; k < nt; k++) {
                pos[row + k] = p + (llama_pos) k;
            }
        }
        p += mtmd_input_chunk_get_n_pos(chunk);
        i += nt;
        ic++;
    }

    if (!text.empty() && !text_ids) {
        std::vector<float> rows(text.size() * n_embd);
        if (!llama_model_get_tok_embd_rows_inp(model, text.data(), (int32_t) text.size(), rows.data())) {
            SLT_ERR(slot, "%s", "failed to read the token embeddings for the text of a media run\n");
            return -1;
        }
        for (size_t k = 0; k < text.size(); k++) {
            std::memcpy(embd.data() + text_rows[k]*n_embd, rows.data() + k*n_embd, n_embd*sizeof(float));
        }
    }

    std::vector<llama_token> row_tok(n, LLAMA_TOKEN_NULL);
    if (text_ids) {
        for (size_t k = 0; k < text.size(); k++) {
            row_tok[text_rows[k]] = text[k];
        }
    }

    common_batch batch(slot.ctx_tgt);
    for (size_t k = 0; k < n; k++) {
        if (row_tok[k] != LLAMA_TOKEN_NULL) {
            batch.add(row_tok[k], pos[k], slot.id, false);
            continue;
        }
        llama_pos pk[GGML_MROPE_SECTIONS] = { 0, 0, 0, 0 };
        for (size_t j = 0; j < n_pos_per_embd; j++) {
            pk[j] = pos[j*n + k];
        }
        batch.add_embd({ embd.data() + k*n_embd, 1, n_embd }, pk, slot.id, false);
    }

    res = llama_process(slot.ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    if (res != 0) {
        SLT_ERR(slot, "failed to decode the media run idx = [%zu, %zu), res = %d\n", idx, idx_end, res);
        return -1;
    }
    draft_follow_target(slot.ctx_tgt, slot.ctx_dft);
    if (!common_speculative_process(slot.spec, batch)) {
        SLT_ERR(slot, "%s", "failed to process the media run in the draft\n");
        return -1;
    }

    SLT_INF(slot, "media run: %zu images + %zu text tokens = %zu tokens, VRAM %zu of %zu MiB asked for, free %zu MiB%s%s%s, room %.1f ms, encode %.1f ms, restore %.1f ms, decode %.1f ms\n",
            chunks.size(), text.size(), n, used / (1024*1024), need / (1024*1024), vram_free_0 / (1024*1024),
            on_device ? ", weights on the device" : "",
            on_cpu ? ", on the CPU" : "",
            aside.moved().c_str(),
            (t_encode - t_room) / 1000.0, (t_restore - t_encode) / 1000.0, (t_decode - t_restore) / 1000.0, (ggml_time_us() - t_decode) / 1000.0);

    return 0;
}

// The heads of a hydra that are each at an image chunk with the same token count (see the caller): one round of making
// room, one encode per image, then one decode of the embeddings of all heads, each row with its head's sequence and
// positions. A batch of several sequences splits into ubatches with an equal number of tokens per sequence, so heads
// with images of the same size fill each ubatch, and the expert upload of a large ubatch is paid once for all of
// them. text_ids: see process_mtmd_run(). returns 0 on success
static int process_mtmd_group(const std::vector<const server_slot *> & heads, size_t vram_keep, bool text_ids) {
    GGML_ASSERT(!heads.empty());

    const server_slot & slot0 = *heads[0];

    mtmd_context * mctx = slot0.mctx;
    llama_context * ctx = slot0.ctx_tgt;
    const llama_model * model = llama_get_model(ctx);
    const size_t n_embd = llama_model_n_embd_inp(model);
    const bool   mrope  = mtmd_decode_use_mrope(mctx);
    const size_t n_pos_per_embd = mrope ? 4 : 1;

    std::vector<mtmd::batch_ptr> mbatches;
    std::vector<const mtmd_input_chunk *> chunks;
    std::vector<size_t> n_text; // text tokens of each head before its image
    size_t need = 0;
    for (const server_slot * h : heads) {
        const auto & tokens = h->task->tokens;
        const size_t idx = h->prompt.n_tokens();
        size_t i = idx;
        while (tokens[i] != LLAMA_TOKEN_NULL) {
            i++;
        }
        const auto & chunk = tokens.find_chunk(i);
        mbatches.emplace_back(mtmd_batch_init(mctx));
        if (mtmd_batch_add_chunk(mbatches.back().get(), chunk.get()) != 0) {
            return -1;
        }
        need = std::max(need, mtmd_batch_encode_vram_need(mbatches.back().get()));
        chunks.push_back(chunk.get());
        n_text.push_back(i - idx);
    }

    const size_t nt = mtmd_input_chunk_get_n_tokens(chunks[0]);

    // the same room-making as process_mtmd_run(): once for the largest encode, with the vision weights on the device
    static const bool pin_weights = !getenv("MTMD_PIN_WEIGHTS") || atoi(getenv("MTMD_PIN_WEIGHTS")) != 0;
    const size_t w_bytes = need > 0 && pin_weights && heads.size() > 1 ? mtmd_weights_device_bytes(mctx) : 0;

    const int64_t t_room = ggml_time_us();
    const size_t vram_free_0 = need > 0 ? llama_vram_free(ctx) : 0;
    const size_t room = need + w_bytes + vram_keep;

    vram_step_aside aside(ctx, slot0.ctx_dft);
    aside.release(need > 0 ? room : 0, need + vram_keep);

    const int64_t t_encode = ggml_time_us();
    const bool on_device = w_bytes > 0 && vram_free_usable(ctx) >= need + w_bytes + vram_keep && mtmd_weights_to_device(mctx);

    int32_t res = 0;
    size_t used = 0;
    bool on_cpu = false;
    for (auto & mb : mbatches) {
        res = mtmd_batch_encode(mb.get());
        bool cpu = false;
        used = std::max(used, mtmd_batch_encode_vram_used(mb.get(), &cpu));
        on_cpu = on_cpu || cpu;
        if (res != 0) {
            break;
        }
    }
    if (on_device) {
        mtmd_weights_to_host(mctx);
    }

    const int64_t t_restore = ggml_time_us();
    aside.restore();
    const int64_t t_decode = ggml_time_us();

    if (res != 0) {
        SLT_ERR(slot0, "failed to encode an image of a group of %zu heads, res = %d\n", heads.size(), res);
        return -1;
    }

    // whole heads per decode, as many as n_batch holds
    const size_t n_batch = llama_n_batch(ctx);

    int    n_decodes = 0;
    size_t n_text_all = 0;
    for (size_t h0 = 0; h0 < heads.size(); ) {
        size_t h1 = h0;
        size_t n  = 0;
        while (h1 < heads.size() && (h1 == h0 || n + n_text[h1] + nt <= n_batch)) {
            n += n_text[h1] + nt;
            h1++;
        }

        std::vector<float>         embd(n * n_embd);
        std::vector<llama_pos>     pos(n * n_pos_per_embd);
        std::vector<llama_seq_id>  seq(n);
        std::vector<llama_token>   row_tok(n, LLAMA_TOKEN_NULL);

        size_t row = 0;
        for (size_t ih = h0; ih < h1; ih++) {
            const server_slot & h = *heads[ih];
            const size_t row0 = row;
            llama_pos p = h.prompt.tokens.pos_next();

            // the text before the image, as rows of the token embedding table (or as token ids, see text_ids)
            if (n_text[ih] > 0) {
                std::vector<llama_token> text(n_text[ih]);
                for (size_t k = 0; k < n_text[ih]; k++) {
                    text[k] = h.task->tokens[h.prompt.n_tokens() + k];
                }
                if (text_ids) {
                    std::copy(text.begin(), text.end(), row_tok.begin() + row);
                } else if (!llama_model_get_tok_embd_rows_inp(model, text.data(), (int32_t) text.size(), embd.data() + row*n_embd)) {
                    SLT_ERR(h, "%s", "failed to read the token embeddings for the text before an image\n");
                    return -1;
                }
                // a text token takes the same position in every M-RoPE section, as in llama_batch_allocr
                for (size_t k = 0; k < n_text[ih]; k++) {
                    for (size_t j = 0; j < n_pos_per_embd; j++) {
                        pos[j*n + row + k] = p + (llama_pos) k;
                    }
                }
                row += n_text[ih];
                p   += (llama_pos) n_text[ih];
                n_text_all += n_text[ih];
            }

            const float * out = mtmd_batch_get_output_embd(mbatches[ih].get(), chunks[ih]);
            if (out == nullptr) {
                return -1;
            }
            std::memcpy(embd.data() + row*n_embd, out, nt*n_embd*sizeof(float));

            if (mrope) {
                std::vector<mtmd_decoder_pos> rel(nt);
                mtmd_helper_image_get_decoder_pos(mtmd_input_chunk_get_tokens_image(chunks[ih]), p, rel.data());
                for (size_t k = 0; k < nt; k++) {
                    pos[0*n + row + k] = rel[k].t;
                    pos[1*n + row + k] = rel[k].y;
                    pos[2*n + row + k] = rel[k].x;
                    pos[3*n + row + k] = rel[k].z;
                }
            } else {
                for (size_t k = 0; k < nt; k++) {
                    pos[row + k] = p + (llama_pos) k;
                }
            }
            row += nt;

            for (size_t k = row0; k < row; k++) {
                seq[k] = h.id;
            }
        }
        GGML_ASSERT(row == n);

        common_batch batch(ctx);
        for (size_t k = 0; k < n; k++) {
            if (row_tok[k] != LLAMA_TOKEN_NULL) {
                batch.add(row_tok[k], pos[k], seq[k], false);
                continue;
            }
            llama_pos pk[GGML_MROPE_SECTIONS] = { 0, 0, 0, 0 };
            for (size_t j = 0; j < n_pos_per_embd; j++) {
                pk[j] = pos[j*n + k];
            }
            batch.add_embd({ embd.data() + k*n_embd, 1, n_embd }, pk, seq[k], false);
        }

        res = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (res != 0) {
            SLT_ERR(slot0, "failed to decode the images of a group of %zu heads, res = %d\n", heads.size(), res);
            return -1;
        }
        draft_follow_target(ctx, slot0.ctx_dft);
        if (!common_speculative_process(slot0.spec, batch)) {
            SLT_ERR(slot0, "%s", "failed to process the images of a head group in the draft\n");
            return -1;
        }
        n_decodes++;

        h0 = h1;
    }

    SLT_INF(slot0, "hydra image group: %zu heads x %zu image tokens + %zu text tokens in %d decode(s), VRAM %zu of %zu MiB asked for, free %zu MiB%s%s%s, room %.1f ms, encode %.1f ms, restore %.1f ms, decode %.1f ms\n",
            heads.size(), nt, n_text_all, n_decodes, used / (1024*1024), need / (1024*1024), vram_free_0 / (1024*1024),
            on_device ? ", weights on the device" : "",
            on_cpu ? ", on the CPU" : "",
            aside.moved().c_str(),
            (t_encode - t_room) / 1000.0, (t_restore - t_encode) / 1000.0, (t_decode - t_restore) / 1000.0, (ggml_time_us() - t_decode) / 1000.0);

    return 0;
}
