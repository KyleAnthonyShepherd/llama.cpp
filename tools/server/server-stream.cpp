#include "server-stream.h"
#include "server-common.h"
#include "server-http.h"
#include "server-queue.h"

#include <algorithm>
#include <chrono>
#include <map>
#include <memory>
#include <utility>
#include <shared_mutex>

namespace {
constexpr int64_t STREAM_SESSION_TTL_SECONDS         = 12 * 60 * 60; // fork: was 300, a locked phone comes back much later
constexpr size_t  STREAM_SESSIONS_DONE_MAX_BYTES     = 64 * 1024 * 1024; // fork: of all finished sessions, the oldest go first
constexpr size_t  STREAM_SESSION_MAX_BYTES           = 16 * 1024 * 1024; // fork: was 4 MiB, about 8k tokens with their timings
constexpr int64_t STREAM_SESSION_GC_INTERVAL_SECONDS = 60;
constexpr int64_t STREAM_READ_WAKE_INTERVAL_MS       = 200;

int64_t now_seconds() {
    return std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()
    ).count();
}
}

// owns all live sessions keyed by conversation_id, one conv = at most one live session.
// a periodic GC evicts expired ones
class stream_session_manager {
public:
    stream_session_manager();
    ~stream_session_manager();

    stream_session_manager(const stream_session_manager &)             = delete;
    stream_session_manager & operator=(const stream_session_manager &) = delete;

    // install a new session, evicting and cancelling any previous one. conversation_id must be non empty
    stream_session_ptr create_or_replace(const std::string & conversation_id, const std::string & request_id);

    stream_session_ptr get(const std::string & conversation_id);

    std::vector<stream_session_ptr> list_all() const;

    void evict(const std::string & conversation_id);

    void evict_and_cancel(const std::string & conversation_id);

    // fork: the session of one request, also an earlier step of the run
    stream_session_ptr find(const std::string & conversation_id, const std::string & request_id);

    // fork: the client has read all steps of the run before this one
    void drop_steps_before(const std::string & conversation_id, const std::string & request_id);

    void start_gc();
    void stop_gc();

private:
    void gc_loop();

    mutable std::shared_mutex                           map_mu;
    std::unordered_map<std::string, stream_session_ptr> sessions; // key: conversation_id
    // fork: earlier steps of the runs in `sessions`, a client that was away reads them one by one. Guarded by map_mu
    std::map<std::pair<std::string, std::string>, stream_session_ptr> steps; // key: conversation_id, request_id

    // caller holds map_mu
    void erase_steps(const std::string & conversation_id, const std::function<bool(const std::string &)> & should_erase);
    std::thread                                         gc_thread;
    bool                                                running;
    std::mutex                                          gc_wake_mu;
    std::condition_variable                             gc_wake_cv;
};

// process wide manager, lifecycle controlled by llama-server main() via start_gc/stop_gc
static stream_session_manager g_stream_sessions;

void server_stream_session_manager_start() {
    g_stream_sessions.start_gc();
}

void server_stream_session_manager_stop() {
    g_stream_sessions.stop_gc();
}

stream_session::stream_session(std::string conversation_id_, size_t max_bytes_)
    : conversation_id(std::move(conversation_id_))
    , started_ts(now_seconds())
    , prefix_dropped(0)
    , cap_bytes(max_bytes_)
    , done(false)
    , cancelled(false)
    , completed_ts(0) {
    buffer.reserve(64 * 1024);
}

bool stream_session::append(const char * data, size_t len) {
    if (len == 0) {
        return true;
    }
    {
        std::lock_guard<std::mutex> lock(mu);
        if (done) {
            return false;
        }
        if (len >= cap_bytes) {
            // single chunk bigger than the cap, keep only the tail that fits
            size_t skip = len - cap_bytes;
            prefix_dropped += buffer.size() + skip;
            buffer.clear();
            buffer.insert(buffer.end(), data + skip, data + len);
        } else {
            size_t needed = buffer.size() + len;
            if (needed > cap_bytes) {
                size_t to_drop = needed - cap_bytes;
                buffer.erase(buffer.begin(), buffer.begin() + to_drop);
                prefix_dropped += to_drop;
            }
            buffer.insert(buffer.end(), data, data + len);
        }
    }
    cv.notify_all();
    return true;
}

void stream_session::finalize() {
    {
        std::lock_guard<std::mutex> lock(mu);
        if (done) {
            return;
        }
        done         = true;
        completed_ts = now_seconds();
    }
    cv.notify_all();
}

stream_read_status stream_session::read_from(size_t offset,
        const std::function<bool(const char *, size_t)> & sink,
        const std::function<bool()> & should_stop) {
    std::unique_lock<std::mutex> lock(mu);
    while (true) {
        if (should_stop && should_stop()) {
            return stream_read_status::OK;
        }
        if (offset < prefix_dropped) {
            return stream_read_status::OFFSET_LOST;
        }
        size_t logical_end = prefix_dropped + buffer.size();
        if (offset < logical_end) {
            size_t local_off = offset - prefix_dropped;
            size_t n         = buffer.size() - local_off;
            // copy the available chunk under the lock, release before calling the sink
            std::vector<char> chunk(buffer.begin() + local_off, buffer.begin() + local_off + n);
            offset += n;
            lock.unlock();
            bool keep_going = sink(chunk.data(), chunk.size());
            if (!keep_going) {
                return stream_read_status::OK;
            }
            lock.lock();
            continue;
        }
        if (done) {
            return stream_read_status::OK;
        }
        // wait for new bytes, finalize, or a periodic wake to re check should_stop
        cv.wait_for(lock, std::chrono::milliseconds(STREAM_READ_WAKE_INTERVAL_MS));
    }
}

stream_read_status stream_session::read_available(size_t offset, std::string & out) const {
    std::lock_guard<std::mutex> lock(mu);
    if (offset < prefix_dropped) {
        return stream_read_status::OFFSET_LOST;
    }
    const size_t local_off = std::min(offset - prefix_dropped, buffer.size());
    out.append(buffer.begin() + local_off, buffer.end());
    return stream_read_status::OK;
}

bool stream_session::is_done() const {
    std::lock_guard<std::mutex> lock(mu);
    return done;
}

size_t stream_session::total_size() const {
    std::lock_guard<std::mutex> lock(mu);
    return prefix_dropped + buffer.size();
}

size_t stream_session::dropped_prefix() const {
    std::lock_guard<std::mutex> lock(mu);
    return prefix_dropped;
}

int64_t stream_session::completed_at() const {
    std::lock_guard<std::mutex> lock(mu);
    return completed_ts;
}

void stream_session::cancel() {
    // the should_stop closure on both the producer and any HTTP reader polls is_cancelled()
    // so flipping this is the only signal needed to unwind both sides
    cancelled.store(true, std::memory_order_release);
}

bool stream_session::is_cancelled() const {
    return cancelled.load(std::memory_order_acquire);
}

stream_session_manager::stream_session_manager()
    : running(false) {
}

stream_session_manager::~stream_session_manager() {
    stop_gc();
}

bool server_stream_split_request_id(const std::string & request_id, std::string & run_id, int & step) {
    const size_t pos = request_id.rfind('.');
    if (pos == std::string::npos || pos == 0 || pos + 1 == request_id.size() || request_id.size() - pos > 7) {
        return false;
    }
    if (!std::all_of(request_id.begin() + pos + 1, request_id.end(), [](char c) { return c >= '0' && c <= '9'; })) {
        return false;
    }
    run_id = request_id.substr(0, pos);
    step   = std::stoi(request_id.substr(pos + 1));
    return true;
}

static bool is_same_run(const std::string & request_id_a, const std::string & request_id_b) {
    std::string run_a;
    std::string run_b;
    int step;
    return server_stream_split_request_id(request_id_a, run_a, step) && server_stream_split_request_id(request_id_b, run_b, step) && run_a == run_b;
}

void stream_session_manager::erase_steps(const std::string & conversation_id, const std::function<bool(const std::string &)> & should_erase) {
    for (auto it = steps.lower_bound({conversation_id, ""}); it != steps.end() && it->first.first == conversation_id; ) {
        it = should_erase(it->first.second) ? steps.erase(it) : std::next(it);
    }
}

stream_session_ptr stream_session_manager::find(const std::string & conversation_id, const std::string & request_id) {
    std::shared_lock<std::shared_mutex> lock(map_mu);
    auto it = sessions.find(conversation_id);
    if (it != sessions.end() && it->second->request_id == request_id) {
        return it->second;
    }
    auto it_step = steps.find({conversation_id, request_id});
    return it_step == steps.end() ? nullptr : it_step->second;
}

void stream_session_manager::drop_steps_before(const std::string & conversation_id, const std::string & request_id) {
    std::string run_id;
    int step = 0;
    if (!server_stream_split_request_id(request_id, run_id, step)) {
        return;
    }
    std::unique_lock<std::shared_mutex> lock(map_mu);
    erase_steps(conversation_id, [&](const std::string & other) {
        std::string other_run;
        int other_step = 0;
        return !server_stream_split_request_id(other, other_run, other_step) || other_run != run_id || other_step < step;
    });
}

stream_session_ptr stream_session_manager::create_or_replace(const std::string & conversation_id, const std::string & request_id) {
    // evict any previous session on the same conv, this guarantees the invariant
    // "one conv = at most one live session" and propagates cancel to its producer
    stream_session_ptr previous;
    auto fresh = std::make_shared<stream_session>(conversation_id, STREAM_SESSION_MAX_BYTES);
    fresh->request_id = request_id;
    {
        std::unique_lock<std::shared_mutex> lock(map_mu);
        auto it = sessions.find(conversation_id);
        if (it != sessions.end()) {
            previous = it->second;
            it->second = fresh;
            // fork: the next step of a run keeps the steps before it
            if (is_same_run(previous->request_id, request_id)) {
                steps[{conversation_id, previous->request_id}] = previous;
                previous = nullptr;
            } else {
                erase_steps(conversation_id, [](const std::string &) { return true; });
            }
        } else {
            sessions.emplace(conversation_id, fresh);
        }
    }
    if (previous) {
        previous->cancel();
        previous->finalize();
    }
    return fresh;
}

stream_session_ptr stream_session_manager::get(const std::string & conversation_id) {
    std::shared_lock<std::shared_mutex> lock(map_mu);
    auto it = sessions.find(conversation_id);
    if (it == sessions.end()) {
        return nullptr;
    }
    return it->second;
}

std::vector<stream_session_ptr> stream_session_manager::list_all() const {
    std::vector<stream_session_ptr> out;
    std::shared_lock<std::shared_mutex> lock(map_mu);
    out.reserve(sessions.size());
    for (auto & kv : sessions) {
        out.push_back(kv.second);
    }
    return out;
}

void stream_session_manager::evict(const std::string & conversation_id) {
    stream_session_ptr s;
    {
        std::unique_lock<std::shared_mutex> lock(map_mu);
        auto it = sessions.find(conversation_id);
        if (it == sessions.end()) {
            return;
        }
        s = it->second;
        sessions.erase(it);
    }
    // finalize outside the map lock so any pending readers wake up and exit
    s->finalize();
}

void stream_session_manager::evict_and_cancel(const std::string & conversation_id) {
    stream_session_ptr s;
    {
        std::unique_lock<std::shared_mutex> lock(map_mu);
        erase_steps(conversation_id, [](const std::string &) { return true; }); // fork
        auto it = sessions.find(conversation_id);
        if (it == sessions.end()) {
            std::string live;
            for (const auto & kv : sessions) {
                if (!live.empty()) live += ", ";
                live += kv.first;
            }
            SRV_WRN("stop on unknown stream session, conv_id=%s matched nothing, %zu live: [%s]\n",
                    conversation_id.c_str(), sessions.size(), live.c_str());
            return;
        }
        s = it->second;
        sessions.erase(it);
    }
    // cancel first so the producer's on_complete() drain loop and any pending HTTP reader
    // observe is_cancelled() and stop pulling further output, then finalize to wake readers
    // blocked in read_from(). note: this does not interrupt the underlying generation itself,
    // which keeps running to its own natural stop condition (EOS/max_tokens)
    s->cancel();
    s->finalize();
}

void stream_session_manager::start_gc() {
    {
        std::lock_guard<std::mutex> lock(gc_wake_mu);
        if (running) {
            return;
        }
        running = true;
    }
    gc_thread = std::thread([this] { gc_loop(); });
}

void stream_session_manager::stop_gc() {
    bool was_running;
    {
        std::lock_guard<std::mutex> lock(gc_wake_mu);
        was_running = running;
        running = false;
    }
    if (was_running) {
        gc_wake_cv.notify_all();
        if (gc_thread.joinable()) {
            gc_thread.join();
        }
    }
    // finalize all live sessions so no reader ever hangs, and cancel them so their producers stop too: the server is
    // shutting down, no result comes for a generation that is still running
    std::vector<stream_session_ptr> snapshot;
    {
        std::unique_lock<std::shared_mutex> lock(map_mu);
        snapshot.reserve(sessions.size());
        for (auto & kv : sessions) {
            snapshot.push_back(kv.second);
        }
        sessions.clear();
        steps.clear(); // fork
    }
    for (auto & s : snapshot) {
        s->cancel();
        s->finalize();
    }
}

void stream_session_manager::gc_loop() {
    while (true) {
        {
            std::unique_lock<std::mutex> lock(gc_wake_mu);
            gc_wake_cv.wait_for(lock,
                std::chrono::seconds(STREAM_SESSION_GC_INTERVAL_SECONDS),
                [this] { return !running; });
            if (!running) {
                return;
            }
        }
        int64_t cutoff = now_seconds() - STREAM_SESSION_TTL_SECONDS;
        std::vector<stream_session_ptr> to_drop;
        {
            std::unique_lock<std::shared_mutex> lock(map_mu);
            for (auto it = sessions.begin(); it != sessions.end(); ) {
                int64_t completed = it->second->completed_at();
                if (completed != 0 && completed <= cutoff) {
                    to_drop.push_back(it->second);
                    it = sessions.erase(it);
                } else {
                    ++it;
                }
            }

            // fork: with the longer TTL, bound what the finished sessions hold
            std::vector<stream_session_ptr> finished;
            for (const auto & [id, s] : sessions) {
                if (s->is_done()) {
                    finished.push_back(s);
                }
            }
            for (auto it = steps.begin(); it != steps.end(); ) {
                const int64_t completed = it->second->completed_at();
                if (completed != 0 && completed <= cutoff) {
                    it = steps.erase(it);
                } else {
                    finished.push_back(it->second);
                    ++it;
                }
            }
            std::sort(finished.begin(), finished.end(), [](const stream_session_ptr & a, const stream_session_ptr & b) {
                return a->completed_at() > b->completed_at();
            });
            size_t held = 0;
            for (const auto & s : finished) {
                held += s->total_size() - s->dropped_prefix();
                if (held > STREAM_SESSIONS_DONE_MAX_BYTES) {
                    auto it = sessions.find(s->conversation_id);
                    if (it != sessions.end() && it->second == s) {
                        sessions.erase(it);
                    }
                    steps.erase({s->conversation_id, s->request_id});
                    to_drop.push_back(s);
                }
            }
        }
        // finalize outside the map lock, idempotent if the session was already done
        for (auto & s : to_drop) {
            s->finalize();
        }
    }
}

// stream_pipe

// consumer end: read-only replay of the ring buffer, the destructor does not finalize the session
struct stream_pipe_consumer : stream_pipe {
    stream_read_status read(size_t & offset,
        const std::function<bool(const char *, size_t)> & sink,
        const std::function<bool()> & should_stop);

    static std::shared_ptr<stream_pipe_consumer> create(stream_session_ptr session);

private:
    explicit stream_pipe_consumer(stream_session_ptr session);
};

stream_pipe::stream_pipe(stream_session_ptr session)
    : session_(std::move(session)) {
}

bool stream_pipe::is_cancelled() const {
    return session_->is_cancelled();
}

// stream_pipe_producer

stream_pipe_producer::stream_pipe_producer(stream_session_ptr session)
    : stream_pipe(std::move(session)) {
}

stream_pipe_producer::~stream_pipe_producer() {
    session_->finalize();
}

bool stream_pipe_producer::write(const char * data, size_t len) {
    return session_->append(data, len);
}

stream_pipe_producer * stream_pipe_producer::create(stream_session_ptr session) {
    return new stream_pipe_producer(std::move(session));
}

// stream_pipe_consumer

stream_pipe_consumer::stream_pipe_consumer(stream_session_ptr session)
    : stream_pipe(std::move(session)) {
}

stream_read_status stream_pipe_consumer::read(size_t & offset,
        const std::function<bool(const char *, size_t)> & sink,
        const std::function<bool()> & should_stop) {
    return session_->read_from(offset, sink, should_stop);
}

std::shared_ptr<stream_pipe_consumer> stream_pipe_consumer::create(stream_session_ptr session) {
    return std::shared_ptr<stream_pipe_consumer>(new stream_pipe_consumer(std::move(session)));
}

// helper, builds the standard error response and assigns it to a brand new http_res
static server_http_res_ptr make_error_response(int status, const std::string & message, error_type type) {
    auto res = std::make_unique<server_http_res>();
    json err = format_error_response(message, type);
    res->status = json_value(err, "code", status);
    res->content_type = "application/json; charset=utf-8";
    res->data = safe_json_to_str({{"error", err}});
    return res;
}

server_http_res_ptr server_stream_replay(const stream_session_ptr & session, size_t from, const server_http_req & req) {
    auto res = std::make_unique<server_http_res>();
    res->status = 200;
    res->content_type = "text/event-stream";
    // the next closure reads from the ring buffer at the requested offset, blocks until
    // bytes arrive or the session finalizes. exit each call after draining the available
    // chunk so set_chunked_content_provider gets a chance to flush to the socket
    auto offset_ptr = std::make_shared<size_t>(from);
    // consumer pipe: read-only, does not finalize the session on destruction
    auto pipe = stream_pipe_consumer::create(session);
    res->next = [pipe, offset_ptr, &req](std::string & output) -> bool {
        bool got_any = false;
        pipe->read(*offset_ptr,
            [&](const char * d, size_t n) {
                output.append(d, n);
                *offset_ptr += n;
                got_any = true;
                return false;
            },
            req.should_stop);
        return got_any;
    };
    return res;
}

stream_session_ptr server_stream_find(const std::string & conversation_id, const std::string & request_id) {
    return g_stream_sessions.find(conversation_id, request_id);
}

void server_stream_drop_steps_before(const std::string & conversation_id, const std::string & request_id) {
    g_stream_sessions.drop_steps_before(conversation_id, request_id);
}

void server_stream_cancel(const std::string & conversation_id) {
    g_stream_sessions.evict_and_cancel(conversation_id);
}

server_http_context::handler_t server_stream_make_get_handler() {
    return [](const server_http_req & req) -> server_http_res_ptr {
        // GET /v1/stream?conv_id=<id>&from=N replays buffered SSE bytes then blocks for live
        // bytes until the session finalizes, streamed as text/event-stream for EventSource
        std::string conv_id = req.get_param("conv_id");
        if (conv_id.empty()) {
            return make_error_response(400, "Missing conversation id in path", ERROR_TYPE_INVALID_REQUEST);
        }
        // fork: request_id names one step of a run, a client that was away may be behind the newest one
        const std::string request_id = req.get_param("request_id");
        auto session = request_id.empty() ? g_stream_sessions.get(conv_id) : g_stream_sessions.find(conv_id, request_id);
        if (!session) {
            return make_error_response(404, "Stream not found or expired", ERROR_TYPE_NOT_FOUND);
        }
        size_t from = 0;
        std::string from_str = req.get_param("from");
        if (!from_str.empty()) {
            try {
                from = static_cast<size_t>(std::stoull(from_str));
            } catch (const std::exception &) {
                return make_error_response(400, "Invalid 'from' offset", ERROR_TYPE_INVALID_REQUEST);
            }
        }
        if (from < session->dropped_prefix()) {
            return make_error_response(400, "Stream offset lost, please restart", ERROR_TYPE_INVALID_REQUEST);
        }
        return server_stream_replay(session, from, req);
    };
}

server_http_context::handler_t server_stream_make_lookup_handler() {
    return [](const server_http_req & req) -> server_http_res_ptr {
        // POST /v1/streams/lookup returns the matching sessions, only for ids the caller already
        // knows. each id matches the exact key and any "<id>::<model>" per model variant
        std::vector<std::string> requested;
        std::string request_id; // fork: only the session of this request
        try {
            json body = json::parse(req.body);
            request_id = json_value(body, "request_id", std::string());
            if (body.contains("conversation_ids") && body["conversation_ids"].is_array()) {
                for (const auto & v : body["conversation_ids"]) {
                    if (v.is_string()) {
                        std::string id = v.get<std::string>();
                        if (!id.empty()) {
                            requested.push_back(std::move(id));
                        }
                    }
                }
            }
        } catch (const std::exception & e) {
            auto res = std::make_unique<server_http_res>();
            res->status = 400;
            res->content_type = "application/json; charset=utf-8";
            res->data = safe_json_to_str({{"error", {{"message", std::string("invalid body: ") + e.what()},
                                                     {"type", "invalid_request_error"}}}});
            return res;
        }

        std::vector<stream_session_ptr> sessions;
        if (!request_id.empty()) {
            for (const auto & rid : requested) {
                if (auto s = g_stream_sessions.find(rid, request_id)) {
                    sessions.push_back(s);
                }
            }
        } else if (!requested.empty()) {
            auto all = g_stream_sessions.list_all();
            for (const auto & rid : requested) {
                const std::string with_sep = rid + "::";
                for (auto & s : all) {
                    if (s->conversation_id == rid ||
                        s->conversation_id.compare(0, with_sep.size(), with_sep) == 0) {
                        sessions.push_back(s);
                    }
                }
            }
        }

        json arr = json::array();
        for (auto & s : sessions) {
            arr.push_back({
                {"conversation_id", s->conversation_id},
                {"request_id",      s->request_id},
                {"is_done",         s->is_done()},
                {"total_bytes",     s->total_size()},
                {"started_at",      s->started_ts},
                {"completed_at",    s->completed_at()},
            });
        }
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->content_type = "application/json; charset=utf-8";
        res->data = safe_json_to_str(arr);
        return res;
    };
}

server_http_context::handler_t server_stream_make_delete_handler() {
    return [](const server_http_req & req) -> server_http_res_ptr {
        // DELETE /v1/stream?conv_id=<id> is the explicit user Stop, cancels the producer and evicts
        // the buffer. idempotent, returns 204 even if the session was already gone
        std::string conv_id = req.get_param("conv_id");
        if (conv_id.empty()) {
            return make_error_response(400, "Missing conversation id in path", ERROR_TYPE_INVALID_REQUEST);
        }
        SRV_TRC("DELETE /v1/stream conv_id=%s -> evict_and_cancel\n", conv_id.c_str());
        g_stream_sessions.evict_and_cancel(conv_id);
        auto res = std::make_unique<server_http_res>();
        res->status = 204;
        res->content_type = "application/json";
        return res;
    };
}

// case-insensitive scan, target is lowercase
static std::string stream_header_value(const std::map<std::string, std::string> & headers, const std::string & target) {
    const size_t target_len = target.size();
    for (const auto & [hk, hv] : headers) {
        if (hk.size() != target_len) continue;
        bool match = true;
        for (size_t i = 0; i < target_len; ++i) {
            char c = hk[i];
            if (c >= 'A' && c <= 'Z') c = char(c + 32);
            if (c != target[i]) { match = false; break; }
        }
        if (match) {
            return hv;
        }
    }
    return std::string();
}

std::string server_stream_conv_id_from_headers(const std::map<std::string, std::string> & headers) {
    return stream_header_value(headers, "x-conversation-id");
}

static stream_pipe_producer * server_stream_create_spipe(const std::map<std::string, std::string> & headers) {
    std::string conversation_id = server_stream_conv_id_from_headers(headers);
    SRV_TRC("conv_id=%s (empty=%d)\n", conversation_id.c_str(), conversation_id.empty() ? 1 : 0);
    if (conversation_id.empty()) {
        return nullptr;
    }
    auto session = g_stream_sessions.create_or_replace(conversation_id, stream_header_value(headers, "x-stream-request-id"));
    return stream_pipe_producer::create(session);
}

//
// server_res_spipe
//

void server_res_spipe::set_req(const server_http_req * req) {
    this->req = req;
    // optionally attach spipe to the response when X-Conversation-Id is present
    spipe.reset(server_stream_create_spipe(req->headers));
}

bool server_res_spipe::conn_alive() {
    GGML_ASSERT(req != nullptr);
    return !req->should_stop();
}

bool server_res_spipe::should_stop() {
    if (spipe) {
        // note: if DELETE /v1/stream is called for this conv, is_cancelled() will be true
        return spipe->is_cancelled();
    } else {
        return !conn_alive();
    }
}

void server_res_spipe::on_complete() {
    if (!spipe || next_finished) {
        return;
    }
    // an empty next_orig means set_next() never ran: the request failed before streaming
    // started, typically a params validation throw. evict the session installed by set_req()
    // so the failed request leaves nothing behind for discovery or replay
    if (!next_orig) {
        g_stream_sessions.evict(server_stream_conv_id_from_headers(req->headers));
        return;
    }
    std::string chunk;
    while (!spipe->is_cancelled()) {
        chunk.clear();
        bool has_next = next_orig(chunk);
        if (!chunk.empty()) {
            spipe->write(chunk.data(), chunk.size());
        }
        if (!has_next) {
            break;
        }
    }
}

void server_res_spipe::set_next(std::function<bool(std::string &)> next_fn) {
    next_orig = std::move(next_fn);
    next = [this](std::string & out) {
        bool has_next = next_orig(out);
        if (spipe) {
            // if spipe is set, tee-style pipe input to both HTTP and spipe
            spipe->write(out.data(), out.size());
        }
        if (!has_next) {
            next_finished = true;
        }
        return has_next;
    };
}
