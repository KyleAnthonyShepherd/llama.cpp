#include "server-run.h"
#include "server-stream.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <set>
#include <thread>
#include <vector>

using run_clock = std::chrono::steady_clock;

// a client that is there asks for the next thing at once
static constexpr int  RUN_GRACE_MS  = 5000;
static constexpr auto RUN_MAX_ALONE = std::chrono::hours(2);
static constexpr auto RUN_TTL       = std::chrono::hours(12); // as the finished streams, see server-stream.cpp

static constexpr size_t RUNS_MAX_BYTES = 64 * 1024 * 1024; // of the runs nobody works on, the oldest go first

// the one tool that the web UI reads as a stream
static const char * const STREAM_TOOL = "exec_shell_command";

static std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    return s;
}

static std::string get_header(const std::map<std::string, std::string> & headers, const std::string & key) {
    for (const auto & [k, v] : headers) {
        if (to_lower(k) == key) {
            return v;
        }
    }
    return "";
}

static void drop_header(std::map<std::string, std::string> & headers, const std::string & key) {
    for (auto it = headers.begin(); it != headers.end(); ) {
        it = to_lower(it->first) == to_lower(key) ? headers.erase(it) : std::next(it);
    }
}

static void set_header(std::map<std::string, std::string> & headers, const std::string & key, const std::string & value) {
    drop_header(headers, key);
    headers[key] = value;
}

static server_http_res_ptr make_error(int status, const std::string & message, error_type type) {
    auto res = std::make_unique<server_http_res>();
    res->status = status;
    res->data   = safe_json_to_str({{"error", format_error_response(message, type)}});
    return res;
}

//
// reply of one step
//

// the web UI sends a call without arguments, or with broken ones, as {}: the prompt must be the same
static json parse_tool_arguments(const std::string & arguments) {
    if (arguments.find_first_not_of(" \t\r\n") == std::string::npos) {
        return json::object();
    }
    return json::parse_no_throw(arguments);
}

struct server_run_reply {
    // a loop guard note closes a message and opens a new one
    struct part {
        std::string content;
        std::string reasoning;
        std::string note; // the system message after it, empty for the last part
    };
    std::vector<part> parts { 1 };

    struct tool_call {
        std::string id;
        std::string name;
        std::string arguments;
    };
    std::vector<tool_call> tool_calls;

    std::string finish_reason;
    int64_t n_tokens = 0; // context in use after the step
    bool is_done  = false;
    bool is_error = false;

    // takes server-sent events, cut anywhere
    void feed(const std::string & bytes) {
        buffer += bytes;
        size_t start = 0;
        for (size_t end; (end = buffer.find('\n', start)) != std::string::npos; start = end + 1) {
            const std::string line = buffer.substr(start, end - start);
            if (line.rfind("data: ", 0) == 0) {
                on_data(line.substr(6));
            }
        }
        buffer.erase(0, start);
    }

private:
    std::string buffer;

    void on_data(const std::string & data) {
        if (data.rfind("[DONE]", 0) == 0) {
            is_done = true;
            return;
        }
        const json event = json::parse_no_throw(data);
        if (event.is_discarded() || !event.is_object()) {
            return;
        }
        if (event.contains("error")) {
            is_error = true;
            return;
        }
        if (event.contains("timings") && event.at("timings").is_object()) {
            const json & t = event.at("timings");
            n_tokens = json_value(t, "prompt_n", (int64_t) 0) + json_value(t, "cache_n", (int64_t) 0) + json_value(t, "predicted_n", (int64_t) 0);
        }
        if (event.contains("loop_guard") && event.at("loop_guard").is_object()) {
            const json & guard = event.at("loop_guard");
            if (json_value(guard, "event", std::string()) == "note" && guard.contains("message")) {
                parts.back().note = json_value(guard.at("message"), "content", std::string());
                parts.emplace_back();
            }
            return;
        }
        if (!event.contains("choices") || !event.at("choices").is_array() || event.at("choices").empty()) {
            return;
        }
        const json & choice = event.at("choices").at(0);
        const std::string reason = json_value(choice, "finish_reason", std::string());
        if (!reason.empty()) {
            finish_reason = reason;
        }
        if (!choice.contains("delta") || !choice.at("delta").is_object()) {
            return;
        }
        const json & delta = choice.at("delta");
        parts.back().content   += json_value(delta, "content",           std::string());
        parts.back().reasoning += json_value(delta, "reasoning_content", std::string());

        if (delta.contains("tool_calls") && delta.at("tool_calls").is_array()) {
            for (const json & item : delta.at("tool_calls")) {
                const size_t index = json_value(item, "index", tool_calls.empty() ? (size_t) 0 : tool_calls.size() - 1);
                if (index > 1000) {
                    is_error = true;
                    return;
                }
                if (index >= tool_calls.size()) {
                    tool_calls.resize(index + 1);
                }
                auto & call = tool_calls[index];
                const std::string id = json_value(item, "id", std::string());
                if (!id.empty()) {
                    call.id = id;
                }
                if (item.contains("function") && item.at("function").is_object()) {
                    call.name      += json_value(item.at("function"), "name",      std::string());
                    call.arguments += json_value(item.at("function"), "arguments", std::string());
                }
            }
        }
    }
};

//
// tool results
//

// a line that is only a base64 data URI
static bool parse_data_uri(const std::string & line, std::string & uri, std::string & mime, size_t & data_pos) {
    const size_t first = line.find_first_not_of(" \t\r");
    if (first == std::string::npos || line.compare(first, 5, "data:") != 0) {
        return false;
    }
    uri = line.substr(first, line.find_last_not_of(" \t\r") - first + 1);
    const size_t sep = uri.find(";base64,");
    if (sep == std::string::npos || sep == 5) {
        return false;
    }
    mime = to_lower(uri.substr(5, sep - 5));
    if (mime.find(';') != std::string::npos) {
        return false;
    }
    data_pos = sep + 8;
    size_t end = uri.size();
    while (end > data_pos && uri[end - 1] == '=') {
        end--;
    }
    return end > data_pos && std::all_of(uri.begin() + data_pos, uri.begin() + end, [](unsigned char c) {
        return std::isalnum(c) || c == '+' || c == '/';
    });
}

static std::string media_extension(const std::string & mime, bool is_image) {
    static const std::map<std::string, std::string> extensions = {
        { "image/gif",  "gif"  }, { "image/jpeg", "jpg" }, { "image/jpg", "jpg" }, { "image/png", "png" }, { "image/webp", "webp" },
        { "audio/mp3",  "mp3"  }, { "audio/mpeg", "mp3" },
        { "audio/wav",  "wav"  }, { "audio/wave", "wav" }, { "audio/x-wav", "wav" }, { "audio/x-wave", "wav" }, { "audio/x-pn-wav", "wav" }, { "audio/vnd.wave", "wav" },
    };
    const auto it = extensions.find(mime);
    return it != extensions.end() ? it->second : is_image ? "img" : "mp3";
}

// the text of the answer of POST /tools
static std::string tool_text(const std::string & body, int status, bool is_stream) {
    if (is_stream) {
        std::string text;
        size_t start = 0;
        for (size_t end; (end = body.find('\n', start)) != std::string::npos; start = end + 1) {
            if (body.compare(start, 6, "data: ") != 0) {
                continue;
            }
            const json event = json::parse_no_throw(body.substr(start + 6, end - start - 6));
            if (event.is_discarded() || !event.is_object()) {
                continue;
            }
            text += json_value(event, "chunk", std::string());
            const std::string error = json_value(event, "error", std::string());
            if (!error.empty()) {
                text += (text.empty() ? "Error: " : "\nError: ") + error;
            }
        }
        return text;
    }

    const json data = json::parse_no_throw(body);
    if (data.is_discarded() || !data.is_object()) {
        return body;
    }
    if (status != 200) {
        const json & error = data.contains("error") ? data.at("error") : data;
        return "Error: " + (error.is_object() ? json_value(error, "message", body) : error.is_string() ? error.get<std::string>() : body);
    }
    if (data.contains("error")) {
        return data.at("error").is_string() ? data.at("error").get<std::string>() : data.at("error").dump_safe();
    }
    if (data.contains("plain_text_response")) {
        return data.at("plain_text_response").is_string() ? data.at("plain_text_response").get<std::string>() : data.at("plain_text_response").dump_safe();
    }
    return data.dump_safe();
}

// the text and media of a tool result, as the web UI makes them
struct server_run_tool_message {
    json   content; // string, or parts
    size_t n_chars = 0;
};

static server_run_tool_message make_tool_message(const std::string & body, int status, bool is_stream, const std::string & call_id, bool has_vision, bool has_audio) {
    const std::string text = tool_text(body, status, is_stream);

    std::string cleaned;
    json media = json::array();
    std::set<std::string> seen;
    int n_media = 0;

    for (size_t start = 0; start <= text.size(); ) {
        size_t end = text.find('\n', start);
        if (end == std::string::npos) {
            end = text.size();
        }
        std::string line = text.substr(start, end - start);

        std::string uri;
        std::string mime;
        size_t data_pos = 0;
        if (parse_data_uri(line, uri, mime, data_pos)) {
            const bool is_image = mime.rfind("image/", 0) == 0;
            const bool is_audio = mime.rfind("audio/", 0) == 0;
            n_media++;
            if (is_image || is_audio) {
                line = "[Attachment saved: mcp-attachment-" + call_id + "-" + std::to_string(n_media) + "." + media_extension(mime, is_image) + "]";
            }
            if (is_image && has_vision) {
                media.push_back(json {
                    {"type",      "image_url"},
                    {"image_url", {{"url", uri}}},
                });
            } else if (is_audio && has_audio) {
                media.push_back(json {
                    {"type",        "input_audio"},
                    {"input_audio", {{"data", uri.substr(data_pos)}, {"format", media_extension(mime, false)}}},
                });
            }
        }
        cleaned += (start == 0 ? "" : "\n") + line;
        start = end + 1;
    }

    server_run_tool_message res;
    res.n_chars = cleaned.size();
    if (media.empty()) {
        res.content = cleaned;
    } else {
        res.content = json::array();
        res.content.push_back(json {{"type", "text"}, {"text", cleaned}});
        res.content.insert(media);
    }
    return res;
}

//
// run
//

struct server_run_tool {
    std::string body;         // what the handler answered so far
    int         status = 200;
    std::string content_type;
    bool        is_stream  = false;
    bool        is_started = false; // status, content_type and is_stream are known
    bool        is_done    = false;
    bool        is_used    = false; // the server gave the result to the model
};

struct server_run {
    const std::string id;
    const std::string conv_id;

    server_run(std::string id, std::string conv_id) : id(std::move(id)), conv_id(std::move(conv_id)) {}

    std::atomic<bool> cancelled { false };

    std::mutex mutex; // guards the fields below
    std::condition_variable cv;

    run_clock::time_point t_contact = run_clock::now(); // the client was last seen
    bool is_working = false; // work_ahead() runs

    // how the client wants the run to go on, from the last request it sent
    std::map<std::string, std::string> headers;
    std::map<std::string, bool> auto_tools; // run without asking, the server can run them. True for a tool of an MCP server
    std::string cwd;
    int64_t steps_left = 0;
    std::chrono::milliseconds grace { RUN_GRACE_MS };
    int64_t compact_at = -1; // the client compacts at this many tokens, -1 = never
    bool    has_vision = false;
    bool    has_audio  = false;
    bool    keep_reasoning = true;

    json body; // the last request, without the "run" field

    enum step_state { STEP_RUNNING, STEP_DONE };
    std::map<std::string, step_state> steps; // key: request id

    // the last finished step ended with tool calls
    bool             has_pending = false;
    int              step = 0;
    server_run_reply pending;

    std::map<std::string, server_run_tool_ptr> tools; // key: tool call id

    size_t n_bytes_body = 0;

    std::string request_id(int n) const { return id + "." + std::to_string(n); }

    void contact() { t_contact = run_clock::now(); }

    size_t n_bytes() const {
        size_t res = n_bytes_body;
        for (const auto & [_, tool] : tools) {
            res += tool->body.size();
        }
        return res;
    }

    // nothing more to do ahead: the next request comes from the client
    void drop_body() {
        has_pending  = false;
        pending      = {};
        body         = nullptr;
        n_bytes_body = 0;
    }

    // the request of the next step: the last one, its reply and the tool results, as the web UI would send it
    json make_next_body(size_t & n_chars) {
        json next = body;
        json & messages = next.at("messages");

        // a prefill is the start of the reply
        server_run_reply::part prefill;
        if (json_value(next, "continue_final_message", false) && !messages.empty()) {
            const json & last = messages.at(messages.size() - 1);
            prefill.content   = json_value(last, "content",           std::string());
            prefill.reasoning = json_value(last, "reasoning_content", std::string());
            messages.erase(messages.size() - 1);
        }
        next.erase("continue_final_message");
        next.erase("add_generation_prompt");

        for (size_t i = 0; i < pending.parts.size(); i++) {
            const auto & part = pending.parts[i];
            const std::string content   = (i == 0 ? prefill.content   : "") + part.content;
            const std::string reasoning = (i == 0 ? prefill.reasoning : "") + part.reasoning;

            json message = {{"role", "assistant"}};
            const bool is_last = i + 1 == pending.parts.size();
            if (!content.empty() || !is_last) {
                message["content"] = content;
            }
            if (!reasoning.empty() && keep_reasoning) {
                message["reasoning_content"] = reasoning;
            }
            if (is_last) {
                json calls = json::array();
                for (const auto & call : pending.tool_calls) {
                    const json args = parse_tool_arguments(call.arguments);
                    const bool is_empty = !args.is_object() || args.empty();
                    calls.push_back(json {
                        {"id",       call.id},
                        {"type",     "function"},
                        {"function", {{"name", call.name}, {"arguments", is_empty ? "{}" : call.arguments}}},
                    });
                }
                message["tool_calls"] = calls;
            }
            messages.push_back(message);
            if (!is_last) {
                messages.push_back(json {{"role", "system"}, {"content", part.note}});
            }
        }

        n_chars = 0;
        for (const auto & call : pending.tool_calls) {
            const auto & tool = tools.at(call.id);
            auto result = make_tool_message(tool->body, tool->status, tool->is_stream, call.id, has_vision, has_audio);
            n_chars += result.n_chars;
            messages.push_back(json {
                {"role",         "tool"},
                {"tool_call_id", call.id},
                {"content",      result.content},
            });
        }
        return next;
    }
};

//
// a step the client asked for: passes the reply on, and reads along
//

struct server_run_step_res : server_http_res {
    server_runs &       runs;
    server_run_ptr      run;
    std::string         request_id;
    server_http_res_ptr inner;
    server_run_reply    reply;
    bool                has_more = true;

    server_run_step_res(server_runs & runs, server_run_ptr run, std::string request_id, server_http_res_ptr && inner_)
            : runs(runs), run(std::move(run)), request_id(std::move(request_id)), inner(std::move(inner_)) {
        content_type = inner->content_type;
        status       = inner->status;
        headers      = inner->headers;
        next = [this](std::string & out) { return read(out); };
    }

    bool read(std::string & out) {
        has_more = has_more && inner->next(out);
        reply.feed(out);
        return has_more;
    }

    void on_complete() override {
        const bool was_read = !has_more;
        // the client left: the generation goes on, into the stream session
        while (has_more) {
            std::string chunk;
            read(chunk);
        }
        inner->on_complete();
        runs.finish_step(run, request_id, std::move(reply), was_read);
    }
};

//
// server_runs
//

server_runs::~server_runs() {
    stop();
    join();
}

void server_runs::stop() {
    stopping.store(true);
    std::lock_guard<std::mutex> lock(mutex);
    for (auto & [_, run] : runs) {
        run->cancelled.store(true);
        run->cv.notify_all();
    }
}

void server_runs::join() {
    std::unique_lock<std::mutex> lock(mutex);
    cv.wait(lock, [this] { return n_threads == 0; });
}

void server_runs::spawn(std::function<void()> && work) {
    {
        std::lock_guard<std::mutex> lock(mutex);
        n_threads++;
    }
    std::thread([this, work = std::move(work)]() {
        try {
            work();
        } catch (const std::exception & e) {
            SRV_ERR("a run failed: %s\n", e.what());
        }
        std::lock_guard<std::mutex> lock(mutex);
        n_threads--;
        cv.notify_all(); // under the lock: join() may destroy this right after
    }).detach();
}

server_run_ptr server_runs::find(const std::string & run_id) {
    std::lock_guard<std::mutex> lock(mutex);
    const auto it = runs.find(run_id);
    return it == runs.end() || it->second->cancelled ? nullptr : it->second;
}

void server_runs::drop_old() {
    const auto now = run_clock::now();
    std::vector<std::pair<run_clock::time_point, std::string>> idle;
    size_t n_bytes = 0;
    std::map<std::string, size_t> sizes;

    for (auto & [id, run] : runs) {
        std::unique_lock<std::mutex> lock(run->mutex, std::try_to_lock);
        if (!lock.owns_lock()) {
            continue;
        }
        const bool is_busy = run->is_working ||
            std::any_of(run->steps.begin(), run->steps.end(), [](const auto & s) { return s.second == server_run::STEP_RUNNING; }) ||
            std::any_of(run->tools.begin(), run->tools.end(), [](const auto & t) { return !t.second->is_done; });
        if (!is_busy) {
            idle.emplace_back(run->t_contact, id);
            sizes[id] = run->n_bytes();
            n_bytes  += sizes[id];
        }
    }
    std::sort(idle.begin(), idle.end());
    for (const auto & [t_contact, id] : idle) {
        if (now - t_contact > RUN_TTL || n_bytes > RUNS_MAX_BYTES) {
            n_bytes -= sizes[id];
            runs.erase(id);
        }
    }
}

server_run_ptr server_runs::find_or_add(const std::string & run_id, const std::string & conv_id) {
    std::lock_guard<std::mutex> lock(mutex);
    drop_old();
    auto & run = runs[run_id];
    if (!run || run->cancelled || run->conv_id != conv_id) {
        run = std::make_shared<server_run>(run_id, conv_id);
    }
    return run;
}

void server_runs::cancel_conversation(const std::string & conv_id, const std::string & except_run_id) {
    std::lock_guard<std::mutex> lock(mutex);
    for (auto it = runs.begin(); it != runs.end(); ) {
        auto & run = it->second;
        if (run->conv_id == conv_id && run->id != except_run_id) {
            run->cancelled.store(true);
            run->cv.notify_all();
            it = runs.erase(it);
        } else {
            ++it;
        }
    }
}

void server_runs::poke(const server_run_ptr & run) {
    if (!run->is_working && run->has_pending && !run->cancelled && !stopping) {
        run->is_working = true;
        spawn([this, run]() { work_ahead(run); });
    }
}

server_run_tool_ptr server_runs::start_tool(const server_run_ptr & run, const std::string & call_id, const std::string & body, const std::map<std::string, std::string> & headers) {
    auto tool = std::make_shared<server_run_tool>();
    run->tools[call_id] = tool;

    // on its own thread: the tool goes on when the connection that asked for it is gone
    spawn([this, run, tool, body, headers]() {
        const server_http_req req {
            {}, headers, "/tools", "", body, {},
            [this, run]() { return stopping.load() || run->cancelled.load(); },
        };
        server_http_res_ptr res = handle_tools(req);
        {
            std::lock_guard<std::mutex> lock(run->mutex);
            tool->status       = res->status;
            tool->content_type = res->content_type;
            tool->is_stream    = res->is_stream();
            tool->is_started   = true;
        }
        run->cv.notify_all();

        for (bool has_more = res->is_stream(); has_more; ) {
            std::string chunk;
            has_more = res->next(chunk);
            std::lock_guard<std::mutex> lock(run->mutex);
            tool->body += chunk;
            run->cv.notify_all();
        }
        res->on_complete();

        std::lock_guard<std::mutex> lock(run->mutex);
        if (!tool->is_stream) {
            tool->body = std::move(res->data);
        }
        tool->is_done = true;
        run->cv.notify_all();
        poke(run); // a tool the user allowed by hand can end after the client left
    });
    return tool;
}

void server_runs::finish_step(const server_run_ptr & run, const std::string & request_id, server_run_reply && reply, bool by_client) {
    std::string run_id;
    int step = 0;
    server_stream_split_request_id(request_id, run_id, step);

    std::lock_guard<std::mutex> lock(run->mutex);
    if (by_client) {
        run->contact();
    }
    if (run->cancelled || !reply.is_done || reply.is_error) {
        run->steps.erase(request_id);
        run->drop_body();
    } else {
        run->steps[request_id] = server_run::STEP_DONE;
        if (reply.tool_calls.empty() || reply.finish_reason == "length") {
            run->drop_body(); // the end of the run
        } else {
            run->has_pending = true;
            run->step        = step;
            run->pending     = std::move(reply);
        }
    }
    run->cv.notify_all();
    poke(run);
}

void server_runs::work_ahead(const server_run_ptr & run) {
    std::unique_lock<std::mutex> lock(run->mutex);

    const char * why = nullptr; // it stopped
    while (!why) {
        if (stopping || run->cancelled) {
            why = "cancelled";
            break;
        }
        if (!run->has_pending) {
            why = "done";
            break;
        }
        const std::string next_id = run->request_id(run->step + 1);
        if (run->steps.count(next_id)) {
            why = "the client goes on";
            break;
        }
        const auto now = run_clock::now();
        if (now < run->t_contact + run->grace) {
            run->cv.wait_until(lock, std::min<run_clock::time_point>(run->t_contact + run->grace, now + std::chrono::seconds(1)));
            continue;
        }
        if (now > run->t_contact + RUN_MAX_ALONE) {
            why = "the client is away for too long";
            break;
        }
        if (run->steps_left <= 0) {
            why = "no steps left";
            break;
        }

        // the first tool call without a result
        const server_run_reply::tool_call * call = nullptr;
        for (const auto & c : run->pending.tool_calls) {
            const auto it = run->tools.find(c.id);
            if (it == run->tools.end() || !it->second->is_done) {
                call = &c;
                break;
            }
        }
        if (call) {
            if (run->tools.count(call->id)) {
                run->cv.wait_for(lock, std::chrono::seconds(1)); // it runs
                continue;
            }
            if (call->id.empty() || !run->auto_tools.count(call->name)) {
                why = "a tool needs the client";
                break;
            }
            const bool is_mcp = run->auto_tools.at(call->name);
            json args = parse_tool_arguments(call->arguments);
            if (!args.is_object()) {
                auto tool = std::make_shared<server_run_tool>();
                tool->body         = safe_json_to_str({{"error", "Error: the arguments of this tool call were cut off or are not valid JSON, so the tool did not run. Send the call again with complete arguments."}});
                tool->content_type = "application/json; charset=utf-8";
                tool->is_started   = true;
                tool->is_done      = true;
                run->tools[call->id] = tool;
                continue;
            }
            SRV_INF("run %s: the client is away, running tool %s\n", run->id.c_str(), call->name.c_str());
            auto headers = run->headers;
            if (is_mcp) {
                drop_header(headers, "x-conversation-id"); // it would become an argument that the tool does not know
            } else if (!run->cwd.empty()) {
                set_header(headers, "x-tool-cwd", run->cwd);
            }
            start_tool(run, call->id, safe_json_to_str({
                {"tool",   call->name},
                {"params", args},
                {"stream", call->name == STREAM_TOOL},
            }), headers);
            continue;
        }

        size_t n_chars = 0;
        json next = run->make_next_body(n_chars);
        if (run->compact_at >= 0 && run->pending.n_tokens + (int64_t) (n_chars + 3) / 4 >= run->compact_at) {
            why = "the context is full, the client compacts it";
            break;
        }

        SRV_INF("run %s: the client is away, starting step %d\n", run->id.c_str(), run->step + 1);
        for (const auto & c : run->pending.tool_calls) {
            run->tools.at(c.id)->is_used = true;
        }
        run->steps[next_id] = server_run::STEP_RUNNING;
        run->steps_left--;

        auto headers = run->headers;
        set_header(headers, "X-Stream-Request-Id", next_id);
        const server_http_req req {
            {}, headers, "/v1/chat/completions", "", safe_json_to_str(next), {},
            [this, run]() { return stopping.load() || run->cancelled.load(); },
        };
        lock.unlock();

        server_run_reply reply;
        bool is_ok = false;
        {
            server_http_res_ptr res = handle_chat(req);
            is_ok = res->is_stream() && res->status == 200;
            for (bool has_more = is_ok; has_more; ) {
                std::string chunk;
                has_more = res->next(chunk);
                reply.feed(chunk);
            }
            res->on_complete();
        }

        lock.lock();
        if (run->cancelled || !is_ok || !reply.is_done || reply.is_error) {
            // the client asks for this step itself and sees the error
            run->steps.erase(next_id);
            why = "a step failed";
            break;
        }
        run->steps[next_id] = server_run::STEP_DONE;
        run->step++;
        if (reply.tool_calls.empty() || reply.finish_reason == "length") {
            run->drop_body();
        } else {
            run->n_bytes_body = req.body.size();
            run->body         = std::move(next);
            run->pending      = std::move(reply);
        }
        run->cv.notify_all();
    }

    SRV_TRC("run %s: stop working ahead at step %d: %s\n", run->id.c_str(), run->step, why);
    run->is_working = false;
}

//
// routes
//

server_http_context::handler_t server_runs::wrap_chat(server_http_context::handler_t handler) {
    handle_chat = std::move(handler);

    return [this](const server_http_req & req) -> server_http_res_ptr {
        const std::string conv_id    = server_stream_conv_id_from_headers(req.headers);
        const std::string request_id = get_header(req.headers, "x-stream-request-id");

        std::string run_id;
        int step = 0;
        const bool has_step = server_stream_split_request_id(request_id, run_id, step);

        json body = conv_id.empty() || !has_step ? json() : json::parse_no_throw(req.body);
        if (!body.is_object() || !body.contains("run") || !body.at("run").is_object() || !body.contains("messages") || !body.at("messages").is_array()) {
            if (!conv_id.empty()) {
                cancel_conversation(conv_id, "");
            }
            return handle_chat(req);
        }

        cancel_conversation(conv_id, run_id);
        auto run = find_or_add(run_id, conv_id);

        const json spec = body.at("run");
        body.erase("run");

        while (true) {
            {
                std::lock_guard<std::mutex> lock(run->mutex);
                run->contact();
                run->headers        = req.headers;
                run->cwd            = json_value(spec, "cwd",            std::string());
                run->steps_left     = json_value(spec, "steps_left",     (int64_t) 0);
                run->grace          = std::chrono::milliseconds(std::max(0, json_value(spec, "grace_ms", RUN_GRACE_MS)));
                run->compact_at     = json_value(spec, "compact_at",     (int64_t) -1);
                run->has_vision     = json_value(spec, "vision",         false);
                run->has_audio      = json_value(spec, "audio",          false);
                run->keep_reasoning = json_value(spec, "keep_reasoning", true);
                run->auto_tools.clear();
                for (const char * key : { "auto_tools", "auto_mcp_tools" }) {
                    if (spec.contains(key) && spec.at(key).is_array()) {
                        for (const json & name : spec.at(key)) {
                            if (name.is_string()) {
                                run->auto_tools[name.get<std::string>()] = std::string(key) == "auto_mcp_tools";
                            }
                        }
                    }
                }
                run->cv.notify_all();
                if (!run->steps.count(request_id)) {
                    run->steps[request_id] = server_run::STEP_RUNNING;
                    run->has_pending       = false;
                    run->pending           = {};
                    run->n_bytes_body      = req.body.size();
                    run->body              = std::move(body);
                    break;
                }
            }
            // the server was here first, read along. An error leaves nothing to read: then this request does the step
            auto session = server_stream_find(conv_id, request_id);
            if (session && session->total_size() > 0) {
                server_stream_drop_steps_before(conv_id, request_id);
                auto res = server_stream_replay(session, 0, req);
                res->next = [run, read = std::move(res->next)](std::string & out) {
                    const bool has_more = read(out);
                    std::lock_guard<std::mutex> lock(run->mutex);
                    run->contact();
                    return has_more;
                };
                return res;
            }
            if (req.should_stop() || run->cancelled || stopping) {
                return make_error(503, "the run was stopped", ERROR_TYPE_UNAVAILABLE);
            }
            if (!session) {
                std::lock_guard<std::mutex> lock(run->mutex);
                const auto it = run->steps.find(request_id);
                if (it != run->steps.end() && it->second == server_run::STEP_DONE) {
                    run->steps.erase(it); // its stream is gone
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }

        server_stream_drop_steps_before(conv_id, request_id);

        server_http_res_ptr res = handle_chat(req);
        if (!res->is_stream() || res->status != 200) {
            std::lock_guard<std::mutex> lock(run->mutex);
            run->steps.erase(request_id);
            run->drop_body();
            return res;
        }
        return std::make_unique<server_run_step_res>(*this, run, request_id, std::move(res));
    };
}

server_http_context::handler_t server_runs::wrap_tools(server_http_context::handler_t handler) {
    handle_tools = std::move(handler);

    return [this](const server_http_req & req) -> server_http_res_ptr {
        const std::string run_id  = get_header(req.headers, "x-run-id");
        const std::string call_id = get_header(req.headers, "x-tool-call-id");
        if (run_id.empty() || call_id.empty()) {
            return handle_tools(req);
        }
        // the client asked before and does not know what came of it
        const bool is_retry = !get_header(req.headers, "x-tool-retry").empty();

        auto run = find(run_id);
        if (!run) {
            return is_retry ? make_error(404, "unknown run", ERROR_TYPE_NOT_FOUND) : handle_tools(req);
        }

        std::unique_lock<std::mutex> lock(run->mutex);
        run->contact();
        server_run_tool_ptr tool;
        const auto it = run->tools.find(call_id);
        if (it != run->tools.end()) {
            tool = it->second;
        } else if (is_retry) {
            return make_error(404, "unknown tool call", ERROR_TYPE_NOT_FOUND);
        } else {
            tool = start_tool(run, call_id, req.body, req.headers);
        }

        const auto is_over = [&]() { return req.should_stop() || run->cancelled || stopping; };
        while (!tool->is_started || (!tool->is_stream && !tool->is_done)) {
            if (is_over()) {
                return make_error(503, "the run was stopped", ERROR_TYPE_UNAVAILABLE);
            }
            run->cv.wait_for(lock, std::chrono::milliseconds(200));
        }
        run->contact();

        auto res = std::make_unique<server_http_res>();
        res->status       = tool->status;
        res->content_type = tool->content_type;
        if (!tool->is_stream) {
            res->data = tool->body;
            if (tool->is_used && tool->status == 200) {
                // the model saw the media as they are, so the client must not shrink them later
                json data = json::parse_no_throw(tool->body);
                if (data.is_object() && data.contains("plain_text_response")) {
                    data["media_as_is"] = true;
                    res->data = safe_json_to_str(data);
                }
            }
            return res;
        }
        res->next = [this, run, tool, &req, offset = (size_t) 0](std::string & out) mutable {
            std::unique_lock<std::mutex> lock(run->mutex);
            while (offset == tool->body.size() && !tool->is_done && !req.should_stop() && !run->cancelled && !stopping) {
                run->cv.wait_for(lock, std::chrono::milliseconds(200));
            }
            run->contact();
            out.append(tool->body, offset, std::string::npos);
            offset = tool->body.size();
            return !tool->is_done && !req.should_stop() && !run->cancelled && !stopping;
        };
        return res;
    };
}

server_http_context::handler_t server_runs::wrap_stream_get(server_http_context::handler_t handler) {
    return [this, handler = std::move(handler)](const server_http_req & req) -> server_http_res_ptr {
        auto res = handler(req);

        std::string run_id;
        int step = 0;
        auto run = server_stream_split_request_id(req.get_param("request_id"), run_id, step) ? find(run_id) : nullptr;
        if (run && res->is_stream()) {
            res->next = [run, read = std::move(res->next)](std::string & out) {
                const bool has_more = read(out);
                std::lock_guard<std::mutex> lock(run->mutex);
                run->contact();
                return has_more;
            };
        }
        return res;
    };
}

server_http_context::handler_t server_runs::wrap_stream_delete(server_http_context::handler_t handler) {
    return [this, handler = std::move(handler)](const server_http_req & req) -> server_http_res_ptr {
        const std::string conv_id = req.get_param("conv_id");
        if (!conv_id.empty()) {
            cancel_conversation(conv_id, "");
        }
        return handler(req);
    };
}
