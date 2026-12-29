// fork tests: a run goes on while its client is away, see tools/server/server-run.h
// the model and the tools are scripts, so each request that the server builds can be checked

#include "server-run.h"
#include "server-stream.h"

#undef NDEBUG
#include <cassert>
#include <chrono>
#include <cstdio>
#include <future>
#include <thread>
#include <vector>

static const std::string CONV = "conv";

static void sleep_ms(int ms) {
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

template <typename F> static void wait_for(const char * what, F && check, int timeout_ms = 5000) {
    for (int i = 0; i < timeout_ms / 5; i++) {
        if (check()) {
            return;
        }
        sleep_ms(5);
    }
    fprintf(stderr, "timeout: %s\n", what);
    abort();
}

#define CHECK_EQ(a, b) do { \
    const std::string va = (a); \
    const std::string vb = (b); \
    if (va != vb) { fprintf(stderr, "%s:%d:\n  got      %s\n  expected %s\n", __FILE__, __LINE__, va.c_str(), vb.c_str()); abort(); } \
} while (0)

static std::string sse(const json & data) {
    return "data: " + data.dump() + "\n\n";
}

static std::string delta(const json & d) {
    json choice = {{"index", 0}, {"finish_reason", nullptr}};
    choice["delta"] = d;
    json res = json::object();
    res["choices"] = json::array();
    res["choices"].push_back(choice);
    return sse(res);
}

static std::string finish(const std::string & reason, int n_tokens = 100) {
    json res = json::parse(R"({"choices": [{"index": 0, "delta": {}}]})");
    res["choices"][0]["finish_reason"] = reason;
    res["timings"] = json {{"prompt_n", n_tokens - 30}, {"cache_n", 20}, {"predicted_n", 10}};
    return sse(res);
}

static std::string call(int index, const std::string & id, const std::string & name, const std::string & args) {
    json item = {{"index", index}, {"id", id}, {"type", "function"}, {"function", {{"name", name}, {"arguments", args}}}};
    json d = json::object();
    d["tool_calls"] = json::array();
    d["tool_calls"].push_back(item);
    return delta(d);
}

// the scripts and what was asked of them
struct world {
    server_runs runs;

    std::mutex mutex;
    std::vector<std::vector<std::string>> steps; // the chunks of each generation
    std::vector<json> bodies;                    // of each generation
    std::vector<std::string> names;              // X-Client-Name of each generation
    int chunk_ms = 0;

    std::map<std::string, std::string> results; // tool name -> plain text
    std::map<std::string, int> n_calls;         // tool name and arguments -> number of calls
    std::map<std::string, std::string> cwds;
    std::map<std::string, std::string> convs;
    int tool_ms = 0;
    std::atomic<int> n_tools_running { 0 };
    std::atomic<int> n_tools_stopped { 0 };

    server_http_context::handler_t chat;
    server_http_context::handler_t tools;
    server_http_context::handler_t stream_get;
    server_http_context::handler_t stream_delete;

    world() {
        chat = runs.wrap_chat([this](const server_http_req & req) -> server_http_res_ptr {
            auto res = std::make_unique<server_res_spipe>();
            res->set_req(&req);
            res->content_type = "text/event-stream";
            std::vector<std::string> chunks;
            {
                std::lock_guard<std::mutex> lock(mutex);
                assert(bodies.size() < steps.size() && "one generation too many");
                chunks = steps[bodies.size()];
                bodies.push_back(json::parse(req.body));
                names.push_back(req.headers.count("X-Client-Name") ? req.headers.at("X-Client-Name") : "");
            }
            auto * p = res.get();
            res->set_next([this, p, chunks, i = (size_t) 0](std::string & out) mutable {
                if (p->should_stop()) {
                    return false;
                }
                sleep_ms(chunk_ms);
                if (i == chunks.size()) {
                    out = "data: [DONE]\n\n";
                    return false;
                }
                out = chunks[i++];
                return true;
            });
            return res;
        });
        tools = runs.wrap_tools([this](const server_http_req & req) -> server_http_res_ptr {
            const json body = json::parse(req.body);
            const std::string name = body.at("tool").get<std::string>();
            std::string text;
            {
                std::lock_guard<std::mutex> lock(mutex);
                n_calls[name + body.at("params").dump()]++;
                cwds[name] = req.headers.count("x-tool-cwd") ? req.headers.at("x-tool-cwd") : "";
                convs[name] = req.headers.count("X-Conversation-Id") ? req.headers.at("X-Conversation-Id") : "";
                text = results[name];
            }
            n_tools_running++;
            for (int i = 0; i < tool_ms / 5 && !req.should_stop(); i++) {
                sleep_ms(5);
            }
            n_tools_running--;
            if (req.should_stop()) {
                n_tools_stopped++;
            }
            auto res = std::make_unique<server_http_res>();
            if (json_value(body, "stream", false)) {
                res->content_type = "text/event-stream";
                res->next = [text, i = 0](std::string & out) mutable {
                    out = i == 0 ? sse({{"chunk", "", }, {"exec_id", 3}}) : i == 1 ? sse({{"chunk", text}}) : sse({{"done", true}, {"error", "exit 1"}});
                    return ++i < 3;
                };
            } else {
                res->data = json {{"plain_text_response", text}}.dump();
            }
            return res;
        });
        stream_get    = runs.wrap_stream_get(server_stream_make_get_handler());
        stream_delete = runs.wrap_stream_delete(server_stream_make_delete_handler());
    }

    size_t n_generations() {
        std::lock_guard<std::mutex> lock(mutex);
        return bodies.size();
    }

    int calls_of(const std::string & key) {
        std::lock_guard<std::mutex> lock(mutex);
        return n_calls[key];
    }

    ~world() {
        server_stream_cancel(CONV);
    }
};

struct answer {
    int status = 0;
    std::string body;
};

// one HTTP request. The client leaves after n_chunks (-1 = it stays), the server side then ends on its own thread
static answer request(const server_http_context::handler_t & handler, const std::map<std::string, std::string> & headers,
                      const std::string & body, int n_chunks = -1, const std::map<std::string, std::string> & params = {}) {
    auto gone = std::make_shared<std::atomic<bool>>(false);
    auto req  = std::make_shared<server_http_req>(server_http_req { params, headers, "", "", body, {}, [gone]() { return gone->load(); } });

    std::shared_ptr<server_http_res> res = handler(*req);
    answer ans;
    ans.status = res->status;
    if (!res->is_stream()) {
        ans.body = res->data;
        res->on_complete();
        return ans;
    }
    bool has_more = true;
    for (int i = 0; has_more && i != n_chunks; i++) {
        std::string chunk;
        has_more = res->next(chunk);
        ans.body += chunk;
    }
    if (has_more) {
        gone->store(true);
        std::thread([req, res]() { res->on_complete(); }).detach();
    } else {
        res->on_complete();
    }
    return ans;
}

static json make_body(const json & spec, const json & extra = json::object()) {
    json body = json::parse(R"({"stream": true, "temperature": 0.5, "messages": [{"role": "user", "content": "go"}]})");
    for (const auto & [k, v] : extra.items()) {
        body[k] = v;
    }
    body["run"] = json::parse(R"({"auto_tools": ["read_file", "exec_shell_command"], "auto_mcp_tools": ["web_search"], "steps_left": 10, "grace_ms": 40, "vision": true, "keep_reasoning": true})");
    for (const auto & [k, v] : spec.items()) {
        body["run"][k] = v;
    }
    return body;
}

static answer ask_step(world & w, const std::string & id, const json & body, int n_chunks = -1) {
    return request(w.chat, {{"X-Conversation-Id", CONV}, {"X-Stream-Request-Id", id}, {"X-Client-Name", "Phone"}}, body.dump(), n_chunks);
}

static answer ask_tool(world & w, const std::string & run, const std::string & call_id, const std::string & name, bool is_retry, bool is_stream = false) {
    std::map<std::string, std::string> headers = {{"X-Run-Id", run}, {"X-Tool-Call-Id", call_id}};
    if (is_retry) {
        headers["X-Tool-Retry"] = "1";
    }
    return request(w.tools, headers, json {{"tool", name}, {"params", json::object()}, {"stream", is_stream}}.dump());
}

static std::vector<std::string> step_call(const std::string & id, const std::string & name = "web_search", const std::string & args = R"({"q":1})") {
    return { delta({{"reasoning_content", "hm"}}), delta({{"content", "ok"}}), call(0, id, name, args), finish("tool_calls") };
}

static std::vector<std::string> step_text(const std::string & text) {
    return { delta({{"content", text}}), finish("stop") };
}

static const char * MESSAGE_CALL = R"({"role":"assistant","content":"ok","reasoning_content":"hm","tool_calls":[{"id":"c1","type":"function","function":{"name":"web_search","arguments":"{\"q\":1}"}}]})";

static void test_same_step_twice() {
    world w;
    w.steps = { step_text("hello") };
    const json body = make_body({});
    const auto a = ask_step(w, "a.1", body);
    const auto b = ask_step(w, "a.1", body);
    assert(a.status == 200 && b.status == 200);
    CHECK_EQ(b.body, a.body);
    assert(w.n_generations() == 1);
}

static void test_client_away() {
    world w;
    w.steps = { step_call("c1"), step_call("c2", "read_file", R"({"q":2})"), step_text("the end") };
    w.results["web_search"] = "found";
    const json body = make_body({{"cwd", "/work"}});

    ask_step(w, "b.1", body, 1);
    wait_for("the run ends by itself", [&] { return w.n_generations() == 3; });
    assert(w.calls_of(R"(web_search{"q":1})") == 1);
    assert(w.calls_of(R"(read_file{"q":2})") == 1);
    // an MCP tool gets nothing but its arguments
    CHECK_EQ(w.cwds["web_search"], "");
    CHECK_EQ(w.convs["web_search"], "");
    CHECK_EQ(w.cwds["read_file"], "/work");
    CHECK_EQ(w.convs["read_file"], CONV);
    CHECK_EQ(w.names[2], "Phone");

    // the request is the last one and what came of it
    const json & m = w.bodies[1].at("messages");
    assert(m.size() == 3);
    CHECK_EQ(m.at(1).dump(), MESSAGE_CALL);
    CHECK_EQ(m.at(2).dump(), R"({"role":"tool","tool_call_id":"c1","content":"found"})");
    assert(w.bodies[1].at("temperature").get<double>() == 0.5);
    assert(w.bodies[2].at("messages").size() == 5);
    assert(!w.bodies[1].contains("run"));

    // the client comes back and reads everything in order
    wait_for("step 3 is stored", [&] { auto s = server_stream_find(CONV, "b.3"); return s && s->is_done(); });
    const auto step_1 = request(w.stream_get, {}, "", -1, {{"conv_id", CONV}, {"request_id", "b.1"}});
    assert(step_1.status == 200 && step_1.body.find("[DONE]") != std::string::npos);
    const auto tool = ask_tool(w, "b", "c1", "web_search", true);
    CHECK_EQ(json::parse(tool.body).at("plain_text_response").get<std::string>(), "found");
    const auto step_2 = ask_step(w, "b.2", body);
    assert(step_2.body.find("c2") != std::string::npos && step_2.body.find("[DONE]") != std::string::npos);
    ask_tool(w, "b", "c2", "read_file", false);
    const auto step_3 = ask_step(w, "b.3", body);
    assert(step_3.body.find("the end") != std::string::npos);

    assert(w.n_generations() == 3);
    assert(w.calls_of("web_search{}") == 0 && w.calls_of("read_file{}") == 0);
    assert(server_stream_find(CONV, "b.1") == nullptr); // read, so it is gone
}

static void test_client_there() {
    world w;
    w.steps = { step_call("c1"), step_text("the end") };
    const json body = make_body({{"grace_ms", 300}});
    ask_step(w, "c.1", body);
    sleep_ms(150);
    assert(w.calls_of(R"(web_search{"q":1})") == 0); // the server waits for it
    ask_tool(w, "c", "c1", "web_search", false);
    sleep_ms(150);
    assert(w.n_generations() == 1);
    ask_step(w, "c.2", body);
    sleep_ms(400);
    assert(w.n_generations() == 2);
    assert(w.calls_of("web_search{}") == 1);
}

static void test_leaves_during_tool() {
    world w;
    w.steps = { step_call("c1", "ask_me"), step_text("the end") };
    w.results["ask_me"] = "yes";
    w.tool_ms = 150;
    ask_step(w, "d.1", make_body({}));
    sleep_ms(100);
    assert(w.n_tools_running == 0); // it needs the user

    // the user allows it, then the phone locks: the request has no reader any more
    auto gone = std::make_shared<std::atomic<bool>>(false);
    auto asked = std::async(std::launch::async, [&] {
        const server_http_req req { {}, {{"X-Run-Id", "d"}, {"X-Tool-Call-Id", "c1"}}, "", "", R"({"tool":"ask_me","params":{}})", {}, [gone] { return gone->load(); } };
        return w.tools(req)->status;
    });
    wait_for("the tool runs", [&] { return w.n_tools_running == 1; });
    gone->store(true);
    asked.wait();
    wait_for("the run goes on", [&] { return w.n_generations() == 2; });
    assert(w.n_tools_stopped == 0);
    CHECK_EQ(w.bodies[1].at("messages").at(2).at("content").get<std::string>(), "yes");
    ask_tool(w, "d", "c1", "ask_me", true);
    assert(w.calls_of("ask_me{}") == 1);
}

static void test_reads_along() {
    world w;
    w.steps = { step_call("c1"), { delta({{"content", "a"}}), delta({{"content", "b"}}), delta({{"content", "c"}}), delta({{"content", "d"}}), finish("stop") } };
    ask_step(w, "e.1", make_body({}));
    w.chunk_ms = 40;
    wait_for("step 2 runs", [&] { return w.n_generations() == 2; });
    sleep_ms(60);
    const auto step_2 = ask_step(w, "e.2", make_body({}));
    for (const char * s : { R"("a")", R"("b")", R"("c")", R"("d")", "[DONE]" }) {
        assert(step_2.body.find(s) != std::string::npos);
    }
    assert(w.n_generations() == 2);
}

static void test_media() {
    world w;
    w.steps = { step_call("c1"), step_text("a cat") };
    w.results["web_search"] = "two:\ndata:image/png;base64,iVBORw0KGgo=\ndata:audio/wav;base64,UklGRg==\ndone";
    ask_step(w, "f.1", make_body({}));
    wait_for("it does not wait for the client", [&] { return w.n_generations() == 2; });
    CHECK_EQ(w.bodies[1].at("messages").at(2).at("content").dump(),
        R"([{"type":"text","text":"two:\n[Attachment saved: mcp-attachment-c1-1.png]\n[Attachment saved: mcp-attachment-c1-2.wav]\ndone"},)"
        R"({"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}}])");
    const json tool = json::parse(ask_tool(w, "f", "c1", "web_search", true).body);
    assert(tool.at("media_as_is").get<bool>());
}

static void test_shapes() {
    // a prefill, a loop guard note, two calls at once, a shell command and broken arguments
    world w;
    const std::string note = sse(json::parse(R"({"choices": [{"index": 0, "delta": {}}], "loop_guard": {"event": "note", "message": {"role": "system", "content": "stop it"}}})"));
    w.steps = {
        { delta({{"content", " one"}}), note, delta({{"content", "two"}}), call(0, "c1", "exec_shell_command", ""), call(1, "c2", "read_file", "{\"q\""), call(2, "c3", "web_search", "[1]"), finish("tool_calls") },
        step_text("the end"),
    };
    w.results["exec_shell_command"] = "out";
    json extra = json::parse(R"({"continue_final_message": true, "add_generation_prompt": false,
        "messages": [{"role": "user", "content": "go"}, {"role": "assistant", "content": "Well,", "reasoning_content": "so"}]})");
    ask_step(w, "g.1", make_body({}, extra));
    wait_for("step 2", [&] { return w.n_generations() == 2; });

    const json & body = w.bodies[1];
    assert(!body.contains("continue_final_message") && !body.contains("add_generation_prompt"));
    const json & m = body.at("messages");
    assert(m.size() == 7);
    CHECK_EQ(m.at(1).dump(), R"({"role":"assistant","content":"Well, one","reasoning_content":"so"})");
    CHECK_EQ(m.at(2).dump(), R"({"role":"system","content":"stop it"})");
    CHECK_EQ(m.at(3).at("content").get<std::string>(), "two");
    assert(m.at(3).at("tool_calls").size() == 3);
    for (const json & c : m.at(3).at("tool_calls")) {
        CHECK_EQ(c.at("function").at("arguments").get<std::string>(), "{}"); // the server rejects broken ones
    }
    CHECK_EQ(m.at(4).at("content").get<std::string>(), "out\nError: exit 1");
    assert(m.at(5).at("content").get<std::string>().find("not valid JSON") != std::string::npos);
    assert(m.at(6).at("content").get<std::string>().find("not valid JSON") != std::string::npos);
    assert(w.calls_of("read_file{}") == 0 && w.calls_of("web_search{}") == 0);

    const auto shell = ask_tool(w, "g", "c1", "exec_shell_command", true, true);
    assert(shell.body.find("\"exec_id\":3") != std::string::npos && shell.body.find("\"done\":true") != std::string::npos);
}

static void test_limits() {
    {
        world w;
        w.steps = { step_call("c1"), step_call("c2"), step_text("never") };
        ask_step(w, "h.1", make_body({{"steps_left", 1}}));
        wait_for("step 2", [&] { return w.n_generations() == 2; });
        sleep_ms(200);
        assert(w.n_generations() == 2);
    }
    {
        // 100 tokens and 400 characters
        world w;
        w.steps = { step_call("c1"), step_text("never") };
        w.results["web_search"] = std::string(400, 'x');
        ask_step(w, "i.1", make_body({{"compact_at", 200}}));
        sleep_ms(250);
        assert(w.calls_of(R"(web_search{"q":1})") == 1 && w.n_generations() == 1);
    }
    {
        world w;
        w.steps = { step_call("c1"), step_text("fits") };
        w.results["web_search"] = std::string(396, 'x');
        ask_step(w, "j.1", make_body({{"compact_at", 200}}));
        wait_for("step 2", [&] { return w.n_generations() == 2; });
    }
}

static void test_stop() {
    world w;
    w.steps = { step_call("c1"), step_text("never") };
    w.tool_ms = 3000;
    ask_step(w, "k.1", make_body({}));
    wait_for("the tool runs", [&] { return w.n_tools_running == 1; });
    request(w.stream_delete, {}, "", -1, {{"conv_id", CONV}});
    wait_for("the tool is stopped", [&] { return w.n_tools_stopped == 1; }, 1000);
    sleep_ms(100);
    assert(w.n_generations() == 1);
    assert(ask_tool(w, "k", "c1", "web_search", true).status == 404); // never a second time
    assert(w.calls_of("web_search{}") == 0);
}

static void test_new_message() {
    // another request of the conversation ends the run
    world w;
    w.steps = { step_call("c1"), step_text("new") };
    w.tool_ms = 3000;
    ask_step(w, "l.1", make_body({}));
    wait_for("the tool runs", [&] { return w.n_tools_running == 1; });
    ask_step(w, "m.1", make_body({}));
    wait_for("the tool is stopped", [&] { return w.n_tools_stopped == 1; }, 1000);
    assert(w.n_generations() == 2);
}

static void test_step_fails() {
    // the client asks for the step itself, and gets its own answer
    world w;
    w.steps = { step_call("c1"), { delta({{"content", "x"}}), sse({{"error", {{"message", "too long"}}}}) }, step_text("better") };
    ask_step(w, "p.1", make_body({}));
    wait_for("step 2 failed", [&] { auto s = server_stream_find(CONV, "p.2"); return s && s->is_done(); });
    sleep_ms(150);
    assert(w.n_generations() == 2); // not again and again
    ask_tool(w, "p", "c1", "web_search", false);
    const auto step_2 = ask_step(w, "p.2", make_body({}));
    assert(step_2.body.find("better") != std::string::npos && step_2.body.find("too long") == std::string::npos);
    assert(w.n_generations() == 3);
}

static void test_race() {
    // the client and the server come for the same thing at the same time
    for (int i = 0; i < 100; i++) {
        world w;
        w.steps = { step_call("c1"), step_text("the end") };
        const std::string run = "n" + std::to_string(i);
        const json body = make_body({{"grace_ms", i % 4}});
        ask_step(w, run + ".1", body);
        sleep_ms(i % 5);
        assert(ask_tool(w, run, "c1", "web_search", false).status == 200);
        sleep_ms(i % 3);
        const auto step_2 = ask_step(w, run + ".2", body);
        assert(step_2.body.find("the end") != std::string::npos);
        assert(w.n_generations() == 2);
        assert(w.calls_of("web_search{}") + w.calls_of(R"(web_search{"q":1})") == 1);
    }
}

static void test_exit_while_working() {
    // the destructor waits for the threads
    world w;
    w.steps = { step_call("c1"), step_text("never") };
    w.tool_ms = 3000;
    ask_step(w, "o.1", make_body({}));
    wait_for("the tool runs", [&] { return w.n_tools_running == 1; });
    const auto start = std::chrono::steady_clock::now();
    w.runs.stop();
    w.runs.join();
    assert(std::chrono::steady_clock::now() - start < std::chrono::seconds(2));
}

int main() {
#define RUN(test) do { printf("%s\n", #test); fflush(stdout); test(); } while (0)
    RUN(test_same_step_twice);
    RUN(test_client_away);
    RUN(test_client_there);
    RUN(test_leaves_during_tool);
    RUN(test_reads_along);
    RUN(test_media);
    RUN(test_shapes);
    RUN(test_limits);
    RUN(test_stop);
    RUN(test_new_message);
    RUN(test_step_fails);
    RUN(test_race);
    RUN(test_exit_while_working);
    printf("all tests passed\n");
    return 0;
}
