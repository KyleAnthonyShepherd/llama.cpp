#pragma once

// fork: the server goes on with a tool loop while its client is away. See PLAN-work-while-locked.md
//
// A run is one tool loop of a client. The client drives it, the server only watches: it knows each step (one chat request)
// and each tool call by an id, and keeps their results. When the client does not come for the next thing in time, the
// server does it. Asking for a thing that is done, or in work, never does it again.

#include "server-common.h"
#include "server-http.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>

struct server_run;
struct server_run_reply;
struct server_run_tool;

using server_run_ptr      = std::shared_ptr<server_run>;
using server_run_tool_ptr = std::shared_ptr<server_run_tool>;

struct server_runs {
    server_runs() = default;
    ~server_runs();

    // each takes the handler of a route, which must not throw, and gives the one to register
    server_http_context::handler_t wrap_chat         (server_http_context::handler_t handler);
    server_http_context::handler_t wrap_tools        (server_http_context::handler_t handler);
    server_http_context::handler_t wrap_stream_get   (server_http_context::handler_t handler);
    server_http_context::handler_t wrap_stream_delete(server_http_context::handler_t handler);

    // ends all runs, does not wait. Can be called more than once
    void stop();

    // waits for the threads of the runs, call it after stop() and before the model and the tools go away
    void join();

private:
    friend struct server_run_step_res;

    server_http_context::handler_t handle_chat;
    server_http_context::handler_t handle_tools;

    std::atomic<bool> stopping { false };

    // guards the fields below. It can be taken while the mutex of a run is held, so not the other way round
    std::mutex mutex;
    std::condition_variable cv;
    std::map<std::string, server_run_ptr> runs; // key: run id
    int n_threads = 0;

    server_run_ptr find(const std::string & run_id);
    server_run_ptr find_or_add(const std::string & run_id, const std::string & conv_id);
    void cancel_conversation(const std::string & conv_id, const std::string & except_run_id);
    void drop_old(); // caller holds mutex

    void spawn(std::function<void()> && work);

    // caller holds the mutex of the run
    void poke(const server_run_ptr & run);
    server_run_tool_ptr start_tool(const server_run_ptr & run, const std::string & call_id, const std::string & body, const std::map<std::string, std::string> & headers);

    void work_ahead(const server_run_ptr & run);
    void finish_step(const server_run_ptr & run, const std::string & request_id, server_run_reply && reply, bool by_client);
};
