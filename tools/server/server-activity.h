#pragma once

// fork: who uses the server now, for GET /activity. See PLAN-busy-indicator.md

#include "server-common.h"

#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

enum server_activity_state {
    SERVER_ACTIVITY_WAITING,   // no slot yet, or the slot waits for another one
    SERVER_ACTIVITY_READING,   // prompt processing
    SERVER_ACTIVITY_WRITING,
    SERVER_ACTIVITY_PAUSED,    // by the client or by a GPU lease
    SERVER_ACTIVITY_LISTENING, // a realtime session that waits for audio
};

// one request that uses the model. The main loop writes the atomics, HTTP threads read them
struct server_activity_entry {
    int64_t     id = 0;
    std::string client;    // name for people
    std::string client_id; // never sent out
    const char * kind = "";
    int64_t     t_start_us = 0;

    std::atomic<int>     state         { SERVER_ACTIVITY_WAITING };
    std::atomic<int32_t> n_prompt      { 0 };
    std::atomic<int32_t> n_prompt_done { 0 };
    std::atomic<int32_t> n_gen         { 0 };
    std::atomic<int32_t> n_gen_max     { -1 }; // -1 = no limit
    std::atomic<int32_t> n_tasks       { -1 }; // tasks left, -1 = not posted yet

    // the slots are done, only the client still reads the reply
    bool is_done() const {
        return n_tasks.load() == 0;
    }
};

using server_activity_entry_ptr = std::shared_ptr<server_activity_entry>;

struct server_activity_lease {
    std::string holder; // empty = no lease
    int64_t     t_grant_us  = 0;
    int64_t     t_expire_us = 0;
};

using server_http_headers = std::map<std::string, std::string>;

// the open requests, oldest first. It has its own mutex and never uses the main loop, so it answers while that is held up
struct server_activity {
    server_activity_entry_ptr open(const server_http_headers & headers, const char * kind);
    void close(const server_activity_entry_ptr & entry);

    void set_lease(server_activity_lease && lease);

    // note: no prompt, reply, client id or conversation id may be in here. A conversation id is enough to read its stream
    json to_json(const server_http_headers & headers, int n_slots);

private:
    std::mutex mutex;
    int64_t    next_id = 1;

    std::vector<server_activity_entry_ptr> entries;

    server_activity_lease lease;

    struct {
        std::string  client; // empty = no request yet
        std::string  client_id;
        const char * kind     = "";
        int64_t      t_end_us = 0;
    } last;
};

// keeps an entry in the list for as long as the response lives
struct server_activity_guard {
    server_activity_guard() = default;
    server_activity_guard(const server_activity_guard &) = delete;
    server_activity_guard & operator=(const server_activity_guard &) = delete;
    ~server_activity_guard();

    server_activity_entry_ptr open(server_activity & activity, const server_http_headers & headers, const char * kind);

private:
    server_activity *         activity = nullptr;
    server_activity_entry_ptr entry;
};

// the X-Client-Name header, or a label made from the User-Agent
std::string server_activity_client_name(const server_http_headers & headers);
