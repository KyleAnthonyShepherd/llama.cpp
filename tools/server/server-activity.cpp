#include "server-activity.h"

#include "ggml.h"

#include <algorithm>
#include <cctype>

static constexpr size_t MAX_NAME_CHARS = 64;
static constexpr size_t MAX_ID_BYTES   = 128;

static std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    return s;
}

// key is lowercase
static std::string get_header(const server_http_headers & headers, const std::string & key) {
    for (const auto & [k, v] : headers) {
        if (k.size() == key.size() && to_lower(k) == key) {
            return v;
        }
    }
    return "";
}

static int hex_value(char c) {
    if (c >= '0' && c <= '9') { return c - '0'; }
    if (c >= 'a' && c <= 'f') { return c - 'a' + 10; }
    if (c >= 'A' && c <= 'F') { return c - 'A' + 10; }
    return -1;
}

// percent-decoded, without control characters, cut to MAX_NAME_CHARS code points
static std::string clean_name(const std::string & in) {
    std::string out;
    size_t n_chars = 0;
    for (size_t i = 0; i < in.size(); i++) {
        unsigned char c = in[i];
        if (c == '%' && i + 2 < in.size() && hex_value(in[i + 1]) >= 0 && hex_value(in[i + 2]) >= 0) {
            c = (unsigned char) (hex_value(in[i + 1]) * 16 + hex_value(in[i + 2]));
            i += 2;
        }
        if (c < 0x20 || c == 0x7f || (c == ' ' && out.empty())) {
            continue;
        }
        const bool is_continuation = (c & 0xc0) == 0x80;
        if (!is_continuation && ++n_chars > MAX_NAME_CHARS) {
            break;
        }
        out += (char) c;
    }
    while (!out.empty() && out.back() == ' ') {
        out.pop_back();
    }
    return out;
}

static std::string name_from_user_agent(const std::string & user_agent) {
    const std::string ua = to_lower(user_agent);
    const auto has = [&ua](const char * s) { return ua.find(s) != std::string::npos; };

    if (ua.rfind("mozilla/", 0) == 0) {
        // Android before Linux, its user agent has both
        static const std::pair<const char *, const char *> devices[] = {
            { "iphone",     "iPhone browser"     },
            { "ipad",       "iPad browser"       },
            { "android",    "Android browser"    },
            { "windows",    "Windows browser"    },
            { "macintosh",  "Mac browser"        },
            { "cros",       "Chromebook browser" },
            { "linux",      "Linux browser"      },
        };
        for (const auto & [key, name] : devices) {
            if (has(key)) {
                return name;
            }
        }
        return "Browser";
    }
    if (has("python")) {
        return "Python program";
    }
    // "curl/8.5.0" -> "curl"
    const std::string name = clean_name(user_agent.substr(0, user_agent.find_first_of("/ ")));
    return name.empty() ? "Unknown program" : name;
}

std::string server_activity_client_name(const server_http_headers & headers) {
    const std::string name = clean_name(get_header(headers, "x-client-name"));
    return name.empty() ? name_from_user_agent(get_header(headers, "user-agent")) : name;
}

static std::string get_client_id(const server_http_headers & headers) {
    return get_header(headers, "x-client-id").substr(0, MAX_ID_BYTES);
}

static const char * state_name(int state) {
    switch (state) {
        case SERVER_ACTIVITY_READING:   return "reading";
        case SERVER_ACTIVITY_WRITING:   return "writing";
        case SERVER_ACTIVITY_PAUSED:    return "paused";
        case SERVER_ACTIVITY_LISTENING: return "listening";
        default:                        return "waiting";
    }
}

//
// server_activity
//

server_activity_entry_ptr server_activity::open(const server_http_headers & headers, const char * kind) {
    auto entry = std::make_shared<server_activity_entry>();
    entry->client     = server_activity_client_name(headers);
    entry->client_id  = get_client_id(headers);
    entry->kind       = kind;
    entry->t_start_us = ggml_time_us();

    std::lock_guard<std::mutex> lock(mutex);
    entry->id = next_id++;
    entries.push_back(entry);
    return entry;
}

void server_activity::close(const server_activity_entry_ptr & entry) {
    std::lock_guard<std::mutex> lock(mutex);
    entries.erase(std::remove(entries.begin(), entries.end(), entry), entries.end());

    // a request refused before it was posted did not use the model
    if (entry->n_tasks.load() >= 0) {
        last.client    = entry->client;
        last.client_id = entry->client_id;
        last.kind      = entry->kind;
        last.t_end_us  = ggml_time_us();
    }
}

void server_activity::set_lease(server_activity_lease && new_lease) {
    std::lock_guard<std::mutex> lock(mutex);
    lease = std::move(new_lease);
}

json server_activity::to_json(const server_http_headers & headers, int n_slots) {
    const std::string client_id = get_client_id(headers);
    const auto is_mine = [&client_id](const std::string & id) { return !client_id.empty() && client_id == id; };

    std::lock_guard<std::mutex> lock(mutex);

    const int64_t now = ggml_time_us();
    const auto ms_since = [now](int64_t t_us) { return std::max<int64_t>(0, (now - t_us) / 1000); };

    json requests = json::array();
    for (const auto & entry : entries) {
        if (entry->is_done()) {
            continue;
        }
        const int     state     = entry->state.load();
        const int32_t n_gen_max = entry->n_gen_max.load();

        json item = {
            {"id",        entry->id},
            {"client",    entry->client},
            {"mine",      is_mine(entry->client_id)},
            {"kind",      entry->kind},
            {"state",     state_name(state)},
            {"age_ms",    ms_since(entry->t_start_us)},
            {"prompt",    {{"done", entry->n_prompt_done.load()}, {"total", entry->n_prompt.load()}}},
            {"generated", entry->n_gen.load()},
            {"max",       n_gen_max < 0 ? json(nullptr) : json(n_gen_max)},
        };
        if (state == SERVER_ACTIVITY_WAITING) {
            item["ahead"] = requests.size();
        }
        requests.push_back(std::move(item));
    }

    json lease_data = nullptr;
    if (!lease.holder.empty() && now < lease.t_expire_us) {
        lease_data = {
            {"holder",        lease.holder},
            {"held_ms",       ms_since(lease.t_grant_us)},
            {"expires_in_ms", (lease.t_expire_us - now) / 1000},
        };
    }

    json last_data = nullptr;
    if (!last.client.empty()) {
        last_data = {
            {"client",       last.client},
            {"mine",         is_mine(last.client_id)},
            {"kind",         last.kind},
            {"ended_ms_ago", ms_since(last.t_end_us)},
        };
    }

    const bool busy = !requests.empty() || !lease_data.is_null();
    return {
        {"busy",     busy},
        {"slots",    n_slots},
        {"requests", std::move(requests)},
        {"lease",    std::move(lease_data)},
        {"last",     std::move(last_data)},
    };
}

//
// server_activity_guard
//

server_activity_guard::~server_activity_guard() {
    if (entry) {
        activity->close(entry);
    }
}

server_activity_entry_ptr server_activity_guard::open(server_activity & new_activity, const server_http_headers & headers, const char * kind) {
    GGML_ASSERT(!entry);
    activity = &new_activity;
    entry    = activity->open(headers, kind);
    return entry;
}
