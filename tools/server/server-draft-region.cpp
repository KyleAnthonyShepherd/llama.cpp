#include "server-draft-region.h"

#include "log.h"
#include "speculative.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

// a marker is never this long; a longer "<..." run is plain text
static constexpr size_t MARKER_MAX = 256;

void server_draft_region::reset(bool in_thinking) {
    kind = in_thinking ? THINKING : CONTENT;
    fn.clear();
    par.clear();
    tail.clear();
}

std::string server_draft_region::name() const {
    switch (kind) {
        case THINKING:  return "thinking";
        case TOOL_HEAD: return "tool_head";
        case TOOL_ARG:  return "tool_arg:" + fn + "." + par;
        default:        return "content";
    }
}

static bool starts_with(const std::string & s, size_t pos, const char * prefix) {
    return s.compare(pos, strlen(prefix), prefix) == 0;
}

// a named marker "<function=NAME>" / "<parameter=NAME>" at pos: returns the length when complete, 0 when it can
// still complete, -1 when it is not one
static int named_marker(const std::string & s, size_t pos, const char * head, std::string & name) {
    const size_t n_head = strlen(head);
    const size_t n_rest = s.size() - pos;
    if (n_rest < n_head) {
        return s.compare(pos, n_rest, head, n_rest) == 0 ? 0 : -1;
    }
    if (!starts_with(s, pos, head)) {
        return -1;
    }
    for (size_t i = pos + n_head; i < s.size(); i++) {
        if (s[i] == '>') {
            name = s.substr(pos + n_head, i - pos - n_head);
            return (int) (i - pos + 1);
        }
        if (s[i] == '\n' || s[i] == '<' || i - pos > MARKER_MAX) {
            return -1;
        }
    }
    return 0;
}

void server_draft_region::feed(const std::string & piece) {
    static const struct { const char * tag; kind_t kind; bool clear; } plain[] = {
        { "<think>",      THINKING,  true  },
        { "</think>",     CONTENT,   true  },
        { "<tool_call>",  TOOL_HEAD, true  },
        { "</tool_call>", CONTENT,   true  },
        { "</parameter>", TOOL_HEAD, false },
        { "</function>",  TOOL_HEAD, false },
    };

    tail += piece;

    size_t pos = 0;
    while (true) {
        pos = tail.find('<', pos);
        if (pos == std::string::npos) {
            tail.clear();
            return;
        }

        bool partial = false;
        int  len     = -1;

        for (const auto & p : plain) {
            const size_t n_tag  = strlen(p.tag);
            const size_t n_rest = tail.size() - pos;
            if (n_rest < n_tag) {
                partial |= tail.compare(pos, n_rest, p.tag, n_rest) == 0;
                continue;
            }
            if (starts_with(tail, pos, p.tag)) {
                kind = p.kind;
                if (p.clear) {
                    fn.clear();
                    par.clear();
                }
                len = (int) n_tag;
                break;
            }
        }

        if (len < 0) {
            std::string name;
            const int l_fn = named_marker(tail, pos, "<function=", name);
            if (l_fn > 0) {
                kind = TOOL_HEAD;
                fn   = name;
                len  = l_fn;
            } else {
                partial |= l_fn == 0;
                const int l_par = named_marker(tail, pos, "<parameter=", name);
                if (l_par > 0) {
                    kind = TOOL_ARG;
                    par  = name;
                    len  = l_par;
                } else {
                    partial |= l_par == 0;
                }
            }
        }

        if (len > 0) {
            pos += len;
            continue;
        }
        if (partial) {
            // keep the start of a marker for the next token
            tail.erase(0, pos);
            return;
        }
        pos++;
    }
}

static common_speculative_type draft_type_from_name(const std::string & name) {
    if (name == "mtp")     return COMMON_SPECULATIVE_TYPE_DRAFT_MTP;
    if (name == "ngram")   return COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE; // any loaded n-gram drafter, see resolve()
    if (name == "dflash2") return COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;
    if (name == "dflash")  return COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;
    if (name == "any")     return COMMON_SPECULATIVE_TYPE_NONE;
    const auto type = common_speculative_type_from_name(name);
    if (type == COMMON_SPECULATIVE_TYPE_COUNT) {
        throw std::invalid_argument("unknown drafter '" + name + "'");
    }
    return type;
}

server_draft_rule server_draft_rule_parse(const common_json & j) {
    server_draft_rule rule;
    if (!j.is_object()) {
        throw std::invalid_argument("a draft rule must be an object");
    }
    if (j.contains("draft")) {
        rule.type = draft_type_from_name(j.at("draft").get<std::string>());
    }
    if (j.contains("n_max")) {
        rule.n_max = std::max(0, j.at("n_max").get<int32_t>());
    }
    return rule;
}

void server_draft_policy::load(const std::string & path) {
    enabled = true;

    // a file overrides the built-in rules one key at a time
    {
        // PLAN-region-drafting.md step 0, Qwen4-35B-A3B on the 6 GB laptop: prose ties at depths 1-3,
        // tool calls accept ~0.99 and gain ~13% from depth 3 (needs --spec-draft-n-max 3)
        def       = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP, 2 };
        content   = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP, 2 };
        thinking  = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP, 2 };
        tool_head = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP, 3 };
        tool_arg  = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP, 3 };
    }
    if (path == "default") {
        return;
    }

    std::ifstream f(path);
    if (!f) {
        throw std::runtime_error("cannot open --spec-policy file " + path);
    }
    std::stringstream ss;
    ss << f.rdbuf();
    const common_json j = common_json::parse(ss.str());

    const auto rule_of = [&](const char * key, server_draft_rule & out) {
        if (j.contains(key)) {
            out = server_draft_rule_parse(j.at(key));
        }
    };
    rule_of("default",   def);
    rule_of("content",   content);
    rule_of("thinking",  thinking);
    rule_of("tool_head", tool_head);
    rule_of("tool_arg",  tool_arg);

    if (j.contains("tools")) {
        for (const auto & tool : j.at("tools").items()) {
            for (const auto & par : tool.value().items()) {
                tools[tool.key()][par.key()] = server_draft_rule_parse(par.value());
            }
        }
    }
}

static bool is_ngram(common_speculative_type t) {
    return t == COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE || t == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K ||
           t == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V || t == COMMON_SPECULATIVE_TYPE_NGRAM_MOD ||
           t == COMMON_SPECULATIVE_TYPE_NGRAM_CACHE;
}

static bool is_dflash(common_speculative_type t) {
    return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH || t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
           t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK || t == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
}

// the loaded drafter for a rule: the same type, else one of the same family, else any (NONE)
static common_speculative_type map_loaded(common_speculative_type t, const std::vector<common_speculative_type> & loaded) {
    if (t == COMMON_SPECULATIVE_TYPE_NONE || std::find(loaded.begin(), loaded.end(), t) != loaded.end()) {
        return t;
    }
    for (auto l : loaded) {
        if ((is_ngram(t) && is_ngram(l)) || (is_dflash(t) && is_dflash(l))) {
            return l;
        }
    }
    return COMMON_SPECULATIVE_TYPE_NONE;
}

void server_draft_policy::resolve(const std::vector<common_speculative_type> & types) {
    loaded = types;

    const auto fix = [&](server_draft_rule & r, const std::string & where) {
        const auto t = map_loaded(r.type, loaded);
        if (t != r.type) {
            if (t == COMMON_SPECULATIVE_TYPE_NONE) {
                LOG_WRN("--spec-policy: %s names %s, which is not loaded, any drafter is used there\n",
                        where.c_str(), common_speculative_type_to_str(r.type).c_str());
            }
            r.type = t;
        }
    };
    fix(def, "default");
    fix(content, "content");
    fix(thinking, "thinking");
    fix(tool_head, "tool_head");
    fix(tool_arg, "tool_arg");
    for (auto & [tool, pars] : tools) {
        for (auto & [par, rule] : pars) {
            fix(rule, tool + "." + par);
        }
    }
}

server_draft_rule server_draft_policy::lookup(const server_draft_region & region, const common_json & tool_hints) const {
    server_draft_rule rule;

    if (region.kind == server_draft_region::TOOL_ARG || region.kind == server_draft_region::TOOL_HEAD) {
        // the request's own tool definitions first, then the policy file; the parameter, then the whole tool
        const char * par = region.kind == server_draft_region::TOOL_ARG ? region.par.c_str() : nullptr;
        if (!region.fn.empty() && tool_hints.is_object() && tool_hints.contains(region.fn)) {
            const auto & h = tool_hints.at(region.fn);
            if (par && h.contains(par)) {
                rule = server_draft_rule_parse(h.at(par));
            } else if (h.contains("*")) {
                rule = server_draft_rule_parse(h.at("*"));
            }
            rule.type = map_loaded(rule.type, loaded);
        }
        if (rule.empty() && !region.fn.empty()) {
            const auto it = tools.find(region.fn);
            if (it != tools.end()) {
                const auto ip = par ? it->second.find(par) : it->second.end();
                if (ip != it->second.end()) {
                    rule = ip->second;
                } else if (it->second.count("*")) {
                    rule = it->second.at("*");
                }
            }
        }
        if (rule.empty()) {
            rule = region.kind == server_draft_region::TOOL_ARG ? tool_arg : tool_head;
        }
    } else if (region.kind == server_draft_region::THINKING) {
        rule = thinking;
    } else {
        rule = content;
    }

    if (rule.type == COMMON_SPECULATIVE_TYPE_NONE) {
        rule.type = def.type;
    }
    if (rule.n_max == 0) {
        rule.n_max = def.n_max;
    }
    return rule;
}

common_json server_draft_tool_hints(const common_json & tools) {
    common_json hints = common_json::object();
    if (!tools.is_array()) {
        return hints;
    }
    for (size_t i = 0; i < tools.size(); i++) {
        const auto & t = tools.at(i);
        if (!t.is_object() || !t.contains("function")) {
            continue;
        }
        const auto & f = t.at("function");
        if (!f.is_object() || !f.contains("name")) {
            continue;
        }
        const std::string name = f.at("name").get<std::string>();
        common_json h = common_json::object();
        if (f.contains("x-llama-draft")) {
            server_draft_rule_parse(f.at("x-llama-draft")); // reject a bad rule with the request
            h["*"] = f.at("x-llama-draft");
        }
        if (f.contains("parameters") && f.at("parameters").is_object() && f.at("parameters").contains("properties")) {
            for (const auto & p : f.at("parameters").at("properties").items()) {
                if (p.value().is_object() && p.value().contains("x-llama-draft")) {
                    server_draft_rule_parse(p.value().at("x-llama-draft"));
                    h[p.key()] = p.value().at("x-llama-draft");
                }
            }
        }
        if (h.size() > 0) {
            hints[name] = h;
        }
    }
    return hints;
}
