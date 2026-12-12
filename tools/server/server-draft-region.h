#pragma once

// region-aware speculative drafting, see PLAN-region-drafting.md
// the region is what the model is writing now (thinking, answer, a tool call, one argument of one tool); a policy maps
// it to a drafter and a draft depth

#include "common.h"
#include "json.h"

#include <map>
#include <string>
#include <vector>

// tracks the region from the generated text (Qwen4 markers: <think>, <tool_call>, <function=NAME>, <parameter=P>)
struct server_draft_region {
    enum kind_t { CONTENT, THINKING, TOOL_HEAD, TOOL_ARG };

    kind_t      kind = CONTENT;
    std::string fn;  // tool name inside a tool call
    std::string par; // parameter name inside TOOL_ARG

    void reset(bool in_thinking);
    void feed(const std::string & piece);

    // "content", "thinking", "tool_head" or "tool_arg:NAME.P"
    std::string name() const;

  private:
    std::string tail; // text not yet resolved: the start of a marker that the next tokens may complete
};

struct server_draft_rule {
    common_speculative_type type  = COMMON_SPECULATIVE_TYPE_NONE; // NONE = any (the configured order)
    int32_t                 n_max = 0;                            // 0 = the configured --spec-draft-n-max

    bool empty() const { return type == COMMON_SPECULATIVE_TYPE_NONE && n_max == 0; }
};

struct server_draft_policy {
    bool enabled = false;

    server_draft_rule def;
    server_draft_rule content;
    server_draft_rule thinking;
    server_draft_rule tool_head;
    server_draft_rule tool_arg;

    // tool name -> parameter name ("*" = the whole tool) -> rule
    std::map<std::string, std::map<std::string, server_draft_rule>> tools;

    // path to a JSON file, or "default" for the built-in rules; throws on a bad file
    void load(const std::string & path);

    // resolve the drafter names against the loaded speculative types, warns and drops rules for drafters not loaded
    void resolve(const std::vector<common_speculative_type> & loaded);

    // request tool hints (x-llama-draft keys of the request's tools, see server_draft_tool_hints) win over the file
    server_draft_rule lookup(const server_draft_region & region, const common_json & tool_hints) const;

  private:
    std::vector<common_speculative_type> loaded;
};

// parse one rule: {"draft": "mtp" | "ngram" | "dflash2" | a --spec-type name, "n_max": N}
server_draft_rule server_draft_rule_parse(const common_json & j);

// the x-llama-draft keys of an OpenAI tools array: {"NAME": {"*": rule, "P": rule}}, empty if none
common_json server_draft_tool_hints(const common_json & tools);
