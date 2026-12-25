// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
// How browser_batch reads its steps, for the pane that runs them and the check
// on what they send.

#pragma once

#include <cstddef>
#include <optional>
#include <string>

#include "gaia/types.h"
#include "text_util.h"

namespace gaia {
namespace browser_batch {

/// Steps run per call; later ones are ignored.
constexpr std::size_t kMaxSteps = 20;

struct Step {
    std::string tool;  // "open", "click", "type"...: lower case, without "browser_"
    json args;         // always an object
};

/// `step` as it runs, or nullopt when it names no tool.
inline std::optional<Step> parseStep(const json& step) {
    if (!step.is_object() || !step.contains("tool") || !step["tool"].is_string()) return std::nullopt;
    Step out{detail::lowerAscii(detail::trimAllSpace(step["tool"].get<std::string>())), json::object()};
    if (out.tool.rfind("browser_", 0) == 0) out.tool = out.tool.substr(8);
    if (step.contains("args") && step["args"].is_object()) out.args = step["args"];
    return out;
}

// Check the same normalized steps that batch() will execute, including
// edits expanded from a field map. A later unavailable action must leave
// earlier fields untouched. Hidden but enabled tools remain callable.
inline std::optional<json> unavailableAction(const std::string& name, const json& args,
                                             const ToolInfo::Available& available) {
    if (name == "browser_wait_for_login" && args.contains("url") && args.at("url").is_string() &&
        !args.at("url").get_ref<const std::string&>().empty() && !available("browser_open")) {
        return json{{"status", "error"}, {"executed", false},
                    {"error", "Opening a URL is unavailable. Hand off the current page without a URL."}};
    }
    if (name != "browser_batch" || !args.contains("steps") || !args.at("steps").is_array()) return std::nullopt;
    const auto& steps = args.at("steps");
    for (std::size_t i = 0; i < steps.size() && i < kMaxSteps; ++i) {
        const auto step = parseStep(steps.at(i));
        if (!step || available("browser_" + step->tool)) continue;
        return json{{"status", "error"}, {"executed", false}, {"completed_steps", 0}, {"total_steps", steps.size()},
                    {"stopped_at_step", i + 1}, {"steps", json::array()},
                    {"error", "A browser action in this batch is unavailable. No steps ran. "
                              "Use the current page or explain what is missing."}};
    }
    return std::nullopt;
}

}  // namespace browser_batch
}  // namespace gaia
