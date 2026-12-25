// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <gaia/memory_store.h>
#include <functional>
#include <optional>

namespace gaia {

// One instance per interactive desktop worker, serialized by the worker lock.
// Only a reviewed draft crosses sessions. The model never supplies a target record.
class DesktopLessons {
public:
    using Dispatch = std::function<json(const json&)>;
    using Available = std::function<bool()>;
    static bool requested(const std::string& request, bool hasDraft, MemoryStore& memory);
    static std::string replayName(const std::string& request);
    static json validate(const json& args);
    json handle(const json& args, const std::string& request, long turn,
                MemoryStore& memory, const Available& available, const Dispatch& dispatch);

private:
    struct Draft {
        DesktopWorkflow workflow;
        std::int64_t epoch;
        long edited;
    };
    std::optional<Draft> draft_;
    std::optional<long> attempted_;
};
}  // namespace gaia
