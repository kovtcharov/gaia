// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "gaia/json_utils.h"

#include <string_view>

namespace gaia::detail {

json parseBoundedJsonView(std::string_view text, size_t maxDepth = kMaxWireJsonDepth);

}  // namespace gaia::detail
