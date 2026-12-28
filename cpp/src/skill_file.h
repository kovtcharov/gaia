// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "gaia/skill.h"

namespace gaia::detail {

// Discovery reads the file once per refresh. On a change, parse those same bytes.
std::string readSkillText(const std::string& skillFile);
Skill parseSkillFileText(const std::string& text, const std::string& skillFile,
                         const std::string& root, bool readOnly, bool checkDirectoryName);

}  // namespace gaia::detail
