// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "nanousd/types.h"

#include <string_view>

namespace nanousd {

inline Role RoleForTypeName(std::string_view typeName) {
    if (typeName.size() >= 2 && typeName.substr(typeName.size() - 2) == "[]") {
        typeName.remove_suffix(2);
    }
    if (typeName == "color3d" || typeName == "color3f" ||
        typeName == "color3h" || typeName == "color4d" ||
        typeName == "color4f" || typeName == "color4h") {
        return Role::Color;
    }
    if (typeName == "normal3d" || typeName == "normal3f" || typeName == "normal3h") {
        return Role::Normal;
    }
    if (typeName == "point3d" || typeName == "point3f" || typeName == "point3h") {
        return Role::Point;
    }
    if (typeName == "vector3d" || typeName == "vector3f" || typeName == "vector3h") {
        return Role::Vector;
    }
    if (typeName == "frame4d") {
        return Role::Frame;
    }
    if (typeName == "texCoord2d" || typeName == "texCoord2f" || typeName == "texCoord2h" ||
        typeName == "texCoord3d" || typeName == "texCoord3f" || typeName == "texCoord3h") {
        return Role::TexCoord;
    }
    return Role::None;
}

} // namespace nanousd
