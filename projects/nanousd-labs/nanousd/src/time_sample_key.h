// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <charconv>
#include <string>

namespace nanousd {

// Layer dictionaries use string keys. Preserve distinct sample times even
// when they differ beyond the six decimals printed by std::to_string.
inline std::string TimeSampleKey(double time) {
    char buf[64];
    auto result = std::to_chars(buf, buf + sizeof(buf), time);
    return std::string(buf, result.ptr);
}

} // namespace nanousd
