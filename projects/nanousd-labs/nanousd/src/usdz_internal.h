// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "nanousd/asset_resolver.h"

#include <cstddef>
#include <string>

namespace nanousd {
class Layer;
class Stage;
namespace detail {

constexpr size_t kMaxPackageDepth = 32;
std::string PackageLayerPath(std::string path);
std::string ResolvePackageEntry(const std::string& packagePath,
                                const std::string& anchorEntry,
                                const std::string& assetPath,
                                bool anchored);

void RemapLayerAssets(Layer& layer, const AssetResolver& rewrite);
bool WriteStagePackage(const Stage& stage, const std::string& path);

} // namespace detail
} // namespace nanousd
