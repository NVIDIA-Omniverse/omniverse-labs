#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
sample_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if ! command -v python3 >/dev/null; then
    echo 'Python 3.11 or newer is required to bootstrap Linux setup. Install python3 and retry.' >&2
    exit 1
fi
exec python3 "$sample_root/tools/launch_linux.py" "$@"
