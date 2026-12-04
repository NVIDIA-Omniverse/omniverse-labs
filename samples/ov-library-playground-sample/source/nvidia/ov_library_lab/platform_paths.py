# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Platform-specific executable paths shared by setup, diagnostics, and workers."""
import os
from pathlib import Path


def environment_python(environment):
    return Path(environment)/('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def worker_python(runtime_root, name):
    return environment_python(Path(runtime_root)/(name+'-env'))
