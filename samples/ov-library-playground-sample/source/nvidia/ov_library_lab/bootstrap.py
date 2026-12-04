# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Locate native dependencies supplied by the installed libraries, without Kit."""
import importlib.util
import os
from pathlib import Path
import sys

_dll_directories=[]
_native_libraries=[]

LINUX_GRAPHICS_DEFAULTS = {
    '__NV_PRIME_RENDER_OFFLOAD': '1',
    '__GLX_VENDOR_LIBRARY_NAME': 'nvidia',
    '__VK_LAYER_NV_optimus': 'NVIDIA_only',
}


def configure_graphics(environment=None):
    """Prefer NVIDIA before any graphics library loads; preserve explicit overrides."""
    if sys.platform != 'linux':
        return
    env = os.environ if environment is None else environment
    # The desktop may run on Intel while RTX uses NVIDIA. The UI's GL context
    # must also use NVIDIA for CUDA image transfer. These are per-process
    # driver settings, not changes to the desktop or system driver.
    # https://download.nvidia.com/XFree86/Linux-x86_64/550.76/README/primerenderoffload.html
    for key, value in LINUX_GRAPHICS_DEFAULTS.items():
        env.setdefault(key, value)


def configure():
    configure_graphics()
    os.environ.setdefault('OVRTX_SKIP_USD_CHECK','1')
    # In the pinned ovui build Vulkan renders offscreen; it has no desktop
    # swapchain. OpenGL presents desktop windows and also supports CUDA upload.
    # Keep Vulkan for headless recording and respect diagnostic overrides.
    headless = os.environ.get('OMNIUI_HEADLESS','').lower() in ('1','true','yes','on')
    os.environ.setdefault('OMNIUI_BACKEND', 'vulkan' if headless else 'opengl')
    if sys.platform == 'linux' and not _native_libraries:
        # ovui links to CUDA by SONAME. Resolve the runtime from the pinned
        # ovstream wheel before importing ovui, without a global search path
        # or a separate system CUDA toolkit.
        import ctypes
        spec = importlib.util.find_spec('ovstream')
        if spec is None:
            raise RuntimeError('Run the application launcher to install the required libraries.')
        cuda = Path(spec.origin).parent/'libcudart.so.12'
        _native_libraries.append(ctypes.CDLL(str(cuda), mode=ctypes.RTLD_GLOBAL))
    if os.name=='nt' and not _dll_directories:
        # ovui's Windows wheel needs cudart64_12.dll. The pinned ovstream wheel
        # already supplies that runtime; no system-wide CUDA toolkit is needed.
        spec=importlib.util.find_spec('ovstream')
        if spec is None:
            raise RuntimeError('Run tools/setup_libraries.ps1 to install the required libraries.')
        folder=Path(spec.origin).parent
        _dll_directories.append(os.add_dll_directory(str(folder)))
        # NVRTC uses a legacy LoadLibrary lookup for its builtins. Python's
        # add_dll_directory alone does not satisfy it on Windows. Preload the
        # matching library shipped alongside OVRTX's compiler, by absolute path;
        # never search a system CUDA toolkit or alter the user's global PATH.
        rtx=importlib.util.find_spec('ovrtx')
        if rtx is not None:
            import ctypes
            compiler_dir=Path(rtx.origin).parent/'bin/plugins/rtx'
            _dll_directories.append(os.add_dll_directory(str(compiler_dir)))
            for builtins in compiler_dir.glob('nvrtc-builtins64_*.dll'):
                _native_libraries.append(ctypes.WinDLL(str(builtins)))
