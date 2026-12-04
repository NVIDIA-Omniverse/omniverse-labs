# Linux setup

The Linux launcher uses the same application, campus, eight library experiences,
and SDK versions as the Windows launcher. Setup installs private CPython 3.12.14
and three isolated dependency environments; it does not change system Python,
PATH, or the NVIDIA driver. A system CUDA toolkit is not required.

## Prerequisites

- Ubuntu 24.04 x86_64 with system Python 3.11 or newer and Bash.
- An NVIDIA RTX-capable GPU, NVIDIA graphics driver, and an X11 graphical
  desktop with OpenGL and Vulkan support. A compute-only GPU cannot render the lab.
- 24 GB or more GPU memory recommended for the campus and robot sensors.
- 20 GB free disk space and access to the download hosts in the main README.

Run the app from your desktop's terminal. An SSH shell alone does not supply a
display; use a GPU-backed remote desktop, such as an existing Amazon DCV session,
when the machine is remote. The app does not configure remote desktop access.
Wayland-only sessions, ARM64, containers, and WSL are not supported by this sample.

## Launch

From `samples/ov-library-playground-sample/`:

```bash
bash scripts/launch_ov_library_lab.sh
```

The terminal shows download and verification progress. The window opens after
setup and prepares shaders and sensors before entering the campus. First launch
takes longer than subsequent launches; leave the terminal open while it runs.

```bash
# Install from SSH without opening a window.
bash scripts/launch_ov_library_lab.sh --setup-only

# Recheck dependencies and all downloaded asset checksums.
bash scripts/launch_ov_library_lab.sh --repair

# Use a separate writable runtime and begin at lower rendering cost.
bash scripts/launch_ov_library_lab.sh --runtime-root "$HOME/playground-runtime" --quality Performance
```

Other quality values are `Balanced` and `Studio`. Without `--quality`, the app
uses your saved choice. Runtime environments cannot be shared between Linux and
Windows. Keep the runtime folder between source updates to preserve saved data.

For a visual comparison with the Windows app, select the same quality on both
machines. Studio uses higher resolution and more light bounces; Performance
trades these for speed and can make indirectly lit interiors substantially
darker. Change quality from the settings cog without restarting.

For setup or launch failures, retain the terminal output and the runtime's `logs/`
and `diagnostics/` folders. Do not run setup as root or install SDKs into system
Python. The installer reuses verified downloads when retried.

## NVIDIA graphics selection

The launcher requests NVIDIA PRIME render offload for this application so the
UI and RTX renderer use NVIDIA graphics even when Intel drives the desktop.
The same defaults apply when running `tools/run_lab.py` or the native checks
directly. No system driver, desktop configuration, or global environment is
changed. Direct GPU-to-UI image transfer stays enabled.

The process defaults are `__NV_PRIME_RENDER_OFFLOAD=1`,
`__GLX_VENDOR_LIBRARY_NAME=nvidia`, and `__VK_LAYER_NV_optimus=NVIDIA_only`, as
described in [NVIDIA's PRIME guide](https://download.nvidia.com/XFree86/Linux-x86_64/550.76/README/primerenderoffload.html).
Explicit environment overrides, including a specific NVIDIA provider, are
preserved. The preflight report records these requested settings; they do not
by themselves establish which GPU created the graphics context.

If the viewport freezes on a mixed Intel/NVIDIA system, use the current launcher
and check the desktop's NVIDIA graphics context. If `glxinfo` is installed, run:

```bash
env __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia __VK_LAYER_NV_optimus=NVIDIA_only glxinfo -B
```

The output should report an NVIDIA OpenGL vendor and renderer. Retain it and the runtime's
`diagnostics/preflight.json` if the issue persists. The installed driver must
provide a working NVIDIA graphics context in the desktop session.

## Validation

Native validation used Ubuntu 24.04.4, an NVIDIA L40 with 48 GB VRAM, driver
595.58.03, 16 CPU cores, 64 GB system RAM, and an X11 desktop accessed through
Amazon DCV. It covers the current
R48 campus and all eight library experiences, including real LiDAR returns,
both fisheye cameras, Newton motion, and Package publish/install/repair controls.
This qualifies that configuration; it does not establish coverage for every
Linux distribution or GPU. Startup and viewport updates have also been confirmed
on an Intel/RTX PRO 6000 workstation using the normal launcher with automatic
PRIME selection; full room-by-room validation is limited to the L40 configuration.

On a completely fresh shader cache, preparation took about 14 minutes on this
machine. Subsequent launches reused the cache and reached the campus in about
a minute. Keep the shader caches and runtime between launches.

The live desktop test used direct GPU-to-UI image transfer. It measured about
19 fps in the atrium and 14 fps in the sensor room at Performance quality, and
15/13 fps respectively at Balanced. A before/after screenshot check confirmed
that camera movement changed the displayed viewport; these are interactive
measurements, not video playback rates.

The following checks use the actual renderer and libraries. Run one GPU check
at a time, from the same desktop session used to launch the app:

```bash
bash scripts/launch_ov_library_lab.sh --verify --quality Performance
.ov_library_lab_runtime/libraries-env/bin/python tools/check_experience.py --runtime-root .ov_library_lab_runtime --output .ov_library_lab_runtime/diagnostics/flows.json
.ov_library_lab_runtime/libraries-env/bin/python tools/check_extended_rooms.py --desktop --runtime-root .ov_library_lab_runtime --output .ov_library_lab_runtime/diagnostics/extended
```

The native checks require real LiDAR returns and distinct front/rear camera images,
in addition to physics, scene edits, UI controls, storage and shared-memory streaming.
The extended checks exercise Newton and Package through their isolated workers.
CPU-only archive, worker, bootstrap, and source checks also run in Linux and Windows CI.

## Testing on another workstation

Begin with a fresh checkout and runtime folder to exercise the complete setup.
Record the commit, distribution, GPU and VRAM, driver version, desktop session
(X11 or Wayland), and whether the desktop is local or streamed.

1. Launch from a desktop terminal and keep its output. Allow the first shader
   preparation to finish; record the time to reach the campus.
2. Walk, turn, use quick navigation, and interact with the robot guide. Check
   image quality at Studio and responsiveness at Balanced.
3. Visit all eight rooms. Confirm that the ovrtx robot moves, LiDAR returns update,
   and both camera images change. Run carton physics, move the ovstage fleet, and
   change the ovui controls. Try ovstorage save/restore, ovstream frame/command
   transfer, ovnewton motion, and ovpackage publish/install/verify/repair.
4. Reset a room, leave and re-enter it, then close and reopen the application.
   Confirm the second launch reuses the installed files and shader caches.

Report failures with steps, the selected quality, terminal output, and the
runtime's `logs/` and `diagnostics/` files. Review diagnostics before sharing.
Record the original failure before attempting fixes, and describe any workaround
separately from the initial result.
