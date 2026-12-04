# Your first visit

## Start the application

Use Windows 11 x64 or Ubuntu 24.04 x86_64 with an NVIDIA RTX-capable GPU.
24 GB or more VRAM is recommended; allow 20 GB of free disk space. See
[system requirements](../README.md#system-requirements) before installing.

Open the sample folder. On Windows, double-click `scripts/launch_ov_library_lab.bat`.
On Linux, run the following in a terminal within your X11 graphical desktop:

```bash
bash scripts/launch_ov_library_lab.sh
```

Linux setup needs Bash and system Python 3.11 or newer. An SSH shell alone cannot
display the application; use a local or GPU-backed remote desktop. See
[Linux setup](LINUX.md) for desktop requirements and repair options.
First setup creates an isolated Python environment, downloads the pinned libraries
and three scene archives, verifies their contents, and prepares RTX shaders.
The default scene includes the campus, robot guide and prepared exhibits.
The launcher downloads the archives automatically without a GitHub account;
see [scene asset setup](SCENE_ASSETS.md) for checksums and manual installation.

## Explore the rooms

RTX starts with **Robot sensors**: a mobile robot, live LiDAR point cloud and
front/rear fisheye images. OVRTX renders all three from one scene revision.
Pause the scripted route, move the target pallet and compare their outputs.
Expand **Point-cloud display** for Distance/Height colors or a 3D/Top view.
The illustrative sensor profile is not a calibrated physical sensor or an
autonomous-navigation example. **Concept car** is the second subject; **Robot arms** is third.
The sensor is prepared during loading and uses additional GPU memory; this
mode has been verified on the documented Windows and Linux GPUs. If its worker stops,
**Retry sensors** reconnects it while the rest of the lab remains available.

In RTX, select Concept car to change the paint, switch finish, and move the light. Try
Physics next: release the cartons, reset, and compare friction. Visit Stage to
turn one AMR into a fleet. Newton and Package offer a short numbered sequence:
select a motion and run it; or publish a robot revision and install it.

Storage and Package each emphasize one next-action button. Storage guides you
through save, change and restore, with the working rack on the left and saved
snapshot on the right. Package guides you through publish and install, then
verifies the installed files. Expand **More** for revision history and optional
editing rather than guessing which action comes next.

RTX's **Camera** tab also displays native distance, surface-normal and object
class outputs, with perspective or wide fisheye optics. Physics has optional
collision-shape and mass controls. OVUI's **In scene** panel shares its controls
with the sidebar; adjusting either changes the same equipment value.

Tabs change pages; radio controls select a mode; action buttons perform work.
The result identifies what ran. Reset room restarts an experiment; Start over
returns to the atrium and keeps your saved data.
The **i** beside each library name opens a separate learning page with explanations,
use cases and example code. **Back to controls** restores the same experiment
without resetting it or resizing the viewport. **Reset room** remains a small
utility action at the bottom of the controls.

WASD walks, arrows/drag look, Shift moves faster, Home returns to the atrium.
Press Esc to release movement and click the scene to resume. F1/settings lets
you increase text, reduce quality, retry a failed action, or save diagnostics.
Begin with Balanced quality and use Performance if navigation feels slow.
Studio provides higher resolution and more detailed lighting at greater GPU
cost. Compare Windows and Linux using the same quality setting; Performance
can make interiors darker because it uses fewer light bounces.

## Troubleshooting

| Symptom | Next step |
| --- | --- |
| Download failed | Check access to GitHub, PyPI, and pypi.nvidia.com; Retry reuses cached files. |
| Version missing or wrong | Use Repair in the Windows launcher, or add `--repair` to the Linux launch command. |
| First image taking time | Check the preparation message; first shader compilation can take minutes. |
| No window on Linux | Launch from an X11 desktop terminal; SSH alone does not provide a display. |
| Frozen viewport on Linux | The launcher requests NVIDIA graphics automatically. Check the driver and desktop graphics context using [NVIDIA graphics selection](LINUX.md#nvidia-graphics-selection). |
| Slow walking | Try Performance and include GPU, display scaling, and quality in feedback. |
| Small text | Use Settings > Text size; Windows scaling also applies. |
| Keys edit a control | Click the scene to restore navigation focus. |
| Experiment fails | Note the message, retry/reset, and save diagnostics if it repeats. |
| App exits | On Windows, use the launcher's View log. On Linux, check the terminal and runtime logs, then retry or launch with `--repair`. |
| Newton/Package unavailable | Repair installs their isolated worker environments. |

Your runtime folder is `.ov_library_lab_runtime` beside the sample by default.
It contains logs, inspection images, storage revisions, Package workspaces, and
diagnostics. Saved files survive resets and app updates if the runtime is kept.
Use separate runtime folders for Windows and Linux.
Review logs before sharing: they can contain local paths. Diagnostics are local;
the application uploads nothing. Use the [feedback template](FEEDBACK.md) to
report a reproducible issue or suggest improvements to a showcase.
