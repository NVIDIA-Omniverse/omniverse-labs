# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Install the pinned Linux runtime and launch the native desktop application."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile

if sys.platform == 'linux':
    import fcntl

from scene_assets import download, progress, sha256, verify_archive

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'source'))
from nvidia.ov_library_lab.bootstrap import configure_graphics


def clean_environment(runtime):
    env = dict(os.environ)
    configure_graphics(env)
    for key in ('PYTHONPATH', 'PYTHONHOME', 'CARB_APP_PATH', 'OV_PXR_PLUGINPATH_2511',
                'PXR_PLUGINPATH_NAME', 'OMNI_PLUGINS_BASE_PATH', 'OMNI_USD_PLUGINS_BASE_PATH'):
        env.pop(key, None)
    env.update(PYTHONNOUSERSITE='1', PYTHONUNBUFFERED='1',
               UV_PYTHON_INSTALL_DIR=str(runtime/'python'), UV_NO_MODIFY_PATH='1',
               UV_CACHE_DIR=str(runtime/'cache/uv'), UV_PYTHON_DOWNLOADS='automatic')
    return env


def run(command, env):
    subprocess.run([str(arg) for arg in command], env=env, cwd=ROOT, check=True)


def extract_bootstrap(archive, pin, target):
    """Extract only the verified executable, never archive paths or symlinks."""
    verify_archive(archive, pin)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix('.tmp')
    with tarfile.open(archive, 'r:gz') as tar:
        member = tar.getmember(pin['member'])
        if not member.isfile():
            raise ValueError('The bootstrap executable must be a regular file.')
        with tar.extractfile(member) as source, temporary.open('wb') as dest:
            shutil.copyfileobj(source, dest)
    temporary.chmod(0o755)
    temporary.replace(target)


def prepare(runtime, repair=False):
    env = clean_environment(runtime)
    pin = json.loads((ROOT/'config/bootstrap-linux.json').read_text())
    uv = runtime/'bootstrap'/('uv-'+pin['uv_version'])/'uv'
    environments = (('libraries', 'requirements-linux.lock'),
                    ('newton', 'requirements-newton-linux.lock'),
                    ('package', 'requirements-package-linux.lock'))
    if any(not (runtime/(name+'-env/bin/python')).is_file() for name, _ in environments):
        progress('Preparing verified Python bootstrap')
        archive = download(pin, {}, runtime/'cache/bootstrap')
        extract_bootstrap(archive, pin, uv)
        run([uv, 'python', 'install', pin['python'], '--no-bin'], env)
    for name, lock_name in environments:
        environment = runtime/(name+'-env')
        python = environment/'bin/python'
        if not python.is_file():
            run([uv, 'venv', '--python', pin['python'], '--seed', environment], env)
        if name == 'libraries':
            progress('Checking GPU and available disk space')
            run([python, ROOT/'tools/preflight.py', '--runtime-root', runtime, '--hardware-only',
                 '--output', runtime/'diagnostics/hardware.json'], env)
        lock = ROOT/'config'/lock_name
        # Include the Python pin so a bootstrap version change requires repair.
        expected = hashlib.sha256((sha256(lock)+pin['python']).encode()).hexdigest()
        stamp = runtime/(name+'-linux-installation.sha256')
        if repair or not stamp.is_file() or stamp.read_text().strip() != expected:
            progress('Installing '+name+' dependencies (first launch may take several minutes)')
            run([python, '-m', 'pip', 'install', '--require-hashes',
                 '--disable-pip-version-check', '-r', lock], env)
            run([python, '-m', 'pip', 'check'], env)
            stamp.write_text(expected+'\n')
    python = runtime/'libraries-env/bin/python'
    run([python, ROOT/'tools/preflight.py', '--runtime-root', runtime,
         '--output', runtime/'diagnostics/preflight.json'], env)
    for tool in ('setup_scene.py', 'setup_simready.py'):
        run([python, ROOT/'tools'/tool, '--runtime-root', runtime,
             *(['--repair'] if repair else [])], env)
    progress('Installation ready')
    return python, env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-root', type=Path, default=ROOT/'.ov_library_lab_runtime')
    parser.add_argument('--setup-only', action='store_true', help='Install without opening the desktop window')
    parser.add_argument('--repair', action='store_true', help='Recheck dependencies and every asset checksum')
    parser.add_argument('--quality', choices=('Performance', 'Balanced', 'Studio'))
    parser.add_argument('--verify', action='store_true', help='Run native GPU checks instead of the interactive visit')
    args = parser.parse_args()
    if sys.platform != 'linux' or platform.machine() != 'x86_64' or sys.version_info < (3, 11):
        parser.error('Linux x86_64 and system Python 3.11 or newer are required.')
    libc, version = platform.libc_ver()
    if libc != 'glibc' or tuple(map(int, version.split('.')[:2])) < (2, 35):
        parser.error('These SDK wheels require glibc 2.35 or newer. Use Ubuntu 24.04 x86_64.')
    if not args.setup_only and not (os.environ.get('DISPLAY')
                                   or os.environ.get('OMNIUI_HEADLESS')):
        parser.error('Open a terminal in your Linux desktop session, or use --setup-only over SSH.')
    runtime = args.runtime_root.expanduser().resolve()
    runtime.mkdir(parents=True, exist_ok=True)
    # A shared runtime cannot be repaired while another launcher is using it.
    with (runtime/'linux-launch.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('This runtime is already in use by another launcher.')
        python, env = prepare(runtime, args.repair)
        if args.setup_only:
            return 0
        command = [str(python), str(ROOT/'tools/run_lab.py'), '--runtime-root', str(runtime),
                   '--profile', 'public']
        if args.quality:
            command += ['--quality', args.quality]
        if args.verify:
            command.append('--verify')
        while True:
            result = subprocess.run(command, cwd=ROOT, env=env)
            if result.returncode != 75:  # Restart requested from the settings panel.
                return result.returncode


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, tarfile.TarError, subprocess.CalledProcessError) as error:
        print('Launch failed: '+str(error)+'\nRetry the launcher; use --repair to recheck dependencies and assets.', file=sys.stderr)
        sys.exit(1)
