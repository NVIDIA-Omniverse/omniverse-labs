# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only regression checks for process ownership and verified Linux bootstrap."""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'source'))
from nvidia.ov_library_lab.owned_process import OwnedProcess
from launch_linux import clean_environment, extract_bootstrap
from nvidia.ov_library_lab import bootstrap
from unittest.mock import patch


class GraphicsSelection(unittest.TestCase):
    def test_launcher_child_inherits_nvidia_preference(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(sys, 'platform', 'linux'):
            env = clean_environment(Path('/private/runtime'))
        probe = 'import json,os; print(json.dumps([os.environ.get(k) for k in ' + repr(list(bootstrap.LINUX_GRAPHICS_DEFAULTS)) + ']))'
        result = subprocess.run([sys.executable, '-I', '-c', probe], env=env,
                                capture_output=True, text=True, check=True, timeout=10)
        self.assertEqual(json.loads(result.stdout), ['1', 'nvidia', 'NVIDIA_only'])

    def test_explicit_gpu_and_backend_overrides_survive(self):
        original = {'__NV_PRIME_RENDER_OFFLOAD': '0', '__GLX_VENDOR_LIBRARY_NAME': 'mesa',
                    '__VK_LAYER_NV_optimus': 'non_NVIDIA_only',
                    '__NV_PRIME_RENDER_OFFLOAD_PROVIDER': 'NVIDIA-G1',
                    'CUDA_VISIBLE_DEVICES': '1', 'OMNIUI_BACKEND': 'vulkan',
                    'OMNIUI_HEADLESS': '1'}
        with patch.object(os, 'environ', dict(original)), patch.object(sys, 'platform', 'linux'):
            env = clean_environment(Path('/private/runtime'))
            self.assertEqual(dict(os.environ), original)
        self.assertTrue(all(env[key] == value for key, value in original.items()))

    def test_windows_graphics_selection_is_unchanged(self):
        env = {'DISPLAY': ':0', 'OMNIUI_BACKEND': 'opengl'}
        with patch.object(sys, 'platform', 'win32'):
            bootstrap.configure_graphics(env)
        self.assertEqual(env, {'DISPLAY': ':0', 'OMNIUI_BACKEND': 'opengl'})

    def test_direct_bootstrap_selects_gpu_before_native_load(self):
        from types import SimpleNamespace
        def load(*args, **kwargs):
            self.assertEqual([os.environ.get(k) for k in bootstrap.LINUX_GRAPHICS_DEFAULTS],
                             ['1', 'nvidia', 'NVIDIA_only'])
            self.assertEqual(os.environ['OMNIUI_BACKEND'], 'vulkan')
            return object()
        with patch.dict(os.environ, {'OMNIUI_HEADLESS': '1'}, clear=True), \
                patch.object(sys, 'platform', 'linux'), patch.object(bootstrap, '_dll_directories', [object()]), \
                patch.object(bootstrap, '_native_libraries', []), \
                patch.object(bootstrap.importlib.util, 'find_spec', return_value=SimpleNamespace(origin='/ovstream/__init__.py')), \
                patch('ctypes.CDLL', side_effect=load) as loader:
            bootstrap.configure()
            loader.assert_called_once()


class WorkerOwnership(unittest.TestCase):
    def test_shutdown_only_terminates_owned_worker(self):
        command = [sys.executable, '-c', 'import time; time.sleep(60)']
        unrelated = subprocess.Popen(command)
        worker = OwnedProcess(command)
        try:
            self.assertTrue(worker.owns(worker.pid))
            self.assertFalse(worker.owns(unrelated.pid))
            worker.terminate()
            worker.wait(5)
            worker.release()
            worker.terminate()
            worker.release()
            self.assertFalse(worker.owns(worker.pid))
            self.assertIsNone(unrelated.poll())
        finally:
            if worker.poll() is None:
                worker.terminate()
                worker.wait(5)
            worker.release()
            unrelated.kill()
            unrelated.wait(5)

    def test_worker_exits_normally(self):
        worker = OwnedProcess([sys.executable, '-c', 'print("ready")'], stdout=subprocess.PIPE, text=True)
        try:
            self.assertEqual(worker.process.stdout.readline().strip(), 'ready')
            self.assertEqual(worker.wait(5), 0)
            worker.terminate()
        finally:
            worker.process.stdout.close()
            worker.release()


class VerifiedBootstrap(unittest.TestCase):
    def make_archive(self, root, symlink=False):
        archive = root/'bootstrap.tar.gz'
        payload = b'verified executable'
        with tarfile.open(archive, 'w:gz') as tar:
            member = tarfile.TarInfo('uv/uv')
            if symlink:
                member.type = tarfile.SYMTYPE
                member.linkname = '/bin/sh'
                tar.addfile(member)
            else:
                member.size = len(payload)
                tar.addfile(member, io.BytesIO(payload))
            # Only the named executable should ever be extracted.
            member = tarfile.TarInfo('../outside')
            member.size = len(payload)
            tar.addfile(member, io.BytesIO(payload))
        pin = {'bytes': archive.stat().st_size,
               'sha256': hashlib.sha256(archive.read_bytes()).hexdigest(), 'member': 'uv/uv'}
        return archive, pin

    def test_only_verified_executable_is_extracted(self):
        with tempfile.TemporaryDirectory(prefix='bootstrap space ') as folder:
            root = Path(folder)
            archive, pin = self.make_archive(root)
            target = root/'install with spaces/uv'
            extract_bootstrap(archive, pin, target)
            self.assertEqual(target.read_bytes(), b'verified executable')
            self.assertFalse((root/'outside').exists())
            self.assertFalse((root.parent/'outside').exists())

    def test_tampered_download_does_not_replace_executable(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive, pin = self.make_archive(root)
            target = root/'uv'
            target.write_bytes(b'previous executable')
            pin['sha256'] = '0'*64
            with self.assertRaisesRegex(ValueError, 'checksum'):
                extract_bootstrap(archive, pin, target)
            self.assertEqual(target.read_bytes(), b'previous executable')

    def test_executable_symlink_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive, pin = self.make_archive(root, symlink=True)
            with self.assertRaisesRegex(ValueError, 'regular file'):
                extract_bootstrap(archive, pin, root/'uv')
            self.assertFalse((root/'uv').exists())

    def test_setup_does_not_inherit_another_python_or_kit(self):
        from unittest.mock import patch
        with patch.dict(os.environ, {'PYTHONHOME': '/different/python', 'CARB_APP_PATH': '/kit',
                                     'DISPLAY': ':7', 'PATH': '/usr/bin'}):
            env = clean_environment(Path('/private/runtime'))
            self.assertNotIn('PYTHONHOME', env)
            self.assertNotIn('CARB_APP_PATH', env)
            self.assertEqual(env['PATH'], '/usr/bin')
            self.assertEqual(env['DISPLAY'], ':7')
            self.assertEqual(env['UV_PYTHON_INSTALL_DIR'], '/private/runtime/python' if os.name != 'nt' else '\\private\\runtime\\python')
            self.assertEqual(os.environ['PYTHONHOME'], '/different/python')


@unittest.skipUnless(sys.platform == 'linux', 'Linux launcher checks')
class LinuxLauncher(unittest.TestCase):
    def test_second_launcher_does_not_modify_a_running_runtime(self):
        import fcntl
        with tempfile.TemporaryDirectory(prefix='runtime space ') as folder:
            with (Path(folder)/'linux-launch.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                result = subprocess.run([sys.executable, str(Path(__file__).with_name('launch_linux.py')),
                    '--setup-only', '--runtime-root', folder], capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 2)
                self.assertIn('already in use', result.stderr)
                self.assertEqual([p.name for p in Path(folder).iterdir()], ['linux-launch.lock'])

    def test_missing_desktop_fails_before_installation(self):
        env = dict(os.environ)
        for key in ('DISPLAY', 'WAYLAND_DISPLAY', 'OMNIUI_HEADLESS'):
            env.pop(key, None)
        with tempfile.TemporaryDirectory() as folder:
            result = subprocess.run([sys.executable, str(Path(__file__).with_name('launch_linux.py')),
                '--runtime-root', folder], capture_output=True, text=True, env=env, timeout=10)
            self.assertEqual(result.returncode, 2)
            self.assertIn('desktop session', result.stderr)
            self.assertEqual(list(Path(folder).iterdir()), [])


if __name__ == '__main__':
    unittest.main()
