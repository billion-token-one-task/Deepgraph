"""An interrupted lock acquisition must not masquerade as an owned lock."""
import os
import tempfile
import types
import unittest
from unittest import mock

from compat.filelock import FileLock


class FileLockAcquireFailureTests(unittest.TestCase):
    def _check_acquire_failure(self, platform):
        with tempfile.TemporaryDirectory() as directory:
            lock = FileLock(os.path.join(directory, "worker.lock"))
            handles = []

            def tracked_open(*args, **kwargs):
                handle = open(*args, **kwargs)
                handles.append(handle)
                return handle

            operation = mock.Mock(side_effect=[OSError("lock interrupted"), None])
            platform_module = (
                types.SimpleNamespace(locking=operation, LK_LOCK=1)
                if platform == "nt" else
                types.SimpleNamespace(flock=operation, LOCK_EX=2)
            )
            module_name = "msvcrt" if platform == "nt" else "fcntl"
            with (
                mock.patch("compat.filelock.os.name", platform),
                mock.patch("compat.filelock.open", side_effect=tracked_open, create=True),
                mock.patch.dict("sys.modules", {module_name: platform_module}),
            ):
                with self.assertRaisesRegex(OSError, "lock interrupted"):
                    lock.acquire()
                self.assertIsNone(lock._handle)
                self.assertTrue(handles[0].closed)
                lock.acquire()
                self.assertIs(lock._handle, handles[1])
                self.assertEqual(operation.call_count, 2)
                handles[1].close()
                lock._handle = None

    def test_posix_acquisition_can_be_retried_after_failure(self):
        self._check_acquire_failure("posix")

    def test_windows_acquisition_can_be_retried_after_failure(self):
        self._check_acquire_failure("nt")

    def test_context_manager_closes_successfully_acquired_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            lock = FileLock(os.path.join(directory, "worker.lock"))
            with lock:
                handle = lock._handle
                self.assertFalse(handle.closed)
            self.assertTrue(handle.closed)
            self.assertIsNone(lock._handle)
