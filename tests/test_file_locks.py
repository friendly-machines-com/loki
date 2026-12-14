"""Exercise native lock lifetimes and Windows error translation."""

import tempfile
import unittest
from unittest import mock

from loki_agent import file_locks, private_files, windows_api


class ExclusiveLockTests(unittest.TestCase):
    def test_release_after_failure_and_immediate_reacquisition(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        directory = private_files.open_directory(root)
        self.addCleanup(private_files.close, directory)
        with self.assertRaisesRegex(RuntimeError, 'aborted'):
            with file_locks.locked_at(directory, 'lock', wait=False) as first:
                self.assertTrue(first)
                with file_locks.locked_at(directory, 'lock', wait=False) as second:
                    self.assertFalse(second)
                raise RuntimeError('aborted')
        with file_locks.locked_at(directory, 'lock', wait=False) as third:
            self.assertTrue(third)

    def test_close_when_explicit_unlock_fails(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        directory = private_files.open_directory(root)
        self.addCleanup(private_files.close, directory)
        with mock.patch.object(file_locks, 'unlock', side_effect=OSError('unlock failed')), \
                mock.patch.object(private_files, 'close', wraps=private_files.close) as close:
            with self.assertRaisesRegex(OSError, 'unlock failed'):
                with file_locks.locked_at(directory, 'lock', wait=False) as acquired:
                    self.assertTrue(acquired)
            close.assert_called_once()

    def test_windows_waits_for_a_synchronous_commit(self):
        with mock.patch.object(file_locks.sys, 'platform', 'win32'), \
                mock.patch.object(windows_api, 'lock_file') as lock, \
                mock.patch.object(windows_api, 'unlock_file'), mock.patch.object(private_files, 'close'):
            with file_locks.locked_at(1, 'lock', wait=True, opener=mock.Mock(return_value=2)) as acquired:
                self.assertTrue(acquired)
        lock.assert_called_once_with(2, windows_api.LockFlags.LOCKFILE_EXCLUSIVE_LOCK)

    def test_windows_contention_is_reported_as_blocking_io_error(self):
        with mock.patch.object(file_locks.sys, "platform", "win32"), \
                mock.patch.object(
                    windows_api, "lock_file",
                    side_effect=windows_api.WindowsApiError(
                        "busy", status=windows_api.ERROR_LOCK_VIOLATION)):
            with self.assertRaises(BlockingIOError):
                file_locks.try_lock_exclusive(0x1234)

    def test_windows_errors_other_than_contention_propagate(self):
        with mock.patch.object(file_locks.sys, "platform", "win32"), \
                mock.patch.object(
                    windows_api, "lock_file",
                    side_effect=windows_api.WindowsApiError(
                        "nope", status=windows_api.ERROR_ACCESS_DENIED)):
            with self.assertRaises(OSError) as caught:
                file_locks.try_lock_exclusive(0x1234)

        self.assertNotIsInstance(caught.exception, BlockingIOError)

    def test_windows_lock_and_unlock_use_the_one_byte_range_at_zero(self):
        with mock.patch.object(file_locks.sys, "platform", "win32"), \
                mock.patch.object(windows_api, "lock_file") as lock, \
                mock.patch.object(windows_api, "unlock_file") as unlock:
            file_locks.try_lock_exclusive(0x1234)
            file_locks.unlock(0x1234)

        lock.assert_called_once_with(
            0x1234,
            windows_api.LockFlags.LOCKFILE_EXCLUSIVE_LOCK
            | windows_api.LockFlags.LOCKFILE_FAIL_IMMEDIATELY)
        unlock.assert_called_once_with(0x1234)


if __name__ == "__main__":
    unittest.main()
