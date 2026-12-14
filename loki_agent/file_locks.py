"""Coordinate writers through a stable file beside the entry they replace.

POSIX flock covers the whole lock file. Windows LockFileEx excludes ordinary
I/O on byte zero through other handles. Neither protects the data file from
nonparticipants. Never unlink the lock: a waiter can still have it open.
"""

from __future__ import annotations

import asyncio
import sys
from contextlib import asynccontextmanager, contextmanager

from . import private_files, windows_api

if sys.platform != "win32":
    import fcntl


def _lock_exclusive(token, *, wait):
    if sys.platform == "win32":
        flags = windows_api.LockFlags.LOCKFILE_EXCLUSIVE_LOCK
        if not wait:
            flags |= windows_api.LockFlags.LOCKFILE_FAIL_IMMEDIATELY
        try:
            windows_api.lock_file(token, flags)
        except windows_api.WindowsApiError as error:
            if not wait and error.status == windows_api.ERROR_LOCK_VIOLATION:
                raise BlockingIOError from error
            raise OSError(str(error)) from error
    else:
        fcntl.flock(token, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)


def try_lock_exclusive(token) -> None:
    """Take the exclusive lock, raising BlockingIOError while it is held."""
    _lock_exclusive(token, wait=False)


def unlock(token) -> None:
    """Release the lock taken by :func:`try_lock_exclusive`."""
    if sys.platform == "win32":
        try:
            windows_api.unlock_file(token)
        except windows_api.WindowsApiError as error:
            raise OSError(str(error)) from error
    else:
        fcntl.flock(token, fcntl.LOCK_UN)


def _open_at(directory, name):
    token = private_files.open_lock_file_at(directory, name, 0o600)
    try:
        facts = private_files.information(token)
        if not facts.regular or facts.reparse_point:
            raise OSError('lock is not a regular file')
    except BaseException:
        private_files.close(token)
        raise
    return token


@contextmanager
def locked_at(directory, name, *, wait, opener=_open_at):
    """Lock synchronously. Only a nonwaiting attempt can yield False.

    Credential storage supplies its stricter private opener. Both openers
    transfer ownership here. Explicitly unlock before close: Windows can
    defer the release of outstanding locks after CloseHandle.
    """
    token = opener(directory, name)
    try:
        if wait:
            _lock_exclusive(token, wait=True)
        else:
            try:
                try_lock_exclusive(token)
            except BlockingIOError:
                yield False
                return
        try:
            yield True
        finally:
            unlock(token)
    finally:
        private_files.close(token)


@asynccontextmanager
async def exclusive_at(directory, name, *, opener=_open_at, wait_while=None):
    """Wait without a deadline or an open handle across cancellation points.

    Credential waiters may stop when a grant changes. Slot allocation must
    never wait under the document lock needed by the current slot owner.
    """
    while True:
        with locked_at(directory, name, wait=False, opener=opener) as acquired:
            if acquired:
                yield True
                return
        if wait_while is not None and not wait_while():
            yield False
            return
        await asyncio.sleep(0.01)
