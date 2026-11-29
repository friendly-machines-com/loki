"""POSIX group ownership inside the trusted stdio launcher.

The parent can close a pipe, not signal a remembered PGID. The launcher keeps
its direct server child unreaped until it has signalled that child's original
group. Unlike the ordinary asyncio process, the guard cannot observe exit by
reaping the process whose PID anchors the group. Detached groups are outside
this contract.
"""

import contextlib
import ctypes
import errno
import os
import select
import signal
import sys


# Linux UAPI (linux/wait.h and asm-generic/siginfo.h). PyPy lacks os.waitid;
# libc exposes the same operation. Only si_signo is read, at offset zero
# even on ABIs that swap the other fields. Never decode the status union.
_LINUX_P_PID = 1
_LINUX_WAIT_OPTIONS = 0x00000004 | 0x00000001 | 0x01000000  # WEXITED | WNOHANG | WNOWAIT


class _LinuxWaitInfo(ctypes.Union):
    _fields_ = [("storage", ctypes.c_byte * 128), ("signo", ctypes.c_int), ("alignment", ctypes.c_long)]


def _exit_observer(child: int):
    if hasattr(os, "waitid"):
        return lambda: os.waitid(os.P_PID, child, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
    try:
        waitid = ctypes.CDLL(None, use_errno=True).waitid
    except AttributeError as error:
        raise OSError(errno.ENOSYS, "Linux libc waitid is unavailable") from error
    waitid.argtypes = [ctypes.c_int, ctypes.c_uint, ctypes.POINTER(_LinuxWaitInfo), ctypes.c_int]
    waitid.restype = ctypes.c_int

    def exited() -> bool:
        info = _LinuxWaitInfo()
        if waitid(_LINUX_P_PID, child, ctypes.byref(info), _LINUX_WAIT_OPTIONS) == 0:
            return info.signo != 0
        error = ctypes.get_errno()
        if error == errno.EINTR:
            return False
        raise OSError(error, "Unable to observe child exit without reaping")

    return exited


def _wait_for_exit_or_stop(child: int, stop: int) -> None:
    if sys.platform != "darwin":
        exited = _exit_observer(child)
        while not exited():
            # Poll only for state changes: no deadline is inferred from an
            # elapsed duration. Reads on the private pipe mean stop/owner EOF.
            if select.select([stop], [], [], 0.05)[0]:
                return
        return
    # Use kqueue on Darwin, including Python versions without waitid there.
    # It observes exit without consuming status, alongside the owner pipe.
    with select.kqueue() as queue:
        changes = [
            select.kevent(stop, filter=select.KQ_FILTER_READ, flags=select.KQ_EV_ADD),
            select.kevent(child, filter=select.KQ_FILTER_PROC, flags=select.KQ_EV_ADD, fflags=select.KQ_NOTE_EXIT),
        ]
        try:
            queue.control(changes, 1)
        except ProcessLookupError:
            pass  # The child exited before registration; it is still unreaped.


def _retire_child_group(child: int) -> int:
    # The unreaped PID pins the group's number until these signals finish.
    # If the child hasn't made its group yet, stop that direct child instead.
    try:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(child, signal.SIGKILL)
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(child, signal.SIGKILL)
        _, status = os.waitpid(child, 0)
    code = os.waitstatus_to_exitcode(status)
    return code if code >= 0 else 128 - code


def fork_tool(stop: int, status_writer: int) -> None:
    """Return only in the child that will exec the approved program."""
    monitor_available = (hasattr(select, "kqueue") if sys.platform == "darwin"
                         else sys.platform.startswith("linux") or hasattr(os, "waitid"))
    if os.getpid() != os.getsid(0) or not monitor_available:
        raise OSError(errno.ENOSYS, "POSIX MCP needs an isolated session with non-reaping exit observation")
    if select.select([stop], [], [], 0)[0]:
        os._exit(1)  # Revoked before creating a target.
    signal.signal(signal.SIGCHLD, signal.SIG_DFL)  # Never auto-reap our anchor.
    child = os.fork()
    if child == 0:
        # The launcher marked the stop descriptor close-on-exec. Its error
        # path also owns closing it if setpgid or exec fails.
        os.setpgid(0, 0)
        return

    code = 2
    try:
        # The target owns stdio and the startup status writer. The guardian
        # must not hold pipes open after the target exits or exec succeeds.
        for fd in [status_writer, 0, 1, 2]:
            os.close(fd)
        try:
            # Establish the group from either side of fork; EACCES means the
            # child already execed, which it can do only after setting PGID.
            os.setpgid(child, child)
        except OSError as error:
            if error.errno not in [errno.EACCES, errno.ESRCH]:
                raise
        _wait_for_exit_or_stop(child, stop)
    except ChildProcessError:
        # Do not issue a numeric signal if the anchor is unexpectedly gone.
        os._exit(code)
    finally:
        try:
            code = _retire_child_group(child)
        finally:
            os._exit(code)
