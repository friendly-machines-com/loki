"""Select destinations for atomic settings and editor writes."""

import errno
import os
import stat

_MAX_LINK_DEPTH = 8


def _follow_final_link(file_path: str) -> str:
    """The name to replace: an existing final symlink's target, else the name.

    Following a final symlink is the one thing a write must do with a name:
    editors' atomic saves replace the link's target and leave the link, and
    replacing the link instead breaks pnpm-style links, shared configuration
    and git's view of the file (a typechange from symlink to regular file).
    Loki still never normalises or resolves a *path*: this reads the link
    itself with ``readlink`` and joins at most ``_MAX_LINK_DEPTH`` of them, so
    no ancestor of the operand is opened and no other component is rewritten.
    """
    target = file_path
    for _ in range(_MAX_LINK_DEPTH):
        try:
            link = os.readlink(target)
        except FileNotFoundError:
            return target
        except OSError as error:
            if error.errno == errno.EINVAL:
                return target  # The selected entry is not a symbolic link.
            raise
        if os.path.isabs(link):
            target = link
        else:
            # readlink's relative operand starts at this link's directory,
            # not the process cwd. Keep its dotdot components for the kernel.
            directory, _name = os.path.split(target)
            target = os.path.join(directory, link)
    raise OSError(f"too many levels of symbolic links: {file_path}")


def existing_target(file_path: str, observed_stat) -> str:
    """Reject an object replaced while this operation selects its destination.

    This is a best-effort check inside one selection, not a lock or an identity
    requirement between separate Read and Write/Edit calls.
    """
    target = _follow_final_link(file_path)
    if not os.path.samestat(observed_stat, os.stat(target)):
        raise OSError('path changed during target selection')
    return target


def write_destination(file_path: str, *, recheck=True) -> str:
    """Follow final links without discarding native dot-component traversal.

    Editors reject replacement during selection. Settings instead read and
    validate the latest file under the destination lock. They still need the
    same parent checks before creating any missing directories.
    """
    try:
        observed = os.stat(file_path)
    except FileNotFoundError:
        directory, name = os.path.split(file_path)
        if name in ['', '.', '..']:
            raise
        parent = write_destination(directory or '.')
        try:
            parent_stat = os.stat(parent)
        except FileNotFoundError:
            pass
        else:
            if not stat.S_ISDIR(parent_stat.st_mode):
                raise NotADirectoryError(parent)
            parent = existing_target(parent, parent_stat)
        target = os.path.join(parent, name)
        try:
            link = os.readlink(target)
        except FileNotFoundError:
            return target
        except OSError as error:
            if error.errno == errno.EINVAL:
                return target
            raise
        return write_destination(os.path.join(parent, link), recheck=recheck)
    return existing_target(file_path, observed) if recheck else _follow_final_link(file_path)
