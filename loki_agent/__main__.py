"""Terminal/headless supervisor and its internal runtime dispatch.

The public invocation captures credentials and supervises a newly execed copy
of the same sanctioned executable. Internal ``--runtime`` and ``--subagent``
invocations consume delegated descriptors; they never capture credentials or
construct root authentication authority.
"""

import asyncio
import sys

from . import diagnostics
from . import host_ipc
from . import runtime_isolation
from .arguments import public_abstract_unix_permission, read_abstract_unix_launch_args
from .windows_api import WindowsApiError
from .credentials import capture_process_credentials
from .diagnostics import configure_logging
from .runtime_isolation import RuntimeIsolationError
from .process_protections import (
    ProcessProtectionError,
    protect_credential_process,
)


def _descriptor(value: str):
    try:
        return host_ipc.child_endpoint(value)
    except (OSError, ValueError) as error:
        raise ValueError("credential protection is unavailable") from error


def _terminal_runtime_arguments(args):
    if (
            len(args) < 5
            or args[0] != "--session-owner-fd"
            or args[2] != "--credential-capability-fd"
    ):
        raise ValueError("credential protection is unavailable")
    directory_fd = None
    separator = 4
    if args[separator] == "--credential-directory-fd":
        if len(args) < 7:
            raise ValueError("credential protection is unavailable")
        directory_fd = _descriptor(args[separator + 1])
        separator += 2
    allow_abstract_unix, rest = read_abstract_unix_launch_args(args[separator:])
    if rest[:1] != ["--"]:
        raise ValueError("credential protection is unavailable")
    return (
        _descriptor(args[1]),
        _descriptor(args[3]),
        directory_fd,
        rest[1:],
        allow_abstract_unix,
    )


def _protect_runtime(directory_fd=None) -> bool:
    # Isolation happens before the large runtime import and while this newly
    # execed Python process is still single-threaded.
    runtime_isolation.isolate_runtime(directory_fd)
    runtime_isolation.prepare_runtime_scratch()
    return protect_credential_process()


def _report_security_error(error) -> int:
    diagnostics.report("Security initialization error:", error)
    return 2


def main() -> int:
    if sys.argv[1:2] == ['--tool-exec']:
        # An ordinary child inherits credential hiding, not credential authority.
        # Dispatch before capture, logging, Session creation or frontend imports.
        from .tool_executions import main as tool_main
        return tool_main(sys.argv[2:])

    if sys.argv[1:2] == ["--runtime"]:
        try:
            owner_fd, capability_fd, directory_fd, args, allow_abstract_unix = (
                _terminal_runtime_arguments(sys.argv[2:]))
            _protect_runtime(directory_fd)
        except (ProcessProtectionError, RuntimeIsolationError, WindowsApiError,
                ValueError) as error:
            return _report_security_error(error)
        if not configure_logging(contained=True):
            return 2
        from .terminal_frontend import main as terminal_main
        return terminal_main(args, owner_fd, capability_fd, allow_abstract_unix=allow_abstract_unix)

    if sys.argv[1:2] == ["--subagent"]:
        try:
            # A subagent is delegated by the terminal runtime. On Linux it
            # inherits that runtime's credential cover; re-unsharing would
            # add a namespace level for no security gain and can hit nesting
            # or policy limits. Only the first Linux runtime installs the cover.
            runtime_isolation.verify_contained_runtime()
            protect_credential_process()
        except (ProcessProtectionError, RuntimeIsolationError, WindowsApiError) as error:
            return _report_security_error(error)
        if not configure_logging(contained=True):
            return 2
        from .subagents import main as subagent_main
        return subagent_main(sys.argv[2:])

    if sys.argv[1:2] == ["--print-default-system-prompt"]:
        if len(sys.argv) != 2:
            diagnostics.report("--print-default-system-prompt must be used alone")
            return 2
        from .prompts import DEFAULT_SYSTEM_PROMPT
        sys.stdout.write(DEFAULT_SYSTEM_PROMPT)
        return 0

    # Public entrypoints alone capture startup credentials. The child runtime
    # is execed with this store's sanitized environment and therefore cannot
    # construct a parallel root authority from environment values.
    credentials = capture_process_credentials()
    try:
        protect_credential_process()
    except ProcessProtectionError as error:
        return _report_security_error(error)
    if not configure_logging():
        return 2
    if sys.argv[1:2] == ["status"]:
        from .response_headers import main as status_main
        return status_main(sys.argv[2:])
    if sys.argv[1:2] == ["auth"]:
        from .authentication_commands import main as authentication_main
        return authentication_main(
            sys.argv[2:], program=sys.argv[0])
    allow_abstract_unix, args = public_abstract_unix_permission(sys.argv[1:])
    try:
        status = runtime_isolation.preflight(args)
    except (RuntimeIsolationError, WindowsApiError) as error:
        return _report_security_error(error)
    if status is not None:
        return status
    from .credential_storages import (
        CredentialStorageError,
        JsonCredentialStorage,
    )
    from .credential_supervisors import CredentialSupervisor

    storage = None
    try:
        storage = JsonCredentialStorage()
        supervisor = CredentialSupervisor(credentials, storage)
        return asyncio.run(supervisor.run_terminal_runtime(sys.argv[0], args, allow_abstract_unix=allow_abstract_unix))
    except CredentialStorageError as error:
        diagnostics.report("Credential storage error:", error)
        return 2
    except (OSError, RuntimeIsolationError, WindowsApiError) as error:
        # Reuse the exact sanctioned executable selected by the caller.
        diagnostics.report("Could not start Loki runtime:", error)
        return 2
    finally:
        if storage is not None:
            storage.close()


if __name__ == "__main__":
    raise SystemExit(main())
