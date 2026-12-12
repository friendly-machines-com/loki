"""Worker entry point: single-session Loki speaking ACP on stdio.

Spawned by loki_agent.acp.Front.  stdin/stdout are a socketpair with the
front process; stderr is inherited (ACP log channel).
"""

from __future__ import annotations

import asyncio
from contextlib import ExitStack
import getopt
import os
import sys

from . import credential_capabilities, credential_runtimes, host_ipc
from . import runtime_isolation
from .arguments import read_abstract_unix_launch_args
from .windows_api import WindowsApiError
from .process_protections import (
    ProcessProtectionError,
    protect_credential_process,
)
from .runtime_isolation import RuntimeIsolationError
from .lifetimes import finish_cleanup


async def amain(owner_fd: int, capability_fd: int, write, *, allow_abstract_unix: bool = False) -> int:
    runtime = None
    try:
        runtime = await credential_runtimes.CredentialRuntime.connect(
            owner_fd, capability_fd)
    except (
            credential_capabilities.CapabilityError,
            OSError,
    ) as error:
        print(
            f"Configuration error: credential capability: {error}",
            file=sys.stderr,
        )
        return 2
    if runtime is None:
        return 1

    try:
        return await _serve_connected_runtime(runtime, write, allow_abstract_unix=allow_abstract_unix)
    finally:
        # Connection transfers ownership before deferred imports or Session
        # construction. Every later exit must therefore close this runtime.
        await runtime.close()


async def _serve_connected_runtime(runtime, write, *, allow_abstract_unix=False):
    from . import acps, connections, loki, settings
    from .acp_worker import Worker
    from .sessions import Session

    async def serve():
        try:
            loki.apply_runtime_config(connections.build_config_from_env(
                credentials=loki.CREDENTIALS))
        except (loki.protocols.ProtocolError, ValueError):
            # No explicit LOKI_* connection. The model is chosen over the
            # wire; a prompt without one gets the terminal's disconnected
            # response.
            pass
        try:
            configuration = await settings.load_settings(strict=True)
            session.compaction_settings = configuration.compaction
            loki.configure_tool_hook_pipeline(configuration)
        except settings.SettingsError as error:
            print(
                f"Configuration error: {error!r}",
                file=sys.stderr,
            )
            return 2

        reader = acps.AsyncFdLineReader(0)
        try:
            async for raw_line in reader:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    message = acps.decode_message(raw_line)
                except acps.TransportError as error:
                    write(acps.error_response(None, {'code': error.code, 'message': str(error)}))
                    continue
                # Keep reading while a prompt task runs so cancellation does
                # not queue behind the operation it is meant to interrupt.
                if (message.get("method") is None
                        and message.get("id") is not None):
                    # A response to a worker-initiated reverse request
                    # (e.g. a model question the front relayed to the
                    # client). Never a session operation.
                    worker.resolve_reverse(message["id"], message)
                    continue
                await worker.handle(message, concurrent=True)
        except acps.MessageTooLarge as error:
            write(acps.error_response(None, {'code': acps.INVALID_REQUEST, 'message': str(error)}))
            return 2
        finally:
            try:
                # Handler/write failure happens outside readline's own cleanup.
                await finish_cleanup(reader.aclose(), preserve_failure=sys.exc_info()[0] is not None)
            finally:
                await worker.close()
        return 0

    session = Session(shell_cwd=os.getcwd(), allow_abstract_unix=allow_abstract_unix)
    try:
        # One worker serves one conversation; install its default only inside
        # the acquired Session lifetime so installation failures close it too.
        loki._DEFAULT_SESSION = session
        loki.CREDENTIALS = runtime.install(session)
        worker = Worker(session, write)
        completed, result = await runtime.run(serve())
        return result if completed else 1
    finally:
        await session.close_state()


def _descriptor(value: str):
    try:
        return host_ipc.child_endpoint(value)
    except (OSError, ValueError) as error:
        raise ValueError("credential protection is unavailable") from error


def _runtime_descriptors(args):
    required = {"--session-owner-fd", "--credential-capability-fd"}
    if sys.platform == "win32":
        required.add("--stdout-null-handle")
    else:
        required.add("--credential-directory-fd")
    options, positional = getopt.getopt(
        args, "", [name[2:] + "=" for name in sorted(required)])
    if positional:
        raise ValueError("credential protection is unavailable")
    values = {}
    for name, value in options:
        if name in values:
            raise ValueError("credential protection is unavailable")
        values[name] = value
    if set(values) != required:
        raise ValueError("credential protection is unavailable")
    null_handle = None
    if "--stdout-null-handle" in values:
        null_handle = int(values["--stdout-null-handle"])
        if null_handle <= 0:
            raise ValueError("credential protection is unavailable")
    return (
        _descriptor(values["--session-owner-fd"]),
        _descriptor(values["--credential-capability-fd"]),
        null_handle,
        (_descriptor(values["--credential-directory-fd"])
         if "--credential-directory-fd" in values else None),
    )


def _protocol_output(null_fd):
    from . import acps

    saved_stdout = os.dup(1)
    try:
        acps.quarantine_stdout(null_fd)
        return acps.make_writer(saved_stdout)
    finally:
        # make_writer owns a separate duplicate, including on POSIX.
        os.close(saved_stdout)


def main() -> int:
    from .diagnostics import configure_logging

    args = sys.argv[2:] if sys.argv[1:2] == ["--worker"] else sys.argv[1:]
    try:
        allow_abstract_unix, args = read_abstract_unix_launch_args(args)
        owner_fd, capability_fd, null_handle, directory_fd = _runtime_descriptors(args)
        with ExitStack() as cleanup:
            null_fd = None
            if null_handle is not None:
                from . import windows_runtime
                null_fd = cleanup.enter_context(
                    windows_runtime.inherited_stdout_null(null_handle))
            # Adopt the handle before gates/logging can fail; no inherited
            # temporary copy may escape into later tool children.
            runtime_isolation.isolate_runtime(directory_fd)
            runtime_isolation.prepare_runtime_scratch()
            protect_credential_process()
            if not configure_logging(contained=True):
                return 2
            write = _protocol_output(null_fd)
    except (ValueError, getopt.GetoptError, OSError) as error:
        print(f"Configuration error: {error}", file=sys.stderr)
        return 2
    except (ProcessProtectionError, RuntimeIsolationError, WindowsApiError) as error:
        print(f"Security initialization error: {error}", file=sys.stderr)
        return 2
    # On Windows only fd 1's non-inheritable NUL reference remains now.
    # Quarantine precedes connection, so its failure owns no live runtime.
    return asyncio.run(amain(owner_fd, capability_fd, write, allow_abstract_unix=allow_abstract_unix))


if __name__ == "__main__":
    raise SystemExit(main())
