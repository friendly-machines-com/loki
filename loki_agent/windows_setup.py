# pytype: skip-file
"""Windows setup editor: the per-workspace container definition.

Windows-only, and deliberately a separate process from the chat.  This module
is the one place that explains the split; the other Windows modules refer back
here.

What the split does:

* Keeps profile creation and ACL rewriting out of the process that holds
  credentials and drives the model loop, so the runtime has no built-in grant
  path.  Widening a container means editing it here and re-running, exactly as
  a bubblewrap invocation cannot be widened after ``unshare``; the model loop
  cannot reach ``apply`` at all, only argv and an exit status.
* Keeps Tk -- a large C surface -- out of the credential-holding process.

What the split does *not* do:

* It is not a boundary against code that can be written: anything that can run
  a shell can declare the same ctypes bindings.  What contains the chat is the
  AppContainer token and the DACLs -- grants are Modify, never Full Control, so
  there is no ``WRITE_DAC`` -- and the probe in ``windows_verify`` is what
  checks those hold.  The split buys legibility and a smaller blast radius for
  accidental and indirect calls; it does not remove the capability.

The shared data, rules and read-only verification live in ``windows_state`` and
``windows_verify``. Setup uses shared ``windows_api`` handle primitives;
``windows_containers`` supplies profile lifecycle and setup's pathname ACL edits.

Nothing security-relevant crosses the process boundary: the editor writes the
ledger and exits, and the caller re-derives the package SID and re-verifies
itself rather than trusting this process' output or its identity.

Two rules this module enforces rather than documents:

* Paths that would invalidate the property are **errors**: private credentials
  and state cannot be granted; configuration and runtime code can be read, not
  written. Configuration is an automatic grant, with protected credentials
  beneath it. We are the only ones who can know those, so refusing is our job.
* Conventional secret locations a grant would cover are **warnings**, and only
  when we can check that they exist.  We are not the user's police, and a
  generic "are you sure?" trains them to click through the ones that matter.
"""

from __future__ import annotations

from contextlib import contextmanager
import os
import sys

from . import paths
from . import private_files
from . import windows_api
from . import windows_state
from . import windows_containers
from . import windows_verify
from .windows_acl import (
    ace_fields, names_package, dacl_parts, flag_codes, package_access,
    package_allow, private_dacl_sddl, rights_mask,
)
from .windows_state import (
    Access,
    Backend,
    Check,
    Definition,
    Grant,
    Plan,
    add_package_ace,
    access_mask,
    build_plan,
    configuration_path_errors,
    entry_grants,
    handle_path_errors,
    ledger_entry,
    ledger_path,
    load_ledger,
    remove_package_aces,
    recovery_keys_for,
    save_ledger,
    setup_files,
    state_objects,
    state_writer_sids,
    state_acl_errors,
    grants_access,
    tool_role_sid,
    workspace_key,
)


class WindowsBackend:
    """Applies the plan through the shared Windows declarations."""

    def __init__(self, ledger: dict):
        self.ledger = ledger

    # -- helpers --
    @contextmanager
    def _transaction(self):
        # Distinct XDG roots still edit the same installation DACLs. The global
        # user-scoped mutex also covers this account's other logon sessions;
        # it grants no capability to a contained runtime or tool.
        user = windows_api.current_user_sid()
        with windows_api.named_mutex('Global\\Loki.Setup.' + user,
                                     security_descriptor=private_dacl_sddl(user)):
            latest = load_ledger()
            self.ledger.clear()
            self.ledger.update(latest)
            yield

    def _ensure_profile(self, name: str) -> str:
        """Create the profile, or derive the SID when it already exists.

        An existing profile is not a failure: the package SID is a
        deterministic function of the name, so derive it and carry on.  Any
        other creation failure is real and propagates.
        """
        if not windows_api.app_container_profile_name_is_usable(name):
            raise windows_api.WindowsApiError(
                f"generated profile name is not usable: {name!r}")
        try:
            return windows_containers.create_app_container_profile(name)
        except windows_api.WindowsApiError as error:
            if (isinstance(error, windows_api.WindowsResourceError)
                    or error.status != windows_containers.PROFILE_ALREADY_EXISTS):
                raise
            return windows_api.derive_app_container_sid(name)

    def _grant_path(self, handle, path: str, access: Access, package: str) -> None:
        """Append the package's ACE to the DACL of the object ``handle`` names.

        The DACL is read and written through that same handle, so the object
        edited is the object the containment check judged -- not merely a name
        that resolved to it a moment earlier.
        """
        current = windows_api.handle_dacl_sddl(handle)
        if current is None:
            raise windows_api.WindowsApiError(
                f"{path} has no DACL to extend")
        required = access_mask(access)

        def ensure(descriptor, sid):
            # A source interpreter can be inside the already-granted source
            # tree. An exact recursive grant needs no edit; inherited excess or
            # incomplete inheritance must still be refused, never repaired.
            if package_access(descriptor, sid) == required and package_allow(descriptor, sid) == required:
                for kind, flags, rights, obj, inherited, trustee in ace_fields(descriptor):
                    if trustee == sid and kind == 'A' and not obj and not inherited and rights_mask(rights) == required:
                        codes = flag_codes(flags)
                        if {'OI', 'CI'} <= codes <= {'OI', 'CI', 'ID'}:
                            return descriptor
            return add_package_ace(descriptor, sid, access)

        updated = ensure(current, package)
        role = tool_role_sid(package)
        if access is Access.READ_WRITE:
            updated = ensure(updated, role)
        else:
            updated = remove_package_aces(updated, role)
        # Do not rewrite a DACL this edit did not change.  The write is the
        # expensive part (inherited ACEs propagate), and setup is re-runnable:
        # re-applying an existing configuration must not re-touch the runtime
        # tree.  Same rule as _ungrant_path below.
        if updated != current:
            windows_api.set_handle_dacl(handle, updated)

    def _ungrant_path(self, path: str, package: str) -> None:
        current = windows_api.dacl_sddl(path)
        role = tool_role_sid(package)
        if not names_package(current, package) and not names_package(current, role):
            return
        updated = remove_package_aces(remove_package_aces(current, package), role)
        # A deny ACE names the package but has no allow to remove; do not rewrite
        # a DACL that this edit did not change.
        if updated != current:
            windows_containers.set_dacl_sddl(path, updated)

    def _private_directory(self, path: str, user: str) -> None:
        private_files.make_private_directory(path)
        handle = self._state_handle(path)
        try:
            information = windows_api.by_handle_file_information(handle)
            if not information.dwFileAttributes & windows_api.FileAttribute.FILE_ATTRIBUTE_DIRECTORY:
                raise windows_api.WindowsApiError(f'Not a directory: {path!r}')
            if windows_api.handle_owner_sid(handle) != user:
                raise windows_api.WindowsApiError(f'Credential directory is not owned by this user: {path!r}')
            current = windows_api.handle_dacl_sddl(handle)
            existing = dacl_parts(current)[1] if current is not None else []
            if any(ace[1:-1].split(';')[0] not in ['A', 'D'] for ace in existing):
                raise windows_api.WindowsApiError('Unsupported credential directory permissions')
            if (current is not None and 'P' in dacl_parts(current)[0]
                    and not private_files.describe(handle).group_or_other_access):
                return  # Already private; do not rewrite aliases or widen owner access.
            header, private = dacl_parts(private_dacl_sddl(user))
            denied = [ace for ace in existing if ace[1:-1].split(';')[0] == 'D']
            updated = header + ''.join([*denied, *private])
            if updated != current:
                windows_api.set_handle_dacl(handle, updated)
        finally:
            windows_api.close_handle(handle)

    def _state_handle(self, path):
        handle = windows_api.open_with_access(
            path, windows_api.AccessMask.READ_CONTROL | windows_api.AccessMask.WRITE_DAC |
            windows_api.AccessMask.FILE_READ_ATTRIBUTES,
            flags=windows_api.FileFlags.FILE_FLAG_BACKUP_SEMANTICS | windows_api.NtCreateOptions.FILE_OPEN_REPARSE_POINT,
            share_mode=windows_api.FileShareMode.FILE_SHARE_READ | windows_api.FileShareMode.FILE_SHARE_WRITE)
        try:
            if windows_api.by_handle_file_information(handle).dwFileAttributes & windows_api.FileAttribute.FILE_ATTRIBUTE_REPARSE_POINT:
                raise windows_api.WindowsApiError('managed state contains a reparse entry: ' + path)
        except BaseException:
            windows_api.close_handle(handle)
            raise
        return handle

    def _prepare_state(self, user):
        # Protect existing publication remnants before granting runtime access
        # to their parent. All future replacements are private at creation.
        for path in setup_files():
            handle = self._state_handle(path)
            try:
                windows_api.set_handle_dacl(handle, private_dacl_sddl(user))
            finally:
                windows_api.close_handle(handle)
        handle = self._state_handle(paths.loki_state_dir())
        try:
            current = windows_api.handle_dacl_sddl(handle)
            existing = dacl_parts(current)[1] if current is not None else []
            if any(ace[1:-1].split(';')[0] not in ['A', 'D'] for ace in existing):
                raise windows_api.WindowsApiError('unsupported managed-state security entry')
            header, private = dacl_parts(private_dacl_sddl(user))
            # This is Loki's managed root, not a user project directory. Preserve
            # denies and every recorded workspace writer; never carry a broad
            # compatibility-SID write grant into the tool-readable state tree.
            denied = [ace for ace in existing if ace[1:-1].split(';')[0] == 'D']
            updated = header + ''.join([*denied, *private])
            for package in sorted(state_writer_sids(self.ledger)):
                updated = add_package_ace(updated, package, Access.READ_WRITE)
            if updated != current:
                windows_api.set_handle_dacl(handle, updated)
        finally:
            windows_api.close_handle(handle)

    def _grant_state(self, package, user, root_handle):
        writers = state_writer_sids(self.ledger)
        root = windows_state.object_location(root_handle)
        for path in state_objects():
            handle = self._state_handle(path)
            try:
                if not root.contains(windows_state.object_location(handle)):
                    raise windows_api.WindowsApiError(f'State object resolved outside the managed tree: {path!r}')
                current = windows_api.handle_dacl_sddl(handle)
                errors = state_acl_errors(current, user, writers)
                if errors:
                    raise windows_api.WindowsApiError(path + ': ' + '; '.join(errors))
                if not grants_access(current, package, Access.READ_WRITE):
                    updated = add_package_ace(current, package, Access.READ_WRITE)
                    if not grants_access(updated, package, Access.READ_WRITE):
                        raise windows_api.WindowsApiError('state permissions deny the recorded runtime: ' + path)
                    windows_api.set_handle_dacl(handle, updated)
            finally:
                windows_api.close_handle(handle)

    def _ungrant_state(self, root, package):
        # Parents precede descendants: removing an explicit parent grant first
        # revokes its inherited copies; protected children have explicit grants.
        for path in state_objects(root):
            self._ungrant_path(path, package)

    def _record_entry(self, key, entry):
        workspaces = dict(self.ledger.get("workspaces", {}))
        if entry is None:
            workspaces.pop(key, None)
        else:
            workspaces[key] = entry
        updated = {**self.ledger, "workspaces": workspaces}
        save_ledger(updated)
        self.ledger.clear()
        self.ledger.update(updated)

    # -- Backend --
    def apply(self, plan: Plan, definition: Definition) -> list[Check]:
        try:
            with self._transaction():
                return self._apply(plan, definition)
        except (windows_api.WindowsApiError, OSError, ValueError) as error:
            return [Check('apply', 'fail', str(error))]

    def _apply(self, plan: Plan, definition: Definition) -> list[Check]:
        checks: list[Check] = []
        try:
            key = workspace_key(definition.workspace)
            previous = self.ledger.get("workspaces", {}).get(key)
            checked_plan = build_plan(definition, previous)
            if not checked_plan.applicable or plan.profile != checked_plan.profile:
                return [Check("plan", "fail", "; ".join(checked_plan.errors)
                              or "profile does not match workspace")]
            # Retry this key without discarding a second recovery record for
            # the same object. Independent workspaces retain all their grants.
            if any(other != key for other in recovery_keys_for(self.ledger, key)):
                return [Check('plan', 'fail', 'Finish or remove incomplete workspace setup first')]
            user = windows_api.current_user_sid()
            # Configuration is user-owned and shared by workspace profiles.
            # Preserve its DACL so configuring one workspace cannot revoke the
            # others. New directories start private; only recorded read grants
            # are added below. Credentials block inheritance before any grant.
            os.makedirs(paths.loki_config_dir(), mode=0o700, exist_ok=True)
            os.makedirs(paths.loki_state_dir(), mode=0o700, exist_ok=True)
            errors = configuration_path_errors()
            if errors:
                raise windows_api.WindowsApiError("; ".join(errors))
            self._private_directory(paths.credential_directory(), user)
            # Persist recovery coverage BEFORE changing any grant. On a failed
            # or interrupted apply, every old/new path remains recorded, and
            # the startup gate refuses the pending entry. This is not a rollback
            # or a claim of power-loss durability.
            recovery = {workspace_key(g.path): g for g in entry_grants(previous or {})}
            recovery.update({workspace_key(g.path): g for g in definition.grants})
            pending = ledger_entry(definition.workspace, checked_plan.profile,
                                   list(recovery.values()))
            pending["pending"] = True
            self._record_entry(key, pending)
            package = self._ensure_profile(checked_plan.profile)
            checks.append(Check("profile", "pass", package))
            if any(grant.origin == 'state' for grant in definition.grants):
                self._prepare_state(user)
            for change in checked_plan.changes:
                if change.kind == "remove":
                    old = next(grant for grant in entry_grants(previous or {}) if grant.path == change.path)
                    if old.origin == 'state':
                        self._ungrant_state(change.path, package)
                    else:
                        self._ungrant_path(change.path, package)
                    checks.append(Check(f"ungrant {change.path}", "pass"))
            for grant in definition.grants:
                # One handle names the directory for the containment check, the
                # DACL read and the DACL write.  The plan above is a pre-flight
                # on transient handles; this is the check that the write is
                # bound to, so a junction swapped in since planning cannot turn
                # a refused path into a granted one.
                handle = windows_api.open_directory_for_acl(grant.path)
                try:
                    errors = handle_path_errors(
                        handle, grant.path, grant.access, origin=grant.origin)
                    if errors:
                        raise windows_api.WindowsApiError("; ".join(errors))
                    if grant.origin == 'state':
                        self._grant_state(package, user, handle)
                    else:
                        self._grant_path(handle, grant.path, grant.access, package)
                finally:
                    windows_api.close_handle(handle)
                checks.append(
                    Check(f"grant {grant.path}", "pass", grant.access.value))
            self._record_entry(key, ledger_entry(
                definition.workspace, checked_plan.profile, definition.grants))
        except (windows_api.WindowsApiError, OSError, ValueError) as error:
            return checks + [Check("apply", "fail", str(error))]
        return checks + [Check("ledger", "pass", ledger_path())]

    def verify(self, definition: Definition) -> list[Check]:
        return windows_verify.verify_workspace(self.ledger, definition.workspace)

    def uninstall(self, blob: dict) -> list[Check]:
        requested = list(blob.get('workspaces', {}))
        try:
            with self._transaction():
                return self._uninstall(requested)
        except (windows_api.WindowsApiError, OSError, ValueError) as error:
            return [Check('uninstall', 'fail', str(error))]

    def _uninstall(self, requested) -> list[Check]:
        checks: list[Check] = []
        for key in sorted(requested):
            entry = self.ledger.get('workspaces', {}).get(key)
            if entry is None:
                continue
            profile = str(entry.get("profile", ""))
            try:
                # Revocation is retryable. Keep all paths until every removal
                # and profile deletion succeeds; a failed attempt is not an
                # empty/successful installation.
                self._record_entry(key, {**entry, "pending": True})
                package = windows_api.derive_app_container_sid(profile)
                for grant in entry_grants(entry):
                    if grant.origin == 'state':
                        self._ungrant_state(grant.path, package)
                    else:
                        self._ungrant_path(grant.path, package)
                    checks.append(Check(f"ungrant {grant.path}", "pass"))
                windows_containers.delete_app_container_profile(profile)
                self._record_entry(key, None)
                checks.append(Check(f"profile {profile}", "pass", "removed"))
            except (windows_api.WindowsApiError, OSError, ValueError) as error:
                checks.append(Check(f"uninstall {key}", "fail", str(error)))
        return checks


class UnavailableBackend:
    """Refuses every operation: the setup tool is Windows-only."""

    def _refuse(self, *_args, **_kwargs):
        raise windows_api.WindowsUnavailableError(
            "the Windows setup editor runs on Windows only")

    apply = _refuse
    verify = _refuse
    uninstall = _refuse


def backend_for(ledger: dict) -> Backend:
    if sys.platform != "win32":
        return UnavailableBackend()
    return WindowsBackend(ledger)


# -- the editor ----------------------------------------------------------

UNINSTALL_TITLE = "Uninstall Loki"
UNINSTALL_MESSAGE = (
    "This removes the entire Loki coding agent harness:\n\n"
    "  * every recorded workspace container and its grants\n"
    "  * the AppContainer profiles Loki created\n"
    "  * the access Loki added to your directories\n"
    "  * the recorded workspace list itself\n\n"
    "Your files are not deleted. This cannot be undone from here, and any "
    "workspace will have to be set up again.\n\n"
    "Uninstall everything?"
)


def access_label(access: Access) -> str:
    return "read" if access is Access.READ else "read and write"


def automatic_grants(workspace: str) -> list[Grant]:
    """Workspace write access, and runtime/config reads, as automatic rows.

    TEMP/TMP placement belongs to the launcher. Credentials and setup metadata
    remain private. Owning packages maintain state, but the tool write role is
    granted only to writable workspace/user paths, never managed state.
    """
    # The shared installation selector also supplies protected program objects:
    # do not separately reconstruct bundle paths or infer identity from names.
    programs = windows_state.program_directories(automatic_read=True)
    return [
        Grant(workspace, Access.READ_WRITE, "workspace"),
        Grant(paths.loki_config_dir(), Access.READ, "config"),
        Grant(paths.loki_state_dir(), Access.READ_WRITE, 'state'),
        *(Grant(program, Access.READ, 'runtime') for program in programs),
    ]


def definition_for(workspace: str, previous: dict | None) -> Definition:
    """Build the definition to edit: automatic grants plus recorded user ones."""
    grants = automatic_grants(workspace)
    grants.extend(grant for grant in entry_grants(previous or {})
                  if grant.origin == "user")
    return Definition(workspace, grants)


def _tk():
    """Import Tk lazily.

    ``--verify``, ``--list`` and ``--uninstall`` must work without loading
    tcl/tk -- and on a machine where tkinter is not installed at all -- so the
    import happens only here.
    """
    import tkinter as tk
    from tkinter import filedialog, messagebox
    return tk, filedialog, messagebox


class EditorModel:
    """The editor's decisions, with no widgets attached.

    Every rule the UI obeys is a return value here -- which rows are editable,
    what the pending diff says, whether there are unsaved changes -- so the
    widget layer only renders results and the rules can be tested on any
    platform.
    """

    def __init__(self, ledger: dict, workspace: str, backend: Backend):
        self.ledger = ledger
        self.backend = backend
        self.reload(workspace)

    def reload(self, workspace: str) -> None:
        """Load ``workspace``, discarding pending edits."""
        self.workspace = workspace
        self.key = workspace_key(workspace)
        self.previous = self.ledger.get("workspaces", {}).get(self.key)
        self.definition = definition_for(workspace, self.previous)
        self._saved = list(self.definition.grants)

    @property
    def grants(self) -> list[Grant]:
        return list(self.definition.grants)

    @property
    def dirty(self) -> bool:
        return self.definition.grants != self._saved

    def rows(self) -> list[str]:
        rows = []
        for grant in self.definition.grants:
            origin = "" if grant.origin == "user" else f" [{grant.origin}]"
            rows.append(f"{access_label(grant.access)}: {grant.path}{origin}")
        return rows

    def edit_refusal(self, index: int) -> str | None:
        """Why row ``index`` cannot be changed or removed, or None if it can."""
        grant = self.definition.grants[index]
        if grant.origin == "user":
            return None
        return (f"{grant.path} is shared automatically as "
                f"{access_label(grant.access)} and cannot be changed or "
                "removed here. Use Uninstall to remove everything.")

    def add(self, path: str, access: Access) -> None:
        self.definition.grants.append(Grant(path, access, "user"))

    def set_level(self, index: int, access: Access) -> None:
        grant = self.definition.grants[index]
        self.definition.grants[index] = Grant(grant.path, access, grant.origin)

    def remove(self, index: int) -> None:
        del self.definition.grants[index]

    def plan(self) -> Plan:
        return build_plan(self.definition, self.previous)

    def describe(self) -> str:
        return describe_plan(self.plan())

    def apply(self) -> list[Check]:
        checks = self.backend.apply(self.plan(), self.definition)
        if checks and all(check.status == "pass" for check in checks):
            self.previous = self.ledger.get("workspaces", {}).get(self.key)
            self._saved = list(self.definition.grants)
        return checks

    def verify(self) -> list[Check]:
        return self.backend.verify(self.definition)

    def uninstall(self) -> list[Check]:
        checks = self.backend.uninstall(self.ledger)
        self.reload(self.workspace)
        return checks


def describe_plan(plan: Plan) -> str:
    """The pending change, as text to show before anything is applied."""
    verbs = {"add": "will grant", "remove": "will stop granting",
             "level": "will change"}
    lines = [
        f"  * {verbs.get(change.kind, change.kind)} {change.path} "
        f"({access_label(change.access)})"
        for change in plan.changes
    ]
    if not lines:
        lines.append("  * no changes to grants")
    if plan.warnings:
        lines.append("")
        lines.append("Warnings:")
        lines.extend(f"  ! {warning}" for warning in plan.warnings)
    return "\n".join(lines)


def _check_text(checks: list[Check]) -> str:
    return "\n".join(
        f"{check.status}: {check.name} {check.detail}".rstrip()
        for check in checks)


class Editor:
    """The Tk layer: builds widgets and delegates every decision to the model.

    The dialog modules are injected so a test can drive the widgets with scripted
    answers instead of blocking on a modal window.
    """

    def __init__(self, root, model: EditorModel, tk, filedialog, messagebox):
        self.root = root
        self.model = model
        self.tk = tk
        self.filedialog = filedialog
        self.messagebox = messagebox
        self.status = 1
        self._build()
        self.refresh()

    def _build(self) -> None:
        tk = self.tk
        self.root.title("Loki setup - Windows container")
        self.root.minsize(560, 420)
        tk.Label(self.root, anchor="w", justify="left", text=(
            "Workspace (Browse switches which workspace this window edits):")
        ).pack(fill="x", padx=8, pady=(8, 0))
        workspace_row = tk.Frame(self.root)
        workspace_row.pack(fill="x", padx=8)
        self.workspace_var = tk.StringVar(value=self.model.workspace)
        tk.Entry(workspace_row, textvariable=self.workspace_var,
                 state="readonly").pack(side="left", fill="x", expand=True)
        tk.Button(workspace_row, text="Browse...",
                  command=self.browse).pack(side="left", padx=(4, 0))
        tk.Frame(self.root, height=2, bd=1, relief="sunken").pack(
            fill="x", padx=8, pady=8)
        tk.Label(self.root, anchor="w",
                 text="Accessible directories:").pack(fill="x", padx=8)
        list_frame = tk.Frame(self.root)
        list_frame.pack(fill="both", expand=True, padx=8)
        scrollbar = tk.Scrollbar(list_frame, orient="vertical")
        self.listing = tk.Listbox(list_frame, yscrollcommand=scrollbar.set,
                                  selectmode="browse", exportselection=False)
        scrollbar.config(command=self.listing.yview)
        scrollbar.pack(side="right", fill="y")
        self.listing.pack(side="left", fill="both", expand=True)
        tk.Label(self.root, anchor="w", justify="left", fg="#444444", text=(
            "Automatically shared: this workspace (read and write) and the "
            "Loki runtime bundles and configuration (read).\n"
            f"Always protected and never grantable: "
            f"{paths.credential_directory()} and {paths.loki_state_dir()}")).pack(
                fill="x", padx=8, pady=(4, 8))
        buttons = tk.Frame(self.root)
        buttons.pack(fill="x", padx=8, pady=8)
        for label, command in (("Add...", self.add),
                               ("Modify...", self.modify),
                               ("Delete...", self.delete)):
            tk.Button(buttons, text=label, command=command).pack(side="left")
        actions = tk.Frame(self.root)
        actions.pack(fill="x", padx=8, pady=(0, 8))
        for label, command in (("Apply", self.apply), ("Verify", self.verify)):
            tk.Button(actions, text=label, command=command).pack(side="left")
        tk.Button(actions, text="Uninstall...",
                  command=self.uninstall).pack(side="right")
        tk.Button(actions, text="Close",
                  command=self.root.destroy).pack(side="right")

    def refresh(self, select: int | None = None) -> None:
        self.listing.delete(0, "end")
        for row in self.model.rows():
            self.listing.insert("end", row)
        if select is not None and 0 <= select < self.listing.size():
            self.listing.selection_clear(0, "end")
            self.listing.selection_set(select)

    def selected(self) -> int | None:
        chosen = self.listing.curselection()
        return int(chosen[0]) if chosen else None

    def add(self) -> None:
        path = self.filedialog.askdirectory(
            title="Add an accessible directory", mustexist=True)
        if not path:
            return
        level = self.messagebox.askyesnocancel(
            "Access level",
            f"How much access to {path}?\n\n"
            "Yes = read and write (including deleting files)\n"
            "No = read only\n"
            "Cancel = do not add")
        if level is None:
            return
        self.model.add(path, Access.READ_WRITE if level else Access.READ)
        self.refresh(self.listing.size())

    def modify(self) -> None:
        index = self.selected()
        if index is None:
            return
        refusal = self.model.edit_refusal(index)
        if refusal is not None:
            self.messagebox.showinfo("Not editable", refusal)
            return
        grant = self.model.grants[index]
        access = (Access.READ_WRITE if grant.access is Access.READ
                  else Access.READ)
        self.model.set_level(index, access)
        self.refresh(index)

    def delete(self) -> None:
        index = self.selected()
        if index is None:
            return
        refusal = self.model.edit_refusal(index)
        if refusal is not None:
            self.messagebox.showinfo("Not removable", refusal)
            return
        if not self.messagebox.askokcancel(
                "Remove", f"Stop sharing {self.model.grants[index].path}?"):
            return
        self.model.remove(index)
        self.refresh()

    def browse(self) -> None:
        # Unsaved edits are never dropped silently: apply them, discard them,
        # or stay here.
        if self.model.dirty:
            answer = self.messagebox.askyesnocancel(
                "Unsaved changes",
                "This workspace has unapplied changes.\n\n"
                "Yes = apply them first\nNo = discard them\n"
                "Cancel = stay here")
            if answer is None:
                return
            if answer and not self._apply_current():
                return
        picked = self.filedialog.askdirectory(
            title="Select the workspace this window edits", mustexist=True)
        if not picked:
            return
        self.model.reload(picked)
        self.workspace_var.set(self.model.workspace)
        self.refresh()

    def _apply_current(self) -> bool:
        """Apply the pending plan; False when refused or declined."""
        plan = self.model.plan()
        if not plan.applicable:
            self.status = 1
            self.messagebox.showerror(
                "Refused", "Loki never grants these paths:\n\n" +
                "\n".join(f"  * {error}" for error in plan.errors))
            return False
        if not self.messagebox.askokcancel(
                "Apply",
                f"{plan.workspace}\n\n{self.model.describe()}\n\nApply?"):
            return False
        checks = self.model.apply()
        if not checks or any(check.status != "pass" for check in checks):
            self.status = 1
            self.messagebox.showerror("Apply failed", _check_text(checks))
            return False
        self.messagebox.showinfo("Applied", _check_text(checks))
        self.status = 0
        return True

    def apply(self) -> None:
        self._apply_current()

    def verify(self) -> None:
        self.messagebox.showinfo("Verify", _check_text(self.model.verify()))

    def uninstall(self) -> None:
        if not self.messagebox.askokcancel(
                UNINSTALL_TITLE, UNINSTALL_MESSAGE, icon="warning"):
            return
        checks = self.model.uninstall()
        self.status = 1  # No configured workspace to start after uninstall.
        if any(check.status != "pass" for check in checks):
            self.messagebox.showerror("Uninstall incomplete", _check_text(checks))
        else:
            self.messagebox.showinfo("Uninstalled", _check_text(checks))


def run_editor(workspace: str, ledger: dict, backend: Backend) -> int:
    """Run the Tk editor; 0 when the workspace was applied."""
    tk, filedialog, messagebox = _tk()
    root = tk.Tk()
    editor = Editor(root, EditorModel(ledger, workspace, backend),
                    tk, filedialog, messagebox)
    root.mainloop()
    return editor.status


EXPLORER_KEY = r"Software\Classes\Directory\shell\LokiSetup"
EXPLORER_LABEL = "Loki: configure container here..."


def register_explorer_hook(executable: str) -> str:
    """Register the per-user Explorer verb that opens this editor on a folder.

    HKCU only: no elevation and no machine-wide effect.
    """
    import winreg

    with winreg.CreateKeyEx(
            winreg.HKEY_CURRENT_USER, EXPLORER_KEY, 0,
            winreg.KEY_SET_VALUE) as key:
        winreg.SetValueEx(key, None, 0, winreg.REG_SZ, EXPLORER_LABEL)
        winreg.SetValueEx(key, "Icon", 0, winreg.REG_SZ, executable)
    with winreg.CreateKeyEx(
            winreg.HKEY_CURRENT_USER, EXPLORER_KEY + r"\command", 0,
            winreg.KEY_SET_VALUE) as key:
        winreg.SetValueEx(
            key, None, 0, winreg.REG_SZ, f'"{executable}" --edit "%V"')
    return EXPLORER_KEY


def first_run(ledger: dict) -> int:
    """No arguments: install the Explorer entry, explain it, then edit.

    Windows has no shebang and no shell entry for this tool, so the first run
    has to create its own way to be invoked on a workspace.
    """
    try:
        register_explorer_hook(sys.executable)
    except OSError as error:
        print(f"loki-setup: could not register the Explorer entry: {error}",
              file=sys.stderr)
        return 2
    tk, _filedialog, messagebox = _tk()
    root = tk.Tk()
    root.withdraw()
    messagebox.showinfo(
        "Loki",
        f"Loki added \"{EXPLORER_LABEL}\" to the folder right-click menu."
        "\n\nCreate a directory to use as a workspace, right-click it, and "
        "choose that entry. The editor then chooses which directories that "
        "workspace shares with the model connected to Loki.")
    root.destroy()
    return run_editor(os.path.expanduser("~"), ledger, backend_for(ledger))


# -- command line --------------------------------------------------------

USAGE = (
    "usage: loki-setup [--edit [WORKSPACE]] [--configure WORKSPACE] "
    "[--verify WORKSPACE] [--list] [--uninstall]\n"
    "\n"
    "Windows-only container setup for Loki. With no arguments it registers\n"
    "the folder right-click entry and opens the editor. --configure applies\n"
    "the same plan the editor would, without the editor; --edit opens the Tk\n"
    "editor. Grants are a setup-time property; there is no way to widen a\n"
    "container from a running session.\n"
)


def list_workspaces(ledger: dict) -> int:
    for key, entry in sorted(ledger.get("workspaces", {}).items()):
        print(f"{key}\t{entry.get('profile', '')}")
    return 0


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if sys.platform != "win32":
        # Keep the flag vocabulary out of POSIX entirely: an unknown option
        # must fail here rather than quietly doing nothing.
        print("loki-setup: the Windows setup editor runs on Windows only",
              file=sys.stderr)
        return 2
    if arguments and arguments[0] in ["-h", "--help"]:
        print(USAGE, end="")
        return 0
    try:
        ledger = load_ledger()
    except (OSError, ValueError) as error:
        print(f'loki-setup: cannot read the workspace ledger: {error}', file=sys.stderr)
        return 1
    if not arguments:
        return first_run(ledger)
    mode, rest = arguments[0], arguments[1:]
    if mode == "--list":
        return list_workspaces(ledger)
    backend = backend_for(ledger)
    if mode == "--uninstall":
        checks = backend.uninstall(ledger)
        for check in checks:
            print(f"{check.status}: {check.name} {check.detail}".rstrip())
        return 1 if any(check.status != "pass" for check in checks) else 0
    if mode == "--configure":
        if not rest:
            print("loki-setup: --configure needs a workspace", file=sys.stderr)
            return 2
        # The editor's own plan and apply, so the non-interactive path cannot
        # drift from what the buttons do. No Tk is imported.
        checks = EditorModel(ledger, rest[0], backend).apply()
        print(_check_text(checks))
        return 1 if any(check.status != "pass" for check in checks) else 0
    if mode == "--verify":
        if not rest:
            print("loki-setup: --verify needs a workspace", file=sys.stderr)
            return 2
        definition = definition_for(rest[0], ledger.get(
            "workspaces", {}).get(workspace_key(rest[0])))
        failed = False
        for check in backend.verify(definition):
            print(f"{check.status}: {check.name} {check.detail}".rstrip())
            failed |= check.status == "fail"
        return 1 if failed else 0
    if mode == "--edit":
        workspace = rest[0] if rest else os.path.expanduser("~")
        return run_editor(workspace, ledger, backend)
    print(USAGE, end="", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
