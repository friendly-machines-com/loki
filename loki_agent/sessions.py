"""Per-conversation state.

A Session holds everything one conversation owns: its virtual cwd, the
active provider connection, the transcript, todos, and chat-log
bookkeeping.  Front-ends pass it along explicitly; terminal and headless
modes use exactly one for the life of the process.
"""

from __future__ import annotations

import os
import sys
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, TYPE_CHECKING

from . import diagnostics
from .response_headers import Store
from .settings import CompactionSettings
from .selections import Routes
from .lifetimes import finish_cleanup

if TYPE_CHECKING:
    from .mcp_tools import McpConnections
from .usages import ContextTracker


def conversation_id_for_path(path: str) -> str:
    """Recover the provider's persistent conversation partition, not file authority.

    This boundary receives the selected pathname, including arbitrary explicit
    filenames. The native leaf view is needed only to recover the UUID carried
    by Loki's generated log-name grammar after a restart; a saved identity field
    cannot select this partition. Other filenames retain the existing UUID5 of
    their exact spelling. Neither branch changes the filesystem operand.
    """
    _directory, name = os.path.split(path)
    if name.startswith("chat-") and name.endswith(".json"):
        chat_id = name[len("chat-"):-len(".json")]
        # Terminal chats use a bare UUID; ACP-created chats use "loki-UUID".
        candidate = (
            chat_id[len("loki-"):]
            if chat_id.startswith("loki-") else chat_id)
        try:
            return str(uuid.UUID(candidate))
        except ValueError:
            pass
    # Explicitly named chat files still need the same partition after resume.
    # uuid5 avoids sending the absolute path itself to the model service.
    return str(uuid.uuid5(uuid.NAMESPACE_URL, path))


@dataclass
class Session:
    # "Virtual" cwd: base for resolving relative tool input.  The process
    # cwd never changes; subprocesses get an explicit cwd= argument.
    shell_cwd: str = ""
    previous_shell_cwd: str = ""
    # History belongs to the frontend's initially selected workspace, not the
    # fixed process cwd or the mutable tool cwd. The terminal binds this at
    # startup and ACP at session admission. /cd and saved shell_cwd never move
    # it. It is runtime ownership, not authority loaded from saved JSON; explicit
    # log pathnames still select that exact file. No derived directory cache.
    workspace_cwd: str = field(default="", kw_only=True)

    # RuntimeConfig, or None before startup config is applied.
    runtime_config: Any = None
    routes: Routes = field(default_factory=Routes, kw_only=True)
    # Both ordinary replies and explicit compaction can add checkpoints. Borrow
    # the user's startup policy across model changes and transcript replacement;
    # neither a connection descriptor nor saved session_state grants permission.
    compaction_settings: CompactionSettings = field(default_factory=CompactionSettings, kw_only=True)
    # The single-session inference runtime owns this diagnostic store. It is
    # deliberately not serialized or replaced when switching conversations.
    response_headers: Store = field(default_factory=Store)
    # Saves also run outside the turn callback, and retries must report before
    # the turn has an outcome. Borrow the frontend's reporter for this runtime,
    # never from saved state. Headless processes and unopened ACP workers log.
    report: Callable = field(default=diagnostics.report, kw_only=True, repr=False, compare=False)
    # A conversation preference, distinct from the selected model's
    # capabilities. None follows each model's own default. An unsupported
    # concrete value remains dormant so it can become active again after a
    # later model change.
    reasoning_effort_preference: str | None = None
    # Thinking controls, same convention: None means "no choice" and an
    # inapplicable saved value stays dormant until it applies again.
    thinking_mode: str | None = None
    thinking_budget: int | None = None
    reasoning_retention: str = "default"
    # Readable-output display preference. Observation only: it never
    # selects computation.
    reasoning_traces: str = "off"

    # Async request-time credential authority. Top-level processes install a
    # local broker; workers and subagents install a delegated client.
    credential_authority: Any = None
    # Only the terminal installs live MCP clients, from supervisor metadata.
    # Provider connection and transcript restoration cannot reconstruct them.
    mcp_connections: McpConnections | None = None

    # Read-before-write records belong to this live conversation, not saved
    # JSON or the process. Replacing its transcript invalidates them.
    file_observations: dict = field(default_factory=dict)
    transcript_items: list = field(default_factory=list)
    context_usage: ContextTracker = field(default_factory=ContextTracker)
    # Per-item diagnostics for the latest ordinary reply, not the aggregate
    # counts reconstructed by ContextTracker. Retain the decoded table read-only
    # until another reply or a new context replaces it, never across resume.
    latest_usage_attribution: dict | None = field(default=None, init=False, repr=False)
    session_todos: list = field(default_factory=list)
    session_toolsets: list = field(default_factory=list)

    session_state: dict = field(default_factory=dict)
    chat_log_path: str | None = None
    chat_log_dirty: bool = False
    # Dirty describes RAM, not whether another process has saved. A session
    # expects the bytes it loaded or published (None for a new, absent log).
    # Only loading, allocating, or successfully replacing its log changes this.
    chat_log_revision: bytes | None = None
    # One opaque identity belongs to one conversation. It is derived again
    # from persistent chat identity on resume rather than trusting an
    # arbitrary value in the chat log. A nonpersistent runtime keeps this
    # fresh in-memory value for its own lifetime. Provider request builders
    # may use it only where their protocol defines conversation-scoped state.
    #
    # This is not x-codex-turn-state: that routing token is created afresh for
    # every logical user turn.
    conversation_id: str = field(
        default_factory=lambda: str(uuid.uuid4()))

    # "normal" / "explore" / "plan" / "edit"
    agent_mode: str = "normal"
    last_instructed_agent_mode: str | None = None

    # Only internal subagents inherit an agent-tree identity. Roots derive it
    # from conversation_id, so new/load operations follow persistent chat
    # identity rather than process lifetime. Subagents are not resumable and
    # receive this non-secret ID explicitly from their owner, not saved logs.
    delegated_root_conversation_id: str | None = None

    # Delegation depth is runtime ownership state, not transcript state. Root
    # terminal and ACP sessions start at zero; an internal subagent entrypoint
    # installs the explicit depth delegated by its parent.
    subagent_depth: int = 0

    # Launch permission shared by jobs and hooks until this runtime exits.
    # Provider configuration and restored transcripts do not own that authority.
    allow_abstract_unix: bool = field(default=False, kw_only=True)

    # JobManager, created on first use.
    job_manager: Any = None
    # Runtime shutdown is not a turn cancellation or a closed Store: cleanup
    # still needs both while new tools/hooks must already be inadmissible.
    # A worker EOF also ends this Session before its credential client closes.
    _closing: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        if not self.shell_cwd:
            self.shell_cwd = os.getcwd()
        if not self.previous_shell_cwd:
            self.previous_shell_cwd = self.shell_cwd
        if not self.workspace_cwd:
            self.workspace_cwd = self.shell_cwd

    @property
    def active(self):
        if self._closing:
            return False
        from .credential_capabilities import CredentialClient
        authority = self.credential_authority
        return not isinstance(authority, CredentialClient) or not authority.closed

    def begin_close(self):
        self._closing = True
        if self.mcp_connections is not None:
            self.mcp_connections.disconnect_all()
        if self.job_manager is not None:
            self.job_manager.begin_close()

    def require_active(self):
        if not self.active:
            raise RuntimeError('This conversation has closed')

    async def close_state(self):
        """Retire resources after the operation owner joined prompts and launches."""
        async def retire():
            try:
                if self.mcp_connections is not None:
                    await self.mcp_connections.settle()
            finally:
                try:
                    if self.job_manager is not None:
                        await self.job_manager.aclose()
                finally:
                    try:
                        await self.response_headers.save_on_exit(report=self.report)
                    finally:
                        self.response_headers.close()

        try:
            self.begin_close()
        finally:
            # Final manager/Store retirement has one owner and must survive
            # further cancellation, including when synchronous revocation failed.
            await finish_cleanup(retire(), preserve_failure=sys.exc_info()[0] is not None)

    @property
    def root_conversation_id(self) -> str:
        return self.delegated_root_conversation_id or self.conversation_id

    @property
    def model(self) -> str:
        if self.runtime_config is None:
            return ""
        return self.runtime_config.model

    @property
    def audio_formats(self):
        # Staging, submission and Read must each consult the live selection:
        # a recording can outlast the connection that accepted it.
        config = self.runtime_config
        return config.chat_provider.audio_formats if config else frozenset()

    def context_snapshot(self, *, live=False):
        config = self.runtime_config
        if config is None:
            identity, capacity = None, None
        else:
            provider = config.chat_provider
            identity = (
                provider.kind, provider.provider_id or provider.provider_name,
                provider.chat_url, config.model,
            )
            capacity = config.context_capacity
        return self.context_usage.snapshot(
            self.transcript_items, identity, capacity, live=live)

    def replace_transcript(self, transcript, todos, toolsets, state, path, *, revision=None):
        if self.mcp_connections is not None:
            self.mcp_connections.disconnect_all()
        self.file_observations.clear()
        self.transcript_items = transcript
        self.latest_usage_attribution = None
        self.session_todos = todos
        self.session_toolsets = toolsets
        self.session_state = dict(state)
        self.conversation_id = conversation_id_for_path(path)
        # The path as given: Loki never normalises or resolves a filesystem
        # operand -- never, for any purpose.
        self.chat_log_path = path if path else None
        self.chat_log_revision = revision
        self.chat_log_dirty = False
        self.last_instructed_agent_mode = None


def default_session() -> Session:
    return Session()
