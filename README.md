# Loki

Loki is a coding assistant you give tasks in ordinary language. It connects to a
large language model (LLM) that can inspect your project, edit files, and run commands.
You can use it in a terminal or an editor; both use the same agent.

**Its actions are real.** It does not ask for approval before every command or
file change. Keep backups or use version control, review its work, and run it in
an appropriately isolated environment. Your requests and project content can be
sent to the LLM service you select, which may charge for their use.

New to Loki? Follow [Start here](#start-here) through your first task. You do not
need a settings file, hooks, or knowledge of model protocols to get started.

**Guide:** [Everyday use](#everyday-use) | [Use an editor](#use-loki-in-an-editor)

**Reference:** [Connections and models](#connections-and-models) |
[Settings](#settings) | [Compaction](#context-compaction) | [Hooks](#hooks) |
[Skills](#skills) | [Status and accounts](#status-and-account-controls) |
[Troubleshooting](#troubleshooting-and-diagnostics) |
[Developer reference](#developer-reference)

## Start here

The walkthrough uses a new demo directory, not your existing project. A new
folder is **not** a sandbox: on POSIX, use a disposable virtual machine for tool
isolation, and follow the steps inside it. Do not give that VM writable access to
your host's home directory or unrelated projects. Loki does not create the VM for
you. A suitably configured container is another option, but not as secure as a VM.

On Windows, follow [Windows installation](#windows-installation) before
continuing to step 2. The Windows setup uses AppContainer isolation.

### 1. Get Loki

For the POSIX source checkout, you need:

- Python **3.11.10 or later**; if using Python 3.12, **3.12.4 or later**.
- **Bash** and **ripgrep** (`bash` and `rg`) installed and available on `PATH`.
- **Git** to download the source. No Python runtime packages need installing.
- An interactive terminal; Linux with foot is tested.

Install missing prerequisites using your operating system's installation tools.
The POSIX examples below use **Bash**; start `bash` first if you normally use a
different shell. Check the commands are available:

```bash
python3 --version
bash --version
rg --version
git --version
```

Download the source and remember the launcher location:

```bash
mkdir -p "$HOME/src"
git clone https://github.com/friendly-machines-com/loki.git "$HOME/src/loki"
LOKI="$HOME/src/loki/loki.py"
```

If you already have a checkout, skip the clone and set `LOKI` to its `loki.py`.
`LOKI` is just a shell variable used by this guide, not an application setting.
Keep this terminal open for the following steps. In a new terminal, set the
variable again or use the launcher's full path.

Of course, having the loki directory itself be writable by the remote host
would be a terrible idea.  Make it read-only.

### 2. Connect an AI account

Choose **one** way to connect. ChatGPT and Claude subscriptions are separate
from API billing. See [Connections and models](#connections-and-models) for
other providers and custom endpoints.

#### Option A: ChatGPT subscription

If your ChatGPT account supports this connection, log in before starting Loki.

**In Bash:**

```bash
"$LOKI" auth login openai
```

**In PowerShell, after Windows installation:**

```powershell
& $LOKI auth login openai
```

Follow the URL and browser instructions printed by the command. On a headless
or remote machine, use the same command with `--device-code`; your ChatGPT
account or workspace must allow device-code login.

#### Option B: Claude subscription

If your Claude account supports this connection, log in before starting Loki.

**In Bash:**

```bash
"$LOKI" auth login anthropic
```

**In PowerShell, after Windows installation:**

```powershell
& $LOKI auth login anthropic
```

Follow the browser instructions. The browser must be able to reach the
machine running Loki; this login has no device-code option.

#### Option C: Provider API key

Obtain an API key from your provider and arrange any required billing. For
example, OpenAI API keys are managed at
[platform.openai.com/api-keys](https://platform.openai.com/api-keys).
This example supplies an OpenAI API key without putting its value in a shell
command or this repository.

**In Bash:**

```bash
read -r -s -p 'OpenAI API key: ' OPENAI_API_KEY
printf '\n'
export OPENAI_API_KEY
```

**In PowerShell:**

```powershell
$key = Read-Host 'OpenAI API key' -AsSecureString
$env:OPENAI_API_KEY = [System.Net.NetworkCredential]::new('', $key).Password
Remove-Variable key
```

The variable must be set in the terminal that starts Loki. Do not paste the key
into the conversation or commit it to a file in your project. For the Anthropic
API, use `ANTHROPIC_API_KEY` with a key from the
[Claude Console](https://platform.claude.com/); a Claude subscription alone
does not grant Loki API access.

### 3. Open a project and select a model

Create a demo directory **outside the Loki checkout**. Later, substitute your
real project for the demo directory.

**In Bash:**

```bash
mkdir -p "$HOME/projects/loki-demo"
cd "$HOME/projects/loki-demo"
"$LOKI"
```

**In PowerShell:**

Configure each Windows project with `loki-setup` before opening it. Start Loki
from its installation folder (`dist\loki` below) and pass the project with
`--shell-cwd`. Keep the installation outside directories you allow Loki to
modify.

```powershell
New-Item -ItemType Directory -Force "$HOME\projects\loki-demo" | Out-Null
& "$HOME\src\loki\dist\loki-setup\loki-setup.exe" --configure "$HOME\projects\loki-demo"
Set-Location "$HOME\src\loki\dist\loki"
& $LOKI --shell-cwd "$HOME\projects\loki-demo"
```

You are now typing **inside Loki**, not in your shell. Enter:

```text
/model
```

Choose your connection, then a model:

- **ChatGPT subscription:** choose **OpenAI ChatGPT subscription**.
- **Claude subscription:** choose **Anthropic subscription**.
- **API key:** choose the API provider whose key you supplied.

If Loki asks where it may send your credentials, approve only the service you
intend to use.

Starting disconnected is normal until you make this selection. Check the
status area's model and working directory before asking it to work.

### 4. Try a first task

**Inside Loki**, enter this question and press Enter:

```text
What files are in this folder?
```

A message ending in `?` is handled as a read-only question for that turn. Loki
can inspect files but cannot use action tools such as Bash or file editing.

Next, give it a small instruction, **not a question**:

```text
Create hello.sh that prints "Hello from Loki", and run it with Bash.
```

Loki chooses the tools needed for the task, applies changes, and reports the
result. Read its response and open `hello.sh` in your editor to inspect what it
created. Do not assume an agent's success claim is sufficient verification.

Press **Ctrl+C** if you need to stop a running response. At the idle Loki prompt,
enter `/quit` to return to your shell. You can then check the result yourself:

```bash
bash hello.sh
```

In PowerShell, use the script's project pathname:

```powershell
bash "$HOME\projects\loki-demo\hello.sh"
```

It should print `Hello from Loki`. If it does not, reopen the conversation and
give Loki the actual error rather than starting over without that evidence.

In a Git project, review `git status --short` and `git diff` after a task. New,
untracked files appear in `git status` but not in ordinary `git diff`; open
those files too. The empty demo folder need not be a Git repository.

### 5. Return to the conversation

Start Loki as in [step 3](#3-open-a-project-and-select-a-model), using the same
project and adding `--resume` to open the saved-chat picker.

**In Bash:**

```bash
"$LOKI" --resume
```

**In PowerShell:**

```powershell
Set-Location "$HOME\src\loki\dist\loki"
& $LOKI --shell-cwd "$HOME\projects\loki-demo" --resume
```

Choose the conversation by number. To open a specific chat without the picker,
see [Saved conversations](#saved-conversations).

Supply API-key variables again when starting from a new shell. Subscription
login is stored separately. A saved connection may require confirmation before
use.

You now have the basic loop: **describe a task, watch it work, inspect the
changes, verify the result, and give feedback**. The remaining sections explain
controls and optional features; they are not prerequisites for a first task.

## Windows installation

Use Windows **11 24H2 (build 26100) or later**, or **Windows Server 2025 or
later**. The AppContainer setup applies to desktop applications.

The source-build route below requires Python **3.12.4 or later**, Git,
**ripgrep 15** (`rg.exe`), and **Bash** (`bash.exe`, for example from Git for
Windows). PowerShell and `cmd.exe` are not substitutes for the Bash executable
used by Loki's tools. Ensure these programs are on the launching terminal's
`PATH`; restart a terminal or editor after changing it.

**In PowerShell:**

```powershell
python --version
rg --version
bash --version
git --version
New-Item -ItemType Directory -Force "$HOME\src" | Out-Null
git clone https://github.com/friendly-machines-com/loki.git "$HOME\src\loki"
Set-Location "$HOME\src\loki"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install "pyinstaller==6.16.0"
.\.venv\Scripts\python.exe -m PyInstaller --noconfirm --clean --onedir --console --name loki loki.py
.\.venv\Scripts\python.exe -m PyInstaller --noconfirm --clean --onedir --console --name loki-acp loki-acp
.\.venv\Scripts\python.exe -m PyInstaller --noconfirm --clean loki-setup.spec
$LOKI = "$HOME\src\loki\dist\loki\loki.exe"
Set-Location "$HOME\src\loki\dist\loki"
```

These are the executable bundles built by the Windows CI workflow. Stop and fix
any build error before continuing. Keep the complete `dist\loki`,
`dist\loki-acp`, and `dist\loki-setup` directories, including their supporting
files; copying just the `.exe` files is insufficient. If you already have these
built bundles, use their actual locations instead of rebuilding.

### Windows workspace setup

Continue with [step 2: connect an AI account](#2-connect-an-ai-account), then
follow the PowerShell instructions in [step 3](#3-open-a-project-and-select-a-model)
to configure and open a project.

To check an existing workspace or edit its grants, use its actual directory:

```powershell
& "$HOME\src\loki\dist\loki-setup\loki-setup.exe" --verify "$HOME\projects\loki-demo"
& "$HOME\src\loki\dist\loki-setup\loki-setup.exe" --edit "$HOME\projects\loki-demo"
```

`--configure` is noninteractive; `--edit` opens the permissions editor. Running
`loki-setup` without arguments does not configure the current project for you.
Keep workspaces separate from the Loki deployment, interpreter, credentials,
configuration, and state directories; writable grants overlapping protected
storage are refused.

Windows tool scratch files use `<workspace>\.loki\tmp` through `TEMP` and `TMP`.
Loki creates that directory as needed but does not clean it automatically; remove
unneeded contents between runs.

## Everyday use

### Asking, planning, and making changes

You do not need to invoke tools such as Glob, Grep, or Edit yourself. Tell Loki
the outcome you want. For example:

- "Find where configuration is loaded and explain it. Do not change files."
- "Plan a fix for this error before implementing anything."
- "Implement that plan, run the relevant tests, and show what changed."
- "Search the web for the library's documentation and check this usage."

Loki can search files and text, read and edit files, run Bash commands, search
and fetch web pages, delegate exploration to helper agents, and maintain a task
list. A Bash invocation is ephemeral: changes to its shell state do not become
persistent application state. Use `/cd` to change the working directory.

Questions and instructions are distinct. A message ending in `?`, or containing
the literal `what?` without regard to case, restricts the whole turn to
read-only tools. This includes refusing Bash even for a command such as
`git diff`. To request an action, give an instruction such as "Run git diff and
summarize it" rather than "Can you run git diff?". The next message gets a fresh
decision.

Loki validates tool input, repairs some unambiguous formatting mistakes, and
reports corrections. Other invalid calls are rejected. Neither these checks nor
a read-only mode replace operating-system isolation.

### Terminal controls and modes

- **Enter** submits the input.
- **Shift+Enter** inserts a newline when supported by the terminal. Pasting
  multiline text is another option.
- **Up/Down** browse earlier user inputs.
- **Ctrl+C** requests cancellation of the current work or input. In a startup
  picker it can cancel startup; it is not a universal "quit and undo" key.
- **`/quit`** exits from the idle prompt. Cancel running work first if needed.
- **Ctrl+D** on empty input ends the session.
- **Shift+Tab** cycles modes for the **next** turn; it does not change work
  already in progress. Watch the `mode` field in the status area.

Modes are:

- **`normal`:** answer or act according to the request.
- **`explore`:** inspect and answer with read-only tools, without editing project files.
- **`plan`:** inspect and produce a plan; updating the todo list is allowed.
- **`edit`:** implement requested changes and verify them.

The status area shows the selected service/model, context measurement, working
directory, current activity, and available commands. `/ps` is bold while jobs
are running; `/compact` is bold while compaction is executing.

### Working directory and commands

Slash commands are entered **inside Loki**. Command-line options such as
`--resume` are passed when starting it **from your shell**. For startup options,
run `"$LOKI" --help` in Bash or `& $LOKI --help` in PowerShell.

- `/pwd` shows the directory used for relative file paths and Bash commands.
- `/cd` changes that directory to your home directory.
- `/cd DIR` changes it to `DIR`. For example, `/cd src` selects `src` under
  the directory shown by `/pwd`.
- `/cd -` goes back to the previous directory, so you can return after a
  temporary switch. Use `/cd ./-` for a child directory named `-`.
- `!command` runs a shell command directly, without asking the model to generate
  it. For example, `!bash hello.sh` runs the demo from the walkthrough.
  The result is sent to the model as well.
- `/model` selects a connection/model; switching does not discard the chat.
- `/todo` displays the current task list, including while the agent works.

A `cd` inside a Bash command affects only that call. Use `/cd` to change the
working directory for later calls.

`--shell-cwd DIR` sets the working directory at startup.

On Windows, choose a directory permitted by your
[workspace setup](#windows-workspace-setup).

Most successful Bash stdout, Read file bodies, and loaded Skill instructions
are hidden from automatic terminal display by default, but the model still
receives them. Errors, stderr and status notes remain visible. Use `!command`,
`/ps ID`, or [display settings](#tool-output-display) when you need the output
yourself. Ask Loki to summarize its evidence, not merely assert that it ran a
command.

### Images

Use `/image PATH` to stage a PNG, JPEG, GIF, or WebP image for the next prompt.
Relative paths use the directory shown by `/pwd`. Everything after `/image ` is
one filename: use `/image screen shot.png` without quotes. Repeat the command to
stage several images. In the terminal, you can send an empty prompt to submit
just the images. In an editor, include text in the prompt.

Each image is limited to **20 MiB** and is snapshotted when staged, so later
changes to the file do not change what is sent. The selected model must support
image input. See [queued input](#queued-input) to inspect or remove staged
images.

The model can also use Read on a local image during a turn. That sends the
snapshot immediately as visual tool-result content, with the same formats and
size limit; no extra user prompt is needed. The terminal, editor, and replay
show a short notice while the model request and saved conversation retain the
image. Image type is detected from file signatures. Read's line offset/limit
apply only to text. Loki does not capture the terminal framebuffer or perform
local OCR, resizing, or pixel decoding.

### Audio input

Select a model marked `audio` in `/model`. Stage a recording in the terminal
or editor, then send your question:

```text
/audio rehearsal take 2.wav
Which instrument comes in after the piano?
```

As with `/image`, enter the filename without quotes. On POSIX, relative paths
use the directory shown by `/pwd`. On Windows, use an absolute path for `/audio`.
You can stage recordings and images in any order. In the terminal, send an
empty prompt to submit just the attachments. Each file must be at most
**20 MiB**. Read can send a recording during a turn without another prompt.

- OpenAI Chat Completions: WAV and MP3.
- OpenAI Responses (including Codex): WAV, MP3, and audio-only M4A, Ogg and
  WebM. Loki rejects containers when it cannot identify the audio tracks.

The model must advertise audio **input** on that connection. A generic
attachment flag is not enough. For a manually configured named connection,
set `input_modalities = ["text", "audio"]` only if the endpoint supports it.
Loki does not transcribe, convert or split files. Provider limits on duration
and total decoded audio can apply even to small compressed files.

The saved conversation contains the recording itself. The terminal and editor
show a placeholder. If you switch to a connection that cannot accept the
recording, Loki sends an omission notice instead. Switching back restores
access to recordings still in the active context.

### Background jobs

Ask for work to run in the background when appropriate, then inspect it with:

```text
/ps
/ps all
/ps ID
/ps stop ID
/ps kill ID
```

Replace `ID` with the job's identifier. `/ps` lists running, starting, and failed
jobs, oldest first; `/ps all` includes finished jobs. `/ps ID` shows status and
recent stdout/stderr. `stop` requests graceful termination; `kill` forces it.

These terminal controls work while a turn is running and during pickers or
confirmations. They do not wait behind a model response. `/ps` is not an ACP
command. Job listings report the working directory captured at launch.

### Queued input

The terminal can accept input while the agent is busy. Ordinary prompts wait in
send order; monitor commands can answer immediately.

```text
/queue
/queue texts
/queue images
/queue audio
/queue media
/queue texts delete ID
/queue texts edit ID REPLACEMENT TEXT
/queue texts move ID before OTHER_ID
/queue texts move ID end
/queue images delete ID
/queue images move ID before OTHER_ID
/queue images move ID end
```

`txt` and `img` are aliases for `texts` and `images`. IDs identify entries, not
positions: they survive edits/moves, are not reused after removal, and differ
even for identical submissions. Both entries in a move must still be pending;
stale IDs cannot accidentally modify a replacement entry. Successful edits
re-list the queue. The same `delete` and `move` commands work with `audio`
and `media`. Use `/queue media` to reorder images and recordings together.
To replace an attachment, delete it and stage the new file.

`/todo`, `/ps`, `/queue`, `/status` (including `--json`, `all`, and `save`), and
read-only `/account CONTROL` requests answer while a turn is running. Delayed
answers appear separately as they complete, without becoming model input.
Interactive `/account` and `/account CONTROL ACTION` requests wait for the turn
to finish. In ACP, wait for the current prompt before issuing these commands;
editor input queueing also depends on the client.

### Saved conversations

Loki saves and lists chats in `.loki/chats` under the workspace you opened. In
the terminal, that is the directory selected by `--shell-cwd`, or the directory
you started from if you omitted it. In an editor, it is the workspace selected
by the editor. The picker lists chats for that workspace even after `/cd`.

Logs retain the selected model, connection settings and other session state,
**not credential values**. They can still contain sensitive project data.

Loki saves each model response and each tool result before starting the next
operation. It does not save individual pieces of a streaming reply. If a turn
stops during a tool call, the saved chat shows an error for the missing result.
**Check what the tool did before retrying.** It may already have changed files
or other state. Reopening the chat does not run the tool again.

If another Loki session saves a newer version of the same chat, an older
session cannot overwrite it. Its unsaved work stays in memory: copy it before
reopening the chat. Loki waits for other writers of the same chat using a
`.lock` file beside the log. Other chats can save at the same time. This
lock does not prevent changes by external editors.

Start Loki with `--resume` to open the picker. If you used `--shell-cwd`, pass
the same workspace again. To open a particular chat, pass its saved ID with
`-r ID`, or an explicit log file path with `-r PATH`. The equivalent long forms
are `--resume=ID` and `--resume=PATH`.

For example, follow the [PowerShell launch steps](#3-open-a-project-and-select-a-model)
and use this as the final command, replacing `chat-ID.json` with your log's
filename:

```powershell
& $LOKI --shell-cwd "$HOME\projects\loki-demo" -r "$HOME\projects\loki-demo\.loki\chats\chat-ID.json"
```

Supply the connection's credentials again when necessary. Loki asks before
using saved endpoints; missing credentials do not erase the saved connection.
Changing the model preserves the conversation, though provider-specific
reasoning data may not transfer between models. If the active context contains
an opaque compaction checkpoint, Loki refuses a connection or model that cannot
replay it. An incompatible catalog refresh does not replace the saved choice.

`LOKI_*` connection settings initialize new sessions. On resume they temporarily
override the saved connection; choosing a different model updates the saved
choice. Older savefile formats are not automatically migrated. Current Loki
loads schema v4 and compacted schema v5 logs; [compaction](#context-compaction)
does not delete the archived history.

## Use Loki in an editor

An ACP client is an editor component that starts Loki and exchanges tasks and
results with it. You normally configure **the `loki-acp` launcher**, not
`loki.py`. Model selection, tools, saved chats and compaction are the same agent
features, presented through the editor's interface.

Loki saves your message and any staged attachments before it asks the model for a
reply. If that save fails, Loki reports the error and does not send the message
to the model. A local `!` command may already have run at that point.
If Loki says it kept your attachments, submit the same text and resource links
as a new message in that session. You do not need to attach the files again.
Other prompts and messages already in the queue do not get those attachments.
Closing the session discards unsaved attachments.

If you cancel a `!` command before it finishes, the editor can show its partial
output. Loki keeps the submitted command in editor history, but does not send
the command or its output to the model. Staged attachments stay available for
a new submission of that same command in this session. Check what already ran
before submitting it again.

With ACP v2, Loki also saves the submitted text and resource links before it
acknowledges a prompt, even when another turn is busy. If you cancel or the
worker stops, the editor can replay messages that never reached the model.
Loki does not run them on restart or include them in later model requests.
To submit one again, send it as a new message. For `!` commands, check for
side effects first. Local controls such as `/compact`, `/image` and `/audio`
stay live only. Loki sends staged attachments when it starts the model turn.

On POSIX, `SIGTERM` or `SIGHUP` asks `loki-acp` to cancel all active turns.
Each worker also handles these signals directly. It tries to save its chat
without waiting for the model to finish. Shutdown is best effort: `SIGKILL`
or a power loss can interrupt cleanup. The last saved chat may not include
a partial reply.

Run the editor and Loki in the same intended, isolated environment as the
terminal walkthrough. A later `export` in another shell does not update an
already-running editor. Supply API-key environment variables before starting
the editor/agent, or log in with the same user configuration directory for a
subscription connection. Restart the ACP agent after changing startup settings.

On Windows, configure your editor to start `loki-acp.exe` from its protected
installation folder, not from the writable project folder. Select the project
separately in the editor.

### Emacs with agent-shell

Install [agent-shell](https://github.com/xenodium/agent-shell#installation) and
its dependencies. This POSIX example adds Loki to the default list-valued
`agent-shell-agent-configs`:

```elisp
(require 'agent-shell)
(setq agent-shell-prompt-queue-merge nil)

(add-to-list
 'agent-shell-agent-configs
 (agent-shell-make-agent-config
  :identifier 'loki
  :mode-line-name "Loki"
  :buffer-name "Loki"
  :shell-prompt "Loki> "
  :shell-prompt-regexp "Loki> "
  :client-maker
  (lambda (buffer)
    (acp-make-client
     :command "/home/YOU/src/loki/loki-acp"
     :context-buffer buffer
     :environment-variables
     (agent-shell-make-environment-variables :inherit-env t)))))
```

Replace the example command with the **absolute path** to your `loki-acp`.
If you customize agent-shell's configuration through a function, return this
configuration from that function rather than applying `add-to-list` to it.

**Keep queue merging disabled.** By default, agent-shell joins prompts queued
while busy into a single message separated by blank lines. If you queue
`/compact` and then `Run tests`, Loki receives a command with invalid arguments
and neither action runs. It cannot distinguish that message from one multiline
prompt. With `agent-shell-prompt-queue-merge` set to `nil`, agent-shell sends
one prompt at a time in order after each successful turn. After an error,
use `M-x agent-shell-prompt-queue-resume` to continue a paused queue.

Open a file in the project and run **`M-x agent-shell`**, then select Loki. Use
**`C-u M-x agent-shell`** to force a new shell. Select a model using the editor's
model controls, then give Loki a task.

This is a direct local-client example; it does not apply agent-shell command
wrappers for SSH, containers, or other remote execution. Configure those through
the client's documented facilities rather than assuming this example provides
isolation. Other ACP editors similarly need the executable path, project
workspace, and startup environment; follow that client's configuration format.

## Connections and models

A **provider** is the service running the AI model; a **model** is the particular
AI you choose there. Use `/model` in the terminal or your editor's model
controls. Loki uses the models.dev catalog and offers providers for credentials
available at startup, such as `OPENROUTER_API_KEY`. Deprecated models remain
selectable but are labelled.

Before sending a catalog credential, Loki asks whether it may be sent to the
specific request URLs, including model-list alternatives and applicable
account-control URLs. Approval is for complete URLs, not an entire host.
Approvals are saved in the protected credential database; only the supervisor
reads/writes it. Explicit launch settings and Loki's canonical subscription
routes need no saved endpoint approval. Saved-chat confirmation is separate.

Removing an approval affects future credential requests, not a credential
already issued. The old state-directory `provider-endpoints.json` is not loaded
or imported.

ChatGPT subscription credentials are not sent to models.dev or OpenAI's API
billing service. The subscription connection lists models available to that
account; those may differ from API-billed models.

### Session model defaults

To start without the catalog picker, define complete connections in your
[user settings](#settings). Replace the example URLs and model IDs with the
exact values from each service. Set the key variables before starting Loki.

```ini
[connection.primary]
model = primary-model
protocol = openai_chat
chat_url = https://primary.example.com/v1/chat/completions
credential_ref = env:PRIMARY_API_KEY

[connection.fast]
model = fast-model
protocol = openai_chat
chat_url = https://fast.example.com/v1/chat/completions
credential_ref = env:FAST_API_KEY

[selection.main]
candidate.0 = primary
candidate.1 = fast

[selection.auxiliary]
candidate.0 = fast
fallback = main

[selection.webfetch]
inherit = auxiliary

[selection.explore]
inherit = auxiliary

[selection.compaction]
inherit = main
```

**Each definition authorizes the credential for the exact `chat_url` and
any explicit `models_url` at startup**, even if you do not select it. This
does not authorize other paths on the host. Use a credential reference, never
a key value. Omit `credential_ref` for an unauthenticated service. These are
local names, not models.dev entries. Review all candidates: they can receive
private conversation or tool data and charge different rates.

An explicit launch connection takes priority over a saved choice, then the
`main` policy. A launch override does not replace a saved main preference.
Loki checks saved choices against the current definitions. If those change,
you may need to select again. Permission to send a saved chat is separate
from permission to use a credential.

Number candidates from zero without gaps. Loki skips missing credentials and
keeps the first available choice for the chat. It selects helpers on first
use. `inherit` follows another purpose as it changes. `fallback` does the
same only after local candidates run out. The last three sections above show
the defaults. Without an `auxiliary` section, it follows `main`. Running
Explore jobs keep the connection they started with. A failed request does
not change connections unless a [retry hook](#retrying-model-requests) asks.

- `/model status` shows selections, pins and inheritance.
- `/model main` lets you pin a named connection. Bare `/model` still opens
  the usual picker. A manual choice disables automatic switching for that selection.
- `/model auxiliary`, `/model webfetch`, `/model explore` and `/model compaction`
  offer the candidates configured for that purpose. ACP exposes these choices
  in the editor's session controls.
- `/model reset main` returns to the configured policy. Substitute another
  purpose to reset it instead.
- `/model export` prints a settings section for the current main connection.
  Review it before copying it into `settings.ini`. No `/model` command writes
  that file. Restart Loki or the ACP agent after editing it.

### Custom endpoints and startup overrides

For an explicitly configured OpenAI- or Anthropic-compatible endpoint, provide
its actual URL, model identifier and credentials. This Bash example selects an
OpenCode endpoint; it is an **alternative** to the account-picker walkthrough,
not something to combine with it:

```bash
export LOKI_API_BASE="https://opencode.ai/inference/go/openai/v1/chat/completions"
export LOKI_MODEL="glm-5.2"
read -r -s -p 'Endpoint API key: ' LOKI_API_KEY
printf '\n'
export LOKI_API_KEY
"$LOKI"
```

Obtain the key from the service whose URL you configure. Its model availability
can change. The older base
`https://opencode.ai/zen/go/v1/chat/completions` remains supported.

Without `LOKI_API_BASE`, a resumed connection or a `main` policy, choose a
connection and model before sending your first prompt. For an explicit
endpoint, set `LOKI_MODEL` or choose a model after starting Loki.

The explicit endpoint uses `LOKI_API_KEY` if supplied; otherwise it sends no
authentication header. Loki does not borrow another provider's credential merely
because the wire protocol matches. A complete captured connection also appears
as `Explicit LOKI_* connection` in `/model`, including when the catalog is
unavailable or after you switch to another provider.

Connection variables are `LOKI_API_BASE`, `LOKI_PROVIDER`, `LOKI_MODEL`,
`LOKI_API_KEY`, `LOKI_MODELS_URL`, `LOKI_MAX_TOKENS`, `LOKI_CONTEXT_WINDOW`,
`LOKI_AUTH_HEADER`, `LOKI_AUTH_SCHEME`, `LOKI_ANTHROPIC_VERSION`, and `LOKI_STREAM`.
`LOKI_PROMPT_CACHE` controls Anthropic Messages caching. Set them before launch;
changing an unrelated shell's environment cannot change a running session.
Clear old explicit endpoint/model overrides if you want to return to the
account-picker startup flow.

Direct Anthropic API connections enable prompt caching by default. For other
Anthropic-compatible services use `LOKI_PROMPT_CACHE=1`; set it to `0` to disable
caching. Provider cache reuse can depend on the conversation and directory.

### Thinking and trace display

`/thinking` shows and changes the selected model's supported settings:

```text
/thinking effort high
/thinking mode off
/thinking mode adaptive
/thinking mode manual budget 2048
/thinking retention preserve
```

Not every model supports every setting. Manual thinking needs an output limit
larger than the allowance. Retention asks a supported provider to reuse earlier
thinking and may increase input tokens and cost. Use `default` in place of a
value to clear a preference.

Preferences are remembered with the conversation. Inapplicable settings become
inactive when switching models and return if you switch back. Changes during a
response apply to the next turn. ACP clients expose the same settings; use
commands for numerical allowances or changes that must happen together.

`/trace thinking on` displays thinking/summaries returned by the provider;
`/trace thinking off` hides them. These commands do **not** enable thinking or
change how much the model does. Hidden thinking and continuation data remain in
history. Some models return no readable thinking; OpenAI exposes summaries,
not its complete internal reasoning.

### Streaming and context usage

Streaming is on by default when you select an OpenAI ChatGPT or Anthropic Claude
subscription model, and off by default for other new connections. Set
`LOKI_STREAM=1` before launch to request streamed assistant output, or
`LOKI_STREAM=0` to request a buffered response where the provider supports it.
Resumed chats keep their saved setting unless you set `LOKI_STREAM`.

The status area's `Context: 37%` is the **last reported** context usage, not a
precise estimate of your next prompt. `*` marks an older/incomplete measurement;
`unknown` means usage or capacity is unavailable. `LOKI_CONTEXT_WINDOW` sets a
positive capacity override for this display, not a larger limit at the service.
For long conversations, see [context compaction](#context-compaction).

OpenAI Responses can report token counts for every item in the context on
each reply. Loki keeps only the latest reply's `usage.attribution` table in
memory. Saving an older chat removes these tables from the log but keeps the
aggregate counts, messages and tool results.

## Settings

Most users can use Loki without a configuration file. When needed, edit the
optional user `settings.ini`:

- POSIX: `~/.config/loki/settings.ini`.
- Windows: normally `%LOCALAPPDATA%\loki\settings.ini`.
- A nonempty `XDG_CONFIG_HOME` overrides the base on both platforms:
  `$XDG_CONFIG_HOME/loki/settings.ini`.

Startup does not create or rewrite the file. Hooks and compaction permissions
come from this user configuration, **not from a repository or a saved chat**.
Restart Loki or your ACP agent after editing it.

### Automatic compaction

In the terminal and ACP, Loki automatically [compacts a saved conversation](#context-compaction)
when the model reports using **80%** of its context window. These are the defaults:

```ini
[compaction]
auto_threshold_percent = 80
allow_opaque_checkpoints = false
```

Set `auto_threshold_percent` to a whole number from `1` to `100`, or to `0` to
turn off automatic compaction. You can still use `/compact` at any time.
Compaction can take minutes and uses additional model requests.

Loki compares token counts, not the rounded display. For example, 79.9% may
show as `80%` but does not trigger the default. A new chat can show
`Context: unknown` even if the window size is known: the provider has not yet
reported usage. Neither unknown usage nor an unknown window size triggers
compaction. Opening a chat or switching models does not trigger it either.

**If usage stays high:** After compaction, Loki waits for a new measurement.
If it is still at or above the configured percentage, Loki waits until half
the remaining space fills before compacting again. For example:

- At 83%, Loki compacts. The next measurement is 82%, so the next trigger is 91%.
- At 91%, Loki compacts. The next measurement is 86%, so the next trigger is 93%.
- At 93%, Loki compacts. The next measurement is 42%, so the trigger returns to 80%.

To avoid repeated interruptions, Loki makes at most **three automatic attempts**
while usage stays high. It also pauses automatic attempts after a failed or
cancelled attempt, or if no space remains at the first measurement after
compaction. A fresh measurement below the configured threshold resets the
limit and restores the original trigger. Unknown usage does not reset it.
This state is local to the running conversation and selected connection.

### Opaque compaction checkpoints

Loki saves conversations under `.loki/chats` in the workspace. People who
receive the project should be able to inspect what compaction retained. By
default, `/compact` uses a readable text summary on all supported connections.
The distinction is what gets saved, not where the summary is generated.

To allow checkpoints that only the provider can interpret, set
`allow_opaque_checkpoints = true` in the same `[compaction]` section.
This permission is independent of the automatic threshold.

This applies to both the terminal and ACP. It does **not** disable or remove
provider reasoning data needed to continue a conversation, including encrypted
reasoning. See [context compaction](#context-compaction) for supported methods
and the effect on existing chats.

### Tool-output display

To show successful tool bodies that are hidden by default, add:

```ini
[terminal]
show_bash_stdout = true
show_read_stdout = true
show_skill_stdout = true
```

Stderr, errors, status and tool notes remain visible without these options. The
settings also affect automatic shell-job status reports, but not explicit
inspection using `!command` or `/ps ID`, and do not change ACP output.

Hidden output is still captured, saved and sent to the model: these are display
preferences, not redaction. New saved results retain stream identity for replay.
Older combined Bash output cannot be reliably split and shows a notice when
stdout is hidden; enable display to see it in full. Older Read results similarly
show a notice when hidden. New Read results keep errors, empty/binary/image/audio
notices and tool notes visible in either view.

Preference updates preserve hook sections, their order and unknown values, but
rewrite formatting and do not retain comments. Keep disabled hook definitions
somewhere safe rather than relying on commented-out settings surviving updates.
Unknown sections/options are reported but preserved; unknown hook phases do not
run. Malformed supported configuration fails startup rather than silently
removing hooks.

### Custom system instructions

Create `SYSTEM.md` in the same user configuration directory as `settings.ini` to
replace the main conversation's built-in base instructions. To inspect the
current default, run this **from your shell**, not inside Loki:

```bash
"$LOKI" --print-default-system-prompt
```

Save and edit the output if you want a starting point. This export needs no
provider, credentials or runtime setup. The file is literal UTF-8, not a
template; an empty file omits the base instructions. Date/directory information,
tool definitions and mode restrictions are added separately.

Changes apply to **new conversations**, not current or resumed chats: saved
chats retain their original instructions. Deleting the file restores the
built-in default for the next new chat. Loki never creates or rewrites this
file on startup, nor automatically upgrades your custom instructions.

If reading/decoding fails, Loki reports the problem and uses the default without
changing your file. Explore helpers, headless Explore runs and WebFetch's
analysis helper keep their own specialized instructions instead.

### Credentials and isolation

Use the account setup in the walkthrough; for more login controls, these Bash
examples run outside Loki:

```bash
"$LOKI" auth status openai
"$LOKI" auth logout openai
"$LOKI" auth login openai --device-code
```

In PowerShell, use `& $LOKI` for the executable. OpenAI browser login uses
localhost port **1455 or 1457**. Add `--no-browser` to print the URL without
launching a browser; the callback must still reach the machine running Loki.
OpenAI device-code login avoids the callback when the account permits it.
An interrupted credential refresh may require logging in again. `auth status`
without a provider reports both logins and succeeds if either one is stored
and active, even if the other saved login is invalid.

For [Claude subscription login](#option-b-claude-subscription), the browser
callback uses a temporary port on `127.0.0.1`. Add `--client-id` to the login
command only if your account requires a different OAuth registration. Loki
reuses that client ID for later refreshes. Use `"$LOKI" auth status anthropic`
or `"$LOKI" auth logout anthropic` to manage the login. A model appearing in the
picker does not guarantee that your account can use it.

Subscription tokens are stored in the user configuration directory's
`credentials/tokens.json`, normally `~/.config/loki/credentials/tokens.json` on
POSIX. No desktop credential service or message bus is required. Logout removes
the local login but does not immediately revoke credentials already issued to
running sessions; close those sessions too. If an Anthropic login is already
being refreshed when Loki starts, Loki waits for the result before opening
new sessions.

Loki captures credentials at startup, then removes variables ending in `_KEY`,
`_TOKEN`, or `_PAT` from environments passed to tools and hooks. On Linux it also
hides the credential directory from tools/subagents. These protections are not a
general-purpose tool sandbox: POSIX users still need their VM/container, and
Windows users need the configured AppContainer.

On Linux, credential isolation requires permitted user/mount namespaces and
`/proc`; startup fails if they are unavailable. A locked-down container can
therefore fail before displaying a prompt. Other POSIX systems do not gain the
Linux credential-mount cover. Avoid weakening your host's security settings just
to make an unknown container configuration start; use an environment you control.

#### Google AI Ultra (not available yet)

Ultra sign-in uses the subscriber's quota, not a Gemini API key. It is
inactive until Loki has an approved Desktop OAuth client and plan catalog in
`loki_agent/google_subscriptions.py` and an ES256 signer in
`loki_agent/es256_signatures.py`. The placeholder rejects sign-in before a
browser or a network request is started. Do not copy another app's registration.

Once enabled, use `"$LOKI" auth login google-ai-ultra` and select a configured
Ultra model with `/model`. ACP reads the same saved login on its next start.
`auth status google-ai-ultra` and `auth logout google-ai-ultra` manage the local
grant; close any running sessions that already hold access. The quota route
uses SSE even with `LOKI_STREAM=0`, which buffers presentation. Only text and
local function tools are supported; a conversation with another provider's tool
calls cannot be replayed as Ultra tool history.

#### Host abstract Unix sockets on Linux

Linux **tool commands** (Bash, Glob/Grep's `rg`, and external hooks) cannot
make new outbound connections or unconnected datagram sends to host abstract
Unix sockets by default. Their descendants inherit the restriction. The
terminal/headless runtime, ACP workers, and Explore subagents are not scoped
themselves; the ordinary tools they launch are.

This requires enabled Landlock ABI 6 or newer (introduced in Linux 6.12) and a
recognized Linux interpreter ABI. If the restriction cannot be enforced,
the tool does not start. The binding supports the shared Linux syscall numbers
(including x86-64, i386/i686, armhf, armel, AArch64, and RISC-V) and MIPS
O32, N32, and N64. It does not use x32, legacy ARM OABI, or Alpha syscall
numbers. Distributions can replace the native binding in
`loki_agent/landlock_bindings.py` without changing the launch protocol.

To explicitly **allow access** for an invocation you trust, pass
`--allow-tool-host-abstract-unix` as the first argument to `loki.py` or to the
`loki-acp` launcher configured in your editor. This skips only the Landlock
scope; it does not relax mount or descriptor restrictions. Settings, saved
chats, and tool arguments cannot grant this permission.

The scope leaves pathname Unix sockets and IP traffic alone. It does not revoke
connected descriptors or prevent publishing a listener. Landlock also restricts
`ptrace` across its domains. Keep your outer sandbox and firewall, and keep the
launcher, interpreter, and startup imports outside tool-writable mounts.

### Remote MCP tools

Remote MCP is optional. After [connecting an AI account](#2-connect-an-ai-account),
Loki's interactive terminal can connect to an approved HTTPS MCP server using
stateless Streamable HTTP (`2026-07-28`) or initialized Streamable HTTP
(`2025-11-25` or `2025-06-18`). Approve a server **outside** the chat and name
the exact tools it may expose:

```bash
"$LOKI" auth mcp add docs --url https://docs.example.invalid/mcp --auth bearer --tool search
"$LOKI" auth mcp list
```

The address above is a placeholder. Use `--auth none` for an anonymous server,
or `--auth header --header-name X-API-Key` for an API key in a named header.
For either credential mode, Loki collects the value with masked input after
confirmation. Don't put secrets in the URL. URL queries, fragments, user info,
and IPv6 literals are not supported. Repeat `--tool` to approve more names;
there is no wildcard. Only approve servers and tools you trust to receive data
and take actions on your behalf.

Start a new Loki runtime and run `/mcp connect docs` in the chat. `/mcp list`
shows connections and their tool aliases (usable in hook configuration).
`/mcp disconnect docs` retires the local connection. New and resumed chats
start disconnected. Only tools with supported input schemas are offered, and
MCP tools aren't available in Plan, Explore, or question-only turns. Local tool
hooks still apply. Results are bounded text; Loki does not fetch returned
resources.

Profiles and keys use the existing protected credential file. The broker sends
an MCP credential only for the exact approved endpoint, never on a redirect;
model credentials are not shared. `"$LOKI" auth mcp remove docs` removes the
approval. This prevents new connections and stops new authenticated requests
from obtaining that key. Disconnect any already-open anonymous connection as
well. Restart to use an added or replaced approval. Cancelling or losing a
response does not prove that a remote action stopped; Loki does not automatically
repeat it.

New HTTP approvals default to `--protocol auto`: Loki probes with
`server/discover` and falls back to `initialize` only if the discovery request
gets an unrecognized HTTP 400. An auth failure never triggers fallback. To
require one revision, pass `--protocol` with the exact version. Servers such as
Microsoft Learn that negotiate `2025-06-18` require `--protocol 2025-06-18`;
Loki does not silently downgrade to it. Auto fallback and existing approvals
without a protocol setting keep `2025-11-25`. Stateless HTTP
uses per-request JSON or SSE responses and supports validated `Mcp-Param-*`
routing headers; those annotations cannot change credential or transport headers.
Loki does not perform server-requested client input or repeat a failed call.

Standalone HTTP+SSE, workspace `.mcp.json` imports, ACP, and headless MCP are
not supported.

#### Sign in to an MCP server with OAuth

MCP sign-in is separate from signing in to your model provider. Start with a
**pre-registered public client** at the MCP server's OAuth issuer. Run this
command to get the exact loopback URI to register with that issuer:

```bash
"$LOKI" auth mcp redirect-uri --issuer https://auth.example.invalid/tenant --callback-port 41937
```

After registration, use the issued client ID and the same issuer and port:

```bash
"$LOKI" auth mcp add docs-oauth --url https://docs.example.invalid/mcp \
  --auth oauth --issuer https://auth.example.invalid/tenant --client-id YOUR_CLIENT_ID \
  --callback-port 41937 --tool search
"$LOKI" auth mcp login docs-oauth
```

The URLs and client ID are placeholders. The issuer must advertise S256 PKCE
and public-client token requests (`none`). Loki accepts the protected-resource
metadata only from the approved MCP origin, and the authorization and token
endpoints only from the pinned issuer's origin. The resource and issuer
identifiers must match exactly. Cross-origin metadata, client secrets, and
automatic client registration are not supported. Add `--no-browser` to `login`
to open the printed URL yourself; the browser must reach the loopback callback.

Review the requested scopes before continuing to the browser. If a tool needs
additional scopes, Loki shows the names the server provided in the terminal,
not in tool history or model input. Rerun `auth mcp login docs-oauth --scope SCOPE`
with the required names (repeat `--scope` for more). To start with fewer scopes,
sign out first. Start a fresh Loki runtime after signing in and use
`/mcp connect docs-oauth`; an open runtime never switches to a different grant.

The broker keeps refresh tokens in the protected credential file and leases
only access tokens to the terminal. An expired or rejected token can be
refreshed if the issuer provided a refresh token. Loki does not repeat a tool
call after an auth failure. `"$LOKI" auth mcp logout docs-oauth` removes the
local grant without removing the server approval. It stops future leases and
ends local refresh work for that grant, but does not revoke tokens at the issuer.
Loki rejects literal reflections of credentials and session IDs it has seen
for that approval in this runtime, including after rotation or reconnect.
This is not protection from a server encoding data it has received.

### Local MCP tools

The interactive terminal can also start an approved local program over stdio
using initialized MCP (`2025-11-25`). Configure it outside of the chat:

```bash
"$LOKI" auth mcp add-stdio local-docs --cwd /opt/docs-mcp --tool search -- /opt/docs-mcp/bin/server --stdio
```

Use the exact, fully qualified executable and working directory names for
your server. On Windows use drive-rooted paths and a native executable or an
explicit interpreter. Loki passes the arguments after `--` directly, without
shell expansion or program search. It uses the normal restricted tool launcher
with a minimal environment and does not hand the program broker credentials.
Do not put secrets in the command line. Keep the executable and its
dependencies outside tool-writable directories;
local servers still require the [same isolation precautions](#credentials-and-isolation)
as other tools.

Restart Loki after approval and use `/mcp connect local-docs`. The child has a
private JSON-RPC pipe for the chat, not a background job. Disconnecting, closing
the chat, or cancelling an in-flight request closes the pipes and stops the
program. On Windows Loki stops the Job Object. On POSIX a guardian in a fresh
session signals the server's original group before it reaps the server. The
runtime asks the guardian to stop through a private pipe, not a saved process
group number. If the guardian itself is killed, Loki does not try to signal a
former group by number. This is not process-tree containment; use a foreground
server that does not detach.
Connect explicitly again before further calls. Removing an approval prevents
new launches but does not stop an already-running child; disconnect it too.
Stateless stdio and stdio secret injection are not supported.

## Context compaction

A model has a limit on the amount of conversation it can consider at once -- its
**context**. Long chats can approach that limit even though all their history
still exists on disk. Compaction makes a smaller active context so you can
continue the conversation; it does not delete the saved transcript.

**Inside Loki**, request it with:

```text
/compact
```

Text compaction sends the saved conversation to the `compaction` selection.
Loki checks that the result reduces context for the main model. Native opaque
checkpoints stay on the original connection. Both can cost tokens.
Loki chooses the method **before** sending anything. It does not switch
methods after a failed request. A [retry hook](#retrying-model-requests) can
select a configured fallback connection for a text summary during a turn.

- **Text summary (default):** Loki appends a [summary request](loki_agent/compactions.py)
  to the active conversation. It keeps the same system instructions and tool
  definitions, even if no tools were used. This lets providers reuse a cached
  prefix instead of processing the entire conversation again. Loki tells the
  model not to call tools and rejects any tool calls without executing them.

  Loki asks for one `<summary>...</summary>` block covering your requests and
  corrections, design decisions, relevant code, failed attempts, test results,
  and unfinished work. It keeps the original system and developer instructions,
  the summary as assistant history, and your latest request verbatim. After
  saving, Loki shows the exact summary request, how much history it sent, and
  the retained summary. The generated request is not a user turn. It does not
  appear in prompt recall or subsequent model input.
- **Encrypted checkpoint (opt-in):** If you [allow opaque checkpoints](#opaque-compaction-checkpoints),
  the OpenAI ChatGPT subscription Responses connection (including Responses-Lite)
  uses the service's encrypted checkpoint. Loki retains all user messages and
  governing instructions. You cannot inspect the checkpoint contents. Other
  connections, including the public Responses API, still use text summaries.

With the default setting, if a provider returns an opaque checkpoint during
ordinary inference, Loki rejects the response without saving it or executing
its tool calls. A readable preview alongside encrypted state is not sufficient.

Turning the setting off does not rewrite existing chats. An active checkpoint
still requires a compatible connection and model. You can run `/compact` on
that connection to request a text summary. It must cover the old checkpoint,
even if only part of the history fits. On success, the old checkpoint remains
in the archive but is no longer part of the active context.

### When compaction runs

- [Automatic compaction](#automatic-compaction) uses a fresh, successful model
  response. If it requests tools, Loki remembers the measurement and finishes
  the whole batch, including any questions, before compacting and continuing.
- If the response is the final answer, Loki displays it and finishes compaction
  before releasing the next queued prompt. You can keep typing while you wait.
- A manual request that reaches Loki while compaction is pending or running
  shares the same operation. The automatic trigger never submits a user prompt.
- In an idle chat, the command compacts without starting another coding task.
- If there is nothing removable, such as startup instructions alone, it reports
  `Nothing to compact` without a hook, save or provider request.
- A large prompt or tool result can exceed the remaining space before the next
  measurement. An overflow error does not itself trigger automatic compaction.

If the service rejects the summary request for size, Loki can summarize an
older part instead. It tries progressively shorter sections starting at the
beginning, keeping the unsent remainder unchanged. It never cuts between tool
calls and their results. If no suitable section fits or the projected request
would not shrink, the previous context stays active. Fewer bytes do not
guarantee that the next request will fit the model's token limit.

Both methods are lossy. Earlier tool output remains on disk but the model
may no longer remember it. To inspect what remains active, look at the last
`context_replace` entry's `events` in the saved chat and all subsequent events.
For text compaction, the assistant summary's `protocol_data.loki` records the
exact prompt, submitted prefix length, and total number of active events.

Compaction reduces the prompt, **not disk or RAM use**: the full JSON archive is
still saved and held in memory. Context usage becomes unknown after replacement
until an ordinary response reports another measurement.

### Cancellation, failures, and editors

Cancel ongoing work with Ctrl+C in the terminal or the editor's cancellation
control. A `/compact` request received after cancellation starts a separate
attempt once the old one finishes. A rejected policy, failed request or
cancellation before the save leaves the old context selected. After publication,
a cleanup error is a warning: the new context remains selected and the turn can
continue.

During an active turn, compaction uses that turn's configured
[retry hook](#retrying-model-requests) for request retries. Recognized size
rejections of a text summary go directly to the shorter-prefix logic instead
of retrying the same input. Local admission, policy, validation and save
errors are not model-request retries. An unrecovered mid-turn failure ends the
turn while preserving completed work and attempting its normal notification.
Idle compaction and automatic compaction after the final answer use bounded
request retries without the turn-error hook. If that automatic attempt fails,
Loki reports the failure separately. The completed answer still counts as a
successful turn, so an editor can send the next queued prompt.

A client that queues input while busy may not deliver `/compact` until the turn
ends; server support alone cannot bypass the client's queue. Loki supports
negotiated ACP v1 and v2, with different acknowledgement/progress behavior;
see [ACP protocol notes](#acp-protocol-notes) for integrations. The trusted
[pre-compaction hook](#pre-compaction-policy) can permit or deny an attempt.
A [post-compaction hook](#checking-the-compaction-result) can check the result
before Loki saves it.

## Hooks

Hooks are your programs that Loki runs at particular points. They can check or
adjust tool calls, format files, notify you when a turn ends, or choose whether
to retry a failed model request. They are optional. Loki includes a retry
program; the other programs are ones you supply.

Add sections to the user `settings.ini` described under [Settings](#settings).
Hooks of the same kind run in file order. Restart Loki or the ACP agent after
changing them; remove a section and restart to disable that hook.

### A working notification example

Save this as a trusted file such as `/home/me/bin/loki-notify.py`:

```python
import json
import sys

json.load(sys.stdin)
print("Loki finished a turn", file=sys.stderr)
```

Add this section, replacing **all three paths** with your Python executable,
script, and an existing directory:

```ini
[hook.turn_end.notify]
command.0 = /absolute/path/to/python3
command.1 = /home/me/bin/loki-notify.py
cwd = /home/me
# Optional execution limit, in milliseconds:
# timeout_ms = 5000
```

The hook consumes its input, exits successfully with empty stdout, and reports
its message on stderr. After restarting, send a prompt; the message should
appear when its turn finishes. Replace the stderr action with your own
notification action when ready. This hook runs for success, failure and
cancellation in the terminal and ACP, not for local commands/internal subagents.
A notification error cannot change the chat result.

On Windows, use actual Windows paths, including the interpreter's `.exe`.
Find the Python executable you intend to use with
`python -c "import sys; print(sys.executable)"` in that interpreter's environment.

### Command configuration

Every hook requires `cwd`: an existing working directory independent of the
chat's directory. Use an absolute path. Put the executable in `command.0` and
each argument in the next numbered option, with no gaps.

INI quotes are literal, not shell quoting: arguments containing spaces do not
need quotes around them. Leading/trailing whitespace is trimmed, `%` is literal,
and environment-variable names in values are not shell-expanded.

Programs receive one JSON object on stdin followed by EOF. Use stdout for a
single JSON reply object, **not logs**; empty successful stdout is also accepted.
Use stderr for logs. Loki labels these lines and writes them to stderr. Even if
a tool hook fails, its log does not become part of the tool result.
Nonzero exit, timeout, malformed/non-object JSON or output beyond the hook
limits is an error. There is **no timeout by default**; configure
`timeout_ms` if you want a limit. A hook with no limit can hold up the operation.
Hooks never receive Loki's API credentials, but their input/log access can still
expose conversation or project content.

### Tool checks and formatters

Tool hooks receive an `event` identifying the phase and an `invocation` object.
The useful starting fields are `tool_name`, `effective_arguments`, and `cwd`.
Other fields include `call_id`, `raw_arguments`, `original_arguments`, `schema`,
`model`, `provider`, `parse_error`, `validation_issues`, and `adjustments`.

- **`pre_tool_call`:** inspect or replace arguments before execution. Reply with
  `action: "continue"` (the default) or `"deny"`; optional `arguments` replaces
  the proposed arguments. `message`/`note` can explain the decision.
- **`pre_tool_gate`:** approve/deny after arguments pass validation. The same
  actions apply, but returning `arguments` is forbidden.
- **`post_tool_call`:** inspect the result, for example to format files. Input
  adds `outcome` with `status`, `executed`, `ok` and `content`. It can append a
  `note`, not replace/veto the executed result. It also runs after rejected or
  invalid calls, so check the outcome rather than assuming execution occurred.

If you cancel a turn, Loki stops the current tool hook and skips the remaining
ones, including post-tool hooks. If the tool already ran, Loki keeps its result.
Cancellation does not undo changes to files.

Here is a complete gate that denies Bash calls. Save it as your own trusted
`deny-bash.py`:

```python
import json
import sys

request = json.load(sys.stdin)
if request["invocation"]["tool_name"] == "Bash":
    print(json.dumps({"action": "deny", "message": "Bash is disabled by this hook."}))
```

Register it with actual paths:

```ini
[hook.pre_tool_gate.no_shell]
tools.0 = Bash
command.0 = /absolute/path/to/python3
command.1 = /home/me/bin/deny-bash.py
cwd = /home/me/project
```

This demonstrates the hook API; it is not a sandbox and does not disable other
tools. Omit `tools.0`, `tools.1`, etc. to apply a tool hook to all tools. For
argument adjustments or formatting, configure your corresponding programs, for
example:

```ini
[hook.pre_tool_call.normalize]
tools.0 = Write
tools.1 = Edit
command.0 = /home/me/bin/loki-normalize
cwd = /home/me/project
on_error = deny

[hook.post_tool_call.format]
tools.0 = Write
tools.1 = Edit
command.0 = /home/me/bin/loki-format
cwd = /home/me/project
on_error = continue
workspace_side_effects = yes
```

`loki-normalize` and `loki-format` here are **your programs**, not bundled
executables. Write/install them before enabling those example sections. By
default, a before-tool hook error blocks the call; a post-tool hook error is
reported but cannot undo work. `on_error = continue` is available
for pre-tool hooks if you explicitly want that behavior; post-tool hooks cannot
use `deny`.

For `post_tool_call`, media Read results in `outcome.content` include text and
an image or audio block. Its `source` includes `type`, base64 `data`, and either
`media_type` for images or `format` for audio. Hooks receive the full file,
not the display placeholder. `outcome.content` can otherwise be a
text string or a canonical content-block list.

If your tool hook modifies project files, declare `workspace_side_effects` and
report `changed_paths` where possible so Loki invalidates stale file
observations. Paths use the invocation's working directory. Declared effects
without a nonempty path list invalidate all observations; they do not undo
filesystem changes. Do not treat hooks as transactions around arbitrary tools.

### Pre-compaction policy

After writing a trusted policy program, register it using its real path:

```ini
[hook.pre_compact.policy]
command.0 = /absolute/path/to/python3
command.1 = /home/me/bin/precompact-policy.py
cwd = /home/me/project
```

Input fields are `event` (`pre_compact`), `trigger` (`automatic` or `manual`),
`operation` (`client_summary` or `remote_v2`),
`conversation_id`, `chat_log_path`, `chat_log_cwd`, `model`, and `provider`.
`chat_log_cwd` is the lookup context for the log pathname, not necessarily the
hook's configured `cwd`. The log can contain sensitive history.

Empty successful stdout or `{"action":"continue"}` permits the attempt;
`{"action":"deny","message":"Not now"}` rejects it. The reply accepts only
`action`, `message`, and `changed_paths`, not replacement instructions/context.
Errors abort the operation; `pre_compact` cannot use `on_error = continue`.
The hook runs again when compaction switches connections, but not when it
retries the same request.

If declared, pre-compaction workspace effects invalidate file observations
before the program starts, including on failure/cancellation. They cannot be
rolled back. Reported changes also invalidate observations. Turn-end and
turn-error hooks do not accept `workspace_side_effects`.

### Checking the compaction result

For manual and automatic compaction, Loki runs `post_compact` after validating
the result but before saving the new context. Each command runs at most once,
even if Loki had to retry, shorten the input or switch connections. If there is
no valid result or nothing to compact, the hook does not run.

For example, save this check as `/home/me/bin/check-summary.py`:

```python
import json
import sys

summary = json.load(sys.stdin)["summary"]
if summary is not None and "AGENTS.md" not in summary["text"]:
    print(json.dumps({"message": "The summary does not mention AGENTS.md."}))
```

Register it in `settings.ini` with your own paths:

```ini
[hook.post_compact.check]
command.0 = /absolute/path/to/python3
command.1 = /home/me/bin/check-summary.py
cwd = /home/me
```

The command receives the [pre-compaction fields](#pre-compaction-policy) with
`event` set to `post_compact`, the final model and provider, `compaction_id`
and `summary`. The saved log still contains the previous context.

- For `client_summary`, `summary.text` is the summary without the enclosing
  tags. `summary.prompt` is the request. `summary.submitted` counts the active
  events sent for summarization. `summary.total` counts all active events.
- For `remote_v2`, `summary` is `null`. The command does not receive the new
  encrypted checkpoint.

Exit successfully with empty stdout, `{}`, or a JSON object with only these
optional fields:

- `message` (string): Loki shows this notice to you only after a successful
  save. It does not go into the chat or to the model.
- `changed_paths` (list of strings): changes invalidate file observations, as
  for `pre_compact`. The same `workspace_side_effects` rules apply.

By default, Loki warns on a hook error and continues. To reject a result, set
`on_error = deny` and exit with a nonzero status. If that command fails, Loki
skips the remaining checks and keeps the previous context active. The provider
may already have charged for compaction. The hook reply cannot change the
summary, add instructions or start another model request.

### Retrying model requests

Enable the bundled retry hook to keep a prompt active through provider/network
outages rather than resubmitting it yourself. This works in the terminal and
ACP, and for compaction requests made during an active turn.

Add this section, replacing the executable, checkout, and directory paths:

```ini
[hook.turn_error.retry]
command.0 = /absolute/path/to/python3
command.1 = /absolute/path/to/loki/contrib/hooks/retries.py
cwd = /an/existing/directory

# Optional: uncomment both lines to allow at most six retries per prompt.
# command.2 = --max-retries
# command.3 = 6
```

After restarting Loki/the ACP agent, the defaults are:

- HTTP 402 or `insufficient_balance_error` switches immediately to the next
  available connection, even without `--fallback`. If none is available, the
  hook stops. Waiting cannot refill a prepaid account.
- Ordinary failures wait **5 seconds** before the first retry.
- Recognized server overload waits **10 minutes** before the first retry.
- Waits double, up to **30 minutes**.
- There is **no retry-count limit** unless `--max-retries` is supplied.
- Recognized context-limit failures stop; retrying does not shrink or
  automatically compact the conversation.

Pass `--initial-delay`, `--overload-initial-delay`, `--multiplier`, or
`--max-delay` as further numbered arguments, with each option and value in
separate entries. Delays are seconds; the multiplier is a growth factor. A
provider's requested retry wait can exceed the selected cap. Run the script's
`--help` for all options.

Loki reports the failure reason and next wait. In ACP, inspect agent/server logs.
Ctrl+C (terminal) or cancellation (editor) stops waiting. Waiting cannot repair
invalid credentials; some quotas require an account reset or limit change.
Retries can repeat generated output/provider work and can be billed again.
This hook retries **model requests**, not failed Bash commands or other tools.

To switch connections instead of waiting, add `command.2 = --fallback` (or use
whatever index comes next). The bundled hook stops when no fallback is available.
`--max-retries` counts switches too. A switch builds a new request from saved
history. It can send that history to a different provider and incur new charges.
The selection stays there until you change or reset it.

A custom hook can return `{"action":"fallback"}`. Loki supplies `purpose`,
`connection` (local name), `model`, `provider`, `fallback_available` and
`switch_count` for routed requests. The hook cannot specify a destination.
Only the main loop can change the main connection, after the failed request
ends. WebFetch and active-turn text compaction can switch independent
selections, not main. Automatic switches never ask for approval.

For your own recovery program, input includes `event`, `retry_count`,
`error_type`, `error_message`, `recovery_point`, `output_started`,
`response_saved`, and `cwd`. Recovery points are `request_replay` or
`history_resample`. Additional provider/network diagnostics can include
`provider_code`, `provider_error_type`, `error_category`, `http_status`,
`network_errno`, `error_details`, `rate_limit_headers`, `incomplete_reason`, and
`retry_after_seconds`.

Reply with `{"action":"finish"}` to stop recovery, or
`{"action":"retry","delay_seconds":5}` to retry. A delay must be finite,
nonnegative and not boolean. Empty successful output leaves the decision to
subsequent hooks; the first explicit decision wins. If none decides, or a hook
fails, recovery finishes with the original failure. Turn hooks do not take an
`on_error` setting. A broken retry hook stops recovery instead of retrying
itself: check its paths, Python executable, working directory and stderr.

To disable retries, remove the `hook.turn_error.retry` section and restart.
For a custom turn-end notifier, input contains `event`, `reason`, `cwd`, and
`text`; reasons include `completed`, `error`, `cancelled`, and `max_loops`, with
error diagnostics when available. Its returned object cannot change the result.

## Skills

A skill is reusable instructions for the model, stored in a Markdown file. Use
one for a repeatable workflow such as reviewing changes. It is not an executable
plugin, does not grant permissions, and is not a replacement for a model
connection.

### Install or create a skill

Copy its directory, including `SKILL.md` and supporting files, into:

- POSIX: `~/.config/loki/skills`.
- Windows: the LocalAppData known folder's `loki\skills`, normally
  `%LOCALAPPDATA%\loki\skills`.
- With `XDG_CONFIG_HOME`: `$XDG_CONFIG_HOME/loki/skills` on either platform.

Set location overrides before launch. There is no separate skills-path variable;
project-local `.loki/skills` is not searched. No registration command is needed.

For your own `review-changes` skill, create this layout:

```text
skills/
+-- review-changes/
    +-- SKILL.md
```

Use this UTF-8 content:

```markdown
---
description: Review the current diff for correctness and missing tests.
---
Review the current diff without changing files.
Prioritize correctness bugs, edge cases, and missing workflow coverage.
If an Args line is supplied, use it to narrow the review.
Report findings with file and line references; say when none are found.
```

The directory supplies the identifier, `review-changes`. Frontmatter is
optional: Loki reads a single-line `description:`, not arbitrary YAML metadata.
A `name:` field does not rename it.

One grouping level is supported: `skills/team/review-changes/SKILL.md` becomes
`team:review-changes`. If `skills/team/SKILL.md` exists, it registers `team`
instead of scanning children. Deeper trees are not recursively discovered;
ambiguous identifiers are omitted. Avoid names colliding with local commands,
whose handling takes precedence.

### Use and update a skill

Inside Loki or an editor's prompt, enter:

```text
/review-changes focus on error handling
```

For a grouped skill, use `/team:review-changes ...`. You can also ask the model
to use a named available skill. Loki advertises the catalog through its Skill
tool; the model loads a skill with that tool rather than the frontend
preloading it. Trailing arguments remain request text; they are not shell
arguments and do not trigger template substitution.

Skill slash requests are **model-mediated**, unlike local commands such as
`/status`. They need a working model connection, and use of the instructions
depends on the model. ACP clients can expose the advertised catalog in a command
menu; no separate skill RPC is required.

The load result identifies the skill's directory. References to supporting files
are relative to that directory, not the chat's cwd. They are not automatically
read; scripts are not automatically executed. Access still uses ordinary tools
and their permissions. A load reads at most **100,000 characters** and reports
truncation.

The model's catalog refreshes on the next turn and each Skill call rescans the
file. The terminal's visible startup list is a snapshot; ACP menus are announced
on opening/restoring a session rather than continuously watched. Reopen an ACP
session to refresh that menu. Loaded instructions remain conversation history;
there is no unload command. Start a new conversation for a fresh history.

## Status and account controls

### Observed response status

`/status` shows the last HTTP response headers observed for the current
connection. `/status all` includes all known connections; add `--json` for JSON.
These use saved/local observations, **not a live service query**.

Outside a session, inspect saved observations from Bash:

```bash
"$LOKI" status
"$LOKI" status --json
"$LOKI" status --endpoint https://example.com/v1/chat/completions
```

In PowerShell, invoke with `& $LOKI`. For ChatGPT subscriptions, observations
also show last-reported quotas/reset times when available. `window: 7 days`
means the allowance's duration, not time remaining. `[retained observation]`
marks older data. Account quota and conversation-context usage are different
quantities.

Observations save on normal exit; `/status save` saves sooner. Other sessions'
unsaved observations are not visible, and crashes can lose them. Changing to
another account can leave old status visible; use `/account` for a live query.

By default, the saved file is `~/.local/state/loki/response-headers.json` on
POSIX and `%LOCALAPPDATA%\loki-state\response-headers.json` on Windows. With a
nonempty `XDG_STATE_HOME`, it is `$XDG_STATE_HOME/loki/response-headers.json`.
Known secret headers are redacted, but other sensitive data can remain: review
before sharing. Invalid files are reported and can be removed manually to
start over. This is diagnostic data, not a billing record.

### Live account actions

`/account` lists the active connection's controls. Selecting one makes a live
provider request:

- **ChatGPT subscription:** `usage` reports allowance windows/resets; `resets`
  lists banked reset credits and lets you redeem them.
- **Anthropic subscription:** `usage` reports live windows, reset times and
  extra spending when reported. The OAuth grant must include profile access;
  this control does not change account settings or spending limits.
- **OpenRouter:** `balance` reports the key's spend limit and prepaid credit.
- **DeepSeek:** `balance` reports prepaid balance.

The terminal asks for confirmation before running an account action. In an
editor, submitting `/account CONTROL ACTION` is the confirmation; there is no
second prompt. Check the available actions before choosing one: redeeming a
reset is irreversible. Live results are not saved with `/status` observations.

## Troubleshooting and diagnostics

Start with the error message and check the model, working directory, and mode
shown in the status area.

- **No provider/model selected:** use `/model` in the terminal or your editor's
  model controls. Check that the API key was available at startup or that
  subscription login succeeded. Startup endpoint and model settings can override
  the picker defaults.
- **Asked for a change but nothing changed:** check the mode and whether the
  message ended in `?`. Questions, Explore and Plan restrict action tools.
- **Tool output seems missing:** it may be hidden by default; inspect the result
  explicitly or enable [tool-output display](#tool-output-display).
- **Waiting a long time:** inspect `/ps` and any retry notice. The enabled retry
  hook's overload wait starts at ten minutes by default; cancel to stop it.
- **Context limit reached:** see [compaction](#context-compaction). An endless
  retry policy does not make the context smaller or add quota.
- **Windows workspace refused:** configure/verify that exact directory with
  `loki-setup`. Check grants rather than assuming a nearby folder is configured.
- **Linux security initialization failed:** check permitted namespaces and
  `/proc` in your VM/container. Credential protection is not optional fallback.
- **Display or keyboard problems:** the terminal interface uses ANSI/ECMA-48
  screen controls. Check your terminal's support; Linux with foot is tested.
- **Keys or changed settings not visible in an editor:** restart its ACP agent
  with the intended startup environment; another terminal's exports do not
  update the running editor.

### Output streams

The terminal writes the conversation, tool calls and results, and requested
command output to stdout. A Bash result can include the child process's stderr.
That text is part of the result, even if the command failed.

Loki writes its own errors, warnings, retry notices and progress to stderr.
In the interactive terminal, each diagnostic line is in square brackets, even
when you redirect stderr. A command that finishes during a model reply uses the
same rules. Replayed annotations belong to the saved conversation on stdout.
A model or tool can also print brackets. Use the stream, not the punctuation,
to tell live diagnostics from content.

In headless mode, stdout carries the answer. In ACP, stdout carries only JSON
protocol messages. Both use plain stderr for diagnostics and logs.

### Diagnostic logs

Set `LOKI_TRACE=1` before starting Loki to see session diagnostics on stderr:

```bash
LOKI_TRACE=1 "$LOKI"
```

For an editor, set `LOKI_TRACE=1` in its Loki agent's startup environment and
check the agent's stderr. In agent-shell, look in Notices. If you save a log,
use a private location and review it before sharing: it may contain conversation
data or provider secrets.

`LOKI_LOG_CONFIG` configures the launcher, not the running chat session. The
session and its helpers still log to stderr. For launcher diagnostics, set
`LOKI_LOG_CONFIG` to the absolute path of a trusted Python logging INI file.
It overrides `LOKI_TRACE` for the launcher only. An invalid or unreadable file
prevents startup. Logging configuration can execute code; use a file you trust.

This POSIX example keeps launcher warnings on stderr and writes launcher
logs to a file. Replace the filename with an absolute path in a private
directory you can write to. Use a separate log file for each launcher.

```ini
[loggers]
keys=root,loki

[handlers]
keys=console,trace

[formatters]
keys=diagnostic

[logger_root]
level=WARNING
handlers=console

[logger_loki]
qualname=loki_agent
level=DEBUG
handlers=console,trace
propagate=0

[handler_console]
class=StreamHandler
level=WARNING
formatter=diagnostic
args=(sys.stderr,)

[handler_trace]
class=FileHandler
level=DEBUG
formatter=diagnostic
args=('/home/me/private-logs/loki-launcher.log', 'a', 'utf-8')

[formatter_diagnostic]
format=%(asctime)s %(levelname)s %(name)s[%(process)d]: %(message)s
```

Keep editor diagnostics on stderr; stdout is used for the editor connection.
For helper-agent stderr, inspect the helper's job output.

## Developer reference

### ACP protocol notes

Loki supports negotiated ACP versions **1 and 2**. The editor and server must
agree on a version; changing the server does not automatically change the
client's requested version.

Loki sends live notices, such as a retry delay and its cause, through
`session/update` with `sessionUpdate: "notice"`, `severity`, `title` and an
optional `description`. In [v1](https://agentclientprotocol.com/protocol/v1/prompt-turn#session-notices),
set `clientCapabilities.session.notices` to `{}` to receive them. Otherwise
Loki logs them on stderr. [V2](https://agentclientprotocol.com/protocol/v2/prompt-lifecycle#session-notices)
needs no opt-in. Notices are not assistant messages. Loki does not replay them.

A failed command or turn returns a request error in v1. In v2, a failure after
insertion has no second reply. Look for an idle `state_update` with
`stopReason: "error"` and an `error` object. Cancellation uses the `cancelled`
stop reason. Tool failures stay attached to their tool calls.

For compaction, v1 keeps the original prompt pending and separately replies to
each joined control when the shared operation settles; ordinary overlapping
prompts are rejected. Typed compaction progress needs the v1 client's
compaction capability.

With negotiated v2, prompt insertion is acknowledged independently of execution;
ordinary prompts can queue, and session-state/compaction updates report progress
and completion. Acknowledgement is not proof that inference or compaction has
finished. Cancelling queued execution does not erase an already acknowledged
user message. These are frontend protocol differences, not separate compaction
or model backends.

In v2, retry a `session/prompt` submission with the same `idempotencyKey` and
a new RPC ID. Loki returns the inserted message ID without repeating the work.
Use a new key to submit the same text intentionally. Keys for retained user
messages survive restart; keys for live-only commands such as `/compact` are
recognized only while the session stays active on that connection.

A v2 prompt error means Loki did not insert the message. If the front sent
it to a worker but lost the worker's reply, it cannot make that promise.
It ends the ACP connection without answering that request or its joined
retries. This closes **all sessions on that connection**. Reconnect and
resume the conversation to check its history. A missing reply does not mean
the prompt failed. Do not retry automatically if repeating work could cause
harm, especially for commands or prompts sent without a key.

Loki stores unconsumed submissions in `session_state.acp_unconsumed`, not in
the model transcript. Each entry holds the original blocks, message ID and
position among retained user messages. One atomic save moves the submission
into the transcript when its turn starts. Cancellation removes the queued work,
not the saved entry. On `session/resume`, use `replayFrom: {"type":"start"}`
to see retained messages in order. Without replay, Loki still recognizes retries.

### Message and saved-log formats

ACP messages are limited to **16 MiB of UTF-8 JSON before the newline** on both
client/front and front/worker channels. Clients need this budget, not a library's
usual 64 KiB line limit. Loki splits text updates into complete frames without
dropping text. Structured results such as model-option lists are not silently
truncated; oversized results produce an RPC error.

A result-size error does not imply an operation was rolled back: do not blindly
replay a mutating request. Oversized input closes the channel after an error;
IDs that leave insufficient error-response space are rejected before dispatch
with a null-ID error. The frame limit does not bound total conversation memory.

Uncompacted saved logs use schema v4; logs with context replacement use v5, with
the original archive retained. Full decoding/validation happens on actual resume,
not when merely listing saved-session summaries. There is no automatic migration
of arbitrary older formats.

In ACP v1, Loki advertises skills through `session/update` with
`sessionUpdate: "available_commands_update"`. Selecting a skill sends its text
as an ordinary prompt. This v1 wire example is for client authors:

```json
{
  "jsonrpc": "2.0",
  "id": 17,
  "method": "session/prompt",
  "params": {
    "sessionId": "YOUR_SESSION_ID",
    "prompt": [
      {"type": "text", "text": "/review-changes focus on error handling"}
    ]
  }
}
```

The model's Skill call uses an exact identifier without a slash and optional
arguments, for example:

```json
{"skill": "review-changes", "args": "focus on error handling"}
```

Neither path grants extra tools or permissions.

### Settings API and tests

Application code loads one `Settings` value through `loki_agent.settings`;
frontends do not parse settings files. Explicit layered loads let later options
override earlier ones. Hooks are identified by their section, and first
appearance fixes order. Terminal preference updates preserve unknown options and
hook definitions but not original comments/formatting.

Local development and CI use the same root-level parallel test driver. From the
Loki checkout:

```bash
python3 run_tests.py
python3 run_tests.py -p 'test_acp*' -j 4 -v -k prompt
```

Files run in separate Python processes. `-p` selects filenames, `-j` limits
workers, and `-s` selects a test directory. Unittest options such as `-v`, `-q`,
`-b`, `-f` and `-k` are forwarded. Live output is tagged by file, including
partial progress and stack diagnostics; a failing file makes the driver exit
nonzero.

Execution and diagnostic timers are **unlimited/off by default**.
`LOKI_SUITE_STALL_SECONDS=60` enables repeating worker stack dumps without
killing tests or changing results. `--timeout SECONDS` explicitly enables a
per-file execution limit. CI's job budget and diagnostic interval live in
`.github/workflows/python-app.yml`, not in test-driver defaults.
