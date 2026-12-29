# claude-watchdog

![A copper robot asleep over a long scroll of notes while a brass night-watchman robot, pocket watch in hand, lays a fresh notebook on the desk](assets/cover.jpg)

Keeps one long-lived [Claude Code](https://docs.claude.com/en/docs/claude-code) session usable from
outside. It reads the session's transcript and its tmux pane, and types `/clear` and then a resume
prompt into the pane when the session is stuck on a refusal, has read too much context, or has been
idle too long. It can also nudge an idle session back into a turn, and revive the session's
[watchd](https://github.com/vjt/claude-watchd) plugin when it dies inside a session that does not.
A session that is killed it reports, starts again in its pane, and tells to go on.
It announces a dialog that opens in the pane (a permission prompt, a question, folder trust, a command
that auto mode blocked), and answers it, or types a restore after an Esc, when another program asks through `request`: the
watchdog stays the one thing that types into the pane.

One Python file, standard library only. One instance per session, configured by environment.

## Setup

You need Python 3.9+, tmux (3.3+ to start a killed session again), and a Claude Code session running in a tmux pane.

```sh
git clone <this repo> ~/code/claude-watchdog
mkdir -p ~/.local/bin ~/.config/claude-watchdog
ln -s ~/code/claude-watchdog/claude_watchdog.py ~/.local/bin/claude-watchdog
```

Turn [prompt suggestions](https://code.claude.com/docs/en/interactive-mode#turn-prompt-suggestions-off)
off in the session. Claude Code writes them, dim, into the empty input box; on the captured screen they
look like something you typed and did not send, and the watchdog never types over a draft: no warning,
no `/clear`. Either start the session with the variable, which goes in Claude Code's environment and
does nothing in the watchdog's:

```sh
CLAUDE_CODE_ENABLE_PROMPT_SUGGESTION=false claude
```

or put `"promptSuggestionEnabled": false` in the `settings.json` it reads (`~/.claude/settings.json` is
for all your sessions).

Describe the session in `~/.config/claude-watchdog/<name>.env`. The minimum is the directory the
session was started in; the pane is then the one running `claude` with that working directory:

```sh
WATCHDOG_SESSION_DIR=/home/me/projects/mybot
WATCHDOG_RESUME_PROMPT="Resumed after an automatic /clear: read NOTES.md and carry on."
```

Check what it sees, with the same environment:

```sh
(set -a; . ~/.config/claude-watchdog/mybot.env; claude-watchdog status)
```

```
transcript: /home/me/.claude/projects/-home-me-projects-mybot/3f2c....jsonl (41s since last write)
turn: idle, 12 ended; context 162567 of 300000 allowed (claude-opus-5-5)
pane: %0, ready (input box empty, not busy, no dialog)
suggestions: off, promptSuggestionEnabled=false in /home/me/.claude/settings.json
```

Run it:

- **systemd** (user unit):
  ```sh
  cp ~/code/claude-watchdog/systemd/claude-watchdog@.service ~/.config/systemd/user/
  systemctl --user daemon-reload
  systemctl --user enable --now claude-watchdog@mybot
  journalctl --user -u claude-watchdog@mybot -f
  ```
- **FreeBSD** rc(8): render `rc.d/claude_watchdog.in` as its header says.

Force a clear to try it out: `systemctl --user kill -s SIGUSR1 claude-watchdog@mybot`.

## How it works

Every `WATCHDOG_POLL_SEC` it reads new records from the session's transcript, the newest
`*.jsonl` in `~/.claude/projects/<dir>/`, where `<dir>` is the session's directory with every
character that is not a letter or a digit turned into `-`.

**Triggers.**

| trigger | fires when | warning first | announced |
|---|---|---|---|
| refusal | an assistant record with `stop_reason: refusal`, or a system record whose subtype names a refusal | no: a refusing session cannot act on one | yes |
| refusal text | `WATCHDOG_REFUSAL_PATTERN` matches the error record Claude Code writes in place of a reply | yes | yes |
| context | the last reply read `WATCHDOG_MAX_CTX` or more tokens (`input` + `cache_read` + `cache_creation`) | yes | no |
| idle | no transcript activity for `WATCHDOG_IDLE_SEC`, and at least `WATCHDOG_IDLE_MIN_TURNS` turns since the last clear, and no background agent or workflow running | yes | no |
| manual | SIGUSR1 | yes | no |
| nudge | no activity for `WATCHDOG_NUDGE_SEC`: types `WATCHDOG_NUDGE_PROMPT`, never clears | | |

**A turn in flight** is read from the last turn record of the transcript, never guessed from pending
tool calls: a prompt, a tool call, a tool result, or queued input taken for the next turn mean busy;
`system/turn_duration`, an interrupt, an API error, a refusal or a local command (`/model`, `/clear`)
mean idle. A reply that stopped (`end_turn`) is idle once `turn_duration` follows, or after 10 s.
A session that waits for its background agents or workflows is not idle for the idle clear and the
nudge, by the count Claude Code writes in `turn_duration`; background shells are not in it. The other
clears do not wait: agents, workflows and shells live through a `/clear` and report to the new
session, which knows of them only what the notes say.
Bookkeeping records (titles, cost, attachments) do not count. Nothing is typed while a turn runs:
a `/clear` typed then waits in Claude Code's queue until the turn ends.

**Sequence.** The warning is typed, and the watchdog waits for the turn it starts to end (up to
`WATCHDOG_FLUSH_MAX`, in case it never starts), then for the session to be idle, then types
`/clear`. If another turn ran in the meantime (a message that was waiting), the notes are older than
the work: the triggers are looked at again, and a clear that still stands gets a new warning. When the new transcript appears it types the resume prompt.

**Latch.** After typing `/clear` nothing fires until a new transcript appears, whatever the old one
still says. If none appears in `WATCHDOG_CLEAR_LOST_SEC`, the clear counts as lost and the triggers
re-arm. After a clear, automatic triggers wait `WATCHDOG_COOLDOWN_SEC`. SIGUSR1 during a clear is
ignored. A refusal clears once: if the session is refused again before any turn of it ended, another
`/clear` would end the same way, so the watchdog sends `stuck` and types nothing until a turn ends
well or SIGUSR1 comes.

**A restart of the watchdog** goes on from `WATCHDOG_STATE_DIR/state.json`: the step it was at, and the
transcripts it knew. Once `/clear` went in the resume prompt is owed: it waits for the input box as
long as it takes, with an `escalate` after `WATCHDOG_ESCALATE_SEC`.

**A session that ends.** The watchdog knows the session's process, not only its screen, and sets
`remain-on-exit failed` on its pane: tmux then closes a pane whose program ended with status 0, and
keeps, dead, one whose program was killed or failed. So how it ended is a fact:

| the pane | what happened | what the watchdog does |
| --- | --- | --- |
| dead | killed (the OOM killer, a signal), or failed | `gone`; a new shell in the same pane, the line in the pane's `@start` option typed into it, then the resume prompt and `recovered` |
| a live shell | somebody left it: `/exit`, Ctrl-C or Ctrl-D twice | `left`, nothing else |
| closed | somebody closed it | `left`, nothing else |
| gone with the tmux server | the server died, or the host was restarted | `gone`; whoever builds the panes builds them again, then the resume prompt and `recovered` |

`@start` is the line that starts the session, kept on the pane by whoever types it there first, so
that nobody else has to know it. It ends in `|| exit`, which makes the shell pass a kill on to the
pane and stay after an `/exit`:

```sh
start='CLAUDE_CODE_ENABLE_PROMPT_SUGGESTION=false claude --continue || exit'
tmux set-option -p -t "$pane" @start "$start"
tmux send-keys -t "$pane" -l "$start"; tmux send-keys -t "$pane" Enter
```

It is started again once: if it ends again before a turn has ended, or is not back within
`WATCHDOG_ESCALATE_SEC`, or its pane has no `@start`, the watchdog sends `stuck` and leaves it to a
person. Whoever starts it, a session that was killed gets its resume prompt; one that was left does
not. `status` prints the process and the line it would be started with. A session typed without
`|| exit` whose process alone is killed leaves a live shell, and looks like an `/exit`.

**Guards.** Before typing anything it captures the pane and types only if it sees Claude Code's
input box (a `─` border, then `❯` at column 0), the box is empty, the footer does not say
`esc to interrupt`, there is no spinner (`✽ Verb… (`) above the box, and no dialog (key hints such
as `enter to confirm`, `esc to cancel`, `↑/↓ to navigate`, in either case, or a `1. Yes` option).
Text and Enter are sent
separately; it checks before Enter that the box holds the text and nothing else, so what somebody
starts to type in that second is not sent with it, and after it that the box let go. Newlines in a
prompt are typed as spaces.

A full input box holds a clear back without an `escalate`: whoever is typing can see it. Where prompt
suggestions are on it may be one of those, with nobody there, so it escalates and says so; it still
types nothing. Whether they are on it reads where Claude Code does: the variable in the settings files
(local, project, user) or in the environment of the session's process, then the key in the same files.
It says so in `status`, and in the log for each session it finds with them on, or where it cannot read
that (another user's session). It does not look at managed settings, nor at `--settings`.

**The pane**, in this order of configuration: `WATCHDOG_PANE` (a pane id like `%3`, while it runs
`WATCHDOG_PANE_CMD` in `WATCHDOG_SESSION_DIR`: after the tmux server starts again the id is another
pane's), or
`WATCHDOG_PANE_ROLE` (the pane whose tmux user option `@role` has that value: `tmux set -p -t %3
@role orch`; it follows the pane through `break-pane` and `join-pane`), or `WATCHDOG_WINDOW` (a window name in any tmux session) whose pane runs `WATCHDOG_PANE_CMD`
(optionally `WATCHDOG_PANE_INDEX`), or the pane running `WATCHDOG_PANE_CMD` in
`WATCHDOG_SESSION_DIR`. Where tmux shows `node` and no path (FreeBSD), the last falls back to the
pane whose process tree runs `claude`. Never by pane title: Claude Code renames its pane. More than
one match is refused rather than guessed.

**Notifications.** `WATCHDOG_NOTIFY_CMD` runs through `sh -c` with the text on stdin and
`WATCHDOG_EVENT` and `WATCHDOG_LABEL` in its environment. Events: `forced-clear` (a refusal clear),
`gone` (the session's process was killed, and what was done about it), `left` (it ended by somebody's
wish), `stuck` (what the watchdog did once did not help, a clear after a refusal or a new start after
a kill: it does not do it again, somebody has to look), `escalate` (a clear or a reload blocked for `WATCHDOG_ESCALATE_SEC`: no
pane, a dialog, no input box), `recovered`, `clear-lost`, `clear-abandoned`, `watchd-dead` (see below), `dialog` and
`dialog-gone` (see [Dialogs](#dialogs), with `WATCHDOG_DIALOG` in the environment too). Unset, they
are only logged. Anything that routes on the event belongs in a script of yours:

```sh
WATCHDOG_NOTIFY_CMD="logger -t claude-watchdog"
WATCHDOG_NOTIFY_CMD=/home/me/bin/watchdog-notify     # reads $WATCHDOG_EVENT and stdin
```

## Reviving watchd

[watchd](https://github.com/vjt/claude-watchd) runs a session's event watches and its schedule
from inside the session, as a plugin module. A plugin reload can leave that module dead while the
session lives on: no error on screen, the session just stops hearing its watches. The fix is
`/reload-plugins` typed into the session, which is the watchdog's trade, so it does it instead of
asking a person to notice.

Set `WATCHDOG_WATCHD_CHECK` to watchd's `scripts/watchd-check`. The watchdog runs it and reads its
line for the board of `WATCHDOG_SESSION_DIR`; the rule stays in that script. DEAD there means the
lease's process runs but its beat is `LEASE_MS` old or older, the plugin's own number. The watchdog
reads that number where the script does (`hooks/schedule.ts`) and uses it for its own timing:

- **Check** once a lease period. `ok`, `gone`, `free`, `?` or no board: nothing to do (a session
  that ended leaves the board to the next one in that directory).
- **DEAD: keep the evidence first.** The reload rewrites the board and the state file, so before
  anything is typed it copies them (and a half-written state file, and the session's Claude Code
  debug log, where watchd logs, if debug is on), modification times kept, with the pane's screen,
  watchd-check's output and a `MANIFEST` of times and sources, into
  `WATCHDOG_STATE_DIR/watchd-<time>/`, and logs where.
- **Reload.** `/reload-plugins` goes in under the same guards as `/clear`: no clear under way, the
  turn over, the input box empty, no dialog, and the same escalation when the pane stays blocked.
- **Look again** one lease period after it went in. `ok`: logs `watchd revived`. Still DEAD: what
  did not take is done once more, as with keys that did not land (evidence again, reload again).
  Still DEAD after that: one `watchd-dead` notification for the incident, and no more reloads
  until the verdict changes. Any verdict but DEAD ends the incident.

## Dialogs

Claude Code puts a dialog where the input box was: a permission prompt, an `AskUserQuestion`
question, folder trust, a picker. Nothing can be typed into the session until someone answers it.
Every poll the watchdog reads the bottom of the pane, and when the pane's last line is a dialog's
key hints (`esc to cancel`, `enter to confirm`, ...) it reads the dialog above them, up to its top
border:

```
────────────────────────────────────────
 Bash command                                   title
 touch x                                        the rest are its lines
 Do you want to proceed?
 ❯ 1. Yes                                       options; "❯" is the selection
   2. Yes, and always allow access to
      /srv/project from this project            a long option wraps under its label
   3. No

 tab to amend · ctrl+x r to report unwanted prompt · esc to cancel
```

- **`dialog`**, once when a dialog shows, whether or not a clear is waiting and before any
  transcript exists (folder trust comes first). The text on stdin is one line,
  `<label>: dialog open in pane %3: Bash command: 1. Yes | 2. ... | 3. No`, and
  `WATCHDOG_DIALOG` holds it as JSON:
  ```json
  {"id": "<sha256 of the dialog's text>", "title": "Bash command",
   "lines": ["touch x", "", "Do you want to proceed?", "  1. Yes", "  2. Yes, and always allow access to",
             "     /srv/project from this project", "  3. No"],
   "options": [{"n": 1, "label": "Yes"}, {"n": 2, "label": "Yes, and always allow access to"},
               {"n": 3, "label": "No"}]}
  ```
  `id` hashes the dialog's text from its title down, with the `❯` and Claude Code's countdown ("will
  automatically block this request in 1:56") left out: moving the selection, or a second gone by, is
  the same dialog, anything else on it (another question, a toggled checkbox, the same prompt
  wrapped again on a resized pane) is another. `lines` is everything under the title, dedented,
  options and their descriptions included, without the `╌` separators. An option's `label` is its
  first line: what wraps, and an `AskUserQuestion` description under it, is in `lines`, since the
  screen draws the two the same way.
- **`dialog-gone`** when it leaves the screen, answered or replaced by another, with
  `WATCHDOG_DIALOG` = `{"id": "<the same id>"}`. A pane that cannot be found or read for a while
  says nothing: unknown is not gone. The same dialog showing again later is announced again.

  A dialog taller than the pane has lost its first lines, the title with them, and Claude Code keeps
  no scrollback: its `title` is `(the top of this dialog is off the screen)`, and `lines` is what can
  be seen. Whoever answers it answers for more than that. When the text of an open dialog changes by
  itself it is announced again under its new `id`, and the log has the lines that changed.

**A command that auto mode blocked.** When Claude's turn ends and its last call was a command that auto
mode blocked, Claude Code asks about it in a card above the input box, which stays and works:

```
╭ Run anyway? Auto mode blocked it: Destructive or Unwanted Actions       title
│ Claude says: Remove the old backups                                     its lines
│ │ set -e
│ │ rm -rf ../backups/2023
╰ ctrl+x y this session · ctrl+x o once · ctrl+x d deny · Learn more      options, with their keys
──────────────────────────────────────────────────────────────────────
❯
```

It is a dialog like the others: `dialog`, `dialog-gone`, the same JSON. The options are read off the last
row: a narrow pane shows fewer hints, and only what it shows can be chosen. What was measured on
2.1.358, and what follows from it:

- The card stays until it is answered, or a prompt or `/clear` goes in. A turn that nobody typed (a
  background job ended) hides it and it comes back, so while a turn runs it counts as still open.
- Claude Code draws it only if the whole command fits. If not, it prints `Blocked by auto mode … ·
  /permissions to review`, without keys: there is nothing to announce, and `/permissions` in the
  terminal is the way. A blocked `Monitor` call got no card either.
- Nobody can say yes to a command they cannot read whole. If a row of it ends up cut (`…`), or the top is
  off the screen, `lines` gets it whole from the transcript, when the session's last call is the blocked
  one and what shows matches it. Else `deny` is the only option, and the last of `lines` says why.
- The watchdog's own prompts (the warning, `/clear`, the resume prompt, the nudge) would take the
  question away, so they wait for the answer, with the usual `escalate`, for `WATCHDOG_CLEAR_LOST_SEC`
  from when it was announced. Then they go in: the warning lets the session note what was blocked.
  `/reload-plugins` goes in at once, it leaves the card there.

## Requests

A program that is not at the keyboard asks the watchdog to type for it, so the watchdog stays the
only thing that types into the pane: its pane lookup, its guards, and no race with its own clears.

```sh
claude-watchdog request --instance mybot '{"kind": "unstop", "by": "alice"}'
claude-watchdog request --instance mybot '{"kind": "answer", "dialog": "<id>", "choice": 2, "by": "alice"}'
```

`<name>` is the instance: `~/.config/claude-watchdog/<name>.env`, the file `claude-watchdog@<name>`
loads, read to find that instance's `WATCHDOG_STATE_DIR`. The request waits there in a spool, the
running watchdog takes it on its next poll, and `request` prints its answer as one JSON line,
`{"ok": true, "why": "typed into pane %3"}`, and exits **0** done, **2** refused or busy, **1** an
error or no answer. `--timeout <sec>` (default 60) is how long it waits.

- **`unstop`** types `WATCHDOG_UNSTOP_PROMPT` with `{by}` filled in (`by` as one line of printable
  text: an escape would be a key). After an Esc, Claude Code takes nothing from a plugin until a
  person types into the session; this is that input, sent only when someone asks for it. It goes
  in under the guards of every typed line, and never waits for them: a draft in the input box, a
  dialog, a blocked command's card, a turn running (the transcript's or the pane's), or a `/clear`
  under way, and the answer is `ok: false` with that reason, exit 2.
- **`answer`** captures the pane again and checks that the dialog on screen still has id `dialog`;
  a different one, or none, is `{"ok": false, "why": "stale"}`. Then option `choice`'s key: its
  digit, which picks and confirms a numbered option, alone; for an unnumbered list (folder trust,
  where a digit does nothing) the arrows to it, then Enter; for a blocked command's card the keys
  the card shows (`ctrl+x`, then `o`), with a look before each next one that the same card is there.
  Then it checks that the dialog left the screen; still there is `ok: false`, exit 2. While a turn
  hides the card the answer is `ok: false`, `a turn is running`, not `stale`: ask again after it.
  `ok: true` says the keys were taken: after a yes Claude tries again, and auto mode checks again.
  Nothing answers a dialog but this request.

**The spool**, `WATCHDOG_STATE_DIR/requests/`: `request` writes `<id>.json` (under a temporary
name, then renamed) and holds a `flock` on it until it has its answer or gives up. The watchdog
renames it `<id>.taken`, serves it if its requester still holds the lock, and writes
`<id>.result` whole; `request` reads it and removes both. A request whose requester left is
nobody's: not served, and an answer nobody reads is swept away. A request taken by a watchdog that
then stopped is answered by the next one with an error: it may have run. One request that types
per poll; the next waits for the next poll, which sees what the first started.

The watchdog holds a `flock` on the session's transcript directory as long as it runs. A session has
one watchdog, whatever its label: a second one types nothing, sends `escalate` after
`WATCHDOG_ESCALATE_SEC`, and takes over when the first ends. So does one that cannot read the
directory. And a `request` with nobody to answer it fails at once instead of waiting. A request
still waiting when `--timeout` runs out is withdrawn and never runs; one already taken may have run,
and the answer says which.

## Configuration

Environment only. In an env file, double-quote values with spaces and avoid `$` and backticks,
so the same file works for systemd and for rc.subr. Message templates fill in `{label}`,
`{reason}` (what triggered the clear) and, for the nudge, `{idle}` (seconds).

| variable | default | meaning |
|---|---|---|
| `WATCHDOG_SESSION_DIR` | | directory the session runs in; gives the transcript directory and the pane by cwd |
| `WATCHDOG_PROJECT_DIR` | from `WATCHDOG_SESSION_DIR` | the transcript directory, when it is elsewhere |
| `WATCHDOG_PANE` | | tmux pane id (`%3`) |
| `WATCHDOG_PANE_ROLE` | | value of the pane's `@role` user option |
| `WATCHDOG_WINDOW` | | tmux window name, any session |
| `WATCHDOG_PANE_CMD` | `claude` | the pane's foreground command, as tmux reports it |
| `WATCHDOG_PANE_INDEX` | any | pane index within `WATCHDOG_WINDOW` |
| `WATCHDOG_MAX_CTX` | `300000` | context limit: tokens, or `NN%` of `WATCHDOG_CTX_WINDOW` |
| `WATCHDOG_CTX_WINDOW` | `1000000` for a `[1m]` model id, else `200000` | context window for a `%` limit; transcripts do not record it, so set it |
| `WATCHDOG_IDLE_SEC` | `3600` | idle clear after this long; `0` = never |
| `WATCHDOG_IDLE_MIN_TURNS` | `2` | turns ended since the last clear before an idle clear (the resume prompt is one) |
| `WATCHDOG_NUDGE_SEC` | `0` | nudge after this long idle, then at most this often; `0` = never |
| `WATCHDOG_FLUSH_MAX` | `180` | seconds to wait for the warning's turn to end; past it, `/clear` goes in once the session is idle |
| `WATCHDOG_CLEAR_LOST_SEC` | `1800` | a `/clear` with no new transcript after this is lost; also how long a pending clear may wait to be typed, and how long a prompt waits for the answer about a blocked command |
| `WATCHDOG_COOLDOWN_SEC` | `60` | quiet time after a clear |
| `WATCHDOG_ESCALATE_SEC` | `300` | a clear blocked this long sends `escalate`; a killed session not back after this, `stuck` |
| `WATCHDOG_POLL_SEC` | `2` | poll interval |
| `WATCHDOG_WARN_PROMPT` | asks to write in-flight state to notes, then stop | typed before a clear |
| `WATCHDOG_RESUME_PROMPT` | asks to re-read notes and carry on | typed after a clear, and into a session that is back after a kill; empty = none |
| `WATCHDOG_RESUME_PROMPT_FILE` | | file with the resume prompt, read at each use; wins over the above |
| `WATCHDOG_NUDGE_PROMPT` | asks to pick up waiting work or say there is none | the nudge |
| `WATCHDOG_FORCED_CLEAR_MSG` | `{label}: forced /clear ({reason}), ...` | text of the `forced-clear` notification |
| `WATCHDOG_UNSTOP_PROMPT` | `[voce] {by} ha ripristinato la sessione dopo l'Esc` | typed for an `unstop` request; `{by}` is who asked |
| `WATCHDOG_REFUSAL_PATTERN` | API refusal wording | regex for refusal text in an API error record; empty = structural refusals only |
| `WATCHDOG_NOTIFY_CMD` | | notification command; unset = log only |
| `WATCHDOG_LABEL` | `claude-watchdog` | name in notifications |
| `WATCHDOG_GRANT_AS` | | see below |
| `WATCHDOG_WATCHD_CHECK` | | watchd's `scripts/watchd-check`; set, it revives a dead watchd (needs `WATCHDOG_SESSION_DIR`) |
| `WATCHDOG_WATCHD_DATA` | `~/.claude/plugins/data/watchd-inline` | watchd's data folder (`CLAUDE_PLUGIN_DATA`); an installed plugin's is named after its marketplace |
| `WATCHDOG_STATE_DIR` | `$XDG_STATE_HOME/claude-watchdog/<label>` | `state.json`, the request spool, and watchd evidence (`~/.local/state` without `XDG_STATE_HOME`) |

**Another user's session.** The watchdog must run as the tmux server's owner. To watch a session
that runs as another user, give the watchdog's user read access to that user's transcript
directory with a default ACL (a `chmod` of any directory on the way masks it: the watchdog is blind
then, and says so), and set `WATCHDOG_GRANT_AS` to that user: Claude Code creates each
transcript `0600`, which masks the inherited ACL, and the watchdog raises the mask with
`sudo -n -u <user> setfacl -m m::r <transcript>` (allow that in sudoers).

## Limits

- A second Claude Code session started in the same directory writes a new transcript too, and the
  watchdog follows it. One session per directory.
- The pane reading follows what Claude Code renders today; `status` shows what it reads. The
  dialog formats were measured on Claude Code 2.1.346, the blocked command's card on 2.1.358
  (`tests/fixtures/`).
- A prompt of more than 800 characters does not go in: Claude Code shows it as `[Pasted text #1]`,
  and the watchdog sends only what it can read back. Put the text in a file and name the file.
- A multi-select question toggles its options by digit, but its `Next` has no number: that step
  needs the keyboard.
- Claude Code does not write the context window into the transcript: for a `%` limit, set
  `WATCHDOG_CTX_WINDOW` unless the model id ends in `[1m]`.

## Tests

```sh
python3 -m pytest
WATCHD_CHECK=~/code/claude-watchd/scripts/watchd-check python3 -m pytest   # also the real watchd-check
```

## License

MIT
