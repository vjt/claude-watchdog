# claude-watchdog

![A copper robot asleep over a long scroll of notes while a brass night-watchman robot, pocket watch in hand, lays a fresh notebook on the desk](assets/cover.jpg)

Keeps one long-lived [Claude Code](https://docs.claude.com/en/docs/claude-code) session usable from
outside. It reads the session's transcript and its tmux pane, and types `/clear` and then a resume
prompt into the pane when the session is stuck on a refusal, has read too much context, or has been
idle too long. It can also nudge an idle session back into a turn, and revive the session's
[watchd](https://github.com/vjt/claude-watchd) plugin when it dies inside a session that does not.

One Python file, standard library only. One instance per session, configured by environment.

## Setup

You need Python 3.9+, tmux, and a Claude Code session running in a tmux pane.

```sh
git clone <this repo> ~/code/claude-watchdog
mkdir -p ~/.local/bin ~/.config/claude-watchdog
ln -s ~/code/claude-watchdog/claude_watchdog.py ~/.local/bin/claude-watchdog
```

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
| refusal text | `WATCHDOG_REFUSAL_PATTERN` matches an API error record, or a reply under 400 characters | yes | yes |
| context | the last reply read `WATCHDOG_MAX_CTX` or more tokens (`input` + `cache_read` + `cache_creation`) | yes | no |
| idle | no transcript activity for `WATCHDOG_IDLE_SEC`, and at least `WATCHDOG_IDLE_MIN_TURNS` turns since the last clear | yes | no |
| manual | SIGUSR1 | yes | no |
| nudge | no activity for `WATCHDOG_NUDGE_SEC`: types `WATCHDOG_NUDGE_PROMPT`, never clears | | |

**A turn in flight** is read from the last turn record of the transcript, never guessed from pending
tool calls: a prompt, a tool call, a tool result, or queued input taken for the next turn mean busy;
`system/turn_duration`, an interrupt, an API error, a refusal or a local command (`/model`, `/clear`)
mean idle. A reply that stopped (`end_turn`) is idle once `turn_duration` follows, or after 10 s.
Bookkeeping records (titles, cost, attachments) do not count. Nothing is typed while a turn runs:
a `/clear` typed then waits in Claude Code's queue until the turn ends.

**Sequence.** The warning is typed, and the watchdog waits for the turn it starts to end (up to
`WATCHDOG_FLUSH_MAX`, in case it never starts), then for the session to be idle, then types
`/clear`. When the new transcript appears it types the resume prompt.

**Latch.** After typing `/clear` nothing fires until a new transcript appears, whatever the old one
still says. If none appears in `WATCHDOG_CLEAR_LOST_SEC`, the clear counts as lost and the triggers
re-arm. After a clear, automatic triggers wait `WATCHDOG_COOLDOWN_SEC`. SIGUSR1 during a clear is
ignored.

**Guards.** Before typing anything it captures the pane and types only if it sees Claude Code's
input box (a `─` border, then `❯` at column 0), the box is empty, the footer does not say
`esc to interrupt`, there is no spinner (`✽ Verb… (`) above the box, and no dialog footer
(`Enter to confirm`, `Esc to cancel`, `↑/↓ to navigate`, a `1. Yes` option). Text and Enter are sent
separately; it checks that the text reached the box before Enter and that the box let go of it
after. Newlines in a prompt are typed as spaces.

**The pane**, in this order of configuration: `WATCHDOG_PANE` (a pane id like `%3`), or
`WATCHDOG_PANE_ROLE` (the pane whose tmux user option `@role` has that value: `tmux set -p -t %3
@role orch`; it follows the pane through `break-pane` and `join-pane`), or `WATCHDOG_WINDOW` (a window name in any tmux session) whose pane runs `WATCHDOG_PANE_CMD`
(optionally `WATCHDOG_PANE_INDEX`), or the pane running `WATCHDOG_PANE_CMD` in
`WATCHDOG_SESSION_DIR`. Where tmux shows `node` and no path (FreeBSD), the last falls back to the
pane whose process tree runs `claude`. Never by pane title: Claude Code renames its pane. More than
one match is refused rather than guessed.

**Notifications.** `WATCHDOG_NOTIFY_CMD` runs through `sh -c` with the text on stdin and
`WATCHDOG_EVENT` and `WATCHDOG_LABEL` in its environment. Events: `forced-clear` (a refusal clear),
`escalate` (a clear or a reload blocked for `WATCHDOG_ESCALATE_SEC`: no pane, a dialog, no input
box), `recovered`, `clear-lost`, `clear-abandoned`, `watchd-dead` (see below). Unset, they are only
logged. Anything that routes on the event belongs in a script of yours:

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
| `WATCHDOG_CLEAR_LOST_SEC` | `1800` | a `/clear` with no new transcript after this is lost; also how long a pending clear may wait to be typed |
| `WATCHDOG_COOLDOWN_SEC` | `60` | quiet time after a clear |
| `WATCHDOG_ESCALATE_SEC` | `300` | a clear blocked this long sends `escalate` |
| `WATCHDOG_POLL_SEC` | `2` | poll interval |
| `WATCHDOG_WARN_PROMPT` | asks to write in-flight state to notes, then stop | typed before a clear |
| `WATCHDOG_RESUME_PROMPT` | asks to re-read notes and carry on | typed after a clear; empty = none |
| `WATCHDOG_RESUME_PROMPT_FILE` | | file with the resume prompt, read at each use; wins over the above |
| `WATCHDOG_NUDGE_PROMPT` | asks to pick up waiting work or say there is none | the nudge |
| `WATCHDOG_FORCED_CLEAR_MSG` | `{label}: forced /clear ({reason}), ...` | text of the `forced-clear` notification |
| `WATCHDOG_REFUSAL_PATTERN` | API refusal wording | regex for refusal text; empty = structural refusals only |
| `WATCHDOG_NOTIFY_CMD` | | notification command; unset = log only |
| `WATCHDOG_LABEL` | `claude-watchdog` | name in notifications |
| `WATCHDOG_GRANT_AS` | | see below |
| `WATCHDOG_WATCHD_CHECK` | | watchd's `scripts/watchd-check`; set, it revives a dead watchd (needs `WATCHDOG_SESSION_DIR`) |
| `WATCHDOG_WATCHD_DATA` | `~/.claude/plugins/data/watchd-inline` | watchd's data folder (`CLAUDE_PLUGIN_DATA`); an installed plugin's is named after its marketplace |
| `WATCHDOG_STATE_DIR` | `$XDG_STATE_HOME/claude-watchdog/<label>` | where watchd evidence is kept (`~/.local/state` without `XDG_STATE_HOME`) |

**Another user's session.** The watchdog must run as the tmux server's owner. To watch a session
that runs as another user, give the watchdog's user read access to that user's transcript
directory with a default ACL, and set `WATCHDOG_GRANT_AS` to that user: Claude Code creates each
transcript `0600`, which masks the inherited ACL, and the watchdog raises the mask with
`sudo -n -u <user> setfacl -m m::r <transcript>` (allow that in sudoers).

## Limits

- A second Claude Code session started in the same directory writes a new transcript too, and the
  watchdog follows it. One session per directory.
- The pane reading follows what Claude Code renders today; `status` shows what it reads.
- Claude Code does not write the context window into the transcript: for a `%` limit, set
  `WATCHDOG_CTX_WINDOW` unless the model id ends in `[1m]`.

## Tests

```sh
python3 -m pytest
WATCHD_CHECK=~/code/claude-watchd/scripts/watchd-check python3 -m pytest   # also the real watchd-check
```

## License

MIT
