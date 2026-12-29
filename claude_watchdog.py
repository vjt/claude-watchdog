#!/usr/bin/env python3
"""claude-watchdog: keep one long-lived Claude Code session usable, from outside.

It reads the session's transcript (~/.claude/projects/<dir>/*.jsonl) and its
tmux pane, and types `/clear` and then a resume prompt into the pane when

  refusal  the API refused: stop_reason "refusal", a system record whose
           subtype names a refusal, or an API error with refusal wording
  context  the last reply read WATCHDOG_MAX_CTX or more tokens of context
  idle     nothing happened in the transcript for WATCHDOG_IDLE_SEC
  manual   the process got SIGUSR1

Before any clear but a structural refusal it types a warning and waits for that
turn to end. Once it has typed /clear it fires nothing until a new transcript
appears, or WATCHDOG_CLEAR_LOST_SEC passes. Optionally it nudges a session idle
for WATCHDOG_NUDGE_SEC. A session whose process was killed it starts again in
its pane, once, and gives it the resume prompt; one that somebody left it
leaves alone. With WATCHDOG_WATCHD_CHECK it also asks watchd's
scripts/watchd-check whether the session's watchd plugin is alive, and when it
is DEAD keeps the evidence and types /reload-plugins. It announces a dialog
open in the pane, or a command that auto mode blocked, and answers it, or types
a restore after an Esc, when `request` asks. Configuration is environment only: see README.md.

    claude_watchdog.py           run
    claude_watchdog.py status    look at the transcript and the pane once, exit
    claude_watchdog.py request --instance <name> [--timeout <sec>] '<json>'
                                 hand a request to a running instance, print its answer
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import unicodedata
from dataclasses import dataclass, field, replace
from pathlib import Path

# --- transcript ------------------------------------------------------------

# Record types that say where the turn is. Everything else in a transcript is
# bookkeeping (titles, cost, attachments, file history, ...), which Claude Code
# also writes after a turn has ended, sometimes hours later.
TURN_RECORDS = {"assistant", "user", "system", "queue-operation"}
IDLE, BUSY, ENDING = "idle", "busy", "ending"
# An assistant record stopped for any other reason (end_turn, stop_sequence,
# max_tokens) closes the turn: ENDING until system/turn_duration confirms it.
CONTINUES = {"tool_use", "pause_turn", None}
# end_turn -> turn_duration takes a few seconds while Stop hooks run (under 9 s
# measured). Past this, an ENDING turn counts as ended even if turn_duration
# never comes.
SETTLE_SEC = 10

# API refusal wording, looked for only in the error record Claude Code writes in
# place of a reply: there the words are the API's. In a reply they are the
# model's, who may be quoting somebody.
REFUSAL_TEXT = (r"unable to respond to this request|appears to violate our Usage Policy"
                r"|Usage Policy|safeguards flagged this message|Cyber Verification Program")

PENDING_KEYS = ("pendingBackgroundAgentCount", "pendingWorkflowCount")
CTX_KEYS = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(b.get("text", "") for b in content
                         if isinstance(b, dict) and b.get("type") == "text")
    return ""


def _blocks(msg: dict) -> list[dict]:
    content = msg.get("content")
    return [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []


class Session:
    """What one transcript says: where the turn is, how much context the last
    reply read, which model answered, how many turns have ended, how many of
    them well, and the refusal the last one met."""

    def __init__(self, path: Path, now: float):
        self.path = path
        self.pos = 0
        self.buf = b""
        self.state = IDLE
        # Queued input taken for the next turn and not in the transcript yet.
        # Claude Code writes the dequeue before the old turn's turn_duration.
        self.pending_input = False
        self.ctx = 0
        self.model = ""
        self.turns = 0
        self.good = 0  # turns whose reply came to its own end, and no refusal in them
        self.refused: tuple[str, str] | None = None  # ("refusal" | "aup", reason)
        # Background agents and workflows the last turn left running, by Claude
        # Code's own count: each one's end starts a turn. A shell is not counted,
        # there or here: a server or a tail never ends.
        self.pending = 0
        # The command of the last call, if auto mode blocked it: the one Claude Code
        # asks about once the turn ends.
        self.blocked: str | None = None
        self.call: tuple[str, str | None] = ("", None)  # the last call: its id and its command
        self.last_activity = now

    def read(self) -> list[dict]:
        """New complete records. A line still being written waits for its end."""
        try:
            with self.path.open("rb") as f:
                f.seek(self.pos)
                data = f.read()
        except OSError:
            return []
        self.pos += len(data)
        *lines, self.buf = (self.buf + data).split(b"\n")
        out = []
        for line in lines:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if isinstance(rec, dict):
                out.append(rec)
        return out

    def feed(self, rec: dict, now: float, refusal_re) -> None:
        """Apply one record."""
        kind = rec.get("type")
        if kind not in TURN_RECORDS or rec.get("isSidechain"):
            return
        self.last_activity = now
        msg = rec.get("message")
        msg = msg if isinstance(msg, dict) else {}
        if kind == "assistant":
            self._assistant(rec, msg, refusal_re)
        elif kind == "user":
            # A prompt, a tool_result, a skill body, a hook's feedback: the
            # model is about to run. The gap between a tool_result and the
            # next assistant record is a turn in flight too.
            self.pending_input = False
            if self.state == IDLE and rec.get("rowSource") == "recorded" and not rec.get("turnOrigin"):
                return  # written down after the turn, for the next one to read: it starts none
            decision = rec.get("permissionDecision") or {}
            if (decision.get("decision"), decision.get("reasonType")) == ("reject", "classifier") \
                    and self.call[0] in (b.get("tool_use_id") for b in _blocks(msg)):
                self.blocked = self.call[1]
            if self.state == IDLE:  # a new turn: its own end says whether the refusal stands
                self.refused = None
            if "[Request interrupted by user" in _text(msg.get("content")):
                self._end()
            else:
                self.state = BUSY
        elif kind == "system":
            sub = str(rec.get("subtype") or "")
            if "refusal" in sub.lower():
                self._end(("refusal", f"system/{sub}"))
            elif sub == "turn_duration":
                self.pending = sum(rec.get(k) or 0 for k in PENDING_KEYS)
                self._end()
            elif sub == "local_command":  # /model, /clear, ...: no model turn
                self.pending_input = False
                self.state = IDLE
            elif sub == "stop_hook_summary" and self.state == BUSY:
                self.state = ENDING
        elif rec.get("operation") == "dequeue":
            self.pending_input = True

    def _assistant(self, rec: dict, msg: dict, refusal_re) -> None:
        synthetic = msg.get("model") == "<synthetic>" or bool(rec.get("isApiErrorMessage"))
        if not synthetic:
            self.model = str(rec.get("requestedModel") or msg.get("model") or self.model)
            usage = msg.get("usage") or {}
            ctx = sum(usage.get(k) or 0 for k in CTX_KEYS)
            if ctx:
                self.ctx = ctx
        for block in _blocks(msg):
            if block.get("type") == "tool_use":
                self.call, self.blocked = (block.get("id"), (block.get("input") or {}).get("command")), None
        stop = msg.get("stop_reason")
        if stop == "refusal":
            self._end(("refusal", "stop_reason=refusal"))
        elif synthetic:  # an API error stands in for the reply: the turn is over
            m = refusal_re.search(_text(msg.get("content"))) if refusal_re else None
            self._end(("aup", f"refusal text {m.group(0)!r}") if m else None)
        else:
            self.state = BUSY if stop in CONTINUES else ENDING

    def cut(self, now: float) -> None:
        """The process that wrote this is gone, and a turn it had with it."""
        self.state, self.pending_input, self.pending, self.last_activity = IDLE, False, 0, now

    def _end(self, refused: tuple[str, str] | None = None) -> None:
        self.refused = self.refused or refused
        if self.state != IDLE:
            self.turns += 1
        if self.state == ENDING and not self.refused:
            self.good += 1
        self.state = IDLE

    def idle(self, now: float) -> float:
        """Seconds without anything to do. A session that waits for its agents has something."""
        return 0 if self.pending else now - self.last_activity

    def current(self, now: float) -> str:
        if self.pending_input:
            return BUSY
        if self.state == ENDING and now - self.last_activity >= SETTLE_SEC:
            self._end()
        return self.state


# --- pane ------------------------------------------------------------------

# What Claude Code renders at the bottom of its pane:
#
#   ✽ Warping… (12s · ↓ 1.2k tokens)              spinner, only while busy
#
#   ──────────────────────────────────            input box, top border
#   ❯ text being typed                            "❯" + NBSP at column 0
#     second line of it                           continuation lines
#   ──────────────────────────────────            bottom border
#     ⏵⏵ auto mode on · esc to interrupt          footer; status line, if any
#
# A dialog or picker (permissions, /model, folder trust) replaces the input
# box; their own cursor "❯" is indented, never at column 0. Switching the view
# to a subagent puts its name into the top border: not a box to type into.
# The spinner line is "<glyph> <Verb>… (<timer> ...": "✽ Warping… (12s · ↓ 40 tokens)",
# "· Crafting… (running PreToolUse hook · 2m 5s · ...)". Anchored at column 0, so a
# reply line (indented, or after "●") that happens to contain "… (" is not one.
SPINNER = re.compile(r"^[^\s●⎿] \S+… \(")
# Claude Code 2.1 writes its key hints in lower case ("enter to confirm · esc to cancel").
FOOTER = (r"Enter to confirm|Esc to cancel|Enter to select|Enter to save"
          r"|↑/↓ to navigate|Tab/Arrow keys to navigate")
DIALOG = re.compile(FOOTER + r"|↑/↓ to select|^[\s│]*(❯\s*)?1\.\s+Yes", re.IGNORECASE)
ABOVE_BOX = 10  # lines above the box where the spinner and its todo list live


def _is_rule(line: str) -> bool:
    s = line.strip()
    return len(s) >= 8 and set(s) == {"─"}


# A dialog (a permission request, a question, folder trust, a picker) takes the
# input box's place, at the bottom of the pane:
#
#   ──────────────────────────────────          top border, a rule
#    Bash command                               title
#    touch x                                    what it is about, between "╌" lines
#    Do you want to proceed?
#    ❯ 1. Yes                                   options, "❯" on the selected one
#      2. Yes, and always allow access to       a long one wraps under its label
#         /srv/project from this project
#      3. No
#                                               key hints, the pane's last line
#    tab to amend · ctrl+x r to report unwanted prompt · esc to cancel
#
# A digit picks a numbered option and confirms it. Folder trust numbers none
# ("❯ No, exit", "  Yes, I trust this folder"): a digit does not pick there,
# the arrows move the "❯" and Enter confirms.
DIALOG_FOOTER = re.compile(FOOTER, re.IGNORECASE)
DIALOG_TOP = {"─", "▔"}
OPTION = re.compile(r"(\d+)\.\s+(\S.*)")
# In a session nobody watches, a dialog counts down to its own "no", and the line is
# drawn anew each second: a clock, no part of what is asked. It wraps where the pane ends.
COUNTDOWN = re.compile(r"\s+".join(
    r"⚠ Claude Code will automatically block this request in \S+ to avoid holding up an unattended session".split()))
CURSOR = "❯"
NO_TOP = "(the top of this dialog is off the screen)"

# Auto mode blocked a command and Claude stopped without it: Claude Code asks about it in a
# card above the input box. The box stays, and works.
#
#   ╭ Run anyway? Auto mode blocked it: Destructive or Unwanted Actions
#   │ Claude says: Run the command from two.md
#   │ │ set -e                                    the command; "│" once if it takes one row
#   │ │ rm -rf ../old
#   ╰ ctrl+x y this session · ctrl+x o once · ctrl+x d deny · Learn more
#                          ✔ Update installed · /restart to apply      a notice, if any
#   ──────────────────────────────────            the input box
#
# The keys are in its last row, each option a chord and its label. A narrow pane drops hints
# from the end, then wraps them: what the last row holds is read, no more. The conversation
# starts at column 0, so a card with some of it below is an old picture.
CHORD = r"(?:ctrl|alt)\+\S"
KEY_HINT = re.compile(rf"({CHORD}(?: (?:{CHORD}|\S)(?= ))*) (\S.*)")
ASKED = "auto mode asks about a command it blocked"
# Nobody may say yes to a command they cannot read whole. Claude Code shows it whole or draws no
# card (2.1.358); should it ever cut one, with "…" or at the top of the screen, a no is all there is.
DENY = re.compile(r"deny\b", re.IGNORECASE)
NOT_WHOLE = "(this is not the whole command: to allow it, read it in the terminal)"


def _digest(text: str) -> str:
    """The id of a dialog: of its text without the countdown."""
    return hashlib.sha256(COUNTDOWN.sub("", text).encode("utf-8")).hexdigest()


def _tmux_key(hint: str) -> str:
    return hint.replace("ctrl+", "C-").replace("alt+", "M-")


def _box_drawing(line: str) -> bool:
    s = line.strip()
    return bool(s) and set(s) <= set("─▔╌")


@dataclass
class Option:
    n: int
    label: str  # the option's first line; a wrapped rest, or a description, is in lines
    keys: tuple[str, ...] = ()  # what picks it, on a card: tmux's names


@dataclass
class Dialog:
    id: str               # hash of the dialog's text, the cursor and the countdown left out
    title: str
    lines: list[str]      # the text under the title, options included, dedented
    options: list[Option] = field(default_factory=list)
    numbered: bool = False
    cursor: int | None = None  # the n of the option under "❯"
    modal: bool = True      # in the input box's place; a card is not
    cut: int | None = None  # on a card that does not show the whole command: where in lines it starts

    @classmethod
    def parse(cls, text: str) -> Dialog | None:
        """The dialog at the bottom of a pane, or None when its last line is no
        dialog's key hints."""
        lines = [line.rstrip() for line in text.split("\n")]
        while lines and not lines[-1].strip():
            lines.pop()
        if not lines or not DIALOG_FOOTER.search(lines[-1]):
            return None
        foot = len(lines) - 1
        top = next((i for i in range(foot - 1, -1, -1)
                    if len(lines[i].strip()) >= 8 and len(set(lines[i].strip())) == 1
                    and lines[i].strip()[0] in DIALOG_TOP), -1)
        body = lines[top + 1:foot]
        while body and not body[0].strip():
            body.pop(0)
        while body and not body[-1].strip():
            body.pop()
        if not body:
            return None
        if top < 0:  # taller than the pane: what starts it, title and all, cannot be read
            body.insert(0, NO_TOP)
        # Moving the cursor is the same dialog: "❯" becomes a space, columns stay.
        plain = [line.replace(CURSOR, " ") for line in body]
        options, numbered, cursor = cls._options(body)
        rest = [line for line in plain[1:] if not _box_drawing(line)]
        while rest and not rest[0].strip():
            rest.pop(0)
        indent = min((len(line) - len(line.lstrip()) for line in rest if line.strip()), default=0)
        return cls(id=_digest("\n".join(plain)), title=plain[0].strip(), lines=[line[indent:] for line in rest],
                   options=options, numbered=numbered, cursor=cursor)

    @classmethod
    def card(cls, above: list[str]) -> Dialog | None:
        """The card in the lines above the input box, or None when there is none
        or it has no keys."""
        foot = next((i for i in range(len(above) - 1, -1, -1) if above[i][:1].strip()), None)
        if foot is None or not above[foot].startswith("╰ "):
            return None
        hints = [KEY_HINT.fullmatch(part.strip()) for part in above[foot][2:].split("·")]
        options = [Option(n, m.group(2), tuple(_tmux_key(k) for k in m.group(1).split()))
                   for n, m in enumerate(filter(None, hints), 1)]
        if not options:
            return None
        top = foot
        while top and above[top - 1].startswith("│"):
            top -= 1
        lines = [line[2:] for line in above[top:foot]]
        title = above[top - 1][2:] if top and above[top - 1].startswith("╭ ") else NO_TOP
        # The command: from the first row with a "│" of its own, or else the last one that is no hint.
        start = next((i for i, line in enumerate(lines) if line.startswith("│")), None)
        if start is None:
            start = max((i for i, line in enumerate(lines) if not re.match(CHORD, line)), default=0)
        whole = title != NO_TOP and "…" not in "".join(lines[start:])
        return cls(id=_digest("\n".join([title, *lines, above[foot]])), title=title, lines=lines, options=options,
                   modal=False, cut=None if whole else start)

    def offered(self, blocked: str | None) -> Dialog:
        """This dialog as somebody may answer it. A command cut on the screen is put back whole
        from `blocked`, the call auto mode blocked, if what shows is that one with parts left out."""
        if self.cut is None:
            return self
        head, rows = self.lines[:self.cut], [row.removeprefix("│") for row in self.lines[self.cut:]]
        if self.title == NO_TOP:
            rows.insert(0, "…")
        parts = [re.escape(_squash(part)) for part in "".join(rows).split("…")]
        if blocked and any(parts) and re.fullmatch(".*".join(parts), _squash(blocked), re.DOTALL):
            return replace(self, lines=head + [f"│ {line}" for line in blocked.split("\n")])
        return replace(self, lines=[*self.lines, NOT_WHOLE], options=[o for o in self.options if DENY.match(o.label)])

    @staticmethod
    def _options(body: list[str]) -> tuple[list[Option], bool, int | None]:
        """The options: the lines that start where the cursor's text starts, in
        the run around the cursor's line of such lines and of lines indented
        deeper (a wrapped label, a description). Numbered when the cursor's is."""
        at = next((i for i, line in enumerate(body) if line.lstrip().startswith(CURSOR)), None)
        if at is None:
            return [], False, None
        col = body[at].index(CURSOR) + 2  # "❯ " then the option's text

        def item(line: str) -> str | None:
            if len(line) <= col or line[col] == " " or line[:col].replace(CURSOR, " ").strip():
                return None
            return line[col:].strip()

        def part(line: str) -> bool:
            return item(line) is not None or (len(line) > col and not line[:col + 1].strip())

        start, end = at, at
        while start > 0 and part(body[start - 1]):
            start -= 1
        while end + 1 < len(body) and part(body[end + 1]):
            end += 1
        numbered = bool(OPTION.match(item(body[at]) or ""))
        options, cursor = [], None
        for i in range(start, end + 1):
            text = item(body[i])
            if text is None:
                continue
            if numbered:
                m = OPTION.match(text)
                if not m:
                    continue
                opt = Option(int(m.group(1)), m.group(2).strip())
            else:
                opt = Option(len(options) + 1, text)
            options.append(opt)
            if i == at:
                cursor = opt.n
        return options, numbered, cursor

    def as_dict(self) -> dict:
        return {"id": self.id, "title": self.title, "lines": self.lines,
                "options": [{"n": o.n, "label": o.label} for o in self.options]}

    def summary(self) -> str:
        opts = " | ".join(f"{o.n}. {o.label}" for o in self.options)
        return f"{self.title.rstrip(':')}: {opts}" if opts else self.title


TYPING = "someone is typing in the input box"


@dataclass
class PaneView:
    box: bool = False
    typed: str = ""
    busy: bool = False
    dialog: bool = False
    form: Dialog | None = None  # the dialog, or the card over the box, when one can be read off the screen

    @classmethod
    def parse(cls, text: str) -> PaneView:
        lines = [line.rstrip() for line in text.split("\n")]
        top = next((i - 1 for i in range(len(lines) - 1, 0, -1)
                    if lines[i].startswith("❯") and _is_rule(lines[i - 1])), None)
        bottom = None if top is None else next(
            (j for j in range(top + 2, len(lines)) if _is_rule(lines[j])), None)
        if top is None or bottom is None:
            form = Dialog.parse(text)
            return cls(dialog=form is not None or any(DIALOG.search(line) for line in lines[-15:]),
                       form=form)
        body = lines[top + 1:bottom]
        typed = " ".join([body[0][1:]] + body[1:]).replace("\xa0", " ")
        above, below = lines[max(0, top - ABOVE_BOX):top], lines[bottom + 1:]
        return cls(
            box=True,
            typed=" ".join(typed.split()),
            # The footer's "esc to interrupt" can be truncated away on a narrow
            # pane; the spinner above the box is the second witness.
            busy=(any("esc to interrupt" in line for line in below)
                  or any(SPINNER.search(line) for line in above)),
            # Only the footer: a reply above the box may well read "1. Yes".
            dialog=any(DIALOG.search(line) for line in below),
            form=Dialog.card(lines[:top]),
        )

    def blocker(self) -> str | None:
        """Why nothing may be typed into this pane now, or None."""
        if self.dialog:
            return "a dialog is open"
        if not self.box:
            return "no Claude Code input box on screen (a dialog or picker, or not a Claude pane)"
        if self.busy:
            return "a turn is running"
        if self.typed:
            return TYPING
        if self.form:
            return ASKED
        return None


PANE_FIELDS = ("id", "window", "index", "cmd", "path", "pid", "role",
               "server", "dead", "status", "signal", "start")
CMD_TIMEOUT = 10  # seconds for a tmux, ps or watchd-check run
PANE_FORMAT = "\t".join("#{%s}" % f for f in (
    "pane_id", "window_name", "pane_index", "pane_current_command", "pane_current_path", "pane_pid",
    "@role", "pid", "pane_dead", "pane_dead_status", "pane_dead_signal",
    "@start"))  # last: a command may hold a tab


class Tmux:
    def __init__(self, run=subprocess.run):
        self._run = run

    def _out(self, *args: str) -> str | None:
        try:
            r = self._run(["tmux", *args], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=CMD_TIMEOUT)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return r.stdout if r.returncode == 0 else None

    def panes(self) -> list[dict] | None:
        out = self._out("list-panes", "-a", "-F", PANE_FORMAT)
        if out is None:
            return None
        rows = [line.split("\t", len(PANE_FIELDS) - 1) for line in out.splitlines()]
        return [dict(zip(PANE_FIELDS, row)) for row in rows if len(row) == len(PANE_FIELDS)]

    def capture(self, pane: str) -> str | None:
        return self._out("capture-pane", "-p", "-t", pane, "-S", "-30")

    def type(self, pane: str, text: str) -> bool:
        return self._out("send-keys", "-t", pane, "-l", "--", text) is not None

    def key(self, pane: str, key: str) -> bool:
        return self._out("send-keys", "-t", pane, key) is not None

    def keep_if_killed(self, pane: str) -> bool:
        """tmux closes a pane whose program ended. From here on this one stays,
        dead, when the program was killed or failed: closed means on purpose."""
        return self._out("set-option", "-p", "-t", pane, "remain-on-exit", "failed") is not None

    def respawn(self, pane: str, cwd: Path | None) -> bool:
        """A new shell in a dead pane: same place, same options. tmux refuses it on a live one."""
        return self._out("respawn-pane", "-t", pane, *(["-c", str(cwd)] if cwd else [])) is not None

    def processes(self) -> list[tuple[str, str, str]]:
        try:
            out = self._run(["ps", "-A", "-ww", "-o", "pid=,ppid=,command="], capture_output=True,
                            text=True, encoding="utf-8", errors="replace", timeout=CMD_TIMEOUT).stdout
        except (OSError, subprocess.TimeoutExpired):
            return []
        procs = []
        for line in out.splitlines():
            parts = line.split(None, 2)
            if len(parts) == 3:
                procs.append((parts[0], parts[1], parts[2]))
        return procs

    def environ(self, pid: int | str, name: str) -> str | None:
        """A variable a process was started with, "" if it was not there, None if
        ps shows no environment (another user's process, or none)."""
        try:
            out = self._run(["ps", "eww", "-o", "command=", "-p", str(pid)], capture_output=True,
                            text=True, encoding="utf-8", errors="replace", timeout=CMD_TIMEOUT).stdout
        except (OSError, subprocess.TimeoutExpired):
            return None
        words = out.split()  # the command and its environment, in either order
        if not any(w.startswith("PATH=") for w in words):
            return None
        return next((w[len(name) + 1:] for w in words if w.startswith(name + "=")), "")


def _same_dir(path: str, want: Path | None) -> bool:
    if not path or want is None:
        return False
    try:
        return Path(path).resolve() == want
    except OSError:
        return False


def _find_process(cmd: str, root: str, procs) -> str | None:
    """The process nearest to `root` in its tree that runs `cmd` as argv[0] or
    argv[1] (node <cmd>)."""
    command = {pid: c for pid, _, c in procs}
    kids: dict[str, list[str]] = {}
    for pid, ppid, _ in procs:
        kids.setdefault(ppid, []).append(pid)
    level = [root]
    while level:
        for pid in level:
            if any(os.path.basename(a) == cmd for a in command.get(pid, "").split()[:2]):
                return pid
        level = [kid for pid in level for kid in kids.get(pid, [])]
    return None


def _panes_running(cmd: str, rows: list[dict], procs) -> list[dict]:
    """Panes whose process tree runs `cmd`: where tmux reports the command as
    `node` and no path (FreeBSD)."""
    return [r for r in rows if r["pid"] and _find_process(cmd, r["pid"], procs)]


def _alive(pid: int | None) -> bool:
    if pid is None:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # another user's
        pass
    return True


def find_pane(cfg: Config, tmux) -> tuple[str | None, str]:
    """(pane id, "") or (None, why)."""
    row, why = find_row(cfg, tmux)
    return row and row["id"], why


def find_row(cfg: Config, tmux) -> tuple[dict | None, str]:
    """The session's pane, as list-panes has it, or why not. Never by title:
    Claude Code renames its pane after the conversation. More than one match is
    refused, not guessed. A dead pane is none: what ran there is gone. A pane
    id names another pane once the tmux server started again, so it counts only
    while that pane runs the session."""
    rows = tmux.panes()
    if rows is None:
        return None, "tmux list-panes failed (no tmux server?)"
    rows = [r for r in rows if r["dead"] != "1"]
    want = cfg.binding()
    if cfg.pane:
        hits = [r for r in rows if r["id"] == cfg.pane
                and (not cfg.session_dir or not r["path"] or _same_dir(r["path"], cfg.session_dir))]
        if hits and hits[0]["cmd"] != cfg.pane_cmd:
            hits = _panes_running(cfg.pane_cmd, hits, tmux.processes())
    elif cfg.role:
        hits = [r for r in rows if r["role"] == cfg.role]
    elif cfg.window:
        hits = [r for r in rows if r["window"] == cfg.window and r["cmd"] == cfg.pane_cmd
                and cfg.pane_index in (None, r["index"])]
    else:
        hits = [r for r in rows if r["cmd"] == cfg.pane_cmd and _same_dir(r["path"], cfg.session_dir)]
        if not hits:
            hits = _panes_running(cfg.pane_cmd, rows, tmux.processes())
    if len(hits) == 1:
        return hits[0], ""
    if not hits:
        return None, f"no tmux pane matches {want}"
    ids = " ".join(r["id"] for r in hits)
    return None, f"{len(hits)} tmux panes match {want} ({ids}): refusing to guess"


# --- configuration ---------------------------------------------------------

DEFAULT_WARN = (
    "WATCHDOG NOTICE ({reason}): this session gets /clear as soon as this turn ends. "
    "Write any in-flight state to your notes or memory files now: pending requests, "
    "messages to relay, partial work, new standing orders, lessons learned. "
    "Write only; do not start anything new.")
DEFAULT_RESUME = (
    "Resumed by the watchdog ({reason}): re-read your notes or memory files and carry on "
    "from there.")
DEFAULT_NUDGE = (
    "WATCHDOG NUDGE: idle for {idle} s. If work is waiting, pick it up; if there is "
    "genuinely nothing to do, say so in one line and stay idle. This is an automatic "
    "heartbeat, not a person asking.")
DEFAULT_FORCED = (
    "{label}: forced /clear ({reason}), the session was stuck on a refusal. "
    "If it lost track of something, please say it again.")
# Typed for an unstop request: a person's input, so a Stop no longer stands, and
# the session reads who restored it. The wording voce's restore button asks for.
DEFAULT_UNSTOP = "[voce] {by} ha ripristinato la sessione dopo l'Esc"


class ConfigError(Exception):
    pass


def project_dir_for(session_dir: Path) -> Path:
    """Claude Code keeps a session's transcripts in ~/.claude/projects/<dir>,
    <dir> being the session's cwd with every non-alphanumeric turned into "-"."""
    return Path.home() / ".claude" / "projects" / re.sub(r"[^A-Za-z0-9]", "-", str(session_dir))


def default_state_dir(env, label: str) -> Path:
    base = (env.get("XDG_STATE_HOME") or "").strip()
    return (Path(base) if base else Path.home() / ".local" / "state") / "claude-watchdog" / label


def fmt(template: str, **values) -> str:
    """The template with {label}, {reason}, {idle} filled in. A template with
    any other brace is used as written rather than not at all."""
    try:
        return template.format(**values)
    except (KeyError, IndexError, ValueError):
        return template


@dataclass
class Config:
    session_dir: Path | None
    project_dir: Path
    pane: str | None = None
    role: str | None = None
    window: str | None = None
    pane_cmd: str = "claude"
    pane_index: str | None = None
    label: str = "claude-watchdog"
    notify_cmd: str | None = None
    max_ctx_tokens: int = 300_000
    max_ctx_pct: float | None = None
    ctx_window: int | None = None
    idle_sec: int = 3600
    idle_min_turns: int = 2
    nudge_sec: int = 0
    flush_max: int = 180
    clear_lost_sec: int = 1800
    cooldown_sec: int = 60
    escalate_sec: int = 300
    poll_sec: float = 2.0
    warn_prompt: str = DEFAULT_WARN
    resume_prompt: str = DEFAULT_RESUME
    resume_prompt_file: Path | None = None
    nudge_prompt: str = DEFAULT_NUDGE
    forced_clear_msg: str = DEFAULT_FORCED
    unstop_prompt: str = DEFAULT_UNSTOP
    refusal_re: re.Pattern | None = re.compile(REFUSAL_TEXT, re.IGNORECASE)
    grant_as: str | None = None
    watchd_check: Path | None = None
    watchd_data: Path | None = None
    state_dir: Path | None = None

    @classmethod
    def from_env(cls, env) -> Config:
        def get(key: str) -> str | None:
            v = env.get(key, "").strip()
            return v or None

        def num(key: str, default):
            raw = get(key)
            if raw is None:
                return default
            try:
                return type(default)(raw)
            except ValueError:
                raise ConfigError(f"{key}={raw!r} is not a number") from None

        session_dir = get("WATCHDOG_SESSION_DIR")
        session_dir = Path(session_dir).expanduser().resolve() if session_dir else None
        project_dir = get("WATCHDOG_PROJECT_DIR")
        if project_dir:
            project_dir = Path(project_dir).expanduser()
        elif session_dir:
            project_dir = project_dir_for(session_dir)
        else:
            raise ConfigError("set WATCHDOG_SESSION_DIR (the directory the session runs in) "
                              "or WATCHDOG_PROJECT_DIR (its transcript directory)")
        pane, role, window = get("WATCHDOG_PANE"), get("WATCHDOG_PANE_ROLE"), get("WATCHDOG_WINDOW")
        if not (pane or role or window or session_dir):
            raise ConfigError("set WATCHDOG_PANE, WATCHDOG_PANE_ROLE, WATCHDOG_WINDOW or WATCHDOG_SESSION_DIR, "
                              "or the pane cannot be found")
        max_ctx = get("WATCHDOG_MAX_CTX") or "300000"
        pct = None
        try:
            if max_ctx.endswith("%"):
                pct = float(max_ctx[:-1])
                tokens = 0
            else:
                tokens = int(max_ctx)
        except ValueError:
            raise ConfigError(f"WATCHDOG_MAX_CTX={max_ctx!r}: tokens (300000) or a percentage (40%)") from None
        pattern = env.get("WATCHDOG_REFUSAL_PATTERN", REFUSAL_TEXT)
        try:
            refusal_re = re.compile(pattern, re.IGNORECASE) if pattern.strip() else None
        except re.error as e:
            raise ConfigError(f"WATCHDOG_REFUSAL_PATTERN: {e}") from None
        resume_file = get("WATCHDOG_RESUME_PROMPT_FILE")
        label = get("WATCHDOG_LABEL") or "claude-watchdog"
        watchd_check, watchd_data = get("WATCHDOG_WATCHD_CHECK"), get("WATCHDOG_WATCHD_DATA")
        if watchd_check and not session_dir:
            raise ConfigError("WATCHDOG_WATCHD_CHECK needs WATCHDOG_SESSION_DIR: "
                              "watchd names the session's board after it")
        state_dir = get("WATCHDOG_STATE_DIR")
        return cls(
            session_dir=session_dir,
            project_dir=project_dir,
            pane=pane,
            role=role,
            window=window,
            pane_cmd=get("WATCHDOG_PANE_CMD") or "claude",
            pane_index=get("WATCHDOG_PANE_INDEX"),
            label=label,
            notify_cmd=get("WATCHDOG_NOTIFY_CMD"),
            max_ctx_tokens=tokens,
            max_ctx_pct=pct,
            ctx_window=num("WATCHDOG_CTX_WINDOW", 0) or None,
            idle_sec=num("WATCHDOG_IDLE_SEC", 3600),
            idle_min_turns=num("WATCHDOG_IDLE_MIN_TURNS", 2),
            nudge_sec=num("WATCHDOG_NUDGE_SEC", 0),
            flush_max=num("WATCHDOG_FLUSH_MAX", 180),
            clear_lost_sec=num("WATCHDOG_CLEAR_LOST_SEC", 1800),
            cooldown_sec=num("WATCHDOG_COOLDOWN_SEC", 60),
            escalate_sec=num("WATCHDOG_ESCALATE_SEC", 300),
            poll_sec=num("WATCHDOG_POLL_SEC", 2.0),
            warn_prompt=get("WATCHDOG_WARN_PROMPT") or DEFAULT_WARN,
            resume_prompt=env.get("WATCHDOG_RESUME_PROMPT", DEFAULT_RESUME).strip(),
            resume_prompt_file=Path(resume_file).expanduser() if resume_file else None,
            nudge_prompt=get("WATCHDOG_NUDGE_PROMPT") or DEFAULT_NUDGE,
            forced_clear_msg=get("WATCHDOG_FORCED_CLEAR_MSG") or DEFAULT_FORCED,
            unstop_prompt=get("WATCHDOG_UNSTOP_PROMPT") or DEFAULT_UNSTOP,
            refusal_re=refusal_re,
            grant_as=get("WATCHDOG_GRANT_AS"),
            watchd_check=Path(watchd_check).expanduser() if watchd_check else None,
            # Where a checkout loaded with --plugin-dir keeps its data, as
            # watchd-check assumes; an installed plugin's folder is named
            # after its marketplace.
            watchd_data=(Path(watchd_data).expanduser() if watchd_data
                         else project_dir.parent.parent / "plugins" / "data" / "watchd-inline"),
            state_dir=Path(state_dir).expanduser() if state_dir else default_state_dir(env, label),
        )

    def ctx_limit(self, model: str) -> int:
        if self.max_ctx_pct is None:
            return self.max_ctx_tokens
        # Transcripts do not record the window; a "[1m]" model id is the one hint.
        window = self.ctx_window or (1_000_000 if "[1m]" in model.lower() else 200_000)
        return int(window * self.max_ctx_pct / 100)

    def binding(self) -> str:
        if self.pane:
            where = f" in {self.session_dir}" if self.session_dir else ""
            return f"pane {self.pane}, command {self.pane_cmd!r}{where}"
        if self.role:
            return f"pane with @role {self.role!r}"
        if self.window:
            index = f", index {self.pane_index}" if self.pane_index is not None else ""
            return f"window {self.window!r}, command {self.pane_cmd!r}{index}"
        return f"command {self.pane_cmd!r} in {self.session_dir}"

    def resume_text(self) -> str:
        if self.resume_prompt_file:
            try:
                return self.resume_prompt_file.read_text(encoding="utf-8").strip()
            except OSError:
                return ""
        return self.resume_prompt


# --- prompt suggestions --------------------------------------------------------

# Claude Code writes a suggested prompt into the empty input box, dim. The
# capture has no colours, so it reads as a draft, and nothing is typed over a
# draft. Whether a session does that is in its configuration, not on its screen:
# https://code.claude.com/docs/en/interactive-mode#turn-prompt-suggestions-off
SUGGEST_ENV = "CLAUDE_CODE_ENABLE_PROMPT_SUGGESTION"
SUGGEST_KEY = "promptSuggestionEnabled"
SUGGEST_HARM = "one in the input box looks like a draft and holds /clear back"
SUGGEST_FIX = (f"{SUGGEST_HARM}: start claude with {SUGGEST_ENV}=false, or set {SUGGEST_KEY} to false "
               "in its settings.json")


def suggestions(cfg: Config, tmux, pid: int | str | None) -> tuple[bool | None, str]:
    """(on, why): False when something turns them off, None when what decides
    cannot be read. The variable wins over the key, and in a settings file it
    overwrites the one the process was started with; between files local, project,
    user. Managed settings and --settings are not looked at."""
    files = [cfg.session_dir / ".claude" / name for name in ("settings.local.json", "settings.json")
             ] if cfg.session_dir else []
    found = []
    for path in [*files, cfg.project_dir.parent.parent / "settings.json"]:
        try:
            settings = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as e:
            return None, f"cannot read {path} ({getattr(e, 'strerror', None) or e}); if they are on, {SUGGEST_FIX}"
        if isinstance(settings, dict):
            env = settings.get("env")
            found.append((path, settings, env if isinstance(env, dict) else {}))

    def say(value, name: str, where) -> tuple[bool, str]:
        on = str(value).lower() != "false"
        return on, f"{name}={str(value).lower()} in {where}" + (f"; {SUGGEST_HARM}: set it to false there" if on else "")

    for path, _, env in found:
        if SUGGEST_ENV in env:
            return say(env[SUGGEST_ENV], SUGGEST_ENV, path)
    value = None if pid is None else tmux.environ(pid, SUGGEST_ENV)
    if value is None:
        what = "the session's process is not found" if pid is None else f"cannot read the environment of process {pid}"
        return None, f"{what}; if they are on, {SUGGEST_FIX}"
    if value:
        return say(value, SUGGEST_ENV, f"the environment of process {pid}")
    for path, settings, _ in found:
        if SUGGEST_KEY in settings:
            return say(settings[SUGGEST_KEY], SUGGEST_KEY, path)
    return True, f"nothing turns them off; {SUGGEST_FIX}"


def _suggestions_line(on: bool | None, why: str) -> str:
    return f"suggestions: {'unknown' if on is None else 'on' if on else 'off'}, {why}"


# --- watchd ------------------------------------------------------------------

# watchd is a Claude Code plugin that runs a session's event watches and its
# schedule from inside the session. A plugin reload can leave its module dead
# in a session that lives on, deaf to its watches. The session that ticks a
# schedule board holds the board's lease and beats it every tick, and watchd's
# scripts/watchd-check reads that from outside: a lease whose process runs but
# whose beat is the plugin's LEASE_MS old or older is DEAD. The rule lives in
# that script alone: the watchdog runs it and reads its line for this session.
DEAD = "DEAD"
RELOAD = "/reload-plugins"
# The plugin's own number, where watchd-check reads it.
LEASE_MS = re.compile(r"^export const LEASE_MS = ([0-9_]+)", re.MULTILINE)


def watchd_slug(path: str) -> str:
    """The name watchd gives a directory's board and state file."""
    return re.sub(r"[^A-Za-z0-9._-]", "-", path)


class CheckFailed(Exception):
    pass


@dataclass
class Verdict:
    word: str   # ok | DEAD | gone | free | ?, as watchd-check prints them
    line: str   # its whole line for this session's board


class Watchd:
    """This session's watchd, as watchd-check sees it."""

    def __init__(self, script: Path, data: Path, session_dir: Path, run=subprocess.run):
        self.script, self.data, self.session_dir = script, data, session_dir
        self.slug = watchd_slug(str(session_dir))
        self.output = ""  # watchd-check's last output, every board
        self._run = run
        self._lease: float | None = None

    def schedule_ts(self) -> Path:
        return self.script.resolve().parent.parent / "hooks" / "schedule.ts"

    def lease_sec(self) -> float | None:
        """LEASE_MS in seconds, read again each time as watchd-check does; the
        last good reading while the file is unreadable (an update under way)."""
        try:
            m = LEASE_MS.search(self.schedule_ts().read_text(encoding="utf-8"))
        except OSError:
            m = None
        if m:
            self._lease = int(m.group(1).replace("_", "")) / 1000
        return self._lease

    def check(self) -> Verdict | None:
        """The verdict on this session's board; None when there is no board.
        CheckFailed when watchd-check could not say."""
        try:
            r = self._run([str(self.script), str(self.data)], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=CMD_TIMEOUT)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise CheckFailed(f"watchd-check did not run: {e!r}") from None
        self.output = r.stdout
        for line in r.stdout.splitlines():
            # "<verdict> <dir, or the board's name when no state file names it>: <detail>"
            word, _, rest = line.partition(" ")
            if watchd_slug(rest.strip().partition(": ")[0]) == self.slug:
                return Verdict(word, " ".join(line.split()))
        if r.returncode not in (0, 1):  # 1: a board is DEAD, maybe another session's
            raise CheckFailed(f"watchd-check exited {r.returncode}: {r.stderr.strip()[:200]}")
        return None

    def missing(self) -> str:
        return f"no watchd board for {self.session_dir} in {self.data}"

    def files(self) -> list[Path]:
        """The board, the state file, and a state file left half-written."""
        state = self.data / "state"
        try:
            tmp = sorted(state.glob(f"{self.slug}.json.*.tmp"))
        except OSError:
            tmp = []
        return [self.data / "schedule" / f"{self.slug}.json", state / f"{self.slug}.json", *tmp]


def make_watchd(cfg: Config) -> Watchd | None:
    if cfg.watchd_check is None:
        return None
    w = Watchd(cfg.watchd_check, cfg.watchd_data, cfg.session_dir)
    if w.lease_sec() is None:
        raise ConfigError(f"WATCHDOG_WATCHD_CHECK: no LEASE_MS in {w.schedule_ts()} "
                          "(not watchd's scripts/watchd-check?)")
    return w


# --- the watchdog ----------------------------------------------------------

ARMED, WARNED, CLEARING, CLEARED, RESUMING = "armed", "warned", "clearing", "cleared", "resuming"
AWAY = "away"  # the session's process is gone
LEFT, KILLED = "left", "killed"  # how it ended
MANUAL = "SIGUSR1"  # the reason of a clear asked by signal
# What a restart of the watchdog must not forget, in WATCHDOG_STATE_DIR/state.json
# with the transcripts it knew: a /clear on its way, a resume prompt it owes.
STATE = "state.json"
KEPT = ("phase", "phase_since", "reason", "forced_clear", "turns_at_warn", "tried", "manual", "agent", "ending")
# watchd: no incident; DEAD, reload to type; reload typed; gave up, told
W_WATCH, W_PENDING, W_RELOADED, W_GAVE_UP = "watch", "pending", "reloaded", "gave-up"
SEND_TRIES = 2      # what did not take is done once more: keys, Enter, a reload
VERIFY_TRIES = 4    # captures, VERIFY_GAP apart, before deciding keys did not land
VERIFY_GAP = 1.0
LOG_DEDUP_SEC = 60


def _squash(s: str) -> str:
    """What is left of a text once the input box has wrapped it: it also
    composes accents and drops invisible characters."""
    return "".join(c for c in unicodedata.normalize("NFC", s)
                   if not c.isspace() and unicodedata.category(c) != "Cf")


def _newest(paths) -> Path | None:
    def mtime(p: Path) -> float:
        try:
            return p.stat().st_mtime
        except OSError:
            return 0.0
    return max(paths, key=mtime, default=None)


def run_notify(cmd: str | None, label: str, event: str, text: str, log, extra: dict | None = None) -> None:
    """WATCHDOG_NOTIFY_CMD through the shell, the text on stdin and the kind of
    event in $WATCHDOG_EVENT, plus `extra` in the environment. Best effort: a
    failure is logged, never raised."""
    if not cmd:
        return
    env = dict(os.environ, **(extra or {}), WATCHDOG_EVENT=event, WATCHDOG_LABEL=label)
    try:
        r = subprocess.run(cmd, shell=True, input=text + "\n", text=True, env=env,
                           capture_output=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as e:
        log(f"notify command failed: {e!r}")
        return
    if r.returncode:
        log(f"notify command exited {r.returncode}: {r.stderr.strip()[:200]}")


# --- the request spool ---------------------------------------------------------
#
# In WATCHDOG_STATE_DIR/requests/, one request per file:
#   <id>.json    written by the requester (a temporary name, then renamed), who
#                holds a flock on it until it has the answer or gives up
#   <id>.taken   the same file once the watchdog took it
#   <id>.result  the answer, {"ok", "why", "exit"}, written whole
# The watchdog holds a flock on the session's transcript directory as long as it
# runs, so a session has one: a requester that can take that lock knows nobody
# will answer. A request whose requester no longer holds its lock is nobody's:
# not served, and its answer cleared away.

SPOOL = "requests"
REQ, TAKEN, RESULT = ".json", ".taken", ".result"
REQUEST_KINDS = ("unstop", "answer")
REQUEST_TIMEOUT = 60.0  # seconds a requester waits for the answer by default
REQUEST_POLL = 0.2      # how often it looks for the answer


def _answer(ok: bool, why: str, code: int) -> dict:
    """An answer: `exit` is the requester's exit status, 0 done, 2 refused or
    busy, 1 an error."""
    return {"ok": ok, "why": why, "exit": code}


def _lock(path: Path) -> int:
    """Take a flock on path (a directory will do): the descriptor that holds
    it. BlockingIOError while another process has it."""
    fd = os.open(path, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        raise
    return fd


def _locked(path: Path) -> bool:
    """Whether some process holds a flock on path."""
    try:
        os.close(_lock(path))
    except BlockingIOError:
        return True
    except OSError:
        pass
    return False


def _transcripts(d: Path) -> set[Path]:
    """Path.glob would take a directory that cannot be read for an empty one."""
    return {d / name for name in os.listdir(d) if name.endswith(".jsonl")}


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.rename(tmp, path)


def _printable(value) -> str:
    """A name to type into a pane: one line, no control characters (an escape
    would be a key)."""
    if not isinstance(value, str):
        return ""
    return "".join(ch for ch in " ".join(value.split()) if ch.isprintable())


class Watchdog:
    def __init__(self, cfg: Config, clock=time, tmux=None, notify=None, out=None, watchd=None):
        self.cfg = cfg
        self.clock = clock
        self.tmux = tmux or Tmux()
        self.watchd: Watchd | None = watchd
        self.w_phase = W_WATCH
        self.w_next = float("-inf")     # next watchd-check run
        self.w_word: str | None = ""    # its last verdict (None: no board), to log changes only
        self.w_tries = 0                # reloads typed in this incident
        self.w_evidence: Path | None = None
        self.dialog: Dialog | None = None   # the dialog on screen, as last announced
        self.dialog_since = clock.time()    # when it was announced
        self.answered = False               # it was answered: seen again, it asks again
        self.spool: Path | None = None      # where requests come in, once served
        self._lock: int | None = None       # held as long as this process watches the session
        self._notify = notify or (lambda event, text, extra=None: run_notify(
            cfg.notify_cmd, cfg.label, event, text, self.log, extra))
        self._out = out or (lambda line: print(line, flush=True))
        self.agent: dict | None = None  # the session's process: its pid, its pane, the pane's tmux server
        self.ending: str | None = None  # how that process ended, once judged
        self.seen: set[Path] | None = None
        self.session: Session | None = None
        self.phase = ARMED
        self.phase_since = clock.time()
        self.reason = ""
        self.forced_clear = False       # the pending clear is a refusal's
        # What was done to save the session since a turn last ended well, and
        # whether the operator was told that it did not help. Done once: what
        # did not help is not done again, a person is called.
        self.tried: dict[str, bool] = {}
        self.good = 0                   # the session's, when last looked at
        self.manual = False
        self.last_clear = float("-inf")
        self.last_nudge = float("-inf")
        self.turns_at_warn: int | None = 0  # None: the pending clear gave no warning
        self.blind = False              # the last look could not read the session's folder
        self.blocked_since: float | None = None
        self.alerted = False
        self._attempted = False
        self._saved = ""
        self._said: dict[str, str | None] = {}
        self._log = {"msg": "", "ts": 0.0, "repeat": 0}

    # logging: identical lines collapse; `note` logs a state only when it changes

    def log(self, msg: str) -> None:
        now = self.clock.time()
        if msg == self._log["msg"] and now - self._log["ts"] < LOG_DEDUP_SEC:
            self._log["repeat"] += 1
            return
        if self._log["repeat"]:
            self._emit(f"(last line repeated {self._log['repeat']}x)")
        self._emit(msg)
        self._log = {"msg": msg, "ts": now, "repeat": 0}

    def _emit(self, msg: str) -> None:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.clock.time()))
        self._out(f"[{stamp}] {msg}")

    def note(self, key: str, msg: str | None) -> None:
        if self._said.get(key) != msg:
            self._said[key] = msg
            if msg:
                self.log(msg)

    def notify(self, event: str, text: str, extra: dict | None = None) -> None:
        self.log(f"notify [{event}] {text}")
        self._notify(event, text, extra)

    # main loop

    def run(self) -> int:
        signal.signal(signal.SIGUSR1, self._sigusr1)
        c = self.cfg
        limit = f"{c.max_ctx_pct:g}%" if c.max_ctx_pct is not None else str(c.max_ctx_tokens)
        self.log(f"watching {c.project_dir}, {c.binding()}; max context {limit}, "
                 f"idle {c.idle_sec}s, nudge {c.nudge_sec}s")
        if self.watchd:
            self.log(f"watchd: board {self.watchd.slug} in {self.watchd.data}, checked every "
                     f"{self.watchd.lease_sec():g}s by {self.watchd.script}")
        self.serve_requests()
        while True:
            try:
                self.tick()
                self.clock.sleep(c.poll_sec)
            except KeyboardInterrupt:
                self.log("interrupted, exiting")
                return 0
            except Exception as e:  # one bad tick must not stop the watch
                self.log(f"tick failed: {e!r}")
                self.clock.sleep(c.poll_sec)

    def _sigusr1(self, _signum, _frame) -> None:
        self.manual = True

    def tick(self) -> None:
        now = self.clock.time()
        self._attempted = False
        try:
            self._follow(now)
        except OSError as e:  # blind, or one too many: hands off, and somebody is told
            why = "another claude-watchdog watches it" if isinstance(e, BlockingIOError) else e.strerror or e
            self.blind = True
            self._blocked("the watch", f"{self.cfg.project_dir}: {why}", True)
            return
        if self.blind:
            self.blind = False
            self._unblocked("watching again")
        if self.session is not None and self.session.good != self.good:
            self.good = self.session.good
            self.tried.clear()
        self._watch_agent(now)
        if self.manual and self.phase != ARMED:
            self.manual = False
            self.log(f"SIGUSR1 ignored: {self._under_way()}")
        state = self.session.current(now) if self.session is not None else None
        self._watch_dialog(state)
        if self.spool is not None and self._serve(state):
            self._save()
            return  # keys went in: the next tick reads what they started
        if self.session is not None and self.phase != AWAY:
            getattr(self, "_" + self.phase)(now, state)
            if self.watchd is not None:
                self._watchd(now, state)
        if not self._attempted:
            self.blocked_since = None
        self._save()

    def _follow(self, now: float) -> None:
        d = self.cfg.project_dir
        if self._lock is None:
            self.hold()
        files = _transcripts(d)
        if self.seen is None and not self._restore(files, now):
            self.seen = files
            if files:
                self._attach(_newest(files), now, history=True)
            else:
                self.log(f"no transcript in {d} yet")
        if files - self.seen:
            # Only a transcript that did not exist before is a new session:
            # Claude Code writes to finished ones again, hours later, and
            # following the newest mtime would replay their history.
            fresh = files - self.seen
            self.seen |= fresh
            self._attach(_newest(fresh), now, history=False)
            self._fresh(now)
        if self.session is None:
            return
        for rec in self.session.read():
            self.session.feed(rec, now, self.cfg.refusal_re)
        refused = self.session.refused
        self.note("refusal", refused and f"refusal: {refused[1]}")

    def _save(self) -> None:
        if self.session is None or self.cfg.state_dir is None:
            return
        state = {k: getattr(self, k) for k in KEPT}
        state.update(transcript=self.session.path.name, seen=sorted(p.name for p in self.seen))
        text = json.dumps(state)
        if text != self._saved:
            try:
                self.cfg.state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
                _write_atomic(self.cfg.state_dir / STATE, text)
            except OSError as e:
                self.note("save", f"cannot write {STATE}: {e}")
                return
            self._saved = text

    def _restore(self, files: set[Path], now: float) -> bool:
        """Go on from where the previous process stopped. False when it left
        nothing, or the transcript it followed is gone."""
        d = self.cfg.project_dir
        try:
            state = json.loads((self.cfg.state_dir / STATE).read_text(encoding="utf-8"))
            path, seen = d / state["transcript"], {d / name for name in state["seen"]}
            kept = {k: state[k] for k in KEPT}
        except (OSError, ValueError, KeyError, TypeError):
            return False
        if path not in files:
            return False
        self.__dict__.update(kept)
        self.seen = seen
        if self.agent:  # after a reboot its number may be another program's
            pid = str(self.agent["pid"])
            if _find_process(self.cfg.pane_cmd, pid, self.tmux.processes()) != pid:
                self.agent["pid"] = None
            else:
                self.log(f"the session is still process {pid} in pane {self.agent['pane']}")
                self._say_suggestions(pid)
        self._attach(path, now, history=True)
        if self.phase == CLEARING and files - seen:
            self.phase = CLEARED  # it stopped between the /clear and writing that down
        if self.phase != ARMED:
            self.log(f"going on from {self.phase} ({self.reason})")
        return True

    def _attach(self, path: Path, now: float, history: bool) -> None:
        if self.cfg.grant_as:
            # Claude Code creates each transcript 0600, which zeroes the ACL
            # mask and with it a read grant inherited from the directory's
            # default ACL. Its owner can raise the mask again.
            subprocess.run(["sudo", "-n", "-u", self.cfg.grant_as, "setfacl", "-m", "m::r", str(path)],
                           check=False, capture_output=True)
        s = Session(path, now)
        if history:  # where the session stands
            for rec in s.read():
                s.feed(rec, now, self.cfg.refusal_re)
            self.log(f"transcript {path.name}: {s.current(now)}, context {s.ctx}, {s.turns} turns")
        else:
            self.log(f"new transcript {path.name}")
        self.session, self.good = s, s.good

    def _fresh(self, now: float) -> None:
        if self.phase == CLEARED:
            self.log("/clear landed")
            self._enter(RESUMING if self.cfg.resume_text() else ARMED, now)
        elif self.phase in (WARNED, CLEARING):
            self.log("a new transcript appeared before the watchdog typed /clear: standing down")
            self._enter(ARMED, now)

    def _enter(self, phase: str, now: float) -> None:
        if phase != self.phase:
            self.log(f"{self.phase} -> {phase}")
        self.phase, self.phase_since = phase, now
        self._said.pop("wait", None)

    # the session's process: gone when it is, not when its pane cannot be read.
    # tmux says how: a pane whose program was killed or failed stays, dead, and
    # still has the command that starts the session (its @start option).

    def _watch_agent(self, now: float) -> None:
        if self.agent and self.phase != AWAY:
            if _alive(self.agent["pid"]):
                return
            self.ending = None
            self._enter(AWAY, now)
        row, _ = find_row(self.cfg, self.tmux)
        if row and self.phase == AWAY and self.ending is None and row["server"] != self.agent["server"]:
            self.ending, self.reason = KILLED, "its process ended with its tmux server"
        pid = row and _find_process(self.cfg.pane_cmd, row["pid"], self.tmux.processes())
        if pid:
            self.agent = {"pid": int(pid), "pane": row["id"], "server": row["server"]}  # the server's pid
            kept = self.tmux.keep_if_killed(row["id"])
            self.log(f"the session is process {pid} in pane {row['id']}"
                     + ("" if kept else ", which tmux would not keep if it were killed"))
            self._say_suggestions(pid)
            if self.phase == AWAY:
                if self.session is not None:
                    self.session.cut(now)
                if "start" in self.tried:
                    self.tried["start"] = False
                self._enter(RESUMING if self.ending == KILLED else ARMED, now)
        elif self.phase == AWAY and self.ending != LEFT:
            self._gone(now)

    def _say_suggestions(self, pid: str) -> None:
        on, why = suggestions(self.cfg, self.tmux, pid)
        if on is not False:
            self.log(_suggestions_line(on, why))

    def _gone(self, now: float) -> None:
        """Ended with status 0, or its pane closed: somebody's wish, told and
        left alone. Killed or failed: told, and started again where it was,
        once; whoever starts it, it gets its resume prompt."""
        c, a = self.cfg, self.agent
        rows = self.tmux.panes()
        if rows is None and _alive(int(a["server"])):
            return  # tmux did not answer: that says nothing of the pane
        rows = [r for r in rows or [] if r["server"] == a["server"]]
        row = next((r for r in rows if r["id"] == a["pane"]), None)
        if rows and (row is None or row["dead"] != "1"):
            # Not in the look that found it gone: its shell may be about to end too.
            if self.ending is None and now > self.phase_since:
                self.ending = LEFT
                self.notify("left", f"{c.label}: the session ended, "
                            + ("its pane is a shell now" if row else "its pane was closed")
                            + ": not starting it again")
        else:
            how = ("its tmux server" if row is None else
                   f"signal {row['signal']}" if row["signal"] else f"exit status {row['status']}")
            if row and "start" in self.tried:
                self.ending = KILLED
                self._stuck("start", f"its process ended again, with {how}, and no turn ended in between: "
                            "not starting it again")
            elif row and row["start"]:
                self.ending, self.reason, self.phase_since = KILLED, f"its process ended with {how}", now
                self.tried["start"] = False
                done = (self.tmux.respawn(a["pane"], c.session_dir) and self.tmux.type(a["pane"], row["start"])
                        and self.tmux.key(a["pane"], "Enter"))
                self.notify("gone", f"{c.label}: {self.reason}: "
                            + (f"started again in pane {a['pane']}" if done else "tmux did not start it again"))
            elif self.ending is None:
                self.ending, self.reason = KILLED, f"its process ended with {how}"
                self.notify("gone", f"{c.label}: {self.reason}: "
                            + (f"pane {a['pane']} has no @start command, start it by hand" if row
                               else "waiting for the pane to come back"))
        if self.ending == KILLED and now - self.phase_since >= c.escalate_sec:
            self.tried.setdefault("start", False)
            self._stuck("start", f"not back {int(now - self.phase_since)}s after {self.reason}")

    def _under_way(self) -> str:
        return "the session's process is gone" if self.phase == AWAY else f"a /clear is under way ({self.phase})"

    # phases

    def _armed(self, now: float, state: str) -> None:
        s, c = self.session, self.cfg
        if state != IDLE:  # nothing is ever typed into a turn in flight
            return
        if self.manual:
            reason, warn, forced = MANUAL, True, False
        elif now - self.last_clear < c.cooldown_sec:
            return
        elif s.refused and "clear" in self.tried:
            self._stuck("clear", f"refused again ({s.refused[1]}) before a turn ended since the last /clear: "
                        "not clearing again")
            return
        elif s.refused:
            kind, reason = s.refused
            # A structural refusal latches the session: it cannot act on a
            # warning, so none is sent. Refusal wording may be a single reply.
            warn, forced = kind == "aup", True
        elif s.ctx >= c.ctx_limit(s.model):
            reason, warn, forced = f"context {s.ctx} >= {c.ctx_limit(s.model)}", True, False
        elif c.idle_sec and s.idle(now) >= c.idle_sec and s.turns >= c.idle_min_turns:
            reason, warn, forced = f"idle {int(s.idle(now))}s", True, False
        else:
            self._nudge(now)
            return
        self.reason, self.forced_clear = reason, forced
        if not warn:
            self.turns_at_warn = None
            self.log(f"{reason}: clearing")
            self._enter(CLEARING, now)
            self._clearing(now, state)
            return
        if self._type(fmt(c.warn_prompt, label=c.label, reason=reason), f"warning ({reason})"):
            self.turns_at_warn = s.turns
            self.manual = False
            self._enter(WARNED, now)

    def _stuck(self, what: str, why: str) -> None:
        """What was tried did not help: call a person, once."""
        if not self.tried[what]:
            self.tried[what] = True
            self.notify("stuck", f"{self.cfg.label}: {why}, somebody has to look")

    def _nudge(self, now: float) -> None:
        c, s = self.cfg, self.session
        idle = s.idle(now)
        if c.nudge_sec and idle >= c.nudge_sec and now - self.last_nudge >= c.nudge_sec:
            if self._type(fmt(c.nudge_prompt, label=c.label, idle=int(idle)), "nudge", escalate=False):
                self.last_nudge = now

    def _warned(self, now: float, state: str) -> None:
        # The warning is a turn of its own: wait for it to end, so the session
        # can write down what it was doing, rather than sleeping a fixed time.
        if self.session.turns <= self.turns_at_warn:
            if now - self.phase_since < self.cfg.flush_max:
                return
            self.log(f"the warning's turn did not end within {self.cfg.flush_max}s: "
                     "clearing once the session is idle")
        self._enter(CLEARING, now)
        self._clearing(now, state)

    def _clearing(self, now: float, state: str) -> None:
        c = self.cfg
        if state != IDLE:
            # A /clear typed now would wait in Claude Code's queue until the
            # turn ends, while the turn keeps writing the old transcript.
            self.note("wait", "waiting for the turn to end before /clear")
        elif self.turns_at_warn is not None and self.session.turns > self.turns_at_warn + 1:
            self.log("another turn ran after the warning's: its notes are old, starting over")
            self.manual = self.reason == MANUAL
            self._enter(ARMED, now)
            return
        else:
            self._save()  # stopped right after the Enter it has to know that it owes a resume prompt
            if self._type("/clear", f"/clear ({self.reason})"):
                self.last_clear = now
                self._enter(CLEARED, now)
                if self.forced_clear:  # people see the session lose its thread: say why
                    self.tried["clear"] = False
                    self.notify("forced-clear", fmt(c.forced_clear_msg, label=c.label, reason=self.reason))
                return
        if now - self.phase_since >= c.clear_lost_sec:
            self.notify("clear-abandoned", f"{c.label}: gave up on /clear ({self.reason}) "
                        f"after {c.clear_lost_sec}s without a chance to type it")
            self.last_clear = now
            self._enter(ARMED, now)

    def _cleared(self, now: float, state: str) -> None:
        # Latched: whatever the old transcript still says, nothing fires until
        # the /clear shows up as a new transcript or is given up as lost.
        if now - self.phase_since >= self.cfg.clear_lost_sec:
            self.notify("clear-lost", f"{self.cfg.label}: /clear typed {self.cfg.clear_lost_sec}s ago "
                        "never produced a new transcript; watching again")
            self._enter(ARMED, now)

    def _resuming(self, now: float, state: str) -> None:
        # An empty session that was told nothing: owed until it goes in.
        if state != IDLE:
            return
        text = fmt(self.cfg.resume_text(), label=self.cfg.label, reason=self.reason)
        if not text or self._type(text, "resume prompt"):
            if self.ending == KILLED:
                self.ending = None
                self.notify("recovered", f"{self.cfg.label}: the session is back ({self.reason})")
            self._enter(ARMED, now)

    # watchd: one incident runs from DEAD to any other verdict. Checked once a
    # lease period, the plugin's own: what DEAD is measured in. Evidence first,
    # then /reload-plugins, then a look one lease period after it went in.

    def _watchd(self, now: float, state: str) -> None:
        w = self.watchd
        if now >= self.w_next:
            self.w_next = now + w.lease_sec()
            try:
                verdict = w.check()
            except CheckFailed as e:  # says nothing about watchd: no step either way
                self.note("w-check", str(e))
            else:
                self.note("w-check", None)
                word = verdict.word if verdict else None
                if word != self.w_word:
                    self.w_word = word
                    self.log(f"watchd: {verdict.line if verdict else w.missing()}")
                self._verdict(now, verdict)
        if self.w_phase == W_PENDING:
            self._reload(now, state)

    def _verdict(self, now: float, verdict: Verdict | None) -> None:
        word = verdict.word if verdict else None
        if word != DEAD:  # gone, free, ? or no board: the next session takes over
            if self.w_phase == W_PENDING:
                self.log(f"watchd {word or 'board gone'} before {RELOAD} went in: standing down")
            elif self.w_phase != W_WATCH:
                self.log("watchd revived" if word == "ok" else f"watchd {word or 'board gone'}: incident over")
            self.w_phase = W_WATCH
            self._said.pop("w-wait", None)
            return
        if self.w_phase == W_WATCH:
            self.w_tries = 0
            self._watchd_dead(now, verdict)
        elif self.w_phase == W_RELOADED:
            if self.w_tries < SEND_TRIES:
                self.log(f"watchd still DEAD a lease period after {RELOAD}: once more")
                self._watchd_dead(now, verdict)
            else:
                self.w_phase = W_GAVE_UP
                self.notify("watchd-dead", f"{self.cfg.label}: watchd in {self.watchd.session_dir} still "
                            f"DEAD after {self.w_tries}x {RELOAD} ({verdict.line}); "
                            f"evidence in {self.w_evidence}")
        # pending or given up: still DEAD, nothing new to do

    def _watchd_dead(self, now: float, verdict: Verdict) -> None:
        """Keep the evidence before anything is typed: the reload rewrites the board."""
        self.w_evidence = self._keep_evidence(now, verdict)
        self.log(f"watchd DEAD: evidence in {self.w_evidence}" if self.w_evidence
                 else "watchd DEAD: no evidence kept (see above), reloading anyway")
        self.w_phase = W_PENDING

    def _reload(self, now: float, state: str) -> None:
        # The /clear's guards: no clear under way, nothing typed this tick, the
        # turn over; _type checks the pane and escalates as it does for /clear.
        if self.phase != ARMED:
            self.note("w-wait", f"{RELOAD} waiting: a /clear is under way ({self.phase})")
        elif not self._attempted:
            if state != IDLE:
                self.note("w-wait", f"{RELOAD} waiting for the turn to end")
            elif self._type(RELOAD, f"{RELOAD} (watchd DEAD)", prompt=False):
                self.w_tries += 1
                self.w_phase = W_RELOADED
                self.w_next = self.clock.time() + self.watchd.lease_sec()
                self._said.pop("w-wait", None)

    def _keep_evidence(self, now: float, verdict: Verdict) -> Path | None:
        """Copy the board, the state file and the session's debug log, mtimes
        kept, with the pane and watchd-check's output, into a dated directory."""
        root = self.cfg.state_dir or default_state_dir(os.environ, self.cfg.label)
        stamp = time.strftime("%Y%m%dT%H%M%S", time.localtime(now))
        d, n = root / f"watchd-{stamp}", 1
        while d.exists():
            n += 1
            d = root / f"watchd-{stamp}-{n}"
        try:
            d.mkdir(parents=True, mode=0o700)
        except OSError as e:
            self.log(f"watchd evidence: cannot create {d}: {e}")
            return None

        def when(t: float) -> str:
            return time.strftime("%Y-%m-%d %H:%M:%S %z", time.localtime(t))

        manifest = [f"{when(now)}  kept by {self.cfg.label} before {RELOAD} #{self.w_tries + 1}",
                    f"watchd-check: {verdict.line}",
                    f"transcript: {self.session.path if self.session else 'none'}"]
        debug = self.cfg.project_dir.parent.parent / "debug"
        sources = [(p, p.parent.name) for p in self.watchd.files()]
        if self.session:  # watchd logs to Claude Code's debug log, when debug is on
            sources.append((debug / f"{self.session.path.stem}.txt", "debug"))
        for src, sub in sources:
            try:
                mtime = src.stat().st_mtime
                (d / sub).mkdir(exist_ok=True)
                shutil.copy2(src, d / sub / src.name)
                manifest.append(f"{when(mtime)}  {src}")
            except OSError as e:
                manifest.append(f"{'not kept':25}  {src}: {e.strerror or e}")
        pane, why = find_pane(self.cfg, self.tmux)
        screen = self.tmux.capture(pane) if pane else None
        texts = {"watchd-check.txt": self.watchd.output,
                 "pane.txt": screen if screen is not None else f"no pane: {why or 'capture failed'}\n",
                 "MANIFEST": "\n".join(manifest) + "\n"}
        try:
            for name, text in texts.items():
                (d / name).write_text(text, encoding="utf-8")
        except OSError as e:
            self.log(f"watchd evidence: writing {d}: {e}")
        return d

    # dialogs: announced once when one shows, and when it goes. A pane that
    # cannot be found or read says nothing either way, nor does one that runs a
    # turn say anything of a card: Claude Code hides it, and draws it again after
    # a turn that nobody typed (a background job ended, a watch had something).

    def _watch_dialog(self, state: str | None) -> None:
        pane, _ = find_pane(self.cfg, self.tmux)
        raw = self.tmux.capture(pane) if pane else None
        if raw is None:
            return
        view = PaneView.parse(raw)
        form = self._offered(view)
        old = self.dialog
        same = (form and (form.id, form.options)) == (old and (old.id, old.options))
        if (same or self._hidden(view, state)) and not self.answered:
            return
        self.answered = False
        self.dialog, self.dialog_since = form, self.clock.time()
        label = self.cfg.label
        if old and form and (old.title, old.options) == (form.title, form.options):
            changed = [line.strip() for line in form.lines if line not in old.lines]
            self.log(f"the text of the open dialog changed: {changed}")
        if old:
            self.notify("dialog-gone", f"{label}: dialog closed: {old.title}",
                        {"WATCHDOG_DIALOG": json.dumps({"id": old.id})})
        if form:
            self.notify("dialog", f"{label}: dialog open in pane {pane}: {form.summary()}",
                        {"WATCHDOG_DIALOG": json.dumps(form.as_dict(), ensure_ascii=False)})

    def _hidden(self, view: PaneView, state: str | None) -> bool:
        """Whether a turn hides the card last seen."""
        return (self.dialog is not None and not self.dialog.modal and view.box and view.form is None
                and (view.busy or state not in (None, IDLE)))

    def _offered(self, view: PaneView) -> Dialog | None:
        return view.form and view.form.offered(self.session and self.session.blocked)

    # requests: `claude_watchdog.py request` drops one into the spool and holds
    # a lock on it while it waits; served on the poll, one that typed per tick.

    def hold(self) -> None:
        """Be the one watchdog of this session, or raise: two would both type.
        Tried at every look: the lock may be held by one on its way out, or for
        an instant by a requester looking whether anybody serves."""
        try:
            self.cfg.project_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass  # another user's, not there yet: taking the lock says so
        self._lock = _lock(self.cfg.project_dir)

    def serve_requests(self) -> None:
        if self.cfg.state_dir is None:
            return
        spool = self.cfg.state_dir / SPOOL
        try:
            spool.mkdir(parents=True, exist_ok=True, mode=0o700)
        except OSError as e:
            self.log(f"requests: cannot open {spool}: {e}")
            return
        self.spool = spool
        self.log(f"requests: served from {spool}")

    def _serve(self, state: str | None) -> bool:
        """Answer what waits in the spool. True when keys went into the pane:
        the rest waits for the next tick, which reads what they started."""
        self._sweep()
        try:
            waiting = sorted(self.spool.glob("*" + REQ), key=lambda p: p.name)
        except OSError:
            return False
        for path in waiting:
            taken = path.with_suffix(TAKEN)
            try:
                os.rename(path, taken)
            except OSError:  # withdrawn meanwhile
                continue
            if not _locked(taken):  # its requester gave up: nobody to answer
                taken.unlink(missing_ok=True)
                continue
            try:
                req = json.loads(taken.read_text(encoding="utf-8"))
            except (OSError, ValueError) as e:
                req = e
            result, typed = self._request(req, state)
            self.log(f"request {path.stem}: {'done' if result['ok'] else 'not done'}: {result['why']}")
            try:
                _write_atomic(path.with_suffix(RESULT), json.dumps(result, ensure_ascii=False))
            except OSError as e:
                self.log(f"request {path.stem}: cannot write the answer: {e}")
            if typed:
                return True
        return False

    def _sweep(self) -> None:
        """Requests taken whose requester left: their answers go. One taken and
        never answered was cut short when the previous process stopped."""
        try:
            taken = list(self.spool.glob("*" + TAKEN))
        except OSError:
            return
        for path in taken:
            result = path.with_suffix(RESULT)
            if not _locked(path):
                result.unlink(missing_ok=True)
                path.unlink(missing_ok=True)
            elif not result.exists():
                why = "the watchdog stopped while handling it: it may have run"
                try:
                    _write_atomic(result, json.dumps(_answer(False, why, 1)))
                except OSError:
                    pass

    def _request(self, req, state: str | None) -> tuple[dict, bool]:
        """(answer, whether keys went into the pane) for one request."""
        if not isinstance(req, dict):
            return _answer(False, f"not a JSON object: {req}", 1), False
        kind, by = req.get("kind"), _printable(req.get("by"))
        if kind == "unstop":
            if not by:
                return _answer(False, 'unstop needs "by", who restores the session', 1), False
            return self._unstop(by, state)
        if kind == "answer":
            dialog, choice = req.get("dialog"), req.get("choice")
            if not isinstance(dialog, str) or not dialog:
                return _answer(False, 'answer needs "dialog", the id of the dialog', 1), False
            if isinstance(choice, bool) or not isinstance(choice, int):
                return _answer(False, 'answer needs "choice", an option\'s number', 1), False
            return self._answer_dialog(dialog, choice, by or "someone", state)
        return _answer(False, f"unknown kind {kind!r}: unstop or answer", 1), False

    def _look(self) -> tuple[str | None, PaneView | None, str]:
        """(pane, what it shows, "") or (pane or None, None, why not)."""
        pane, why = find_pane(self.cfg, self.tmux)
        if pane is None:
            return None, None, why
        raw = self.tmux.capture(pane)
        if raw is None:
            return pane, None, f"cannot read pane {pane}"
        return pane, PaneView.parse(raw), ""

    def _unstop(self, by: str, state: str | None) -> tuple[dict, bool]:
        """Type the restore under the guards every typed line has; busy is an
        answer, never a wait."""
        if self.phase != ARMED:
            return _answer(False, self._under_way(), 2), False
        if state not in (None, IDLE):
            return _answer(False, "a turn is running", 2), False
        pane, view, why = self._look()
        if view is None:
            return _answer(False, why, 1), False
        block = view.blocker()
        if block:
            return _answer(False, block, 2), False
        why = self._send(pane, fmt(self.cfg.unstop_prompt, by=by, label=self.cfg.label), f"unstop by {by}")
        if why:
            return _answer(False, why, 2), True
        return _answer(True, f"typed into pane {pane}", 0), True

    def _answer_dialog(self, dialog: str, choice: int, by: str, state: str | None) -> tuple[dict, bool]:
        """The option's key, or keys, into the dialog that is on screen now, if it is
        still the one asked about; then see it go."""
        pane, view, why = self._look()
        if view is None:
            return _answer(False, why, 1), False
        form = self._offered(view)
        if self._hidden(view, state) and self.dialog.id == dialog:
            return _answer(False, "a turn is running: the question comes back when it ends", 2), False
        if form is None or form.id != dialog:
            return _answer(False, "stale", 2), False
        option = next((o for o in form.options if o.n == choice), None)
        if option is None:
            return _answer(False, f"no option {choice} in this dialog", 1), False
        self.log(f"answer by {by}: option {choice} ({option.label}) in pane {pane}")

        def same(v: PaneView) -> bool:
            return v.form is not None and v.form.id == dialog
        if option.keys:
            for i, key in enumerate(option.keys):
                # Claude Code waits 3 s for a chord's next key, and forgets the first.
                if i and not self._seen(pane, same, tries=1):
                    return _answer(False, "the dialog went before its last key", 2), True
                if not self.tmux.key(pane, key):
                    return _answer(False, f"tmux send-keys failed on {pane}", 1), bool(i)
        elif form.numbered:
            if not 0 <= choice <= 9:
                return _answer(False, f"option {choice} has no key of its own", 1), False
            if not self.tmux.type(pane, str(choice)):
                return _answer(False, f"tmux send-keys failed on {pane}", 1), False
        else:  # unnumbered: the arrows to it, then Enter
            moves = choice - (form.cursor or 1)
            for _ in range(abs(moves)):
                self.tmux.key(pane, "Down" if moves > 0 else "Up")
            if not self._seen(pane, lambda v: same(v) and v.form.cursor == choice):
                return _answer(False, f"the selection did not reach option {choice}", 2), bool(moves)
            self.tmux.key(pane, "Enter")
        if not self._seen(pane, lambda v: not same(v)):
            return _answer(False, "the dialog is still on screen after the key", 2), True
        self.answered = True
        return _answer(True, f"option {choice} ({option.label}) chosen in pane {pane}", 0), True

    def _seen(self, pane: str, done, tries: int = VERIFY_TRIES) -> bool:
        """Whether a capture shows done(view) within so many looks. A capture
        that fails shows nothing."""
        for _ in range(tries):
            self.clock.sleep(VERIFY_GAP)
            raw = self.tmux.capture(pane)
            if raw is not None and done(PaneView.parse(raw)):
                return True
        return False

    # typing

    def _type(self, text: str, what: str, escalate: bool = True, prompt: bool = True) -> bool:
        """Type a line once the pane is free for it. A prompt, or a /clear, takes
        a card away unanswered, so it waits for the answer as long as a /clear may
        wait; another local command leaves the card there."""
        self._attempted = True
        pane, why = find_pane(self.cfg, self.tmux)
        if pane is None:
            return self._blocked(what, why, escalate)
        raw = self.tmux.capture(pane)
        if raw is None:
            return self._blocked(what, f"cannot read pane {pane}", escalate)
        view = PaneView.parse(raw)
        block = view.blocker()
        if block == ASKED:
            asked = self.clock.time() - self.dialog_since if self.dialog else 0
            if not prompt:
                block = None
            elif asked >= self.cfg.clear_lost_sec:
                block = None
                self.log(f"{what}: nobody answered in {int(asked)}s, going on without the blocked command")
        if block:
            on = False
            if block == TYPING:
                on, how = suggestions(self.cfg, self.tmux, self.agent and self.agent["pid"])
                if on:
                    block = f"the input box holds a draft, or a prompt suggestion: they are on, {how}"
            # Someone at the keyboard can see it: no escalation for typing. A
            # session that waits for its resume prompt does not show it, and
            # nobody at all may be behind a suggestion.
            return self._blocked(what, f"pane {pane}: {block}",
                                 escalate and (not view.typed or self.phase == RESUMING or bool(on)))
        self._unblocked(f"pane {pane} usable again")
        return self._send(pane, text, what) is None

    def _unblocked(self, text: str) -> None:
        self.note("block", None)
        if self.alerted:
            self.alerted = False
            self.notify("recovered", f"{self.cfg.label}: {text}")
        self.blocked_since = None

    def _blocked(self, what: str, why: str, escalate: bool) -> bool:
        now = self.clock.time()
        self.note("block", f"{what} waiting: {why}")
        if escalate:
            if self.blocked_since is None:
                self.blocked_since = now
            elif not self.alerted and now - self.blocked_since >= self.cfg.escalate_sec:
                self.alerted = True
                self.notify("escalate", f"{self.cfg.label}: {what} blocked for "
                            f"{int(now - self.blocked_since)}s: {why}")
        return False

    def _send(self, pane: str, text: str, what: str) -> str | None:
        """Type, see it in the input box and nothing else with it, then Enter,
        then see the box let go. Text and Enter never go in one send-keys: that
        leaves the line unsubmitted. A newline would submit early, so newlines
        become spaces. None once it went in, else why not (logged too)."""
        def fail(why: str) -> str:
            self.log(f"{what}: {why}")
            return why

        text = " ".join(text.split())

        def there(v: PaneView) -> bool:
            return _squash(v.typed) == _squash(text)
        for _ in range(SEND_TRIES):
            if not self.tmux.type(pane, text):
                return fail(f"tmux send-keys failed on {pane}")
            view = self._settle(pane, there)
            if there(view):
                break
            if view.typed:  # somebody started typing just now, and sees both
                return fail("the input box holds something else, not submitting")
            self.log(f"{what}: the keys never showed in the input box, typing again")
        else:
            return f"the keys never showed in the input box of {pane}"
        for _ in range(SEND_TRIES):
            self.tmux.key(pane, "Enter")
            view = self._settle(pane, lambda v: not there(v))
            if not there(view):
                self.log(f"{what}: typed into {pane}")
                return None
        while view.typed:  # or the next look reads it as someone typing; C-u takes one row
            before = view.typed
            self.tmux.key(pane, "C-u")
            view = self._settle(pane, lambda v: v.typed != before)
            if view.typed == before:
                return fail("still in the input box after Enter")
        return fail("still in the input box after Enter, taken back out")

    def _settle(self, pane: str, done) -> PaneView:
        view = PaneView()
        for _ in range(VERIFY_TRIES):
            self.clock.sleep(VERIFY_GAP)
            view = PaneView.parse(self.tmux.capture(pane) or "")
            if done(view):
                break
        return view


def status(cfg: Config, tmux, now: float, watchd: Watchd | None = None) -> list[str]:
    """One look, measured now: the same reading the watch loop acts on."""
    lines = []
    try:
        path, why = _newest(_transcripts(cfg.project_dir)), "none"
    except OSError as e:
        path, why = None, e.strerror
    if path is None:
        lines.append(f"transcript: {why} in {cfg.project_dir}")
    else:
        mtime = path.stat().st_mtime
        s = Session(path, mtime)
        for rec in s.read():
            s.feed(rec, mtime, None)
        lines.append(f"transcript: {path} ({int(now - mtime)}s since last write)")
        lines.append(f"turn: {s.current(now)}, {s.turns} ended; context {s.ctx} of "
                     f"{cfg.ctx_limit(s.model)} allowed ({s.model or 'model unknown'})")
    row, why = find_row(cfg, tmux)
    if row is None:
        lines.append(f"pane: {why}")
    else:
        pane, pid = row["id"], _find_process(cfg.pane_cmd, row["pid"], tmux.processes())
        lines.append(f"process: {pid or f'no {cfg.pane_cmd} found in pane {pane}'}; if killed: "
                     + (f"started again with {row['start']!r}" if row["start"]
                        else "told, not started again (the pane has no @start)"))
        raw = tmux.capture(pane)
        block = "cannot read it" if raw is None else PaneView.parse(raw).blocker()
        lines.append(f"pane: {pane}, " + (block or "ready (input box empty, not busy, no dialog)"))
        lines.append(_suggestions_line(*suggestions(cfg, tmux, pid)))
    if watchd is not None:
        try:
            verdict = watchd.check()
            lines.append(f"watchd: {verdict.line if verdict else watchd.missing()}")
        except CheckFailed as e:
            lines.append(f"watchd: {e}")
    return lines


INSTANCE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.@-]*")


def config_dir() -> Path:
    """Where the systemd unit claude-watchdog@<name> reads <name>.env from."""
    return Path.home() / ".config" / "claude-watchdog"


def read_env_file(path: Path) -> dict:
    """KEY=value lines as systemd's EnvironmentFile reads them: # and ;
    comments, a value in double or single quotes taken whole."""
    env = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line[0] in "#;":
            continue
        key, sep, value = line.partition("=")
        if not sep:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            quote, value = value[0], value[1:-1]
            if quote == '"':
                value = re.sub(r"\\(.)", r"\1", value)
        env[key.strip()] = value
    return env


def request(argv: list[str], environ=os.environ) -> int:
    """`request --instance <name> [--timeout <sec>] '<json>'`: hand the request
    to that instance's running watchdog, print its answer as one JSON line
    {"ok", "why"}. Exit 0 done, 2 refused or busy, 1 an error or no answer."""
    def reply(ok: bool, why: str, code: int) -> int:
        print(json.dumps({"ok": ok, "why": why}, ensure_ascii=False), flush=True)
        return code

    name, timeout, body, args = None, REQUEST_TIMEOUT, None, list(argv)
    while args:
        arg = args.pop(0)
        if arg in ("--instance", "--timeout") and args:
            value = args.pop(0)
            if arg == "--instance":
                name = value
            else:
                try:
                    timeout = float(value)
                except ValueError:
                    return reply(False, f"--timeout {value!r} is not a number of seconds", 1)
        elif body is None and not arg.startswith("--"):
            body = arg
        else:
            return reply(False, "usage: request --instance <name> [--timeout <sec>] '<json>'", 1)
    if not name or body is None:
        return reply(False, "usage: request --instance <name> [--timeout <sec>] '<json>'", 1)
    if not INSTANCE.fullmatch(name):
        return reply(False, f"{name!r} is not an instance name", 1)
    try:
        req = json.loads(body)
    except ValueError as e:
        return reply(False, f"the request is not JSON: {e}", 1)
    if not isinstance(req, dict) or req.get("kind") not in REQUEST_KINDS:
        return reply(False, f"a request is an object whose kind is one of {', '.join(REQUEST_KINDS)}", 1)
    env_file = config_dir() / f"{name}.env"
    try:
        cfg = Config.from_env({**environ, **read_env_file(env_file)})
    except OSError as e:
        return reply(False, f"no instance {name}: {env_file}: {e.strerror or e}", 1)
    except ConfigError as e:
        return reply(False, f"{env_file}: {e}", 1)
    spool, lock = cfg.state_dir / SPOOL, cfg.project_dir
    if not _locked(lock):
        return reply(False, f"no claude-watchdog runs for {name} ({lock} is not locked)", 1)
    rid = f"{time.time_ns()}-{os.getpid()}"
    path, tmp = spool / (rid + REQ), spool / f".{rid}.tmp"
    taken, result = path.with_suffix(TAKEN), path.with_suffix(RESULT)
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except OSError as e:
        return reply(False, f"cannot write into {spool}: {e.strerror or e}", 1)
    with os.fdopen(fd, "w", encoding="utf-8") as f:  # the lock lives as long as this
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(req, ensure_ascii=False))
        f.flush()
        os.rename(tmp, path)
        give_up = time.monotonic() + timeout
        while True:
            try:
                ans = json.loads(result.read_text(encoding="utf-8"))
            except FileNotFoundError:
                ans = None
            except (OSError, ValueError) as e:
                ans = _answer(False, f"unreadable answer {result}: {e}", 1)
            if ans is not None:
                result.unlink(missing_ok=True)
                taken.unlink(missing_ok=True)
                return reply(bool(ans.get("ok")), str(ans.get("why", "")), int(ans.get("exit", 1)))
            gone = not _locked(lock)
            if gone or time.monotonic() >= give_up:
                why = "the watchdog stopped" if gone else f"no answer within {timeout:g}s"
                try:
                    path.unlink()
                except FileNotFoundError:  # taken: whatever it does, nobody waits for it now
                    return reply(False, f"{why}; it took the request, which may have run", 1)
                return reply(False, f"{why}; the request did not run", 1)
            time.sleep(REQUEST_POLL)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["request"]:
        return request(argv[1:])
    if argv not in ([], ["run"], ["status"]):
        print("usage: claude_watchdog.py [run | status | request --instance <name> '<json>']",
              file=sys.stderr)
        return 64
    try:
        cfg = Config.from_env(os.environ)
        watchd = make_watchd(cfg)
    except ConfigError as e:
        print(f"claude-watchdog: {e}", file=sys.stderr)
        return 2
    if argv == ["status"]:
        print("\n".join(status(cfg, Tmux(), time.time(), watchd)))
        return 0
    return Watchdog(cfg, watchd=watchd).run()


if __name__ == "__main__":
    sys.exit(main())
