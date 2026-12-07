#!/usr/bin/env python3
"""claude-watchdog: keep one long-lived Claude Code session usable, from outside.

It reads the session's transcript (~/.claude/projects/<dir>/*.jsonl) and its
tmux pane, and types `/clear` and then a resume prompt into the pane when

  refusal  the API refused: stop_reason "refusal", a system record whose
           subtype names a refusal, or a short refusal text
  context  the last reply read WATCHDOG_MAX_CTX or more tokens of context
  idle     nothing happened in the transcript for WATCHDOG_IDLE_SEC
  manual   the process got SIGUSR1

Before any clear but a structural refusal it types a warning and waits for
that turn to end. Once it has typed /clear it fires nothing until a new
transcript appears, or WATCHDOG_CLEAR_LOST_SEC passes. Optionally it nudges a
session idle for WATCHDOG_NUDGE_SEC. With WATCHDOG_WATCHD_CHECK it also asks
watchd's scripts/watchd-check whether the session's watchd plugin is alive, and
when it is DEAD keeps the evidence and types /reload-plugins. Configuration is
environment only: see README.md.

    claude_watchdog.py           run
    claude_watchdog.py status    look at the transcript and the pane once, exit
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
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

# API refusal wording. Only the structural markers are reliable; the text is a
# fallback for an API error record, or a reply short enough to be nothing else:
# a reply that discusses the Usage Policy is not a refusal.
REFUSAL_TEXT = (r"unable to respond to this request|appears to violate our Usage Policy"
                r"|Usage Policy|safeguards flagged this message|Cyber Verification Program")
REFUSAL_TEXT_MAX = 400

CTX_KEYS = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(b.get("text", "") for b in content
                         if isinstance(b, dict) and b.get("type") == "text")
    return ""


class Session:
    """What one transcript says: where the turn is, how much context the last
    reply read, which model answered, how many turns have ended."""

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

    def feed(self, rec: dict, now: float, refusal_re) -> tuple[str, str] | None:
        """Apply one record. Returns ("refusal" | "aup", reason) for a refusal."""
        kind = rec.get("type")
        if kind not in TURN_RECORDS or rec.get("isSidechain"):
            return None
        self.last_activity = now
        msg = rec.get("message")
        msg = msg if isinstance(msg, dict) else {}
        if kind == "assistant":
            return self._assistant(rec, msg, refusal_re)
        if kind == "user":
            # A prompt, a tool_result, a skill body, a hook's feedback: the
            # model is about to run. The gap between a tool_result and the
            # next assistant record is a turn in flight too.
            self.pending_input = False
            if "[Request interrupted by user" in _text(msg.get("content")):
                self._end()
            else:
                self.state = BUSY
        elif kind == "system":
            sub = str(rec.get("subtype") or "")
            if "refusal" in sub.lower():
                self._end()
                return ("refusal", f"system/{sub}")
            if sub == "turn_duration":
                self._end()
            elif sub == "local_command":  # /model, /clear, ...: no model turn
                self.pending_input = False
                self.state = IDLE
            elif sub == "stop_hook_summary" and self.state == BUSY:
                self.state = ENDING
        elif rec.get("operation") == "dequeue":
            self.pending_input = True
        return None

    def _assistant(self, rec: dict, msg: dict, refusal_re) -> tuple[str, str] | None:
        synthetic = msg.get("model") == "<synthetic>" or bool(rec.get("isApiErrorMessage"))
        if not synthetic:
            self.model = str(rec.get("requestedModel") or msg.get("model") or self.model)
            usage = msg.get("usage") or {}
            ctx = sum(usage.get(k) or 0 for k in CTX_KEYS)
            if ctx:
                self.ctx = ctx
        stop = msg.get("stop_reason")
        if stop == "refusal":
            self._end()
            return ("refusal", "stop_reason=refusal")
        if synthetic:  # an API error stands in for the reply: the turn is over
            self._end()
        elif stop in CONTINUES:
            self.state = BUSY
        else:
            self.state = ENDING
        if refusal_re:
            text = _text(msg.get("content"))
            if text and (synthetic or len(text) <= REFUSAL_TEXT_MAX):
                m = refusal_re.search(text)
                if m:
                    return ("aup", f"refusal text {m.group(0)!r}")
        return None

    def _end(self) -> None:
        if self.state != IDLE:
            self.turns += 1
        self.state = IDLE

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
DIALOG = re.compile(r"Enter to confirm|Esc to cancel|Enter to select|Enter to save"
                    r"|↑/↓ to navigate|↑/↓ to select|Tab/Arrow keys to navigate"
                    r"|^[\s│]*(❯\s*)?1\.\s+Yes")
ABOVE_BOX = 10  # lines above the box where the spinner and its todo list live


def _is_rule(line: str) -> bool:
    s = line.strip()
    return len(s) >= 8 and set(s) == {"─"}


@dataclass
class PaneView:
    box: bool = False
    typed: str = ""
    busy: bool = False
    dialog: bool = False

    @classmethod
    def parse(cls, text: str) -> PaneView:
        lines = [line.rstrip() for line in text.split("\n")]
        top = next((i - 1 for i in range(len(lines) - 1, 0, -1)
                    if lines[i].startswith("❯") and _is_rule(lines[i - 1])), None)
        bottom = None if top is None else next(
            (j for j in range(top + 2, len(lines)) if _is_rule(lines[j])), None)
        if top is None or bottom is None:
            return cls(dialog=any(DIALOG.search(line) for line in lines[-15:]))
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
            return "someone is typing in the input box"
        return None


PANE_FIELDS = ("id", "window", "index", "cmd", "path", "pid", "role")
CMD_TIMEOUT = 10  # seconds for a tmux, ps or watchd-check run
PANE_FORMAT = "\t".join("#{%s}" % f for f in (
    "pane_id", "window_name", "pane_index", "pane_current_command", "pane_current_path", "pane_pid",
    "@role"))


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
        return [dict(zip(PANE_FIELDS, line.split("\t")))
                for line in out.splitlines() if line.count("\t") == len(PANE_FIELDS) - 1]

    def capture(self, pane: str) -> str | None:
        return self._out("capture-pane", "-p", "-t", pane, "-S", "-30")

    def type(self, pane: str, text: str) -> bool:
        return self._out("send-keys", "-t", pane, "-l", "--", text) is not None

    def key(self, pane: str, key: str) -> bool:
        return self._out("send-keys", "-t", pane, key) is not None

    def processes(self) -> list[tuple[str, str, str]]:
        try:
            out = self._run(["ps", "-A", "-o", "pid=,ppid=,command="], capture_output=True,
                            text=True, encoding="utf-8", errors="replace", timeout=CMD_TIMEOUT).stdout
        except (OSError, subprocess.TimeoutExpired):
            return []
        procs = []
        for line in out.splitlines():
            parts = line.split(None, 2)
            if len(parts) == 3:
                procs.append((parts[0], parts[1], parts[2]))
        return procs


def _same_dir(path: str, want: Path | None) -> bool:
    if not path or want is None:
        return False
    try:
        return Path(path).resolve() == want
    except OSError:
        return False


def _panes_running(cmd: str, rows: list[dict], procs) -> list[dict]:
    """Panes whose process tree runs `cmd` as argv[0] or argv[1] (node <cmd>):
    where tmux reports the command as `node` and no path (FreeBSD)."""
    command = {pid: c for pid, _, c in procs}
    kids: dict[str, list[str]] = {}
    for pid, ppid, _ in procs:
        kids.setdefault(ppid, []).append(pid)

    def runs(pid: str, depth: int = 0) -> bool:
        argv = command.get(pid, "").split()[:2]
        if any(os.path.basename(a) == cmd for a in argv):
            return True
        return depth < 8 and any(runs(k, depth + 1) for k in kids.get(pid, []))

    return [r for r in rows if r.get("pid") and runs(r["pid"])]


def find_pane(cfg: Config, tmux) -> tuple[str | None, str]:
    """(pane id, "") or (None, why). Never by title: Claude Code renames its
    pane after the conversation. More than one match is refused, not guessed."""
    rows = tmux.panes()
    if rows is None:
        return None, "tmux list-panes failed (no tmux server?)"
    want = cfg.binding()
    if cfg.pane:
        hits = [r for r in rows if r["id"] == cfg.pane]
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
        return hits[0]["id"], ""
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
    "Resumed after an automatic /clear ({reason}): re-read your notes or memory files "
    "and carry on from there.")
DEFAULT_NUDGE = (
    "WATCHDOG NUDGE: idle for {idle} s. If work is waiting, pick it up; if there is "
    "genuinely nothing to do, say so in one line and stay idle. This is an automatic "
    "heartbeat, not a person asking.")
DEFAULT_FORCED = (
    "{label}: forced /clear ({reason}), the session was stuck on a refusal. "
    "If it lost track of something, please say it again.")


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
            return f"pane {self.pane}"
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
# watchd: no incident; DEAD, reload to type; reload typed; gave up, told
W_WATCH, W_PENDING, W_RELOADED, W_GAVE_UP = "watch", "pending", "reloaded", "gave-up"
SEND_TRIES = 2      # what did not take is done once more: keys, Enter, a reload
VERIFY_TRIES = 4    # captures, VERIFY_GAP apart, before deciding keys did not land
VERIFY_GAP = 1.0
RESUME_MAX = 300    # seconds to get the resume prompt typed into the new session
LOG_DEDUP_SEC = 60


def _squash(s: str) -> str:
    return re.sub(r"\s+", "", s)


def _newest(paths) -> Path | None:
    def mtime(p: Path) -> float:
        try:
            return p.stat().st_mtime
        except OSError:
            return 0.0
    return max(paths, key=mtime, default=None)


def run_notify(cmd: str | None, label: str, event: str, text: str, log) -> None:
    """WATCHDOG_NOTIFY_CMD through the shell, the text on stdin and the kind of
    event in $WATCHDOG_EVENT. Best effort: a failure is logged, never raised."""
    if not cmd:
        return
    env = dict(os.environ, WATCHDOG_EVENT=event, WATCHDOG_LABEL=label)
    try:
        r = subprocess.run(cmd, shell=True, input=text + "\n", text=True, env=env,
                           capture_output=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as e:
        log(f"notify command failed: {e!r}")
        return
    if r.returncode:
        log(f"notify command exited {r.returncode}: {r.stderr.strip()[:200]}")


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
        self._notify = notify or (lambda event, text: run_notify(
            cfg.notify_cmd, cfg.label, event, text, self.log))
        self._out = out or (lambda line: print(line, flush=True))
        self.seen: set[Path] | None = None
        self.session: Session | None = None
        self.phase = ARMED
        self.phase_since = clock.time()
        self.reason = ""
        self.forced_clear = False       # the pending clear is a refusal's
        self.refusal: tuple[str, str] | None = None
        self.manual = False
        self.last_clear = float("-inf")
        self.last_nudge = float("-inf")
        self.turns_at_warn = 0
        self.blocked_since: float | None = None
        self.alerted = False
        self._attempted = False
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

    def notify(self, event: str, text: str) -> None:
        self.log(f"notify [{event}] {text}")
        self._notify(event, text)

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
        self._follow(now)
        if self.manual and self.phase != ARMED:
            self.manual = False
            self.log(f"SIGUSR1 ignored: a /clear is already under way ({self.phase})")
        if self.session is not None:
            state = self.session.current(now)
            getattr(self, "_" + self.phase)(now, state)
            if self.watchd is not None:
                self._watchd(now, state)
        if not self._attempted:
            self.blocked_since = None

    def _follow(self, now: float) -> None:
        d = self.cfg.project_dir
        try:
            files = set(d.glob("*.jsonl")) if d.is_dir() else set()
        except OSError:
            files = set()
        if self.seen is None:
            self.seen = files
            if files:
                self._attach(_newest(files), now, history=True)
            else:
                self.log(f"no transcript in {d} yet")
        elif files - self.seen:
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
            event = self.session.feed(rec, now, self.cfg.refusal_re)
            if event and self.phase == ARMED and not self.refusal:
                self.refusal = event
                self.log(f"refusal: {event[1]}")

    def _attach(self, path: Path, now: float, history: bool) -> None:
        if self.cfg.grant_as:
            # Claude Code creates each transcript 0600, which zeroes the ACL
            # mask and with it a read grant inherited from the directory's
            # default ACL. Its owner can raise the mask again.
            subprocess.run(["sudo", "-n", "-u", self.cfg.grant_as, "setfacl", "-m", "m::r", str(path)],
                           check=False, capture_output=True)
        s = Session(path, now)
        if history:  # where the session stands, without acting on its past
            for rec in s.read():
                s.feed(rec, now, None)
            self.log(f"transcript {path.name}: {s.current(now)}, context {s.ctx}, {s.turns} turns")
        else:
            self.log(f"new transcript {path.name}")
        self.session = s

    def _fresh(self, now: float) -> None:
        self.refusal = None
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

    # phases

    def _armed(self, now: float, state: str) -> None:
        s, c = self.session, self.cfg
        if state != IDLE:  # nothing is ever typed into a turn in flight
            return
        if self.manual:
            reason, warn, forced = "SIGUSR1", True, False
        elif now - self.last_clear < c.cooldown_sec:
            return
        elif self.refusal:
            kind, reason = self.refusal
            # A structural refusal latches the session: it cannot act on a
            # warning, so none is sent. Refusal wording may be a single reply.
            warn, forced = kind == "aup", True
        elif s.ctx >= c.ctx_limit(s.model):
            reason, warn, forced = f"context {s.ctx} >= {c.ctx_limit(s.model)}", True, False
        elif (c.idle_sec and now - s.last_activity >= c.idle_sec
              and s.turns >= c.idle_min_turns):
            reason, warn, forced = f"idle {int(now - s.last_activity)}s", True, False
        else:
            self._nudge(now)
            return
        self.reason, self.forced_clear = reason, forced
        if not warn:
            self.log(f"{reason}: clearing")
            self._enter(CLEARING, now)
            self._clearing(now, state)
            return
        self.turns_at_warn = s.turns
        if self._type(fmt(c.warn_prompt, label=c.label, reason=reason), f"warning ({reason})"):
            self.manual = False
            self._enter(WARNED, now)

    def _nudge(self, now: float) -> None:
        c, s = self.cfg, self.session
        idle = now - s.last_activity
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
        if now - self.phase_since >= c.clear_lost_sec:
            self.notify("clear-abandoned", f"{c.label}: gave up on /clear ({self.reason}) "
                        f"after {c.clear_lost_sec}s without a chance to type it")
            self.last_clear = now
            self._enter(ARMED, now)
            return
        if state != IDLE:
            # A /clear typed now would wait in Claude Code's queue until the
            # turn ends, while the turn keeps writing the old transcript.
            self.note("wait", "waiting for the turn to end before /clear")
            return
        if not self._type("/clear", f"/clear ({self.reason})"):
            return
        self.last_clear = now
        self._enter(CLEARED, now)
        if self.forced_clear:  # people see the session lose its thread: say why
            self.notify("forced-clear", fmt(c.forced_clear_msg, label=c.label, reason=self.reason))

    def _cleared(self, now: float, state: str) -> None:
        # Latched: whatever the old transcript still says, nothing fires until
        # the /clear shows up as a new transcript or is given up as lost.
        if now - self.phase_since >= self.cfg.clear_lost_sec:
            self.notify("clear-lost", f"{self.cfg.label}: /clear typed {self.cfg.clear_lost_sec}s ago "
                        "never produced a new transcript; watching again")
            self._enter(ARMED, now)

    def _resuming(self, now: float, state: str) -> None:
        if now - self.phase_since >= RESUME_MAX:
            self.log(f"gave up typing the resume prompt after {RESUME_MAX}s")
            self._enter(ARMED, now)
            return
        if state != IDLE:
            return
        text = fmt(self.cfg.resume_text(), label=self.cfg.label, reason=self.reason)
        if not text or self._type(text, "resume prompt"):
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
            elif self._type(RELOAD, f"{RELOAD} (watchd DEAD)"):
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

    # typing

    def _type(self, text: str, what: str, escalate: bool = True) -> bool:
        self._attempted = True
        pane, why = find_pane(self.cfg, self.tmux)
        if pane is None:
            return self._blocked(what, why, escalate)
        raw = self.tmux.capture(pane)
        if raw is None:
            return self._blocked(what, f"cannot read pane {pane}", escalate)
        view = PaneView.parse(raw)
        block = view.blocker()
        if block:  # someone at the keyboard can see it: no escalation for typing
            return self._blocked(what, f"pane {pane}: {block}", escalate and not view.typed)
        self.note("block", None)
        if self.alerted:
            self.alerted = False
            self.notify("recovered", f"{self.cfg.label}: pane {pane} usable again")
        self.blocked_since = None
        return self._send(pane, text, what)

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

    def _send(self, pane: str, text: str, what: str) -> bool:
        """Type, see it in the input box, then Enter, then see the box let go.
        Text and Enter never go in one send-keys: that leaves the line
        unsubmitted. A newline would submit early, so newlines become spaces."""
        text = " ".join(text.split())
        needle = _squash(text)[:40]
        for _ in range(SEND_TRIES):
            if not self.tmux.type(pane, text):
                self.log(f"{what}: tmux send-keys failed on {pane}")
                return False
            view = self._settle(pane, lambda v: needle in _squash(v.typed))
            if needle in _squash(view.typed):
                break
            if view.typed:
                self.log(f"{what}: the input box holds something else, not submitting")
                return False
            self.log(f"{what}: the keys never showed in the input box, typing again")
        else:
            return False
        for _ in range(SEND_TRIES):
            self.tmux.key(pane, "Enter")
            view = self._settle(pane, lambda v: needle not in _squash(v.typed))
            if needle not in _squash(view.typed):
                self.log(f"{what}: typed into {pane}")
                return True
        self.log(f"{what}: still in the input box after Enter, taking it back out")
        self.tmux.key(pane, "C-u")  # or the next look reads it as someone typing
        return False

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
        files = list(cfg.project_dir.glob("*.jsonl"))
    except OSError:
        files = []
    path = _newest(files)
    if path is None:
        lines.append(f"transcript: none in {cfg.project_dir}")
    else:
        mtime = path.stat().st_mtime
        s = Session(path, mtime)
        for rec in s.read():
            s.feed(rec, mtime, None)
        lines.append(f"transcript: {path} ({int(now - mtime)}s since last write)")
        lines.append(f"turn: {s.current(now)}, {s.turns} ended; context {s.ctx} of "
                     f"{cfg.ctx_limit(s.model)} allowed ({s.model or 'model unknown'})")
    pane, why = find_pane(cfg, tmux)
    if pane is None:
        lines.append(f"pane: {why}")
    else:
        raw = tmux.capture(pane)
        block = "cannot read it" if raw is None else PaneView.parse(raw).blocker()
        lines.append(f"pane: {pane}, " + (block or "ready (input box empty, not busy, no dialog)"))
    if watchd is not None:
        try:
            verdict = watchd.check()
            lines.append(f"watchd: {verdict.line if verdict else watchd.missing()}")
        except CheckFailed as e:
            lines.append(f"watchd: {e}")
    return lines


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv not in ([], ["run"], ["status"]):
        print("usage: claude_watchdog.py [run | status]", file=sys.stderr)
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
