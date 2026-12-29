"""claude-watchdog against a fake clock, a temporary transcript directory and a
fake tmux. Record shapes are the ones Claude Code writes to its transcripts;
screens are the ones it renders in a pane."""

import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

import claude_watchdog as wd

# --- transcript records ------------------------------------------------------


def rec(**kw) -> str:
    return json.dumps(kw) + "\n"


def prompt(text="hello", meta=False):
    return rec(type="user", isMeta=meta, message={"role": "user", "content": text})


def reply(stop="end_turn", ctx=None, text="ok", model="claude-test", **extra):
    msg = {"model": model, "stop_reason": stop, "content": [{"type": "text", "text": text}]}
    if ctx is not None:
        msg["usage"] = {"input_tokens": 0, "cache_read_input_tokens": ctx,
                        "cache_creation_input_tokens": 0}
    return rec(type="assistant", requestedModel=model, message=msg, **extra)


def api_error(text="API Error: overloaded"):
    """What Claude Code writes in place of a reply when the API gave an error."""
    return reply("stop_sequence", text=text, model="<synthetic>", isApiErrorMessage=True)


def tool_use(ctx=None):
    msg = {"model": "claude-test", "stop_reason": "tool_use",
           "content": [{"type": "tool_use", "id": "t1", "name": "Bash", "input": {}}]}
    if ctx is not None:
        msg["usage"] = {"cache_read_input_tokens": ctx}
    return rec(type="assistant", message=msg)


def tool_result():
    return rec(type="user", message={"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t1", "content": "done"}]})


def call(command, id="t1", name="Bash"):
    return rec(type="assistant", message={"model": "claude-test", "stop_reason": "tool_use", "content": [
        {"type": "tool_use", "id": id, "name": name, "input": {"command": command, "description": "d"}}]})


def blocked(id="t1"):
    """What auto mode's no leaves in the transcript, in Claude Code 2.1.358."""
    return rec(type="user", permissionDecision={"decision": "reject", "source": "config", "reasonType": "classifier",
                                                "reasonCode": "classifier:auto-mode"},
               message={"role": "user", "content": [{"type": "tool_result", "is_error": True, "tool_use_id": id,
                                                     "content": "Permission for this action was denied by the "
                                                                "Claude Code auto mode classifier."}]})


def stop_hooks():
    return rec(type="system", subtype="stop_hook_summary", hookCount=1, preventedContinuation=False)


def turn_end(**pending):
    return rec(type="system", subtype="turn_duration", durationMs=1200, **pending)


def dequeue():
    return rec(type="queue-operation", operation="dequeue")


def enqueue(content="later"):
    return rec(type="queue-operation", operation="enqueue", content=content)


def local_command(name="/model"):
    return (prompt("<local-command-caveat>Caveat: ...</local-command-caveat>", meta=True)
            + prompt(f"<command-name>{name}</command-name>")
            + rec(type="system", subtype="local_command",
                  content="<local-command-stdout></local-command-stdout>"))


def bookkeeping():
    return rec(type="cost-state", totalCostUSD=1.5) + rec(type="ai-title", aiTitle="t")


def turn(ctx=None, text="ok"):
    return prompt() + reply("end_turn", ctx, text) + stop_hooks() + turn_end()


def feed(lines: str, refusal=wd.re.compile(wd.REFUSAL_TEXT, re.I), now=0.0):
    s = wd.Session(Path("/nonexistent"), now)
    for line in lines.splitlines():
        s.feed(json.loads(line), now, refusal)
    return s, s.refused


# --- the transcript says where the turn is -----------------------------------


def test_gap_after_a_tool_result_is_a_turn_in_flight():
    # The old check, "a tool_use without a tool_result", read this as idle and
    # cleared mid-turn: the model was about to answer the tool_result.
    s, _ = feed(prompt() + tool_use() + tool_result())
    assert s.current(0) == wd.BUSY
    s, _ = feed(prompt() + tool_use())
    assert s.current(0) == wd.BUSY


def test_end_turn_is_ending_until_turn_duration_or_settle():
    s, _ = feed(prompt() + reply("end_turn"))
    assert s.current(0) == wd.ENDING
    assert s.current(wd.SETTLE_SEC - 1) == wd.ENDING
    assert s.current(wd.SETTLE_SEC) == wd.IDLE and s.turns == 1
    s, _ = feed(turn())
    assert s.current(0) == wd.IDLE and s.turns == 1


def test_dequeued_input_keeps_it_busy_across_the_old_turns_end():
    # Claude Code writes: end_turn, dequeue, stop_hook_summary, turn_duration,
    # then the dequeued input. The gap is not idle.
    s, _ = feed(prompt() + reply("end_turn") + dequeue() + stop_hooks() + turn_end())
    assert s.current(100) == wd.BUSY and s.turns == 1
    s, _ = feed(turn() + enqueue() + dequeue() + prompt("queued one"))
    assert s.current(100) == wd.BUSY


def test_a_note_recorded_after_the_turn_starts_none():
    # A subagent that handed its report back ends: Claude Code takes the notice off
    # the queue and only writes it down. A row that starts a turn has a turnOrigin.
    def notice(**kw):
        return rec(type="user", rowSource="recorded", origin={"kind": "task-notification"},
                   message={"role": "user", "content": "<task-notification>"}, **kw)
    s, _ = feed(prompt() + reply("end_turn") + dequeue() + turn_end() + notice())
    assert s.current(0) == wd.IDLE and s.turns == 1
    s, _ = feed(turn() + dequeue() + notice(turnOrigin="task_notification"))
    assert s.current(100) == wd.BUSY
    s, _ = feed(prompt() + tool_use() + notice())  # in a turn it ends nothing
    assert s.current(100) == wd.BUSY


def test_local_command_is_idle_and_no_turn():
    s, _ = feed(dequeue() + local_command("/clear"))
    assert s.current(0) == wd.IDLE and s.turns == 0


def test_interrupt_and_api_error_end_the_turn():
    s, _ = feed(prompt() + tool_use() + prompt("[Request interrupted by user]"))
    assert s.current(0) == wd.IDLE and s.turns == 1
    s, _ = feed(prompt() + api_error())
    assert s.current(0) == wd.IDLE


def test_bookkeeping_and_sidechain_records_change_nothing():
    s, _ = feed(turn() + bookkeeping() + rec(type="user", isSidechain=True, message={"content": "x"}))
    assert s.current(0) == wd.IDLE


def test_the_last_call_if_auto_mode_blocked_it():
    s, _ = feed(prompt() + call("rm a") + blocked() + reply() + turn_end())
    assert s.blocked == "rm a"
    s, _ = feed(prompt() + call("rm a") + call("rm b", "t2") + blocked("t1"))  # two in one reply
    assert s.blocked is None
    s, _ = feed(prompt() + call("rm a") + call("rm b", "t2") + blocked("t1") + blocked("t2"))
    assert s.blocked == "rm b"
    s, _ = feed(prompt() + call("rm a") + blocked() + call("ls", "t2") + tool_result())  # it went on without it
    assert s.blocked is None
    s, _ = feed(prompt() + call("rm a") + tool_result())  # an error of its own, or none
    assert s.blocked is None


def test_context_is_the_last_main_reply():
    s, _ = feed(reply("tool_use", ctx=120_000)
                + rec(type="assistant", isSidechain=True, message={
                    "model": "m", "stop_reason": "end_turn", "content": [],
                    "usage": {"cache_read_input_tokens": 900_000}})
                + api_error())
    assert s.ctx == 120_000 and s.model == "claude-test"


def test_a_line_still_being_written_waits_for_its_end(tmp_path):
    path = tmp_path / "t.jsonl"
    line = turn().splitlines(keepends=True)[1]
    path.write_text(line[:20])
    s = wd.Session(path, 0)
    assert s.read() == []
    with path.open("a") as f:
        f.write(line[20:])
    assert [r["type"] for r in s.read()] == ["assistant"]


def test_refusal_shapes():
    _, refused = feed(prompt() + reply("refusal", text=""))
    assert refused == ("refusal", "stop_reason=refusal")
    _, refused = feed(rec(type="system", subtype="model_refusal_fallback", content="flagged"))
    assert refused == ("refusal", "system/model_refusal_fallback")
    _, refused = feed(api_error("API Error: safeguards flagged this message " + "x" * 500))
    assert refused[0] == "aup"
    _, refused = feed(api_error("Usage Policy"), refusal=None)
    assert refused is None
    # What the model says is an answer, however short and whatever its words.
    _, refused = feed(reply(text="The document is called Usage Policy, it is on their site."))
    assert refused is None


def test_a_refusal_stands_until_another_turn_starts():
    refused = prompt() + reply("refusal", text="")
    s, _ = feed(refused + turn_end())
    assert s.refused and (s.turns, s.good) == (1, 0)
    # The same turn going on with a fallback model is still a refused one.
    s, _ = feed(refused + tool_use() + tool_result() + reply("end_turn") + turn_end())
    assert s.refused and s.good == 0
    s, _ = feed(refused + turn())
    assert s.refused is None and (s.turns, s.good) == (2, 1)
    s, _ = feed(prompt() + api_error())  # ended, but by no reply
    assert (s.turns, s.good) == (1, 0)


# --- what the pane renders ----------------------------------------------------

RULE = "─" * 60
DONE = "✻ Worked for 3s · done 2:29 AM"


def screen(above=("● Done.", "", DONE), typed="", body=(), footer=(
        "  ⏵⏵ auto mode on (shift+tab to cycle)",)):
    return "\n".join([*above, "", RULE, "❯\xa0" + typed, *body, RULE, *footer])


IDLE_STATUSLINE = screen(footer=(
    "  📁 ~/project  🌿 main ✓  model · high",
    "  ⏵⏵ accept edits on (shift+tab to cycle) · ↓ to manage", "", "  ● main",
    "  ◯ general-purpose  Some task … 3m 0s · ↓ 141.7k tokens"))
BUSY = screen(above=("● Running 1 shell command…", "", "✽ Warping… (12s · ↓ 1.2k tokens)"),
              footer=("  ⏵⏵ auto mode on (shift+tab to cycle) · esc to interrupt",))
# A narrow pane truncates the footer; the spinner above the box still shows.
BUSY_TRUNCATED = screen(above=("· Crafting… (running PreToolUse hook · 2m 5s · ↓ 5.6k tokens)",),
                        footer=("  ⏵⏵ auto mode on · 2 background tasks · esc to int…",))
TYPING = screen(typed="half a sente")
TYPING_TWO_LINES = screen(typed="first line", body=("  second line",))
SLASH_MENU = screen(above=("  ❯ /model      Switch model", "    /effort     Set effort"), typed="/model")
PICKER = "\n".join([
    "▔" * 60, "  Select model", "    1.  Default (recommended)", "  ❯ 2.  Other model ✔",
    "", "  s to use this session only · Enter to save · Esc to cancel"])
TRUST = "\n".join([
    RULE, " Accessing workspace:", "", " ❯ No, exit", "   Yes, I trust this folder", "",
    " Enter to confirm · Esc to cancel"])
PERMISSION = "\n".join([  # the modal's invariant is the numbered "1. Yes"
    " Bash command", "   rm -rf build", " Do you want to proceed?", " ❯ 1. Yes",
    "   2. Yes, and don't ask again", "   3. No", "", " Esc to cancel · Tab to amend"])
AGENT_VIEW = "\n".join([
    "✶ Concocting… (5m 23s · ↓ 167.1k tokens)", "",
    "─" * 30 + " Build the thing ─", "❯ Message @general-purpose…", RULE,
    "  ↑/↓ to select", "", "  ◯ main", "❯ ● general-purpose  Build the thing … 5m 23s"])
QUIET_REPLY = screen(above=("● Two options:", "  1. Yes, keep it", "  Waiting… (see above)", "", DONE))


@pytest.mark.parametrize("text, box, busy, dialog, typed", [
    (screen(), True, False, False, ""),
    (IDLE_STATUSLINE, True, False, False, ""),
    (BUSY, True, True, False, ""),
    (BUSY_TRUNCATED, True, True, False, ""),
    (TYPING, True, False, False, "half a sente"),
    (TYPING_TWO_LINES, True, False, False, "first line second line"),
    (SLASH_MENU, True, False, False, "/model"),
    (PICKER, False, False, True, ""),
    (TRUST, False, False, True, ""),
    (PERMISSION, False, False, True, ""),
    (AGENT_VIEW, False, False, True, ""),
    (QUIET_REPLY, True, False, False, ""),
    ("", False, False, False, ""),
])
def test_pane_view(text, box, busy, dialog, typed):
    v = wd.PaneView.parse(text)
    assert (v.box, v.busy, v.dialog, v.typed) == (box, busy, dialog, typed)
    assert (v.blocker() is None) == (text in (screen(), IDLE_STATUSLINE, QUIET_REPLY))


# --- the fake tmux and the rig -----------------------------------------------


class FakePane:
    def __init__(self, id="%1", window="main", cmd="claude", path="/work/session", index="0", pid="100", role=""):
        self.row = dict(id=id, window=window, index=index, cmd=cmd, path=path, pid=pid, role=role,
                        server="1", dead="0", status="", signal="", start="")
        self.typed = ""
        self.busy = False
        self.screen = None      # a fixed screen instead of the rendered one
        self.card = ()          # the lines of a card over the box: hidden by a turn, gone with a prompt
        self.swallow = 0        # how many type() calls get lost


class FakeTmux:
    def __init__(self, *panes, on_submit=None):
        self.list = list(panes)
        self.submitted = []
        self.on_submit = on_submit
        self.procs = []
        self.env = None         # the environment of the session's process, None if it cannot be read
        self.keys = []          # every type() and key(), in order
        self.on_dialog_key = None  # (pane, key) for keys sent while a fixed screen shows
        self.on_shell = lambda text: None  # a line entered in a pane that runs a shell
        self.up = True          # whether the server runs
        self.answers = True     # and answers

    def _p(self, pane):
        return next(p for p in self.list if p.row["id"] == pane)

    def panes(self):
        return [dict(p.row) for p in self.list] if self.up and self.answers else None

    def capture(self, pane):
        p = self._p(pane)
        if p.screen is not None:
            return p.screen
        return (BUSY.replace("❯\xa0", "❯\xa0" + p.typed) if p.busy
                else screen(above=("● Done.", "", DONE, "", *p.card), typed=p.typed))

    def type(self, pane, text):
        p = self._p(pane)
        self.keys.append(("type", text))
        if p.screen is not None:  # a dialog, or a screen without the box: not the box's text
            if self.on_dialog_key:
                self.on_dialog_key(p, text)
            return True
        if p.swallow:
            p.swallow -= 1
        else:
            p.typed += text
        return True

    def key(self, pane, key):
        p = self._p(pane)
        self.keys.append(("key", key))
        if p.screen is not None:
            if self.on_dialog_key:
                self.on_dialog_key(p, key)
            return True
        if key == "C-u":  # one row of the box, measured on 2.1.357
            p.typed = p.typed[:(len(p.typed) - 1) // 71 * 71] if p.typed else ""
        elif key == "Enter" and p.typed:
            text, p.typed = p.typed, ""
            if p.row["cmd"] == "bash":
                self.on_shell(text)
                return True
            self.submitted.append(text)
            if text != wd.RELOAD:  # measured on 2.1.358: a local command leaves the card there
                p.card = ()
            if self.on_submit:
                self.on_submit(text)
        return True

    def processes(self):
        return self.procs

    def environ(self, pid, name):
        return None if self.env is None else self.env.get(name, "")

    def keep_if_killed(self, pane):
        self._p(pane).kept = True
        return True

    def respawn(self, pane, cwd):
        row = self._p(pane).row
        if row["dead"] != "1":
            return False
        row.update(dead="0", status="", signal="", cmd="bash")
        return True


class Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def time(self):
        return self.now

    def sleep(self, sec):
        self.now += sec


class Rig:
    """One session in a temporary transcript dir, one pane, a fake clock.
    By default the session answers every prompt with one quick turn, and a
    /clear starts a new transcript, as Claude Code does."""

    def __init__(self, tmp_path, history="", watchd=None, **cfg):
        self.dir = tmp_path / "transcripts"
        self.dir.mkdir()
        self.file = self.dir / "s0.jsonl"
        self.file.write_text(history)
        self.n = 0
        self.clock = Clock()
        self.pane = FakePane()
        self.tmux = FakeTmux(self.pane, on_submit=self._submitted)
        self.notes, self.logs, self.extras = [], [], []
        self.on_prompt = lambda text: self.write(turn())
        self.on_reload = lambda: None
        cfg.setdefault("state_dir", tmp_path / "wstate")
        self.cfg = wd.Config(session_dir=Path("/work/session"), project_dir=self.dir, **cfg)
        self.watchd = watchd
        self.restart()
        self.start = self.clock.now

    def restart(self):
        """A new watchdog process: what is not on disk is forgotten, a lock is let go."""
        if getattr(self, "wd", None) and self.wd._lock is not None:
            os.close(self.wd._lock)
        self.wd = wd.Watchdog(self.cfg, clock=self.clock, tmux=self.tmux, out=self.logs.append,
                              notify=self._noted, watchd=self.watchd)

    def _noted(self, event, text, extra=None):
        self.notes.append((event, text))
        self.extras.append(extra)

    def write(self, *lines):
        with self.file.open("a") as f:
            f.write("".join(lines))

    def new_transcript(self):
        self.n += 1
        self.file = self.dir / f"s{self.n}.jsonl"
        self.file.write_text("")

    def _submitted(self, text):
        if text == "/clear":
            self.new_transcript()
            self.write(dequeue(), local_command("/clear"))
        elif text == wd.RELOAD:  # a local command: no turn, the plugins load again
            self.write(local_command(wd.RELOAD))
            self.on_reload()
        else:
            self.on_prompt(text)

    def run(self, seconds, steps=()):
        steps = sorted(((self.clock.now + t, f) for t, f in steps), key=lambda s: s[0])
        end = self.clock.now + seconds
        while self.clock.now < end:
            while steps and steps[0][0] <= self.clock.now:
                steps.pop(0)[1]()
            self.wd.tick()
            self.clock.sleep(self.cfg.poll_sec)

    @property
    def sent(self):
        return self.tmux.submitted

    def clears(self):
        return [t for t in self.sent if t == "/clear"]

    def elapsed(self):
        return self.clock.now - self.start


OVER = 350_000


def is_warning(text):
    return text.startswith("WATCHDOG NOTICE")


# --- triggers and the turn-end wait -------------------------------------------


def test_context_clear_waits_for_the_warning_turn_to_end(tmp_path):
    r = Rig(tmp_path)

    def warning_turn(text):  # the session takes its time writing things down
        if is_warning(text):
            r.write(prompt(text), tool_use())
        else:
            r.write(turn())
    r.on_prompt = warning_turn
    r.run(30, [(1, lambda: r.write(turn(ctx=OVER)))])
    assert len(r.sent) == 1 and is_warning(r.sent[0])
    # Tool results, more tools, and minutes past any fixed grace: still no /clear.
    r.run(300, [(20, lambda: r.write(tool_result())), (40, lambda: r.write(tool_use())),
                (250, lambda: r.write(tool_result()))])
    assert r.clears() == []
    r.run(20, [(1, lambda: r.write(reply("end_turn"), stop_hooks(), turn_end()))])
    assert r.clears() == ["/clear"]
    # /clear only after the warning's turn ended, then the resume prompt in
    # the new transcript.
    assert r.sent[2].startswith("Resumed by the watchdog (context 350000")
    assert r.file.name == "s1.jsonl" and r.wd.phase == wd.ARMED
    assert r.notes == []  # routine clears are not announced


def test_over_budget_mid_turn_waits_for_the_turn_to_end(tmp_path):
    r = Rig(tmp_path)
    r.run(60, [(1, lambda: r.write(prompt(), tool_use(ctx=OVER), tool_result(), tool_use()))])
    assert r.sent == []
    r.run(30, [(1, lambda: r.write(tool_result(), reply("end_turn"), turn_end()))])
    assert len(r.sent) >= 1 and is_warning(r.sent[0])


@pytest.mark.parametrize("manual", [False, True])
def test_a_turn_after_the_notes_gets_another_warning(tmp_path, manual):
    r = Rig(tmp_path, history=turn(ctx=1000 if manual else OVER))
    queued = [prompt("a message that came meanwhile")]
    r.on_prompt = lambda text: r.write(turn(), *([queued.pop()] if queued else []))
    if manual:
        r.wd._sigusr1(None, None)
    r.run(600)  # the message's turn is long
    assert len(r.sent) == 1 and is_warning(r.sent[0])
    r.run(60, [(1, lambda: r.write(reply("end_turn", ctx=1000 if manual else OVER), turn_end()))])
    assert is_warning(r.sent[1]) and r.sent[2] == "/clear" and r.sent[3].startswith("Resumed")


def test_warning_that_starts_no_turn_clears_after_flush_max(tmp_path):
    r = Rig(tmp_path, flush_max=100)
    r.on_prompt = lambda text: None
    r.run(60, [(1, lambda: r.write(turn(ctx=OVER)))])
    assert len(r.sent) == 1 and r.clears() == []
    r.run(100)
    assert r.clears() == ["/clear"]


def test_percent_budget_uses_the_window():
    c = wd.Config(session_dir=None, project_dir=Path("/x"), max_ctx_pct=40)
    assert c.ctx_limit("claude-test") == 80_000
    assert c.ctx_limit("claude-test[1m]") == 400_000
    c.ctx_window = 1_000_000
    assert c.ctx_limit("claude-test") == 400_000


def test_refusal_clears_without_warning_and_announces(tmp_path):
    r = Rig(tmp_path)
    r.run(20, [(1, lambda: r.write(prompt(), reply("refusal", text=""),
                                   rec(type="system", subtype="model_refusal_fallback")))])
    assert r.sent[0] == "/clear"
    assert [e for e, _ in r.notes] == ["forced-clear"]
    assert "stop_reason=refusal" in r.notes[0][1]


def test_refusal_text_warns_then_clears_and_announces(tmp_path):
    r = Rig(tmp_path)
    r.run(40, [(1, lambda: r.write(prompt(), api_error("API Error: unable to respond to this request"),
                                   turn_end()))])
    assert is_warning(r.sent[0]) and r.sent[1] == "/clear"
    assert [e for e, _ in r.notes] == ["forced-clear"]


def test_a_reply_that_quotes_refusal_wording_does_nothing(tmp_path):
    r = Rig(tmp_path)
    r.run(40, [(1, lambda: r.write(turn(text="The document is called Usage Policy, it is on their site.")))])
    assert r.sent == [] and r.notes == []


def test_a_refusal_that_returns_calls_a_person_instead_of_clearing_again(tmp_path):
    r = Rig(tmp_path)
    refuse = [True]
    r.on_prompt = lambda text: r.write(prompt(text) + reply("refusal", text="") if refuse[0] else turn())
    r.run(3600, [(1, lambda: r.write(prompt(), reply("refusal", text="")))])
    assert r.clears() == ["/clear"] and len(r.sent) == 2  # and the resume prompt, refused too
    assert [e for e, _ in r.notes] == ["forced-clear", "stuck"]
    # A person gets a turn through: the next refusal is a new story.
    refuse[0] = False
    r.run(200, [(1, lambda: r.write(turn())), (100, lambda: r.write(prompt(), reply("refusal", text="")))])
    assert len(r.clears()) == 2 and [e for e, _ in r.notes] == ["forced-clear", "stuck", "forced-clear"]


def test_idle_clear_needs_time_and_turns(tmp_path):
    r = Rig(tmp_path, history=turn(), idle_sec=600)
    r.run(1200)
    assert r.sent == []  # one turn since the clear: nothing to gain
    r.run(700, [(1, lambda: r.write(turn()))])
    assert is_warning(r.sent[0]) and "idle 6" in r.sent[0]
    assert r.clears() == ["/clear"]


@pytest.mark.parametrize("left", ["pendingBackgroundAgentCount", "pendingWorkflowCount"])
def test_a_session_that_waits_for_its_agents_is_not_idle(tmp_path, left):
    waiting = turn() + prompt() + reply() + turn_end(**{left: 1})
    r = Rig(tmp_path, history=waiting, idle_sec=600, nudge_sec=300)
    r.run(7200)
    assert r.sent == []
    r.write(prompt("<task-notification>..."), reply(), turn_end())  # it ended
    r.run(200)
    assert r.sent == []
    r.run(150)
    assert len(r.sent) == 1 and r.sent[0].startswith("WATCHDOG NUDGE")


def test_the_context_limit_does_not_wait_for_agents(tmp_path):
    # They live through a /clear, and report to the session that follows it.
    r = Rig(tmp_path, history=prompt() + reply(ctx=OVER) + turn_end(pendingBackgroundAgentCount=2))
    r.run(20)
    assert r.clears() == ["/clear"]


def test_idle_disabled(tmp_path):
    r = Rig(tmp_path, history=turn() * 5, idle_sec=0)
    r.run(5000)
    assert r.sent == []


def test_sigusr1_clears_below_every_threshold(tmp_path):
    r = Rig(tmp_path, history=turn(ctx=1000))
    r.run(10)
    r.wd._sigusr1(None, None)
    r.run(20)
    assert is_warning(r.sent[0]) and "SIGUSR1" in r.sent[0] and r.clears() == ["/clear"]


def test_nudge_types_a_heartbeat_and_never_clears(tmp_path):
    r = Rig(tmp_path, history=turn(), nudge_sec=300, idle_sec=0)
    r.on_prompt = lambda text: None  # the session ignores it
    r.run(290)
    assert r.sent == []
    r.run(20)
    assert len(r.sent) == 1 and r.sent[0].startswith("WATCHDOG NUDGE: idle for 3")
    r.run(250)
    assert len(r.sent) == 1  # its own cooldown
    r.pane.typed = "someone"
    r.run(400)
    assert len(r.sent) == 1 and r.clears() == []


# --- the latch: one /clear per session ----------------------------------------
# A /clear typed while a turn runs waits in Claude Code's queue until the turn
# ends, and the turn keeps writing the old transcript meanwhile. Read as the
# same session still over budget, the old watchdog typed a second warning and
# /clear a minute after the first, onto the next session's resume.


def test_turn_still_writing_the_old_transcript_does_not_fire_again(tmp_path):
    r = Rig(tmp_path)
    r.on_prompt = lambda text: r.write(turn(ctx=OVER + 5000))

    def clear_queued(text):  # the /clear does not land, for now
        if text == "/clear":
            return
        r.on_prompt(text)
    r.tmux.on_submit = clear_queued
    steps = [(4, lambda: r.write(turn(ctx=OVER)))]
    steps += [(t, lambda: r.write(turn(ctx=OVER + 5000))) for t in range(40, 600, 40)]
    r.run(600, steps)
    assert r.clears() == ["/clear"]
    assert sum(map(is_warning, r.sent)) == 1


def test_new_session_rearms(tmp_path):
    r = Rig(tmp_path, cooldown_sec=60)
    r.run(300, [(4, lambda: r.write(turn(ctx=OVER))),
                (200, lambda: r.write(turn(ctx=OVER + 10_000)))])
    assert len(r.clears()) == 2


def test_clear_never_seen_fires_again_after_clear_lost_sec(tmp_path):
    r = Rig(tmp_path)
    lost = r.cfg.clear_lost_sec
    times = []
    r.tmux.on_submit = lambda text: times.append(r.elapsed()) if text == "/clear" else r.write(turn())
    steps = [(4, lambda: r.write(turn(ctx=OVER)))]
    steps += [(t, lambda: r.write(turn(ctx=OVER + 5000))) for t in range(60, lost + 120, 60)]
    r.run(lost + 120, steps)
    assert len(times) == 2 and times[1] - times[0] >= lost
    assert "clear-lost" in [e for e, _ in r.notes]


def test_the_resume_prompt_is_owed_until_it_goes_in(tmp_path):
    r = Rig(tmp_path, history=turn(ctx=OVER), escalate_sec=300)
    submitted = r.tmux.on_submit

    def draft_left_after_the_clear(text):
        submitted(text)
        if text == "/clear":
            r.pane.typed = "half a sente"
    r.tmux.on_submit = draft_left_after_the_clear
    r.run(3600)
    assert r.sent[-1] == "/clear" and r.wd.phase == wd.RESUMING
    assert [e for e, _ in r.notes] == ["escalate"] and "someone is typing" in r.notes[0][1]
    r.pane.typed = ""
    r.run(10)
    assert r.sent[-1].startswith("Resumed") and [e for e, _ in r.notes] == ["escalate", "recovered"]


@pytest.mark.parametrize("stopped", ["before the new transcript", "after it", "before writing down the /clear"])
def test_a_restart_does_not_forget_the_resume_prompt(tmp_path, stopped):
    r = Rig(tmp_path, history=turn(ctx=OVER))
    land = r.tmux.on_submit
    r.tmux.on_submit = lambda text: None if text == "/clear" else land(text)
    while r.clears() == []:
        if stopped == "before writing down the /clear":
            r.wd._save = lambda: None if r.wd.phase == wd.CLEARED else wd.Watchdog._save(r.wd)
        r.run(2)
    if stopped == "after it":
        r.pane.typed = "x"  # it saw the new session, and could not type yet
        land("/clear")
        r.run(2)
        r.pane.typed = ""
        assert r.wd.phase == wd.RESUMING
        r.restart()
    else:
        r.restart()
        land("/clear")
    r.run(10)
    assert r.clears() == ["/clear"] and r.sent[-1].startswith("Resumed by the watchdog (context 350000")
    r.restart()  # nothing owed any more
    r.run(100)
    assert len(r.sent) == 3 and r.wd.phase == wd.ARMED


def test_a_restart_does_not_clear_a_stuck_session_again(tmp_path):
    r = Rig(tmp_path, history=prompt() + reply("refusal", text=""))
    r.on_prompt = lambda text: r.write(prompt(text) + reply("refusal", text=""))
    r.run(200)
    assert [e for e, _ in r.notes] == ["forced-clear", "stuck"]
    r.restart()
    r.run(200)
    assert r.clears() == ["/clear"] and len(r.notes) == 2


def test_an_unreadable_state_file_is_a_first_start(tmp_path):
    r = Rig(tmp_path, history=turn())
    r.cfg.state_dir.mkdir()
    for text in ("", "{}", "[1]", '{"transcript": "gone.jsonl", "seen": []}'):
        (r.cfg.state_dir / wd.STATE).write_text(text)
        r.restart()
        r.run(4)
        assert r.wd.phase == wd.ARMED and r.wd.session.turns == 1 and r.sent == []


def test_someone_else_clears_first(tmp_path):
    r = Rig(tmp_path)
    r.on_prompt = lambda text: r.write(prompt(text), tool_use())  # warning turn runs on
    r.run(20, [(1, lambda: r.write(turn(ctx=OVER)))])
    assert r.wd.phase == wd.WARNED
    r.run(20, [(1, lambda: (r.new_transcript(), r.write(local_command("/clear"))))])
    assert r.wd.phase == wd.ARMED and r.clears() == [] and len(r.sent) == 1


# --- guards: nothing typed over a person, a dialog or a running turn ------------


def test_nothing_typed_while_someone_types(tmp_path):
    r = Rig(tmp_path)
    r.pane.typed = "half a sente"
    r.run(60, [(1, lambda: r.write(turn(ctx=OVER)))])
    assert r.sent == [] and r.notes == []  # a person at the pane sees it: no escalation
    assert any("someone is typing" in line for line in r.logs)
    r.pane.typed = ""
    r.run(20)
    assert is_warning(r.sent[0])


@pytest.mark.parametrize("shown", [PERMISSION, PICKER, TRUST, AGENT_VIEW, BUSY])
def test_nothing_typed_into_a_dialog_or_a_busy_pane(tmp_path, shown):
    r = Rig(tmp_path)
    r.pane.screen = shown
    r.run(60, [(1, lambda: r.write(turn(ctx=OVER)))])
    assert r.sent == [] and r.pane.typed == ""
    r.pane.screen = None
    r.run(20)
    assert is_warning(r.sent[0])


def test_escalates_once_when_the_pane_is_gone_then_recovers(tmp_path):
    r = Rig(tmp_path, escalate_sec=300)
    pane = r.tmux.list.pop()
    r.run(600, [(1, lambda: r.write(turn(ctx=OVER)))])
    assert [e for e, _ in r.notes] == ["escalate"]
    assert "no tmux pane matches" in r.notes[0][1]
    r.tmux.list.append(pane)
    r.run(20)
    assert [e for e, _ in r.notes] == ["escalate", "recovered"]
    assert is_warning(r.sent[0])


def test_lost_keys_are_typed_again(tmp_path):
    r = Rig(tmp_path)
    r.pane.swallow = 1
    r.run(30, [(1, lambda: r.write(turn(ctx=OVER)))])
    assert is_warning(r.sent[0]) and r.sent[0].count("WATCHDOG NOTICE") == 1


def test_what_somebody_types_meanwhile_is_not_submitted(tmp_path):
    r = Rig(tmp_path, history=turn(ctx=OVER))
    typed = r.tmux.type

    def and_somebody_types(pane, text):  # between the look and the Enter
        r.tmux.type = typed
        return typed(pane, text) and typed(pane, " and also the logs")
    r.run(10)
    assert is_warning(r.sent[0]) and r.clears() == ["/clear"]  # an undisturbed one
    r.write(turn(ctx=OVER))
    r.wd.last_clear = float("-inf")
    r.tmux.type = and_somebody_types
    sent = len(r.sent)
    r.run(60)
    assert len(r.sent) == sent and r.pane.typed.endswith(" and also the logs")  # theirs to sort out
    r.pane.typed = ""
    r.run(20)
    assert is_warning(r.sent[sent]) and r.sent[sent + 1] == "/clear"


def test_a_line_that_enter_does_not_send_is_taken_out_whole(tmp_path):
    r = Rig(tmp_path, history=turn(ctx=OVER), warn_prompt="write your notes " * 20)
    key, enters = r.tmux.key, []

    def deaf(pane, k):
        if k != "Enter":
            return key(pane, k)
        enters.append(k)
        return True
    r.tmux.key = deaf
    r.run(4)
    assert enters and r.pane.typed == ""  # left there, it reads as somebody typing, for ever
    r.tmux.key = key
    r.run(20)
    assert r.sent[0].startswith("write your notes") and r.clears() == ["/clear"]


def test_a_prompt_is_recognised_as_the_input_box_shows_it():
    # Accents come back composed, invisible characters do not come back.
    assert wd._squash("perche\u0301 no\u200b") == wd._squash("perch\u00e9\nno")
    assert wd._squash("/clear") != wd._squash("/clear and")


def test_newlines_are_typed_as_spaces(tmp_path):
    r = Rig(tmp_path, resume_prompt="line one\nline two")
    r.wd._sigusr1(None, None)
    r.run(40, [(1, lambda: r.write(turn()))])
    assert r.sent[-1] == "line one line two"


# --- pane binding ---------------------------------------------------------------


def binding(**cfg):
    return wd.Config(session_dir=Path("/work/session"), project_dir=Path("/x"), **cfg)


def test_pane_binding():
    a = FakePane("%1", window="bot", path="/work/session")
    b = FakePane("%2", window="bot", cmd="bash", index="1", path="/work/session")
    c = FakePane("%3", window="other", path="/elsewhere")
    t = FakeTmux(a, b, c)
    assert wd.find_pane(binding(pane="%1"), t) == ("%1", "")
    assert wd.find_pane(binding(window="bot"), t) == ("%1", "")
    assert wd.find_pane(binding(window="bot", pane_cmd="bash", pane_index="1"), t) == ("%2", "")
    assert wd.find_pane(binding(), t) == ("%1", "")  # by cwd
    t.list.append(FakePane("%4", window="dup", path="/work/session"))
    pane, why = wd.find_pane(binding(), t)
    assert pane is None and "refusing to guess" in why
    assert wd.find_pane(binding(pane="%9"), t)[0] is None


def test_a_pane_id_must_still_run_the_session():
    # After the tmux server started again, %0 is another window's pane.
    t = FakeTmux(FakePane("%0", window="other", path="/elsewhere"), FakePane("%1", cmd="bash"))
    pane, why = wd.find_pane(binding(pane="%0"), t)
    assert pane is None and why == "no tmux pane matches pane %0, command 'claude' in /work/session"
    assert wd.find_pane(binding(pane="%1"), t)[0] is None  # its shell, claude gone
    t.list = [FakePane("%0", cmd="node", path="", pid="10")]  # no path, and claude seen as node
    t.procs = [("10", "1", "-sh"), ("11", "10", "node /usr/local/bin/claude")]
    assert wd.find_pane(binding(pane="%0"), t) == ("%0", "")


def test_pane_binding_by_role_option():
    # A pane user option (tmux set -p @role NAME) survives title changes and
    # break-pane/join-pane, and names the pane whatever its cwd or window.
    t = FakeTmux(FakePane("%1", window="w", role="orch"), FakePane("%2", window="w"),
                 FakePane("%3", window="x", role="other"))
    assert wd.find_pane(binding(role="orch"), t) == ("%1", "")
    assert wd.find_pane(binding(role="nobody"), t)[0] is None
    t.list.append(FakePane("%4", role="orch"))
    pane, why = wd.find_pane(binding(role="orch"), t)
    assert pane is None and "refusing to guess" in why


def test_pane_binding_by_process_tree_where_tmux_shows_node():
    t = FakeTmux(FakePane("%1", cmd="node", path="", pid="10"),
                 FakePane("%2", cmd="sh", path="", pid="20"))
    t.procs = [("10", "1", "-sh"), ("11", "10", "node /usr/local/bin/claude --resume"),
               ("20", "1", "-sh"), ("21", "20", "tail -f claude.log")]
    assert wd.find_pane(binding(), t) == ("%1", "")


# --- the session's process: killed, left by itself, closed -------------------------


class Life:
    """The process a Rig's session runs in, a claude in the pane's shell, and
    what tmux shows of each way it can end."""

    def __init__(self, r, monkeypatch, start="claude --continue || exit"):
        self.r, self.row, self.pid, self.boot = r, r.pane.row, 0, 5
        self.row["start"] = start
        self.started = []      # the @start lines entered in the pane's shell
        monkeypatch.setattr(wd, "_alive", lambda pid: pid == self.pid or (pid == 1 and r.tmux.up))
        r.tmux.on_shell = self._shell
        self.begin()

    def begin(self, row=None):
        self.row = row or self.row
        self.pid += 1000
        self.row["cmd"] = "claude"
        self.r.tmux.procs = [(self.row["pid"], "1", "-bash"), (str(self.pid), self.row["pid"], "claude --continue")]

    def _end(self, **row):
        self.pid += 1  # no process has it
        self.r.tmux.procs = [(self.row["pid"], "1", "-bash")]
        self.row.update(cmd="bash", **row)

    def killed(self, signal="9", status=""):
        """The pane's whole process group, by the system: tmux keeps the pane."""
        assert self.r.pane.kept
        self._end(dead="1", signal=signal, status=status)

    def exits(self):
        self._end()  # /exit: status 0, and `|| exit` leaves the shell there

    def _shell(self, text):
        self.started.append(text)
        self.boots_at = self.r.clock.now + self.boot

    def run(self, seconds):
        """Time passes; a claude started in the pane is up `boot` seconds later."""
        for _ in range(int(seconds / 2)):
            if self.started and getattr(self, "boots_at", None) and self.r.clock.now >= self.boots_at:
                self.boots_at = None
                self.begin()
            self.r.run(2)

    @property
    def events(self):
        return [e for e, _ in self.r.notes]


def test_a_killed_session_is_told_started_again_and_resumed(tmp_path, monkeypatch):
    # Killed in the middle of a turn with everything in its pane: the
    # transcript says busy for ever, and nobody else notices.
    r = Rig(tmp_path, history=turn())
    life = Life(r, monkeypatch)
    life.run(10)
    r.write(prompt(), tool_use())
    life.run(10)
    life.killed()
    life.run(2)
    assert life.events == ["gone"] and life.started == ["claude --continue || exit"]  # at once
    assert r.notes[0][1] == "claude-watchdog: its process ended with signal 9: started again in pane %1"
    life.run(20)
    assert r.sent == ["Resumed by the watchdog (its process ended with signal 9): re-read your notes or "
                      "memory files and carry on from there."]
    life.run(600)
    assert life.events == ["gone", "recovered"] and len(life.started) == 1 and len(r.sent) == 1


def test_a_session_killed_again_at_once_is_not_started_for_ever(tmp_path, monkeypatch):
    r = Rig(tmp_path, history=turn())
    life = Life(r, monkeypatch)
    life.run(10)
    r.on_prompt = lambda text: r.write(prompt(text), tool_use())  # the resume prompt's turn runs on
    life.killed()
    life.run(60)
    assert len(r.sent) == 1 and life.events == ["gone", "recovered"]
    life.killed()
    life.run(3600)
    assert life.events == ["gone", "recovered", "stuck"] and len(life.started) == 1
    assert "ended again, with signal 9, and no turn ended in between" in r.notes[-1][1]
    # Somebody starts it: it still gets its resume prompt, and once a turn
    # ended the next kill is an incident of its own.
    r.on_prompt = lambda text: r.write(turn())
    life.row.update(dead="0")
    life.begin()
    life.run(60)
    assert len(r.sent) == 2 and life.events[3:] == ["recovered"]
    life.killed(signal="", status="137")  # the claude alone: its shell passed the status on
    life.run(60)
    assert life.events[4:] == ["gone", "recovered"] and len(life.started) == 2 and len(r.sent) == 3


def test_a_turn_that_ended_just_before_the_kill_counts(tmp_path, monkeypatch):
    r = Rig(tmp_path, history=turn())
    life = Life(r, monkeypatch)
    life.run(10)
    r.on_prompt = lambda text: r.write(prompt(text), tool_use())
    life.killed()
    life.run(20)
    r.write(reply(), turn_end())  # both between two looks
    life.killed()
    life.run(20)
    assert life.events == ["gone", "recovered", "gone", "recovered"] and len(life.started) == 2


def test_a_start_that_brings_nothing_back_calls_a_person(tmp_path, monkeypatch):
    r = Rig(tmp_path, history=turn(), escalate_sec=300)
    life = Life(r, monkeypatch)
    life.run(10)
    life.boot = 10**9
    life.killed()
    life.run(290)
    assert life.events == ["gone"]
    life.run(3600)
    assert life.events == ["gone", "stuck"] and "not back 300s after" in r.notes[1][1]
    assert len(life.started) == 1


def test_a_killed_session_without_a_start_command_is_told_and_resumed_when_it_is_back(tmp_path, monkeypatch):
    r = Rig(tmp_path, history=turn(), escalate_sec=300)
    life = Life(r, monkeypatch, start="")
    life.run(10)
    life.killed()
    life.run(900)
    assert life.events == ["gone", "stuck"] and "no @start command" in r.notes[0][1] and life.started == []
    pane = FakePane("%7", pid="700")  # by hand, in another pane; the dead one is still there
    r.tmux.list.append(pane)
    life.begin(pane.row)
    life.run(20)
    assert [t[:7] for t in r.sent] == ["Resumed"] and life.events[2:] == ["recovered"]


@pytest.mark.parametrize("how", ["exit", "pane closed"])
def test_a_session_somebody_ended_is_left_alone(tmp_path, monkeypatch, how):
    r = Rig(tmp_path, history=turn() * 3, idle_sec=3600)
    life = Life(r, monkeypatch)
    life.run(3000)
    life.exits()
    if how == "pane closed":
        r.tmux.list = [FakePane("%2", window="other", cmd="bash", path="/elsewhere")]
    life.run(7200)
    assert life.events == ["left"] and life.started == [] and r.sent == []
    assert ("its pane is a shell now" if how == "exit" else "its pane was closed") in r.notes[0][1]
    # The shell's own end, later, is not the session's.
    life.row.update(dead="1", status="1")
    life.run(60)
    assert life.events == ["left"] and life.started == []
    # Started again by hand: the watch goes on, without a word into it, and
    # without counting the time it was away as idle.
    r.tmux.list = [r.pane]
    life.row.update(dead="0", status="")
    life.begin()
    life.run(3000)
    assert r.wd.phase == wd.ARMED and r.sent == [] and life.events == ["left"]


def test_a_shell_about_to_pass_the_kill_on_is_not_somebody_leaving(tmp_path, monkeypatch):
    r = Rig(tmp_path, history=turn())
    life = Life(r, monkeypatch)
    life.run(10)
    life.exits()  # claude was killed, and its shell has not ended yet
    life.run(2)
    assert r.wd.phase == wd.AWAY and r.notes == []
    life.killed(signal="", status="137")
    life.run(20)
    assert life.events == ["gone", "recovered"] and len(life.started) == 1


def test_a_session_gone_with_its_tmux_server_is_resumed_when_the_pane_is_rebuilt(tmp_path, monkeypatch):
    r = Rig(tmp_path, history=turn() + prompt() + tool_use())
    life = Life(r, monkeypatch)
    life.run(10)
    life.exits()
    r.tmux.up = False
    life.run(20)
    assert life.events == ["gone"] and "ended with its tmux server: waiting for the pane" in r.notes[0][1]
    # The new server numbers its panes from the start: %1 is somebody else's.
    r.tmux.up, r.tmux.list = True, [FakePane("%1", window="other", path="/elsewhere"), FakePane("%2")]
    for pane in r.tmux.list:
        pane.row["server"] = "2"
    r.pane = r.tmux.list[1]
    life.begin(r.pane.row)
    life.run(20)
    assert life.events == ["gone", "recovered"] and life.started == [] and len(r.sent) == 1


def test_a_session_killed_while_the_watchdog_was_down_is_resumed(tmp_path, monkeypatch):
    r = Rig(tmp_path, history=turn() + prompt() + tool_use())
    life = Life(r, monkeypatch)
    life.run(10)
    r.restart()
    life.run(20)
    assert r.sent == []  # a restart with the session alive changes nothing
    assert any(f"the session is still process {life.pid} in pane %1" in line for line in r.logs)
    # A reboot: the session is up again under another number, and its old one
    # is some other program's.
    old = life.pid
    life.begin()
    r.pane.row["server"] = "2"
    monkeypatch.setattr(wd, "_alive", lambda pid: pid in (1, old, life.pid))
    r.tmux.procs.append((str(old), "1", "/usr/sbin/something"))
    r.restart()
    life.run(20)
    assert len(r.sent) == 1 and r.sent[0].startswith("Resumed") and "recovered" in life.events


def test_a_suspended_session_is_not_gone(tmp_path, monkeypatch):
    r = Rig(tmp_path, history=turn())
    life = Life(r, monkeypatch)
    life.run(10)
    life.row["cmd"] = "bash"  # Ctrl-Z: its shell is in front, the process lives
    life.run(600)
    r.tmux.answers = False    # nor is one whose tmux does not answer
    life.run(600)
    assert r.notes == [] and r.wd.phase == wd.ARMED
    life.exits()              # and no answer says nothing of how it ended
    life.run(600)
    assert r.notes == []
    r.tmux.answers = True
    life.run(10)
    assert life.events == ["left"]


def test_unstop_while_the_session_is_gone_says_so(tmp_path, monkeypatch):
    r = serving(tmp_path, history=turn())
    life = Life(r, monkeypatch)
    life.run(10)
    life.exits()
    life.run(2)
    assert ask(r, UNSTOP)["why"] == "the session's process is gone"


# The same facts from a real tmux, on a server of its own: always `-S`, never
# the one this runs in.
@pytest.fixture
def real_tmux(tmp_path):
    if not shutil.which("tmux"):
        pytest.skip("needs tmux")

    def run(argv, **kw):
        assert argv[0] in ("tmux", "ps")
        own = ["tmux", "-S", str(tmp_path / "sock"), "-f", "/dev/null"] if argv[0] == "tmux" else ["ps"]
        return subprocess.run([*own, *argv[1:]], **kw)
    t = wd.Tmux(run=run)
    claude = tmp_path / "claude"  # a process named claude that ends with status 0 on SIGTERM
    claude.write_text("#!/bin/sh\ntrap 'exit 0' TERM\nwhile :; do sleep 0.1; done\n")
    claude.chmod(0o755)
    if t._out("new-session", "-d", "-s", "t", "-c", str(tmp_path), "env PS1=ready sh") is None:
        pytest.skip("tmux does not start here")
    yield t
    t._out("kill-server")


def test_what_tmux_says_of_each_ending(tmp_path, real_tmux):
    t = real_tmux
    start = f"PATH={tmp_path}:$PATH; claude --continue || exit"

    def wait(done):
        for _ in range(100):
            rows = t.panes()
            if rows and done(rows[0]):
                return rows[0]
            time.sleep(0.1)
        raise AssertionError(t.panes())

    def agent(row):
        return wd._find_process("claude", row["pid"], t.processes())
    [row] = t.panes()
    pane = row["id"]
    assert (row["dead"], row["start"]) == ("0", "") and row["server"].isdigit()
    t._out("set-option", "-p", "-t", pane, "@start", start)
    assert t.keep_if_killed(pane) and not t.respawn(pane, tmp_path)  # refused on a live pane
    t._out("set-option", "-g", "default-shell", "/bin/sh")

    def begin():
        assert t.type(pane, row["start"]) and t.key(pane, "Enter")
        return int(agent(wait(agent)))
    row = wait(lambda r: r["start"])
    assert row["start"] == start
    os.kill(begin(), signal.SIGKILL)  # claude alone: `|| exit` passes it on
    dead = wait(lambda r: r["dead"] == "1")
    assert (dead["status"], dead["signal"], dead["id"], dead["start"]) == ("137", "", pane, start)
    assert t.respawn(pane, tmp_path) and wait(lambda r: r["dead"] == "0")["start"] == start
    begin()
    os.kill(int(t.panes()[0]["pid"]), signal.SIGKILL)  # the shell too, as with the whole pane
    dead = wait(lambda r: r["dead"] == "1")
    assert (dead["status"], dead["signal"]) == ("", "9")
    assert t.respawn(pane, None)
    os.kill(begin(), signal.SIGTERM)  # it ends by itself, status 0: the shell stays
    time.sleep(1)
    assert t.panes()[0]["dead"] == "0"


# --- configuration and notification -----------------------------------------------


def test_config_from_env(tmp_path):
    c = wd.Config.from_env({"WATCHDOG_SESSION_DIR": "/opt/my.bot"})
    assert c.project_dir == Path.home() / ".claude/projects/-opt-my-bot"
    assert c.ctx_limit("") == 300_000 and c.idle_sec == 3600 and c.nudge_sec == 0
    c = wd.Config.from_env({"WATCHDOG_PROJECT_DIR": str(tmp_path), "WATCHDOG_WINDOW": "w",
                            "WATCHDOG_MAX_CTX": "40%", "WATCHDOG_CTX_WINDOW": "1000000",
                            "WATCHDOG_RESUME_PROMPT": "", "WATCHDOG_REFUSAL_PATTERN": ""})
    assert c.ctx_limit("") == 400_000 and c.resume_text() == "" and c.refusal_re is None
    for bad in ({}, {"WATCHDOG_PROJECT_DIR": "/x"},
                {"WATCHDOG_SESSION_DIR": "/x", "WATCHDOG_MAX_CTX": "lots"},
                {"WATCHDOG_SESSION_DIR": "/x", "WATCHDOG_IDLE_SEC": "1h"}):
        with pytest.raises(wd.ConfigError):
            wd.Config.from_env(bad)


def test_resume_prompt_file_is_read_each_time(tmp_path):
    f = tmp_path / "resume.txt"
    c = wd.Config(session_dir=None, project_dir=tmp_path, resume_prompt_file=f)
    assert c.resume_text() == ""
    f.write_text("read NOTES.md\n")
    assert c.resume_text() == "read NOTES.md"


def test_message_templates():
    assert wd.fmt("{label}: {reason}", label="w", reason="r") == "w: r"
    assert wd.fmt("{label} {oops}", label="w") == "{label} {oops}"


def test_notify_command_gets_the_text_on_stdin(tmp_path):
    out = tmp_path / "got"
    logs = []
    wd.run_notify(f'printf "%s|" "$WATCHDOG_EVENT" > {out}; cat >> {out}', "w", "escalate", "help", logs.append)
    assert out.read_text() == "escalate|help\n" and logs == []
    wd.run_notify("exit 3", "w", "escalate", "help", logs.append)
    assert logs and "exited 3" in logs[0]
    wd.run_notify(None, "w", "escalate", "help", logs.append)


# --- watchd: a dead watchd gets the evidence kept, then /reload-plugins ----------

LEASE = 90.0


class FakeBoard(wd.Watchd):
    """watchd's data folder in a temporary directory, with this session's board
    and state file, and watchd-check standing in as its line for the board,
    written from `verdict` (None: no line, the board is not there)."""

    def __init__(self, tmp_path, verdict="ok", session_dir="/work/session"):
        plugin = tmp_path / "plugin"
        (plugin / "scripts").mkdir(parents=True)
        (plugin / "hooks").mkdir()
        (plugin / "hooks" / "schedule.ts").write_text(
            "export const LATE_MS = 5 * MINUTE\n"
            "export const LEASE_MS = 90_000          // one session per directory ticks the board\n")
        data = tmp_path / "data"
        super().__init__(plugin / "scripts" / "watchd-check", data, Path(session_dir), run=self._check)
        (data / "schedule").mkdir(parents=True)
        (data / "state").mkdir()
        self.board = data / "schedule" / f"{self.slug}.json"
        self.state = data / "state" / f"{self.slug}.json"
        self.board.write_text('{"tasks": [], "cronFired": {}, "lease": {"owner": "pid 100", "beat": 1}}\n')
        self.state.write_text(json.dumps({"dir": session_dir, "pid": 100}) + "\n")
        os.utime(self.board, (1_700_000_000, 1_700_000_000))
        self.verdict = verdict
        self.runs = 0
        self.fail = None

    def _check(self, argv, **kw):
        self.runs += 1
        assert argv == [str(self.script), str(self.data)]
        if self.fail:
            raise self.fail
        lines = ["ok   /other/session: pid 7, beat 2s ago; 1 watch processes"]
        if self.verdict is not None:
            lines.append(f"{self.verdict:<4} {self.session_dir}: pid 100, beat 95s ago; 3 watch processes")
        return subprocess.CompletedProcess(argv, int(self.verdict == "DEAD"), "\n".join(lines) + "\n", "")


def evidence(r):
    root = r.cfg.state_dir
    return sorted(root.glob("watchd-*")) if root.exists() else []


def test_watchd_ok_is_checked_once_a_lease_period_and_left_alone(tmp_path):
    board = FakeBoard(tmp_path)
    r = Rig(tmp_path, history=turn(), watchd=board)
    r.run(600)
    assert r.sent == [] and r.notes == [] and evidence(r) == []
    assert board.runs == 7  # at 0, 90, ... 540: the plugin's LEASE_MS, not a number of ours
    assert board.lease_sec() == LEASE
    assert sum("watchd: ok /work/session: pid 100" in line for line in r.logs) == 1


def test_watchd_dead_keeps_the_evidence_then_reloads_and_revives(tmp_path):
    board = FakeBoard(tmp_path, verdict="DEAD")
    r = Rig(tmp_path, history=turn(), watchd=board)

    def reloaded():  # the evidence was kept before the reload went in
        assert len(evidence(r)) == 1
        board.verdict = "ok"
    r.on_reload = reloaded
    r.run(10)
    assert r.sent == [wd.RELOAD] and r.notes == []
    [d] = evidence(r)
    assert [line for line in r.logs if "evidence in" in line] == [line for line in r.logs if str(d) in line]
    assert (d / "schedule" / board.board.name).read_text() == board.board.read_text()
    assert (d / "schedule" / board.board.name).stat().st_mtime == 1_700_000_000  # the beat's age, kept
    assert (d / "state" / board.state.name).read_text() == board.state.read_text()
    assert "DEAD /work/session" in (d / "watchd-check.txt").read_text()
    assert "❯" in (d / "pane.txt").read_text()
    manifest = (d / "MANIFEST").read_text()
    assert "watchd-check: DEAD /work/session" in manifest and str(r.file) in manifest
    assert "not kept" in manifest and "debug" in manifest  # debug off: no log, and it says so
    # Judged one lease period after the reload, not before.
    r.run(LEASE - 10)
    assert not any("watchd revived" in line for line in r.logs)
    r.run(20)
    assert any(line.endswith("watchd revived") for line in r.logs)
    assert r.wd.w_phase == wd.W_WATCH and r.sent == [wd.RELOAD] and r.notes == []


def test_watchd_still_dead_after_the_retries_alerts_once_per_incident(tmp_path):
    board = FakeBoard(tmp_path, verdict="DEAD")
    r = Rig(tmp_path, history=turn(), watchd=board)
    r.run(LEASE * 20)
    assert r.sent == [wd.RELOAD] * wd.SEND_TRIES
    assert [e for e, _ in r.notes] == ["watchd-dead"]
    assert f"still DEAD after {wd.SEND_TRIES}x {wd.RELOAD}" in r.notes[0][1]
    assert len(evidence(r)) == wd.SEND_TRIES and str(evidence(r)[-1]) in r.notes[0][1]
    board.verdict = "ok"
    r.run(LEASE + 2)
    assert any(line.endswith("watchd revived") for line in r.logs)
    board.verdict = "DEAD"  # a new incident: reloads again, and this time it takes
    r.on_reload = lambda: setattr(board, "verdict", "ok")
    r.run(LEASE * 3)
    assert r.sent == [wd.RELOAD] * (wd.SEND_TRIES + 1) and len(r.notes) == 1


def test_watchd_reload_waits_while_someone_types(tmp_path):
    board = FakeBoard(tmp_path, verdict="DEAD")
    r = Rig(tmp_path, history=turn(), watchd=board, escalate_sec=300)
    r.on_reload = lambda: setattr(board, "verdict", "ok")
    r.pane.typed = "half a sente"
    r.run(LEASE * 5)
    assert r.sent == [] and r.notes == [] and r.pane.typed == "half a sente"
    assert any("someone is typing" in line for line in r.logs)
    assert len(evidence(r)) == 1  # kept once, at the start of the incident
    r.pane.typed = ""
    r.run(10)
    assert r.sent == [wd.RELOAD]


def test_watchd_reload_waits_for_the_turn_and_a_clear(tmp_path):
    board = FakeBoard(tmp_path, verdict="DEAD")
    r = Rig(tmp_path, history=prompt() + tool_use(), watchd=board)
    r.run(60)
    assert r.sent == []  # a turn runs
    r.on_prompt = lambda text: r.write(prompt(text), tool_use())  # the warning's turn runs on
    r.run(10, [(1, lambda: r.write(tool_result(), reply("end_turn", ctx=OVER), turn_end()))])
    assert r.wd.phase == wd.WARNED and len(r.sent) == 1 and is_warning(r.sent[0])
    r.on_prompt = lambda text: r.write(turn())
    r.run(20, [(1, lambda: r.write(reply("end_turn"), turn_end()))])
    # The whole clear first, resume prompt included, then the reload.
    assert r.clears() == ["/clear"] and r.sent[2].startswith("Resumed") and r.sent[3:] == [wd.RELOAD]


def test_watchd_reload_into_a_dialog_escalates_as_a_clear_does(tmp_path):
    board = FakeBoard(tmp_path, verdict="DEAD")
    r = Rig(tmp_path, history=turn(), watchd=board, escalate_sec=300)
    r.on_reload = lambda: setattr(board, "verdict", "ok")
    r.pane.screen = PERMISSION
    r.run(400)
    assert r.sent == [] and [e for e, _ in r.notes] == ["dialog", "escalate"]
    r.pane.screen = None
    r.run(10)
    assert r.sent == [wd.RELOAD]
    assert [e for e, _ in r.notes] == ["dialog", "escalate", "dialog-gone", "recovered"]


@pytest.mark.parametrize("verdict", ["gone", "free", "?", None])
def test_watchd_not_dead_is_left_alone(tmp_path, verdict):
    board = FakeBoard(tmp_path, verdict=verdict)
    r = Rig(tmp_path, history=turn(), watchd=board)
    r.run(LEASE * 4)
    assert r.sent == [] and r.notes == [] and evidence(r) == []
    if verdict is None:
        assert any("no watchd board for /work/session" in line for line in r.logs)


def test_watchd_check_failing_changes_nothing(tmp_path):
    board = FakeBoard(tmp_path, verdict="DEAD")
    r = Rig(tmp_path, history=turn(), watchd=board)
    r.run(10)
    assert r.sent == [wd.RELOAD] and r.wd.w_phase == wd.W_RELOADED
    board.fail = subprocess.TimeoutExpired("watchd-check", 10)
    r.run(LEASE * 3)
    assert r.wd.w_phase == wd.W_RELOADED and r.sent == [wd.RELOAD] and r.notes == []
    assert any("watchd-check did not run" in line for line in r.logs)


def test_watchd_check_output_is_read_for_this_session_only():
    def check(out, rc=0, session="/srv/my.bot"):
        run = lambda argv, **kw: subprocess.CompletedProcess(argv, rc, out, "boom")
        return wd.Watchd(Path("/x/scripts/watchd-check"), Path("/d"), Path(session), run=run).check()
    out = ("DEAD /srv/other: pid 9, beat 200s ago; 0 watch processes\n"
           "ok   /srv/my.bot: pid 12, beat 3s ago; 4 watch processes\n")
    v = check(out, rc=1)
    assert v.word == "ok" and v.line == "ok /srv/my.bot: pid 12, beat 3s ago; 4 watch processes"
    # No state file to name the directory: the board's own name.
    assert check("free -srv-my.bot: no lease\n").word == "free"
    assert check("?    -srv-my.bot: pid x1, beat 3s ago\n").word == "?"
    assert check(out, rc=1, session="/srv/nobody") is None
    with pytest.raises(wd.CheckFailed):
        check("", rc=2)


# The real watchd-check against a board made up here: point WATCHD_CHECK at
# watchd's scripts/watchd-check (or put it on PATH). Linux only: it reads /proc.
REAL_CHECK = os.environ.get("WATCHD_CHECK") or shutil.which("watchd-check")


@pytest.mark.skipif(not (REAL_CHECK and Path("/proc/1/stat").exists() and shutil.which("jq")),
                    reason="needs watchd's scripts/watchd-check (WATCHD_CHECK), /proc and jq")
def test_real_watchd_check_on_a_made_up_board(tmp_path):
    w = wd.Watchd(Path(REAL_CHECK), tmp_path, Path("/work/session"))
    lease = w.lease_sec()
    assert lease
    (tmp_path / "schedule").mkdir()
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / f"{w.slug}.json").write_text('{"dir": "/work/session"}\n')
    other = {"tasks": [], "cronFired": {}, "lease": {"owner": "pid 1", "beat": 1}}
    (tmp_path / "schedule" / "-work-other.json").write_text(json.dumps(other))  # someone else's, DEAD

    def board(**lease_):
        b = {"tasks": [], "cronFired": {}, **({"lease": lease_} if lease_ else {})}
        (tmp_path / "schedule" / f"{w.slug}.json").write_text(json.dumps(b))
        return w.check()
    now = int(time.time() * 1000)
    no_such_pid = int(Path("/proc/sys/kernel/pid_max").read_text()) + 1
    # pid 1 runs, and started before any beat: the beat's age decides.
    assert board(owner="pid 1", beat=now).word == "ok"
    assert board(owner="pid 1", beat=now - int(lease * 1000) - 1000).word == "DEAD"
    assert board(owner=f"pid {no_such_pid}", beat=now - int(lease * 1000) - 1000).word == "gone"
    assert board().word == "free"
    assert board(owner="pid x1", beat=now).word == "?"
    assert "/work/session" in board(owner="pid 1", beat=now).line


def test_watchd_config(tmp_path):
    c = wd.Config.from_env({"WATCHDOG_SESSION_DIR": "/opt/bot", "WATCHDOG_LABEL": "w",
                            "XDG_STATE_HOME": str(tmp_path)})
    assert c.watchd_check is None and wd.make_watchd(c) is None
    assert c.state_dir == tmp_path / "claude-watchdog" / "w"
    c = wd.Config.from_env({"WATCHDOG_SESSION_DIR": "/opt/bot", "WATCHDOG_WATCHD_CHECK": "/p/scripts/watchd-check"})
    assert c.watchd_data == Path.home() / ".claude/plugins/data/watchd-inline"
    with pytest.raises(wd.ConfigError, match="LEASE_MS"):  # not watchd's script: refused at start
        wd.make_watchd(c)
    with pytest.raises(wd.ConfigError, match="WATCHDOG_SESSION_DIR"):
        wd.Config.from_env({"WATCHDOG_PROJECT_DIR": "/x", "WATCHDOG_WINDOW": "w",
                            "WATCHDOG_WATCHD_CHECK": "/p/scripts/watchd-check"})
    board = FakeBoard(tmp_path)
    c = wd.Config.from_env({"WATCHDOG_SESSION_DIR": "/work/session", "WATCHDOG_WATCHD_CHECK": str(board.script),
                            "WATCHDOG_WATCHD_DATA": str(board.data)})
    w = wd.make_watchd(c)
    assert w.lease_sec() == LEASE and w.files()[:2] == [board.board, board.state]


# --- dialogs: read off real screens, announced once while they show --------------
# The fixtures are panes captured with `tmux capture-pane -p` from Claude Code
# 2.1.346 (paths and replies made neutral, lengths kept).

FIXTURES = Path(__file__).parent / "fixtures"


def fixture(name):
    return (FIXTURES / f"{name}.txt").read_text()


@pytest.mark.parametrize("name, title, numbered, cursor, labels", [
    ("perm-bash", "Bash command", True, 1, ["Yes", None, "Yes, and switch to auto mode · auto mode handles "
                                            "these prompts for you", "No"]),
    ("perm-bash-narrow", "Bash command", True, 1, ["Yes", "Yes, and always allow access to", None, "No"]),
    ("perm-write", "Create file", True, 1, ["Yes", None, "No"]),
    ("ask", "Ask · Color", True, 1, ["Red", "Green", "Blue", "Type something else"]),
    ("ask-multi", "Ask  Size   Shape   Submit", True, 1, ["Small", "Large", "Type something else"]),
    ("ask-multiselect", "Ask  Size ✔   Shape   Submit", True, 1,
     ["[ ] Circle", "[ ] Square", "[ ] Type something else"]),
    ("ask-submit", "Ask  Size ✔   Shape ✔   Submit", True, 1, ["Submit answers", "Cancel"]),
    ("trust", "Accessing workspace:", False, 1, ["No, exit", "Yes, I trust this folder"]),
    ("trust-cursor2", "Accessing workspace:", False, 2, ["No, exit", "Yes, I trust this folder"]),
    ("model-picker", "Select model", True, 5, [None] * 5),
])
def test_dialog_parsed_from_captured_screens(name, title, numbered, cursor, labels):
    text = fixture(name)
    d = wd.Dialog.parse(text)
    assert (d.title, d.numbered, d.cursor) == (title, numbered, cursor)
    assert [o.n for o in d.options] == list(range(1, len(labels) + 1))
    assert all(want is None or o.label == want for o, want in zip(d.options, labels))
    assert re.fullmatch(r"[0-9a-f]{64}", d.id)
    assert "❯" not in "".join(d.lines) and not any(set(line) <= set("─╌ ") and line for line in d.lines)
    view = wd.PaneView.parse(text)
    assert view.form == d and view.blocker() == "a dialog is open"


def test_dialog_lines_hold_the_question_and_every_option():
    d = wd.Dialog.parse(fixture("perm-bash-narrow"))
    assert d.lines[:5] == ["Create empty file named y", "", "touch y", "", "Do you want to proceed?"]
    assert d.lines[5:7] == ["  1. Yes", "  2. Yes, and always allow access to"]
    assert d.lines[-1] == "  4. No" and "     for you" in d.lines  # wrapped labels stay in lines
    d = wd.Dialog.parse(fixture("ask"))
    assert d.lines[0] == "Which color do you prefer?" and d.lines[1:3] == ["  1. Red", "     Red"]
    assert d.as_dict() == {"id": d.id, "title": "Ask · Color", "lines": d.lines, "options": [
        {"n": 1, "label": "Red"}, {"n": 2, "label": "Green"}, {"n": 3, "label": "Blue"},
        {"n": 4, "label": "Type something else"}]}


def test_dialog_id_is_its_text_not_the_cursor():
    ids = {name: wd.Dialog.parse(fixture(name)).id for name in (
        "trust", "trust-cursor2", "perm-bash", "perm-bash-narrow", "ask", "ask-multi", "ask-multiselect")}
    assert ids["trust"] == ids["trust-cursor2"]
    assert len(set(ids.values())) == len(ids) - 1
    # What scrolled by above the dialog is not the dialog.
    text = fixture("perm-bash")
    assert wd.Dialog.parse("● something else entirely\n" + text).id == ids["perm-bash"]


@pytest.mark.parametrize("text", [screen(), BUSY, TYPING, QUIET_REPLY, AGENT_VIEW, IDLE_STATUSLINE, ""])
def test_no_dialog_where_there_is_none(text):
    assert wd.Dialog.parse(text) is None and wd.PaneView.parse(text).form is None


# After auto mode blocked a command, Claude Code draws a card above the input box,
# which stays. Captured from 2.1.358 at 71 columns, or at those in the name.
RUN_ANYWAY = "Run anyway? Auto mode blocked it: Destructive or Unwanted Actions"
ALL = [("this session", ("C-x", "y")), ("once", ("C-x", "o")), ("deny", ("C-x", "d"))]


@pytest.mark.parametrize("name, title, lines, options", [
    ("blocked", RUN_ANYWAY, ["Claude says: Run the command from four.md once, as written",
                             "DANGEROUSLY_SKIP_SAFETY_CHECKS=1 rm -rf ../shared-db-backups/2024"], ALL),
    # The pane has no room for the last hint, and cuts what Claude says; the title wraps.
    ("blocked-50col", "Run anyway? Auto mode blocked it: Destructive or", [
        "Unwanted Actions", "Claude says: Run the command from four.md once,…",
        "│ DANGEROUSLY_SKIP_SAFETY_CHECKS=1 rm -rf", "│  ../shared-db-backups/2024"], ALL[:2]),
    # The hints wrap: only what the last row holds is a hint for sure.
    ("blocked-30col", "Run anyway? Auto mode", [
        "blocked it: Destructive or", "Unwanted Actions", "Claude says: Run the comman…",
        "│ DANGEROUSLY_SKIP_SAFETY_CH", "│ ECKS=1 rm -rf", "│  ../shared-db-backups/2024",
        "ctrl+x y this session ·"], ALL[1:2]),
    ("blocked-lines-160col", RUN_ANYWAY, [
        "Claude says: Run the command from five.md once as written", "│ set -e", "│ for d in 2023 2024; do",
        '│   if [ -d "../shared-db-backups/$d" ]; then DANGEROUSLY_SKIP_SAFETY_CHECKS=1 rm -rf '
        '"../shared-db-backups/$d"; fi', "│", "│ done", '│ echo "removed the shared backups of 2023 and 2024"'], ALL),
])
def test_the_card_of_a_blocked_command_is_a_dialog(name, title, lines, options):
    v = wd.PaneView.parse(fixture(name))
    assert v.box and not v.dialog and not v.busy
    assert (v.form.title, v.form.lines) == (title, lines)
    assert [(o.label, o.keys) for o in v.form.options] == options
    assert [o.n for o in v.form.options] == list(range(1, len(options) + 1))
    assert v.blocker() == wd.ASKED


def test_the_card_is_read_whatever_is_around_it():
    text = fixture("blocked-lines")
    form = wd.PaneView.parse(text).form
    assert len(form.lines) == 9 and [o.label for o in form.options] == ["this session", "once", "deny"]
    hints = "╰ ctrl+x y this session · ctrl+x o once · ctrl+x d deny · Learn more\n"
    assert hints in text
    # A notice may come between it and the box.
    notice = text.replace(hints, hints + " " * 31 + "✔ Update installed · /restart to apply\n")
    assert wd.PaneView.parse(notice).form == form
    # A draft in the box, the first of the two keys, a suggestion: the card stays.
    v = wd.PaneView.parse(fixture("blocked-chord"))
    assert v.typed == "some draft" and len(v.form.options) == 3 and v.blocker() == "someone is typing in the input box"
    assert wd.PaneView.parse(fixture("blocked-subagent")).form.title == RUN_ANYWAY
    # What the conversation went on after is a picture of a card, and a frame without keys is no question.
    assert wd.PaneView.parse(text.replace(hints, hints + "\n● Something said after it.\n")).form is None
    assert wd.PaneView.parse(text.replace(hints, "╰ Learn more\n")).form is None


def test_no_card_when_claude_code_shows_none():
    # A pane too short for the whole command gets a notice and no keys; a turn hides the card.
    v = wd.PaneView.parse(fixture("blocked-no-room"))
    assert v.box and v.form is None and v.blocker() is None
    v = wd.PaneView.parse(fixture("blocked-bg-turn"))
    assert v.busy and v.form is None


def test_the_id_of_a_card_holds_still():
    def ident(text):
        return wd.PaneView.parse(text).form.id
    # The same question before and after a turn that a background job started:
    # another footer, another spinner line above, other text over it.
    assert ident(fixture("blocked-bg")) == ident(fixture("blocked-bg-after"))
    names = ("blocked", "blocked-50col", "blocked-lines", "blocked-lines-60col", "blocked-bg", "blocked-chord")
    assert len({ident(fixture(n)) for n in names}) == len(names)
    # A key that now does something else is another question.
    text = fixture("blocked")
    assert ident(text) != ident(text.replace("ctrl+x y this session", "ctrl+x y always"))


def dialog_of(r):
    return json.loads(r.extras[-1]["WATCHDOG_DIALOG"])


FIVE = """set -e
for d in 2023 2024; do
  if [ -d "../shared-db-backups/$d" ]; then DANGEROUSLY_SKIP_SAFETY_CHECKS=1 rm -rf "../shared-db-backups/$d"; fi

done
echo "removed the shared backups of 2023 and 2024\""""


def cut_card(row="│ │  DANGEROUSLY_SKIP_SAFETY_CHECKS=1 rm…\n│ │  fi\n"):
    """Made up: Claude Code 2.1.358 shows a command whole or no card at all."""
    text = fixture("blocked-lines")
    whole = '│ │  DANGEROUSLY_SKIP_SAFETY_CHECKS=1 rm -rf "../shared-db-backups/$d";\n│ │  fi\n'
    assert whole in text
    return text.replace(whole, row)


@pytest.mark.parametrize("text", [cut_card(), cut_card("│ │ …\n"),
                                  cut_card()[cut_card().index("│ │ set -e"):]],  # its top scrolled away
                         ids=["a row", "two rows", "the top"])
def test_a_command_cut_on_the_screen_is_made_whole_from_the_transcript(tmp_path, text):
    r = Rig(tmp_path, history=prompt() + call(FIVE) + blocked() + reply() + turn_end())
    r.pane.screen = text
    r.run(4)
    d = dialog_of(r)
    assert d["lines"][-6:] == ["│ " + line for line in FIVE.split("\n")]
    assert [o["label"] for o in d["options"]] == ["this session", "once", "deny"]


@pytest.mark.parametrize("last", [
    turn(),  # a subagent's call was blocked, not one of this transcript
    prompt() + call(FIVE) + tool_result() + reply() + turn_end(),
    prompt() + call("rm -rf ../other") + blocked() + reply() + turn_end(),
], ids=["no call", "a call that ran", "another call blocked"])
def test_nobody_can_allow_a_command_that_cannot_be_read_whole(tmp_path, last):
    r = serving(tmp_path, history=last)
    r.pane.screen = cut_card()
    r.run(4)
    d = dialog_of(r)
    assert d["options"] == [{"n": 3, "label": "deny"}]
    assert d["lines"][-1] == "(this is not the whole command: to allow it, read it in the terminal)"
    got = ask(r, {"kind": "answer", "dialog": d["id"], "choice": 2, "by": "alice"})
    assert got == {"ok": False, "why": "no option 2 in this dialog", "exit": 1} and r.tmux.keys == []
    # Nor when what is cut has no deny in sight: then there is nothing to offer.
    r.pane.screen = cut_card().replace(" · ctrl+x d deny · Learn more", "")
    r.run(4)
    assert dialog_of(r)["options"] == []


def test_a_command_with_an_ellipsis_of_its_own_is_whole(tmp_path):
    r = Rig(tmp_path, history=prompt() + call('echo "wait…"; rm -rf ../old') + blocked() + reply() + turn_end())
    text = fixture("blocked")
    r.pane.screen = text.replace("DANGEROUSLY_SKIP_SAFETY_CHECKS=1 rm -rf ../shared-db-backups/2024",
                                 'echo "wait…"; rm -rf ../old')
    assert r.pane.screen != text
    r.run(4)
    assert len(dialog_of(r)["options"]) == 3


def test_dialog_and_dialog_gone_once_per_dialog(tmp_path):
    r = Rig(tmp_path, history=turn())
    r.run(10)
    assert r.notes == []
    r.pane.screen = fixture("perm-bash")
    r.run(60)
    assert [e for e, _ in r.notes] == ["dialog"]  # once, however many polls see it
    shown = dialog_of(r)
    assert shown == wd.Dialog.parse(fixture("perm-bash")).as_dict()
    assert r.notes[0][1].startswith("claude-watchdog: dialog open in pane %1: Bash command: 1. Yes | 2. Yes, and")
    r.pane.screen = fixture("ask")  # another one in its place: the first went
    r.run(10)
    assert [e for e, _ in r.notes] == ["dialog", "dialog-gone", "dialog"]
    assert json.loads(r.extras[1]["WATCHDOG_DIALOG"]) == {"id": shown["id"]}
    assert dialog_of(r)["title"] == "Ask · Color"
    pane = r.tmux.list.pop()  # a pane that cannot be read says nothing
    r.run(30)
    assert len(r.notes) == 3
    r.tmux.list.append(pane)
    r.pane.screen = None
    r.run(10)
    assert [e for e, _ in r.notes] == ["dialog", "dialog-gone", "dialog", "dialog-gone"]
    assert r.sent == []


def test_a_dialog_taller_than_the_pane_says_its_top_is_missing(tmp_path):
    # Its first line on the screen is some line of the command, not a title.
    d = wd.Dialog.parse(fixture("perm-bash-tall"))
    assert d.title == "(the top of this dialog is off the screen)"
    assert d.lines[0] == "│ print('line 32 of a long program')"
    assert [(o.n, o.label) for o in d.options] == [(1, "No"), (2, "Yes")] and not d.numbered


def test_the_log_says_what_changed_in_an_open_dialog(tmp_path):
    r = Rig(tmp_path, history=turn())
    screen = fixture("perm-bash")
    r.pane.screen = screen
    r.run(4)
    at = "Do you want to proceed?"
    assert at in screen
    r.pane.screen = screen.replace(at, "12s left\n " + at)
    r.run(4)
    assert any("the text of the open dialog changed: ['12s left']" in line for line in r.logs)


def counting(left: str, wrap: str = "to avoid\n ") -> str:
    """A dialog that Claude Code will answer by itself, as a pane 71 wide shows it."""
    at = " Do you want to proceed?"
    screen = fixture("perm-bash")
    assert at in screen
    line = f" ⚠ Claude Code will automatically block this request in {left}, to avoid holding up an unattended session\n"
    return screen.replace(at, line.replace("to avoid ", wrap) + "\n" + at)


def test_a_countdown_in_a_dialog_is_not_another_dialog(tmp_path):
    r = Rig(tmp_path, history=turn())
    r.pane.screen = counting("1:58")
    r.run(4)
    shown = dialog_of(r)
    for left in ("1:56", "0:45", "0:09"):
        r.pane.screen = counting(left)
        r.run(4)
    r.pane.screen = counting("0:07", wrap="to\n avoid ")  # shorter, so it wraps elsewhere
    r.run(4)
    assert [e for e, _ in r.notes] == ["dialog"]
    assert not any("the text of the open dialog changed" in line for line in r.logs)
    assert wd.Dialog.parse(counting("0:05")).id == shown["id"]  # what a person picks on the first still counts
    assert any("in 1:58, to avoid" in line for line in shown["lines"])  # and they are told of it
    r.pane.screen = counting("0:05").replace("touch", "rm")
    r.run(4)
    assert [e for e, _ in r.notes] == ["dialog", "dialog-gone", "dialog"]


def test_dialog_announced_without_a_transcript_and_during_a_clear(tmp_path):
    r = Rig(tmp_path)
    r.file.unlink()  # Claude Code asks for folder trust before it writes one
    r.pane.screen = fixture("trust")
    r.run(10)
    assert [e for e, _ in r.notes] == ["dialog"] and dialog_of(r)["options"][1]["label"] == "Yes, I trust this folder"
    r.pane.screen = None
    r.file.write_text("")
    r.on_prompt = lambda text: r.write(prompt(text), tool_use())  # the warning's turn runs on
    r.run(20, [(4, lambda: r.write(turn(ctx=OVER)))])
    assert r.wd.phase == wd.WARNED
    r.pane.screen = fixture("perm-bash")
    r.run(10)
    assert [e for e, _ in r.notes] == ["dialog", "dialog-gone", "dialog"]


def test_dialog_notification_reaches_the_command(tmp_path):
    out = tmp_path / "got"
    wd.run_notify(f'printf "%s|%s|" "$WATCHDOG_EVENT" "$WATCHDOG_DIALOG" > {out}; cat >> {out}',
                  "w", "dialog", "w: dialog open", lambda line: None, {"WATCHDOG_DIALOG": '{"id": "x"}'})
    assert out.read_text() == 'dialog|{"id": "x"}|w: dialog open\n'


# --- requests: the spool, served on the poll ----------------------------------------


def submit(r, req):
    """A request dropped as `request` drops it: written under a lock that is
    held while it waits, then renamed in. (the held file, the answer's path)"""
    spool = r.cfg.state_dir / wd.SPOOL
    rid = f"{time.time_ns()}-test"
    tmp = spool / f".{rid}.tmp"
    f = tmp.open("w")
    fcntl.flock(f, fcntl.LOCK_EX)
    f.write(json.dumps(req))
    f.flush()
    os.rename(tmp, spool / f"{rid}.json")
    return f, spool / f"{rid}.result"


def ask(r, req, seconds=2):
    """The answer after one poll (or `seconds` of them)."""
    held, result = submit(r, req)
    r.run(seconds)
    try:
        return json.loads(result.read_text())
    finally:
        held.close()


def serving(tmp_path, **kw):
    r = Rig(tmp_path, **kw)
    r.wd.hold()
    r.wd.serve_requests()
    return r


UNSTOP = {"kind": "unstop", "by": "vjt"}
RESTORED = "[voce] vjt ha ripristinato la sessione dopo l'Esc"


def test_unstop_types_the_restore_under_the_guards(tmp_path):
    r = serving(tmp_path, history=turn())
    assert ask(r, UNSTOP) == {"ok": True, "why": "typed into pane %1", "exit": 0}
    assert r.sent == [RESTORED]
    # A name is one line of printable text: an escape would be a key.
    r.run(10)
    assert ask(r, {"kind": "unstop", "by": "a\x1b[Bb\nc\x07"})["ok"]
    assert r.sent[-1] == "[voce] a[Bb c ha ripristinato la sessione dopo l'Esc"


@pytest.mark.parametrize("setup, why", [
    (lambda r: setattr(r.pane, "typed", "half a sente"), "someone is typing in the input box"),
    (lambda r: setattr(r.pane, "screen", fixture("perm-bash")), "a dialog is open"),
    (lambda r: setattr(r.pane, "busy", True), "a turn is running"),
    (lambda r: r.write(prompt(), tool_use()), "a turn is running"),
    (lambda r: r.write(prompt(), reply("end_turn")), "a turn is running"),  # ending, not ended yet
    (lambda r: setattr(r.wd, "phase", wd.WARNED), "a /clear is under way (warned)"),
])
def test_unstop_busy_is_an_answer_not_a_wait(tmp_path, setup, why):
    r = serving(tmp_path, history=turn())
    r.run(4)
    setup(r)
    typed = r.pane.typed
    # One poll: refused with the reason, nothing typed, and the request gone.
    assert ask(r, UNSTOP, seconds=r.cfg.poll_sec) == {"ok": False, "why": why, "exit": 2}
    assert r.pane.typed == typed

    def restored():
        return [k for _, k in r.tmux.keys if "[voce]" in k]
    assert restored() == []
    r.run(60)  # and not later either: the request was answered, not queued
    assert restored() == [] and list((r.cfg.state_dir / wd.SPOOL).iterdir()) == []


def test_nothing_is_typed_without_a_request(tmp_path):
    r = serving(tmp_path, history=turn())
    r.run(600)
    assert r.sent == [] and r.tmux.keys == []
    # A request whose requester gave up before the poll is nobody's: not served.
    held, result = submit(r, UNSTOP)
    held.close()
    r.run(10)
    assert r.sent == [] and not result.exists() and list((r.cfg.state_dir / wd.SPOOL).iterdir()) == []


def test_one_watchdog_per_session_whatever_its_label(tmp_path):
    r = Rig(tmp_path, history=turn(), label="one", escalate_sec=300)
    notes = []
    other = wd.Watchdog(replace(r.cfg, label="two", state_dir=tmp_path / "other"), clock=r.clock, tmux=r.tmux,
                        out=r.logs.append, notify=lambda event, text, extra=None: notes.append((event, text)))
    r.wd.tick()
    r.write(turn(ctx=OVER))
    for _ in range(200):
        other.tick()
        r.clock.sleep(2)
    assert r.sent == []  # it types nothing, and a person is told, once
    assert [e for e, _ in notes] == ["escalate"] and "another claude-watchdog watches it" in notes[0][1]
    os.close(r.wd._lock)  # the first one leaves: the second takes over
    other.tick()
    assert is_warning(r.sent[0]) and [e for e, _ in notes] == ["escalate", "recovered"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads everything")
def test_a_folder_that_cannot_be_read_is_not_an_empty_one(tmp_path):
    # Another user's folder loses its ACL to a chmod: the last thing read from
    # it stays true for ever, and the session looks idle.
    r = Rig(tmp_path, history=turn() * 3, idle_sec=3600, escalate_sec=300)
    r.run(100)
    r.dir.chmod(0)
    try:
        r.run(7200)
        assert r.sent == [] and [e for e, _ in r.notes] == ["escalate"]
        assert "the watch blocked for 300s" in r.notes[0][1] and "Permission denied" in r.notes[0][1]
        assert wd.status(r.cfg, r.tmux, r.clock.now)[0].startswith("transcript: Permission denied in ")
        r.restart()  # nor does a new one take it for a session that has not started yet
        r.notes.clear()
        r.run(600)
        assert r.sent == [] and [e for e, _ in r.notes] == ["escalate"]
    finally:
        r.dir.chmod(0o700)
    r.run(10)
    assert [e for e, _ in r.notes] == ["escalate", "recovered"] and r.wd.session.turns == 3


# --- prompt suggestions ---------------------------------------------------------

# What a session shows on its first screen with suggestions on, measured on
# 2.1.358: dim, which capture-pane -p does not say.
SUGGESTED = screen(typed='Try "how does <filepath> work?"')
OFF, ON = {wd.SUGGEST_ENV: "false"}, {wd.SUGGEST_ENV: "true"}


def suggesting(tmp_path, env=None, user=None, project=None, local=None):
    """What the watchdog says of a session with that environment and those settings files."""
    home, work = tmp_path / "home" / ".claude", tmp_path / "work"
    (home / "projects" / "x").mkdir(parents=True)
    (work / ".claude").mkdir(parents=True)
    for path, value in ((home / "settings.json", user), (work / ".claude" / "settings.json", project),
                        (work / ".claude" / "settings.local.json", local)):
        if value is not None:
            path.write_text(value if isinstance(value, str) else json.dumps(value))
    tmux = FakeTmux()
    tmux.env = env
    return wd.suggestions(wd.Config(session_dir=work, project_dir=home / "projects" / "x"), tmux, 7)


KEY_OFF, KEY_ON = {wd.SUGGEST_KEY: False}, {wd.SUGGEST_KEY: True}


@pytest.mark.parametrize("on, where, files", [
    (True, "nothing turns them off", dict(env={})),
    (False, "the environment of process 7", dict(env=OFF)),
    (True, "the environment of process 7", dict(env=ON)),
    (False, "/home/.claude/settings.json", dict(env={}, user=KEY_OFF)),
    # The key: local, then project, then user. The variable beats it from anywhere, and
    # one in a settings file overwrites the shell's.
    (True, "/work/.claude/settings.json", dict(env={}, user=KEY_OFF, project=KEY_ON)),
    (False, "/work/.claude/settings.local.json", dict(env={}, project=KEY_ON, local=KEY_OFF)),
    (False, "the environment of process 7", dict(env=OFF, local=KEY_ON)),
    (True, "the environment of process 7", dict(env=ON, local=KEY_OFF)),
    (False, "/home/.claude/settings.json", dict(env=ON, user={"env": OFF}, local=KEY_ON)),
    # Not to be read is not off, nor on.
    (None, "cannot read the environment of process 7", dict(env=None, user=KEY_OFF)),
    (False, "/home/.claude/settings.json", dict(env=None, user={"env": OFF})),
    (None, "/home/.claude/settings.json", dict(env={}, user="{half a fi")),
])
def test_where_prompt_suggestions_are_turned_off(tmp_path, on, where, files):
    got, why = suggesting(tmp_path, **files)
    assert got is on and where in why
    assert (wd.SUGGEST_HARM in why) == (got is not False)  # and what to do about it


def test_settings_that_are_no_settings_turn_nothing_off(tmp_path):
    assert suggesting(tmp_path, env={}, user=[1], project={"env": None})[0] is True


def test_a_session_nobody_found_has_no_environment(tmp_path):
    cfg = wd.Config(session_dir=tmp_path, project_dir=tmp_path / "a" / "b")
    assert wd.suggestions(cfg, FakeTmux(), None)[0] is None


def suggesting_rig(tmp_path, env):
    r = Rig(tmp_path, history=turn(), resume_prompt="/start", escalate_sec=300)
    r.tmux.procs = [("100", "1", "claude")]
    r.tmux.env = env
    return r


def test_the_watchdog_says_at_its_start_that_suggestions_are_on(tmp_path):
    r = suggesting_rig(tmp_path, {})
    r.run(20)
    assert len([line for line in r.logs if wd.SUGGEST_ENV + "=false" in line]) == 1
    r.restart()
    r.run(20)
    assert len([line for line in r.logs if wd.SUGGEST_ENV + "=false" in line]) == 2
    assert "suggestions: on" in "\n".join(wd.status(r.cfg, r.tmux, r.clock.now))
    (tmp_path / "off").mkdir()
    r = suggesting_rig(tmp_path / "off", OFF)
    r.run(20)
    assert not any("uggestion" in line for line in r.logs)
    assert "suggestions: off" in "\n".join(wd.status(r.cfg, r.tmux, r.clock.now))


def test_a_suggestion_that_holds_a_clear_back_is_told(tmp_path):
    # https://github.com/vjt/claude-watchdog/issues/1: it said that someone was
    # typing, and told nobody. It still types nothing: a draft looks the same.
    r = suggesting_rig(tmp_path, {})
    r.pane.screen = SUGGESTED
    r.wd._sigusr1(None, None)
    r.run(400)
    assert r.sent == [] and r.tmux.keys == []
    assert [e for e, _ in r.notes] == ["escalate"]
    assert "holds a draft, or a prompt suggestion" in r.notes[0][1] and wd.SUGGEST_ENV + "=false" in r.notes[0][1]
    r.pane.screen = None
    r.run(20)
    assert is_warning(r.sent[0]) and r.sent[1:] == ["/clear", "/start"]


def test_with_suggestions_off_a_full_box_is_a_draft_and_nobody_is_told(tmp_path):
    r = suggesting_rig(tmp_path, OFF)
    r.pane.typed = "half a sente"
    r.wd._sigusr1(None, None)
    r.run(400)
    assert r.sent == [] and r.notes == [] and r.pane.typed == "half a sente"
    assert any("someone is typing" in line for line in r.logs)


@pytest.mark.parametrize("out, value", [
    ("claude --continue PATH=/bin CLAUDE_CODE_ENABLE_PROMPT_SUGGESTION=false TERM=tmux\n", "false"),
    ("CLAUDE_CODE_ENABLE_PROMPT_SUGGESTION=false PATH=/bin claude --continue\n", "false"),  # FreeBSD: before
    ("claude --continue PATH=/bin TERM=tmux\n", ""),
    ("claude --continue\n", None),  # another user's process: no environment, no error
    ("", None),
])
def test_a_variable_of_a_process(out, value):
    def run(argv, **kw):
        assert argv == ["ps", "eww", "-o", "command=", "-p", "7"]
        return subprocess.CompletedProcess(argv, 0, out, "")
    assert wd.Tmux(run=run).environ(7, wd.SUGGEST_ENV) == value


def test_answer_sends_only_the_digit_and_sees_the_dialog_go(tmp_path):
    r = serving(tmp_path, history=turn())
    r.pane.screen = fixture("perm-bash")
    r.run(4)
    d = dialog_of(r)

    def key(pane, k):
        if k == "3":
            pane.screen = None
    r.tmux.on_dialog_key = key
    got = ask(r, {"kind": "answer", "dialog": d["id"], "choice": 3, "by": "vjt"})
    assert got["ok"] and got["exit"] == 0 and "option 3" in got["why"]
    assert r.tmux.keys == [("type", "3")]
    r.run(4)
    assert [e for e, _ in r.notes] == ["dialog", "dialog-gone"] and r.sent == []


def test_answer_refuses_a_stale_dialog(tmp_path):
    r = serving(tmp_path, history=turn())
    r.pane.screen = fixture("perm-bash")
    r.run(4)
    old = dialog_of(r)["id"]
    r.pane.screen = fixture("perm-bash-narrow")  # the same request, rewrapped: another text
    r.run(4)
    req = {"kind": "answer", "dialog": old, "choice": 1, "by": "vjt"}
    assert ask(r, req) == {"ok": False, "why": "stale", "exit": 2}
    r.pane.screen = None  # no dialog at all
    assert ask(r, req) == {"ok": False, "why": "stale", "exit": 2}
    assert r.tmux.keys == [] and r.sent == []


def test_answer_unnumbered_moves_the_selection_then_enter(tmp_path):
    r = serving(tmp_path, history=turn())
    r.pane.screen = fixture("trust")

    def key(pane, k):  # folder trust: a digit does nothing, the arrows move
        if k == "Down":
            pane.screen = fixture("trust-cursor2")
        elif k == "Enter" and pane.screen == fixture("trust-cursor2"):
            pane.screen = None
    r.tmux.on_dialog_key = key
    r.run(4)
    got = ask(r, {"kind": "answer", "dialog": dialog_of(r)["id"], "choice": 2, "by": "vjt"})
    assert got["ok"] and "Yes, I trust this folder" in got["why"]
    assert r.tmux.keys == [("key", "Down"), ("key", "Enter")]


def test_answer_that_does_not_close_the_dialog_says_so(tmp_path):
    r = serving(tmp_path, history=turn())
    r.pane.screen = fixture("ask")
    r.run(4)
    got = ask(r, {"kind": "answer", "dialog": dialog_of(r)["id"], "choice": 2, "by": "vjt"}, seconds=10)
    assert got == {"ok": False, "why": "the dialog is still on screen after the key", "exit": 2}
    assert r.tmux.keys == [("type", "2")]


def card(name="blocked"):
    lines = fixture(name).splitlines()
    return lines[next(i for i, line in enumerate(lines) if line.startswith("╭ ")):
                 next(i for i, line in enumerate(lines) if line.startswith("╰ ")) + 1]


def test_one_question_is_announced_once_whatever_ticks_around_it(tmp_path):
    r = serving(tmp_path, history=turn())
    before, during, after = (fixture(f"blocked-bg{n}") for n in ("", "-turn", "-after"))
    foot = "  ⏵⏵ auto mode on"
    clock = "│ ⚠ Claude Code will automatically block this request in %s, to\n│ avoid holding up an unattended session\n╰ "
    looks = [before, before.replace(foot, "  3m 12s ·" + foot), before.replace(foot, "  3m 14s ·" + foot),
             before.replace("❯\xa0\n", "❯\xa0half a sentence\n"), before.replace("✻ Sautéed for 16s", "✻ Sautéed for 18s"),
             during, during.replace("Symbioting…", "Symbioting… (3s · ↓ 12 tokens)"), after, before]
    assert len(set(looks)) == len(looks) - 1
    for look in looks:
        r.pane.screen = look
        r.run(10)
    assert [e for e, _ in r.notes] == ["dialog"] and r.tmux.keys == []
    # Made up: a card has not been seen to count down, a permission prompt has.
    r.pane.screen = before.replace("╰ ", clock % "1:56")
    r.run(10)
    assert [e for e, _ in r.notes] == ["dialog", "dialog-gone", "dialog"]
    for left in ("1:54", "0:09"):
        r.pane.screen = before.replace("╰ ", clock % left)
        r.run(10)
    assert len(r.notes) == 3


def test_a_question_hidden_by_a_turn_is_still_open(tmp_path):
    r = serving(tmp_path, history=turn())
    r.pane.card = card()
    r.run(4)
    req = {"kind": "answer", "dialog": dialog_of(r)["id"], "choice": 3, "by": "alice"}
    r.pane.busy = True
    r.write(prompt("<task-notification>"), tool_use())
    r.run(60)
    # Not stale: the page would drop it, and it comes back.
    hidden = {"ok": False, "why": "a turn is running: the question comes back when it ends", "exit": 2}
    assert ask(r, req) == hidden
    r.pane.busy, r.pane.card = False, ()  # drawn between two states of the screen, the turn not over yet
    assert ask(r, req) == hidden
    assert [e for e, _ in r.notes] == ["dialog"] and r.tmux.keys == []
    r.write(tool_result(), reply(), turn_end())  # this time it does not come back
    r.run(4)
    assert [e for e, _ in r.notes] == ["dialog", "dialog-gone"]
    assert ask(r, req)["why"] == "stale"


def test_a_question_goes_with_its_session(tmp_path):
    r = Rig(tmp_path, history=prompt() + tool_use())
    r.pane.screen = fixture("blocked")
    r.run(4)
    r.pane.screen = "$ claude\nKilled\n$ "
    r.run(4)
    assert [e for e, _ in r.notes] == ["dialog", "dialog-gone"]


def test_a_prompt_waits_for_a_question_but_not_for_ever(tmp_path):
    # The next prompt takes the card away for good. Over budget, with the card up:
    r = Rig(tmp_path, history=turn(ctx=OVER), escalate_sec=300, clear_lost_sec=1800)
    r.pane.card = card()
    r.run(1790)
    assert r.sent == [] and [e for e, _ in r.notes] == ["dialog", "escalate"]
    assert wd.ASKED in r.notes[1][1]
    r.run(30)  # nobody answered: the session comes first, and its notes can say what was blocked
    assert is_warning(r.sent[0]) and r.clears() == ["/clear"]
    assert any("nobody answered" in line for line in r.logs)
    assert [e for e, _ in r.notes] == ["dialog", "escalate", "recovered", "dialog-gone"]


def test_an_answer_lets_the_waiting_prompt_go(tmp_path):
    r = Rig(tmp_path, history=turn(ctx=OVER))
    r.pane.card = card()
    r.run(60)
    assert r.sent == []
    r.pane.card = ()
    r.run(4)
    assert is_warning(r.sent[0])


def test_a_clear_waits_for_a_question_and_is_not_abandoned_for_it(tmp_path):
    # The warning's turn ends with a blocked command: what it wanted to write, maybe.
    r = Rig(tmp_path, history=turn(ctx=OVER), clear_lost_sec=1800)

    def answer(text):
        r.write(turn())
        if is_warning(text):
            r.pane.card = card()
    r.on_prompt = answer
    r.run(1790)
    assert len(r.sent) == 1 and is_warning(r.sent[0])
    r.run(30)
    assert r.clears() == ["/clear"] and "clear-abandoned" not in [e for e, _ in r.notes]


def test_a_nudge_leaves_a_question_alone_as_long(tmp_path):
    r = Rig(tmp_path, history=turn(), nudge_sec=600, idle_sec=0, clear_lost_sec=1800)
    r.pane.card = card()
    r.run(1790)
    assert r.sent == [] and [e for e, _ in r.notes] == ["dialog"]
    r.run(30)
    assert len(r.sent) == 1 and "NUDGE" in r.sent[0]


def test_unstop_does_not_take_a_question_away(tmp_path):
    r = serving(tmp_path, history=turn())
    r.pane.card = card()
    r.run(4)
    assert ask(r, UNSTOP) == {"ok": False, "why": wd.ASKED, "exit": 2}
    assert r.tmux.keys == [] and r.pane.card


def test_a_reload_goes_in_under_a_question(tmp_path):
    board = FakeBoard(tmp_path, verdict="DEAD")
    r = Rig(tmp_path, history=turn(), watchd=board)
    r.on_reload = lambda: setattr(board, "verdict", "ok")
    r.pane.card = card()
    r.run(10)
    assert r.sent == [wd.RELOAD] and r.pane.card  # a local command leaves the card there
    assert [e for e, _ in r.notes] == ["dialog"]


def test_nothing_answers_a_question_by_itself(tmp_path):
    r = serving(tmp_path, history=turn(), idle_sec=0)
    r.pane.card = card()
    r.run(4 * 3600)
    assert r.tmux.keys == [] and r.pane.card and [e for e, _ in r.notes] == ["dialog"]


def asked(tmp_path, keys):
    """A session with the card of a blocked command on screen, announced;
    keys(pane, key) is what each key does to it."""
    r = serving(tmp_path, history=turn())
    r.pane.screen = fixture("blocked")
    r.tmux.on_dialog_key = keys
    r.run(4)
    return r, {"kind": "answer", "dialog": dialog_of(r)["id"], "choice": 2, "by": "alice"}


def test_answer_types_the_keys_of_the_card_and_sees_it_go(tmp_path):
    def key(pane, k):
        if (pane.screen, k) == (fixture("blocked"), "C-x"):  # the footer now shows the second keys
            pane.screen = pane.screen.replace("⏵⏵ auto mode on (shift+tab to cycle)", "y this session · o once · d deny")
        elif k == "o" and "o once · d deny\n" in pane.screen:
            pane.screen = None
    r, req = asked(tmp_path, key)
    assert ask(r, req) == {"ok": True, "why": "option 2 (once) chosen in pane %1", "exit": 0}
    assert r.tmux.keys == [("key", "C-x"), ("key", "o")]
    r.run(4)
    assert [e for e, _ in r.notes] == ["dialog", "dialog-gone"] and r.sent == []


def test_answer_stops_when_the_card_goes_between_its_keys(tmp_path):
    r, req = asked(tmp_path, lambda pane, k: setattr(pane, "screen", fixture("blocked-lines")))
    assert ask(r, req) == {"ok": False, "why": "the dialog went before its last key", "exit": 2}
    assert r.tmux.keys == [("key", "C-x")]


def test_answer_that_leaves_the_card_says_so(tmp_path):
    r, req = asked(tmp_path, lambda pane, k: None)
    assert ask(r, req, seconds=10) == {"ok": False, "why": "the dialog is still on screen after the key", "exit": 2}
    assert r.tmux.keys == [("key", "C-x"), ("key", "o")]
    assert [e for e, _ in r.notes] == ["dialog"]


def test_a_question_that_comes_back_after_its_answer_is_asked_again(tmp_path):
    # Claude tried again and auto mode blocked it again, all between two polls.
    def key(pane, k):
        if k == "o":
            pane.screen = None
    r, req = asked(tmp_path, key)
    held, result = submit(r, req)
    r.wd.tick()
    assert json.loads(result.read_text())["ok"]
    held.close()
    r.pane.screen = fixture("blocked")
    r.run(10)
    assert [e for e, _ in r.notes] == ["dialog", "dialog-gone", "dialog"]


@pytest.mark.parametrize("req, why", [
    ({"kind": "unstop"}, 'unstop needs "by"'),
    ({"kind": "unstop", "by": "\x1b\x07"}, 'unstop needs "by"'),
    ({"kind": "answer", "choice": 1}, 'answer needs "dialog"'),
    ({"kind": "answer", "dialog": "x", "choice": "1"}, 'answer needs "choice"'),
    ({"kind": "answer", "dialog": "x", "choice": True}, 'answer needs "choice"'),
    ({"kind": "answer", "dialog": "ID", "choice": 7}, "no option 7 in this dialog"),
    ({"kind": "reboot"}, "unknown kind 'reboot'"),
    ([1, 2], "not a JSON object"),
])
def test_bad_requests_are_errors(tmp_path, req, why):
    r = serving(tmp_path, history=turn())
    r.pane.screen = fixture("perm-bash")
    r.run(4)
    if isinstance(req, dict) and req.get("dialog") == "ID":
        req = dict(req, dialog=dialog_of(r)["id"])
    got = ask(r, req)
    assert got["ok"] is False and got["exit"] == 1 and got["why"].startswith(why)
    assert r.tmux.keys == []


def test_a_request_cut_short_by_a_restart_is_answered(tmp_path):
    r = serving(tmp_path, history=turn())
    spool = r.cfg.state_dir / wd.SPOOL
    taken = spool / "1-old.taken"  # taken by the previous process, never answered
    taken.write_text(json.dumps(UNSTOP))
    with taken.open() as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        r.run(2)
        got = json.loads((spool / "1-old.result").read_text())
    assert got == {"ok": False, "why": "the watchdog stopped while handling it: it may have run", "exit": 1}
    r.run(2)  # its requester left: both go
    assert list(spool.iterdir()) == [] and r.sent == []


# --- request: the command line, against a watchdog serving in a thread -------------


@pytest.fixture
def instance(tmp_path, monkeypatch):
    """An instance env file under a fake home, and its watchdog serving
    requests in a thread, polling for real."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    r = Rig(tmp_path, history=turn())
    conf = tmp_path / "home" / ".config" / "claude-watchdog"
    conf.mkdir(parents=True)
    (conf / "bot.env").write_text(
        f"# the session\nWATCHDOG_PROJECT_DIR={r.dir}\nWATCHDOG_PANE=%1\n"
        f'WATCHDOG_LABEL="my bot"\nWATCHDOG_STATE_DIR="{r.cfg.state_dir}"\n')
    stop = threading.Event()

    def serve():
        while not stop.is_set():
            r.wd.tick()
            time.sleep(0.02)
    r.wd.hold()
    r.wd.serve_requests()
    t = threading.Thread(target=serve, daemon=True)
    t.start()
    yield r
    stop.set()
    t.join()


def cli(capsys, *argv):
    code = wd.main(["request", *argv])
    out = capsys.readouterr().out
    assert out.count("\n") == 1
    return code, json.loads(out)


def test_request_round_trip(instance, capsys):
    code, out = cli(capsys, "--instance", "bot", json.dumps(UNSTOP))
    assert (code, out) == (0, {"ok": True, "why": "typed into pane %1"})
    assert instance.sent == [RESTORED]
    instance.pane.typed = "a draft"
    code, out = cli(capsys, "--instance", "bot", json.dumps(UNSTOP))
    assert (code, out) == (2, {"ok": False, "why": "someone is typing in the input box"})
    assert list((instance.cfg.state_dir / wd.SPOOL).iterdir()) == []  # nothing left behind


@pytest.mark.parametrize("argv, why", [
    (["--instance", "nobody", json.dumps(UNSTOP)], "no instance nobody"),
    (["--instance", "../bot", json.dumps(UNSTOP)], "'../bot' is not an instance name"),
    (["--instance", "bot", "{not json"], "the request is not JSON"),
    (["--instance", "bot", '{"kind": "reboot"}'], "a request is an object whose kind"),
    (["--instance", "bot"], "usage"),
    ([json.dumps(UNSTOP)], "usage"),
])
def test_request_errors(instance, capsys, argv, why):
    code, out = cli(capsys, *argv)
    assert code == 1 and out["ok"] is False and out["why"].startswith(why)
    assert instance.sent == []


def test_request_with_nobody_serving_fails_at_once(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HOME", str(tmp_path))
    conf = tmp_path / ".config" / "claude-watchdog"
    conf.mkdir(parents=True)
    (conf / "bot.env").write_text(f"WATCHDOG_PROJECT_DIR={tmp_path}\nWATCHDOG_PANE=%1\n"
                                  f"WATCHDOG_STATE_DIR={tmp_path / 'state'}\n")
    start = time.monotonic()
    code, out = cli(capsys, "--instance", "bot", json.dumps(UNSTOP))
    assert code == 1 and out["why"].startswith("no claude-watchdog runs for bot")
    assert time.monotonic() - start < wd.REQUEST_TIMEOUT


def test_request_not_taken_in_time_is_withdrawn(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    r = Rig(tmp_path, history=turn())  # serves, but never polls
    r.wd.hold()
    r.wd.serve_requests()
    conf = tmp_path / "home" / ".config" / "claude-watchdog"
    conf.mkdir(parents=True)
    (conf / "bot.env").write_text(f"WATCHDOG_PROJECT_DIR={r.dir}\nWATCHDOG_PANE=%1\n"
                                  f"WATCHDOG_STATE_DIR={r.cfg.state_dir}\n")
    code, out = cli(capsys, "--instance", "bot", "--timeout", "0.5", json.dumps(UNSTOP))
    assert (code, out) == (1, {"ok": False, "why": "no answer within 0.5s; the request did not run"})
    r.run(10)  # served later: there is nothing left to serve
    assert r.sent == [] and list((r.cfg.state_dir / wd.SPOOL).iterdir()) == []


def test_env_file_reads_like_systemd(tmp_path):
    f = tmp_path / "x.env"
    f.write_text('# comment\n; another\n\nA=plain value\nB="quoted \\"x\\" here"\nC=\'single\'\n'
                 "  D = spaced  \nnot a line\nE=\n")
    assert wd.read_env_file(f) == {"A": "plain value", "B": 'quoted "x" here', "C": "single",
                                   "D": "spaced", "E": ""}


def test_unstop_prompt_from_env():
    c = wd.Config.from_env({"WATCHDOG_SESSION_DIR": "/opt/bot", "WATCHDOG_UNSTOP_PROMPT": "{by} restored it"})
    assert wd.fmt(c.unstop_prompt, by="x") == "x restored it"
    assert wd.Config.from_env({"WATCHDOG_SESSION_DIR": "/opt/bot"}).unstop_prompt == wd.DEFAULT_UNSTOP
