"""claude-watchdog against a fake clock, a temporary transcript directory and a
fake tmux. Record shapes are the ones Claude Code writes to its transcripts;
screens are the ones it renders in a pane."""

import json
import re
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


def tool_use(ctx=None):
    msg = {"model": "claude-test", "stop_reason": "tool_use",
           "content": [{"type": "tool_use", "id": "t1", "name": "Bash", "input": {}}]}
    if ctx is not None:
        msg["usage"] = {"cache_read_input_tokens": ctx}
    return rec(type="assistant", message=msg)


def tool_result():
    return rec(type="user", message={"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t1", "content": "done"}]})


def stop_hooks():
    return rec(type="system", subtype="stop_hook_summary", hookCount=1, preventedContinuation=False)


def turn_end():
    return rec(type="system", subtype="turn_duration", durationMs=1200)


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
    events = [e for line in lines.splitlines()
              if (e := s.feed(json.loads(line), now, refusal))]
    return s, events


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


def test_local_command_is_idle_and_no_turn():
    s, _ = feed(dequeue() + local_command("/clear"))
    assert s.current(0) == wd.IDLE and s.turns == 0


def test_interrupt_and_api_error_end_the_turn():
    s, _ = feed(prompt() + tool_use() + prompt("[Request interrupted by user]"))
    assert s.current(0) == wd.IDLE and s.turns == 1
    s, _ = feed(prompt() + reply("stop_sequence", text="API Error: overloaded",
                                 model="<synthetic>", isApiErrorMessage=True))
    assert s.current(0) == wd.IDLE


def test_bookkeeping_and_sidechain_records_change_nothing():
    s, _ = feed(turn() + bookkeeping() + rec(type="user", isSidechain=True, message={"content": "x"}))
    assert s.current(0) == wd.IDLE


def test_context_is_the_last_main_reply():
    s, _ = feed(reply("tool_use", ctx=120_000)
                + rec(type="assistant", isSidechain=True, message={
                    "model": "m", "stop_reason": "end_turn", "content": [],
                    "usage": {"cache_read_input_tokens": 900_000}})
                + reply("stop_sequence", text="API Error", model="<synthetic>", isApiErrorMessage=True))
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
    _, ev = feed(prompt() + reply("refusal", text=""))
    assert ev == [("refusal", "stop_reason=refusal")]
    _, ev = feed(rec(type="system", subtype="model_refusal_fallback", content="flagged"))
    assert ev == [("refusal", "system/model_refusal_fallback")]
    _, ev = feed(reply("stop_sequence", model="<synthetic>", isApiErrorMessage=True,
                       text="API Error: safeguards flagged this message " + "x" * 500))
    assert ev and ev[0][0] == "aup"
    _, ev = feed(reply(text="I'm unable to respond to this request."))
    assert ev and ev[0][0] == "aup"
    # A real answer that discusses the policy is an answer.
    _, ev = feed(reply(text="Here is what the Usage Policy says about it: " + "words " * 100))
    assert ev == []
    _, ev = feed(reply(text="Usage Policy"), refusal=None)
    assert ev == []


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
        self.row = dict(id=id, window=window, index=index, cmd=cmd, path=path, pid=pid, role=role)
        self.typed = ""
        self.busy = False
        self.screen = None      # a fixed screen instead of the rendered one
        self.swallow = 0        # how many type() calls get lost


class FakeTmux:
    def __init__(self, *panes, on_submit=None):
        self.list = list(panes)
        self.submitted = []
        self.on_submit = on_submit
        self.procs = []

    def _p(self, pane):
        return next(p for p in self.list if p.row["id"] == pane)

    def panes(self):
        return [dict(p.row) for p in self.list]

    def capture(self, pane):
        p = self._p(pane)
        if p.screen is not None:
            return p.screen
        return BUSY.replace("❯\xa0", "❯\xa0" + p.typed) if p.busy else screen(typed=p.typed)

    def type(self, pane, text):
        p = self._p(pane)
        if p.swallow:
            p.swallow -= 1
        else:
            p.typed += text
        return True

    def key(self, pane, key):
        p = self._p(pane)
        if key == "C-u":
            p.typed = ""
        elif key == "Enter" and p.typed:
            text, p.typed = p.typed, ""
            self.submitted.append(text)
            if self.on_submit:
                self.on_submit(text)
        return True

    def processes(self):
        return self.procs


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

    def __init__(self, tmp_path, history="", **cfg):
        self.dir = tmp_path / "transcripts"
        self.dir.mkdir()
        self.file = self.dir / "s0.jsonl"
        self.file.write_text(history)
        self.n = 0
        self.clock = Clock()
        self.pane = FakePane()
        self.tmux = FakeTmux(self.pane, on_submit=self._submitted)
        self.notes, self.logs = [], []
        self.on_prompt = lambda text: self.write(turn())
        self.cfg = wd.Config(session_dir=Path("/work/session"), project_dir=self.dir, **cfg)
        self.wd = wd.Watchdog(self.cfg, clock=self.clock, tmux=self.tmux, out=self.logs.append,
                              notify=lambda event, text: self.notes.append((event, text)))
        self.start = self.clock.now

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
    assert r.sent[2].startswith("Resumed after an automatic /clear (context 350000")
    assert r.file.name == "s1.jsonl" and r.wd.phase == wd.ARMED
    assert r.notes == []  # routine clears are not announced


def test_over_budget_mid_turn_waits_for_the_turn_to_end(tmp_path):
    r = Rig(tmp_path)
    r.run(60, [(1, lambda: r.write(prompt(), tool_use(ctx=OVER), tool_result(), tool_use()))])
    assert r.sent == []
    r.run(30, [(1, lambda: r.write(tool_result(), reply("end_turn"), turn_end()))])
    assert len(r.sent) >= 1 and is_warning(r.sent[0])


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
    r.run(40, [(1, lambda: r.write(prompt(), reply(text="I'm unable to respond to this request."),
                                   turn_end()))])
    assert is_warning(r.sent[0]) and r.sent[1] == "/clear"
    assert [e for e, _ in r.notes] == ["forced-clear"]


def test_idle_clear_needs_time_and_turns(tmp_path):
    r = Rig(tmp_path, history=turn(), idle_sec=600)
    r.run(1200)
    assert r.sent == []  # one turn since the clear: nothing to gain
    r.run(700, [(1, lambda: r.write(turn()))])
    assert is_warning(r.sent[0]) and "idle 6" in r.sent[0]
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
    assert wd.find_pane(binding(pane="%3"), t) == ("%3", "")
    assert wd.find_pane(binding(window="bot"), t) == ("%1", "")
    assert wd.find_pane(binding(window="bot", pane_cmd="bash", pane_index="1"), t) == ("%2", "")
    assert wd.find_pane(binding(), t) == ("%1", "")  # by cwd
    t.list.append(FakePane("%4", window="dup", path="/work/session"))
    pane, why = wd.find_pane(binding(), t)
    assert pane is None and "refusing to guess" in why
    assert wd.find_pane(binding(pane="%9"), t)[0] is None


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
