"""Unit tests for debounced terminal-resize detection and automatic UI redraw."""

import os
from types import SimpleNamespace

import pytest

from apexgrid.cli import menu, terminal_ui
from apexgrid.cli.resize_guard import (
    DEFAULT_DEBOUNCE_SECONDS,
    ResizeMonitor,
    TerminalResizeWatcher,
    get_current_terminal_size,
    is_interactive_tty,
)


def test_get_current_terminal_size_tracks_shutil(monkeypatch):
    monkeypatch.setattr(
        "apexgrid.cli.resize_guard.shutil.get_terminal_size",
        lambda fallback=(80, 24): os.terminal_size((110, 38)),
    )
    assert get_current_terminal_size() == (110, 38)


def test_watcher_debounces_rapid_dragging_until_settled():
    state = {"size": (80, 24), "t": 0.0}
    triggered = []

    watcher = TerminalResizeWatcher(
        debounce_seconds=1.9,
        on_resize=triggered.append,
        size_provider=lambda: state["size"],
        time_provider=lambda: state["t"],
    )
    assert watcher.last_size == (80, 24)

    # Initial drag to (90, 24) at t=0.5 -> pending
    state["size"], state["t"] = (90, 24), 0.5
    assert watcher.poll_once() is None
    # Drag continues to (105, 30) at t=1.0 -> timer resets
    state["size"], state["t"] = (105, 30), 1.0
    assert watcher.poll_once() is None
    # Settled at (105, 30) at t=2.0 (only 1.0s elapsed < 1.9s) -> still pending
    state["t"] = 2.0
    assert watcher.poll_once() is None
    assert triggered == []
    # Settled at (105, 30) at t=3.0 (2.0s elapsed >= 1.9s) -> fires once
    state["t"] = 3.0
    assert watcher.poll_once() == (105, 30)
    assert triggered == [(105, 30)]
    assert watcher.last_size == (105, 30)


def test_watcher_cancels_if_dragged_back_to_original_size():
    sizes = [(80, 24), (100, 30), (80, 24)]
    times = [0.0, 0.5, 3.0]
    pos = {"i": 0}
    triggered = []

    def size_fn():
        return sizes[pos["i"]]

    def time_fn():
        return times[pos["i"]]

    watcher = TerminalResizeWatcher(
        debounce_seconds=DEFAULT_DEBOUNCE_SECONDS,
        on_resize=triggered.append,
        size_provider=size_fn,
        time_provider=time_fn,
    )
    pos["i"] = 1
    assert watcher.poll_once() is None
    pos["i"] = 2
    assert watcher.poll_once() is None
    assert triggered == []


def test_non_tty_guard_prevents_background_thread(monkeypatch):
    monkeypatch.setattr("apexgrid.cli.resize_guard.sys.stdin", SimpleNamespace(isatty=lambda: False))
    monkeypatch.setattr("apexgrid.cli.resize_guard.sys.stdout", SimpleNamespace(isatty=lambda: True))
    assert is_interactive_tty() is False

    with ResizeMonitor(on_resize=lambda _sz: None, poll_interval=0.02) as mon:
        assert mon.is_active is False


def test_prompt_choice_with_on_resize_does_not_block_in_non_tty(monkeypatch):
    monkeypatch.setattr("apexgrid.cli.resize_guard.sys.stdin", SimpleNamespace(isatty=lambda: False))
    monkeypatch.setattr("apexgrid.cli.resize_guard.sys.stdout", SimpleNamespace(isatty=lambda: False))
    monkeypatch.setattr("builtins.input", lambda _prompt="": "2")

    called = []
    res = terminal_ui.prompt_choice(
        "Select option",
        ["1", "2", "0"],
        default="1",
        on_resize=lambda sz: called.append(sz),
    )
    assert res == "2"
    assert called == []


def test_dynamic_width_queries_reflect_resize(monkeypatch):
    current = {"cols": 60, "rows": 24}
    monkeypatch.setattr(
        "apexgrid.cli.terminal_ui.shutil.get_terminal_size",
        lambda fallback=(80, 24): os.terminal_size((current["cols"], current["rows"])),
    )
    assert terminal_ui.get_terminal_width() == 60
    narrow_div = terminal_ui.format_menu_divider("Core")

    current["cols"] = 100
    assert terminal_ui.get_terminal_width() == 100
    wide_div = terminal_ui.format_menu_divider("Core")
    assert len(wide_div) > len(narrow_div)


def test_interactive_menu_run_hooks_on_resize(tmp_path, monkeypatch):
    m = menu.InteractiveMenu(root_dir=tmp_path)
    captured = {}

    monkeypatch.setattr(menu, "clear_screen", lambda: None)
    monkeypatch.setattr(menu, "print_banner", lambda **kwargs: None)

    def fake_prompt(prompt_text, valid_choices, default=None, on_resize=None):
        captured["on_resize"] = on_resize
        return "0"

    monkeypatch.setattr(menu, "prompt_choice", fake_prompt)
    with pytest.raises(SystemExit) as exc:
        m.run()
    assert exc.value.code == 0
    assert callable(captured["on_resize"])


def test_prompt_int_str_confirm_accept_on_resize_non_tty(monkeypatch):
    monkeypatch.setattr("apexgrid.cli.resize_guard.sys.stdin", SimpleNamespace(isatty=lambda: False))
    monkeypatch.setattr("apexgrid.cli.resize_guard.sys.stdout", SimpleNamespace(isatty=lambda: False))

    answers = iter(["7", "monza", "y"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))

    called = []
    assert terminal_ui.prompt_int("Enter round", min_val=1, max_val=24, on_resize=called.append) == 7
    assert terminal_ui.prompt_str("Enter track", on_resize=called.append) == "monza"
    assert terminal_ui.prompt_confirm("Proceed?", on_resize=called.append) is True
    assert called == []


def test_prompt_with_resize_reprints_prompt_on_settled_resize(monkeypatch, capsys):
    triggered = []

    class FakeResizeMonitor:
        def __init__(self, on_resize=None, **kwargs):
            self.on_resize = on_resize

        def __enter__(self):
            if self.on_resize is not None:
                self.on_resize((110, 32))
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            pass

    monkeypatch.setattr(terminal_ui, "ResizeMonitor", FakeResizeMonitor)
    monkeypatch.setattr("builtins.input", lambda _prompt="": "42")

    res = terminal_ui.prompt_int("Enter year", min_val=1, max_val=100, on_resize=triggered.append)
    assert res == 42
    assert triggered == [(110, 32)]
    out = capsys.readouterr().out
    assert "Enter year" in out


def test_submenu_view_outputs_and_browse_wire_on_resize(tmp_path, monkeypatch):
    m = menu.InteractiveMenu(root_dir=tmp_path)
    track_dir = m.data_manager.outputs_dir / "monza"
    track_dir.mkdir(parents=True)
    (track_dir / "pred.csv").write_text("a,b\n1,2\n", encoding="utf-8")

    monkeypatch.setattr(menu, "clear_screen", lambda: None)
    monkeypatch.setattr(menu, "print_banner", lambda **kwargs: None)
    monkeypatch.setattr(menu, "print_header", lambda *args, **kwargs: None)

    hooks = []

    def fake_prompt(prompt_text, valid_choices, default=None, on_resize=None):
        hooks.append((prompt_text, on_resize))
        if prompt_text == "Select circuit folder":
            return "1" if len(hooks) == 1 else "0"
        return "0"

    monkeypatch.setattr(menu, "prompt_choice", fake_prompt)
    m.menu_view_outputs()

    assert len(hooks) >= 2
    assert all(callable(cb) for _, cb in hooks)

