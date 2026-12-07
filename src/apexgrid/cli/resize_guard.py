"""
Debounced Terminal Resize Watcher & Guard
=========================================
Detects terminal dimension changes via ``shutil.get_terminal_size()`` and
debounces rapid border-dragging events before invoking a redraw callback.
Automatically disables background polling in non-TTY / piped / test runs.
"""

from __future__ import annotations

import shutil
import sys
import threading
import time
from typing import Callable, Optional, Tuple

DEFAULT_DEBOUNCE_SECONDS = 1.9
DEFAULT_POLL_INTERVAL = 0.2


def is_interactive_tty() -> bool:
    """Return True only when both stdin and stdout are attached to an interactive TTY."""
    try:
        stdin_tty = bool(hasattr(sys.stdin, "isatty") and sys.stdin.isatty())
        stdout_tty = bool(hasattr(sys.stdout, "isatty") and sys.stdout.isatty())
        return stdin_tty and stdout_tty
    except Exception:
        return False


def get_current_terminal_size(fallback: Tuple[int, int] = (80, 24)) -> Tuple[int, int]:
    """Query current terminal dimensions ``(columns, lines)`` dynamically."""
    try:
        size = shutil.get_terminal_size(fallback=fallback)
        cols = int(size.columns) if int(size.columns) > 0 else fallback[0]
        rows = int(size.lines) if int(size.lines) > 0 else fallback[1]
        return (cols, rows)
    except Exception:
        return fallback


class TerminalResizeWatcher:
    """Tracks ``(columns, lines)`` and debounces resize callbacks until settled."""

    def __init__(
        self,
        debounce_seconds: float = DEFAULT_DEBOUNCE_SECONDS,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        on_resize: Optional[Callable[[Tuple[int, int]], None]] = None,
        size_provider: Optional[Callable[[], Tuple[int, int]]] = None,
        time_provider: Optional[Callable[[], float]] = None,
    ) -> None:
        self.debounce_seconds = max(0.0, float(debounce_seconds))
        self.poll_interval = max(0.02, float(poll_interval))
        self.on_resize = on_resize
        self._size_provider = size_provider or get_current_terminal_size
        self._time_provider = time_provider or time.monotonic

        self._last_committed_size: Tuple[int, int] = self._read_size()
        self._pending_size: Optional[Tuple[int, int]] = None
        self._pending_since: Optional[float] = None

    def _read_size(self) -> Tuple[int, int]:
        try:
            cols, rows = self._size_provider()
            return (int(cols), int(rows))
        except Exception:
            return (80, 24)

    @property
    def last_size(self) -> Tuple[int, int]:
        """Most recently committed ``(columns, lines)`` tuple."""
        return self._last_committed_size

    def reset(self) -> None:
        """Sync committed size to current dimensions and clear any pending debounce."""
        self._last_committed_size = self._read_size()
        self._pending_size = None
        self._pending_since = None

    def poll_once(self) -> Optional[Tuple[int, int]]:
        """
        Check for terminal dimension changes once.

        Returns the new ``(columns, lines)`` tuple when a resize has remained
        stable for ``debounce_seconds`` (and invokes ``on_resize``), otherwise
        returns ``None``.
        """
        current = self._read_size()
        now = float(self._time_provider())

        if current == self._last_committed_size:
            self._pending_size = None
            self._pending_since = None
            return None

        if self._pending_size != current:
            # New intermediate size during active dragging: restart debounce timer.
            self._pending_size = current
            self._pending_since = now
            return None

        if self._pending_since is not None and (now - self._pending_since) >= self.debounce_seconds:
            self._last_committed_size = current
            self._pending_size = None
            self._pending_since = None
            if self.on_resize is not None:
                self.on_resize(current)
            return current

        return None


class ResizeMonitor:
    """
    Context manager that runs a daemon resize-polling thread while waiting on
    interactive TTY input, and becomes a safe no-op in non-TTY / test runs.
    """

    def __init__(
        self,
        on_resize: Optional[Callable[[Tuple[int, int]], None]],
        debounce_seconds: float = DEFAULT_DEBOUNCE_SECONDS,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        force_tty: Optional[bool] = None,
        size_provider: Optional[Callable[[], Tuple[int, int]]] = None,
        time_provider: Optional[Callable[[], float]] = None,
    ) -> None:
        self.on_resize = on_resize
        self.debounce_seconds = debounce_seconds
        self.poll_interval = poll_interval
        self.force_tty = force_tty
        self.watcher = TerminalResizeWatcher(
            debounce_seconds=debounce_seconds,
            poll_interval=poll_interval,
            on_resize=on_resize,
            size_provider=size_provider,
            time_provider=time_provider,
        )
        self._stop_event = threading.Event()
        self._render_lock = threading.Lock()
        self._active = False
        self._thread: Optional[threading.Thread] = None

    @property
    def is_active(self) -> bool:
        """Whether background resize monitoring is active for this context."""
        return self._thread is not None

    def _run_loop(self) -> None:
        while not self._stop_event.wait(self.watcher.poll_interval):
            with self._render_lock:
                if not self._active or self._stop_event.is_set():
                    return
                try:
                    self.watcher.poll_once()
                except Exception:
                    # Never crash a background UI helper thread.
                    pass

    def __enter__(self) -> "ResizeMonitor":
        tty_ok = is_interactive_tty() if self.force_tty is None else bool(self.force_tty)
        if tty_ok and self.on_resize is not None:
            self._stop_event.clear()
            with self._render_lock:
                self._active = True
            self._thread = threading.Thread(
                target=self._run_loop,
                name="apexgrid-resize-monitor",
                daemon=True,
            )
            self._thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._stop_event.set()
        with self._render_lock:
            self._active = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
