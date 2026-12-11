"""Maps recognised swipes to scroll commands and dispatches them to the OS."""
from __future__ import annotations

import ctypes
import logging
import os
import sys
from dataclasses import dataclass
from enum import Enum
from typing import Callable, List, Optional, Protocol

from .types import SwipeDirection

log = logging.getLogger("airswipe.actions")

WHEEL_DELTA = 120
VK_UP, VK_DOWN = 0x26, 0x28


class ScrollAction(Enum):
    NEXT_ITEM = "next"          # content moves up, e.g. next Short/Reel
    PREVIOUS_ITEM = "previous"


class OutputMode(Enum):
    WHEEL = "wheel"             # mouse wheel to the window under the pointer
    ARROW_KEYS = "arrow_keys"   # Up/Down arrow keys to the focused window


@dataclass(frozen=True)
class ScrollCommand:
    action: ScrollAction
    mode: OutputMode
    wheel_delta: int = 0   # Windows convention: negative = scroll down (towards next item)
    vk: int = 0

    @property
    def label(self) -> str:
        return "Next item" if self.action == ScrollAction.NEXT_ITEM else "Previous item"


def to_action(direction: SwipeDirection, invert: bool = False) -> ScrollAction:
    """Hand up -> next item, hand down -> previous item (unless inverted)."""
    nxt = direction == SwipeDirection.UP
    if invert:
        nxt = not nxt
    return ScrollAction.NEXT_ITEM if nxt else ScrollAction.PREVIOUS_ITEM


def build_command(direction: SwipeDirection, strength: int = 3, invert: bool = False,
                  mode: OutputMode = OutputMode.WHEEL) -> ScrollCommand:
    strength = max(1, min(10, int(strength)))
    action = to_action(direction, invert)
    nxt = action == ScrollAction.NEXT_ITEM
    if mode == OutputMode.ARROW_KEYS:
        return ScrollCommand(action, mode, 0, VK_DOWN if nxt else VK_UP)
    delta = WHEEL_DELTA * strength
    return ScrollCommand(action, mode, -delta if nxt else delta, 0)


class ScrollDispatcher(Protocol):
    def dispatch(self, command: ScrollCommand) -> bool: ...


class RecordingDispatcher:
    """Test double / dry-run dispatcher."""

    def __init__(self) -> None:
        self.commands: List[ScrollCommand] = []

    def dispatch(self, command: ScrollCommand) -> bool:
        self.commands.append(command)
        return True


class NullDispatcher:
    """Used on platforms without a native backend: logs and does nothing."""

    def dispatch(self, command: ScrollCommand) -> bool:
        log.info("No native scroll backend on %s; ignoring %s", sys.platform, command.label)
        return False


# --- Windows SendInput bindings (structure layout is verified in the unit tests) ---
# Fixed-width types (Win32 LONG/DWORD/WORD are 32/32/16 bit) so the layout is verifiable anywhere.
LONG, DWORD, WORD = ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint16
ULONG_PTR = ctypes.c_size_t
INPUT_MOUSE, INPUT_KEYBOARD = 0, 1
MOUSEEVENTF_WHEEL = 0x0800
KEYEVENTF_KEYUP = 0x0002


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", LONG), ("dy", LONG), ("mouseData", DWORD),
                ("dwFlags", DWORD), ("time", DWORD),
                ("dwExtraInfo", ULONG_PTR)]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", WORD), ("wScan", WORD), ("dwFlags", DWORD),
                ("time", DWORD), ("dwExtraInfo", ULONG_PTR)]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", DWORD), ("wParamL", WORD), ("wParamH", WORD)]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", DWORD), ("u", _INPUT_UNION)]


class WindowsDispatcher:
    """Injects mouse-wheel or arrow-key events with ``SendInput`` (no extra dependency)."""

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise OSError("WindowsDispatcher only works on Windows")
        self._send = ctypes.windll.user32.SendInput  # type: ignore[attr-defined]
        self._send.argtypes = (ctypes.c_uint, ctypes.POINTER(INPUT), ctypes.c_int)
        self._send.restype = ctypes.c_uint

    def dispatch(self, command: ScrollCommand) -> bool:
        if command.mode == OutputMode.ARROW_KEYS:
            down, up = INPUT(type=INPUT_KEYBOARD), INPUT(type=INPUT_KEYBOARD)
            down.ki = KEYBDINPUT(command.vk, 0, 0, 0, 0)
            up.ki = KEYBDINPUT(command.vk, 0, KEYEVENTF_KEYUP, 0, 0)
            arr = (INPUT * 2)(down, up)
            sent = self._send(2, arr, ctypes.sizeof(INPUT))
            return sent == 2
        inp = INPUT(type=INPUT_MOUSE)
        inp.mi = MOUSEINPUT(0, 0, command.wheel_delta & 0xFFFFFFFF, MOUSEEVENTF_WHEEL, 0, 0)
        sent = self._send(1, ctypes.byref(inp), ctypes.sizeof(INPUT))
        if sent != 1:
            log.warning("SendInput failed (error %s)", ctypes.get_last_error())
        return sent == 1


class GuardedDispatcher:
    """Refuses to inject input into AirSwipe's own window.

    Arrow keys go to the *focused* window and the wheel goes to the window under the *pointer*. If that
    window is AirSwipe itself (e.g. right after pressing Start) the keys would move AirSwipe's own sliders,
    so nothing is sent and ``last_block_reason`` tells the user what to do.
    """

    def __init__(self, inner: ScrollDispatcher, focus_is_self: Callable[[], bool],
                 pointer_is_over_self: Callable[[], bool]):
        self.inner, self._focus_self, self._pointer_self = inner, focus_is_self, pointer_is_over_self
        self.last_block_reason: Optional[str] = None

    def dispatch(self, command: ScrollCommand) -> bool:
        self.last_block_reason = None
        if command.mode == OutputMode.ARROW_KEYS and self._focus_self():
            self.last_block_reason = "AirSwipe has focus. Click the app you want to scroll first."
            return False
        if command.mode == OutputMode.WHEEL and self._pointer_self():
            self.last_block_reason = "The mouse pointer is over AirSwipe. Move it over the app you want to scroll."
            return False
        ok = self.inner.dispatch(command)
        if not ok:
            self.last_block_reason = "Windows did not accept the scroll input."
        return ok


def _own_window_probes() -> "tuple[Callable[[], bool], Callable[[], bool]]":
    user32 = ctypes.windll.user32  # type: ignore[attr-defined]
    pid = os.getpid()

    def pid_of(hwnd) -> int:
        if not hwnd:
            return 0
        p = ctypes.c_ulong(0)
        user32.GetWindowThreadProcessId(ctypes.c_void_p(hwnd), ctypes.byref(p))
        return int(p.value)

    class POINT(ctypes.Structure):
        _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

    user32.GetForegroundWindow.restype = ctypes.c_void_p
    user32.WindowFromPoint.restype = ctypes.c_void_p
    user32.WindowFromPoint.argtypes = (POINT,)

    def focus_is_self() -> bool:
        return pid_of(user32.GetForegroundWindow()) == pid

    def pointer_over_self() -> bool:
        pt = POINT()
        if not user32.GetCursorPos(ctypes.byref(pt)):
            return False
        return pid_of(user32.WindowFromPoint(pt)) == pid

    return focus_is_self, pointer_over_self


def create_dispatcher() -> ScrollDispatcher:
    if sys.platform == "win32":
        focus, pointer = _own_window_probes()
        return GuardedDispatcher(WindowsDispatcher(), focus, pointer)
    return NullDispatcher()
