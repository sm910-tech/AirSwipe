
import ctypes
import struct
import sys

import pytest

from gesture_engine import (
    OutputMode,
    RecordingDispatcher,
    ScrollAction,
    SwipeDirection,
    build_command,
    create_dispatcher,
    to_action,
)
from gesture_engine import actions


# 9. Scrolling action mapping --------------------------------------------------------

def test_hand_up_means_next_item_and_scrolls_down():
    cmd = build_command(SwipeDirection.UP, strength=3)
    assert cmd.action == ScrollAction.NEXT_ITEM
    assert cmd.wheel_delta == -360


def test_hand_down_means_previous_item_and_scrolls_up():
    cmd = build_command(SwipeDirection.DOWN, strength=2)
    assert cmd.action == ScrollAction.PREVIOUS_ITEM
    assert cmd.wheel_delta == 240


def test_invert_flips_mapping():
    assert to_action(SwipeDirection.UP, invert=True) == ScrollAction.PREVIOUS_ITEM
    assert build_command(SwipeDirection.UP, 1, invert=True).wheel_delta == 120


@pytest.mark.parametrize(
    "strength,expected",
    [(0, 120), (-5, 120), (1, 120), (10, 1200), (99, 1200)]
)
def test_strength_is_clamped(strength, expected):
    assert abs(build_command(SwipeDirection.DOWN, strength).wheel_delta) == expected


def test_arrow_key_mode():
    nxt = build_command(SwipeDirection.UP, mode=OutputMode.ARROW_KEYS)
    prv = build_command(SwipeDirection.DOWN, mode=OutputMode.ARROW_KEYS)

    assert (nxt.vk, prv.vk) == (actions.VK_DOWN, actions.VK_UP)
    assert nxt.wheel_delta == 0


def test_recording_dispatcher():
    d = RecordingDispatcher()

    assert d.dispatch(build_command(SwipeDirection.UP))
    assert len(d.commands) == 1


def test_non_windows_gets_null_dispatcher():
    if sys.platform != "win32":
        assert not create_dispatcher().dispatch(build_command(SwipeDirection.UP))

        with pytest.raises(OSError):
            actions.WindowsDispatcher()


def test_sendinput_structure_layout_matches_win64_abi():
    if struct.calcsize("P") == 8:
        assert ctypes.sizeof(actions.INPUT) == 40
        assert ctypes.sizeof(actions.MOUSEINPUT) == 32

    assert actions.INPUT.u.offset == (
        8 if struct.calcsize("P") == 8 else 4
    )


def test_negative_wheel_delta_encodes_as_dword():
    assert (-360) & 0xFFFFFFFF == 0xFFFFFE98


@pytest.mark.skipif(
    sys.platform != "win32",
    reason="needs the real Windows SendInput API"
)
def test_windows_sendinput_roundtrip():
    d = create_dispatcher()

    assert isinstance(d, actions.GuardedDispatcher)
    assert isinstance(d.inner, actions.WindowsDispatcher)

    # A real wheel event is injected.
    # On a headless CI desktop it may be rejected, but it must not raise.
    assert isinstance(
        d.dispatch(build_command(SwipeDirection.DOWN, 1)),
        bool
    )

    assert isinstance(
        d.dispatch(
            build_command(
                SwipeDirection.DOWN,
                mode=OutputMode.ARROW_KEYS
            )
        ),
        bool
    )
