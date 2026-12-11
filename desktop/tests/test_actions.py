
@pytest.mark.skipif(sys.platform != "win32", reason="needs the real Windows SendInput API")
def test_windows_sendinput_roundtrip():
    d = create_dispatcher()

    assert isinstance(d, actions.GuardedDispatcher)
    assert isinstance(d.inner, actions.WindowsDispatcher)

    # A real wheel event is injected; on a headless CI desktop it may be rejected,
    # but it must not raise.
    assert isinstance(
        d.dispatch(build_command(SwipeDirection.DOWN, 1)), bool
    )
    assert isinstance(
        d.dispatch(
            build_command(SwipeDirection.DOWN, mode=OutputMode.ARROW_KEYS)
        ),
        bool,
    )
