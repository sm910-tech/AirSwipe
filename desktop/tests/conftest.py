import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(autouse=True, params=["learned", "rules"])
def engine_mode(request, monkeypatch):
    """Every test runs twice: with the bundled learned motion model and with the rule-based fallback."""
    import gesture_engine.classifier as clf_mod
    from gesture_engine.learned import default_model
    if request.param == "rules":
        monkeypatch.setattr(clf_mod, "default_model", lambda: None)
    else:
        assert default_model() is not None, "bundled motion model missing"
    return request.param
