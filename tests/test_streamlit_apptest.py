"""Functional Streamlit AppTest suite for Codveda Data Science Studio (Real CPU Inference)."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_FILE = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")


def test_codveda_apptest_initial_render_and_real_iris_prediction():
    at = AppTest.from_file(APP_FILE, default_timeout=30)
    at.run()
    assert not at.exception
    assert any("Codveda Technologies" in t.value for t in at.title)
    # Trigger real Iris SVM prediction button
    pred_buttons = [b for b in at.button if "Run Live Iris Prediction" in b.label]
    assert len(pred_buttons) == 1
    pred_buttons[0].click().run()
    assert not at.exception
    assert any("Predicted Species:" in s.value for s in at.success)


def test_codveda_apptest_preset_button_and_repeated_interaction():
    at = AppTest.from_file(APP_FILE, default_timeout=30)
    at.run()
    setosa_btn = [b for b in at.button if "Setosa Example" in b.label][0]
    setosa_btn.click().run()
    assert not at.exception
    pred_btn = [b for b in at.button if "Run Live Iris Prediction" in b.label][0]
    pred_btn.click().run()
    assert not at.exception
    assert any("Setosa" in s.value for s in at.success)
