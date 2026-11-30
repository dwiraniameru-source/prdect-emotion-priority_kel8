"""Tes antarmuka Streamlit terhadap API sungguhan (AppTest)."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def _app(monkeypatch, url):
    monkeypatch.setenv("API_URL", url)
    return AppTest.from_file(APP, default_timeout=120)


def test_app_renders_and_shows_model_active(live_api, monkeypatch):
    at = _app(monkeypatch, live_api).run()
    assert not at.exception
    assert any("Model aktif" in s.value for s in at.sidebar.success)


def test_single_review_flow(live_api, monkeypatch):
    at = _app(monkeypatch, live_api).run()
    at.text_area[0].input("barang rusak, penjual tidak membalas").run()
    at.button(key="btn_single").click().run()
    assert not at.exception
    assert at.metric[0].label == "Emosi"
    assert at.session_state["last"]["emotion"] in {"Anger", "Fear", "Happy", "Love", "Sadness"}


def test_empty_review_shows_warning(live_api, monkeypatch):
    at = _app(monkeypatch, live_api).run()
    at.button(key="btn_single").click().run()
    assert any("kosong" in w.value for w in at.warning)


def test_api_down_shows_friendly_error(monkeypatch):
    at = _app(monkeypatch, "http://127.0.0.1:9").run()
    assert not at.exception
    assert any("tidak aktif" in e.value for e in at.sidebar.error)
