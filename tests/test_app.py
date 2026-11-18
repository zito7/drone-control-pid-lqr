"""Tests de fumée de l'interface Streamlit (exécution sans navigateur)."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).parents[1] / "streamlit_app.py")


@pytest.mark.parametrize("scenario", ["Échelon", "Vent constant", "Rafale", "Cercle"])
def test_app_runs_every_scenario(scenario):
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.selectbox(key="scenario").select(scenario).run()
    assert not at.exception
    assert len(at.dataframe) >= 1


def test_app_with_single_controller():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.multiselect(key="chosen").set_value(["LQR"]).run()
    assert not at.exception


def test_app_with_no_controller():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.multiselect(key="chosen").set_value([]).run()
    assert not at.exception
    assert at.info


def test_english_version():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.button_group(key="lang").set_value("EN").run()
    assert not at.exception
    assert any("Who does best" in s.value for s in at.subheader)
    at.selectbox(key="scenario_en").select("Rafale").run()  # valeur interne en français
    assert not at.exception


def test_language_switch_keeps_choices():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.selectbox(key="scenario").select("Cercle").run()
    at.multiselect(key="chosen").set_value(["LQR"]).run()
    at.button_group(key="lang").set_value("EN").run()
    assert at.selectbox(key="scenario_en").value == "Cercle"
    assert at.multiselect(key="chosen_en").value == ["LQR"]
    at.button_group(key="lang").set_value("FR").run()
    assert at.selectbox(key="scenario").value == "Cercle"
    assert not at.exception


def test_no_github_mention_in_header():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert all("GitHub" not in c.value for c in at.caption)
