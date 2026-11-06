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
