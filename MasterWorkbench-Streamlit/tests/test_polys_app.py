from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_ROOT = Path(__file__).resolve().parents[1]


def test_polys_user_guide_is_always_available() -> None:
    app = AppTest.from_file(str(APP_ROOT / "app.py"), default_timeout=30).run()
    assert not app.button(key="poly_nav_guide").disabled
    app.button(key="poly_nav_guide").click().run()
    rendered = "\n".join(markdown.value for markdown in app.markdown)
    assert "Polys — Complete User Guide" in rendered
    assert "Worked use case" in rendered


def test_polys_ui_runs_complete_synthetic_workflow() -> None:
    app = AppTest.from_file(str(APP_ROOT / "app.py"), default_timeout=30).run()
    assert not app.exception
    assert app.button(key="poly_nav_contacts").disabled

    app.button(key="poly_nav_data").click().run()
    app.session_state["poly_primary_cutoff_0"] = 0.01
    app.session_state["poly_cutoffs_text_0"] = ""
    app.button(key="poly_load_synthetic").click().run()
    assert len(app.session_state["poly_data"]["distances"]) == 1800
    assert not app.button(key="poly_nav_contacts").disabled

    app.button(key="poly_nav_contacts").click().run()
    revision = app.session_state["poly_data_revision"]
    assert app.number_input(key=f"poly_primary_cutoff_{revision}").value == 0.55
    assert app.text_input(key=f"poly_cutoffs_text_{revision}").value == "0.45, 0.55, 0.65"
    app.button(key="poly_run_contacts").click().run()
    assert app.session_state["poly_contacts"]["contact_data"]["matrices"].shape == (120, 6, 6)
    assert not app.button(key="poly_nav_dynamics").disabled

    app.button(key="poly_nav_dynamics").click().run()
    app.button(key="poly_run_dynamics").click().run()
    assert len(app.session_state["poly_dynamics"]["turnover_series"]) == 119
    assert not app.button(key="poly_nav_symbols").disabled

    app.button(key="poly_nav_symbols").click().run()
    app.button(key="poly_run_symbols").click().run()
    assert len(app.session_state["poly_symbols"]["symbolic_sequences"]) == 714
    assert not app.button(key="poly_nav_validation").disabled

    app.button(key="poly_nav_validation").click().run()
    app.button(key="poly_run_validation").click().run()
    assert len(app.session_state["poly_validation"]["null_distribution"]) == 200
    assert not app.button(key="poly_nav_results").disabled

    app.button(key="poly_nav_results").click().run()
    assert app.button(key="poly_start_new_session")
    assert not app.exception
