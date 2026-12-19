from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_ROOT = Path(__file__).resolve().parents[1]


def test_pareto_user_guide_is_always_available() -> None:
    app = AppTest.from_file(str(APP_ROOT / "app.py"), default_timeout=30).run()
    assert not app.button(key="pareto_nav_guide").disabled
    app.button(key="pareto_nav_guide").click().run()
    rendered = "\n".join(markdown.value for markdown in app.markdown)
    assert "Complete User Guide" in rendered
    assert "Worked use case" in rendered
    assert "99 unique molecules" in rendered


def test_pareto_ui_runs_notebook_workflow_end_to_end() -> None:
    app = AppTest.from_file(str(APP_ROOT / "app.py"), default_timeout=30).run()
    assert not app.exception
    assert app.button(key="pareto_nav_mutations").disabled

    app.session_state["pareto_section"] = "Seed & Oracle"
    app.run()
    app.button(key="pareto_use_notebook_seed").click().run()
    assert app.session_state["pareto_seed_name"] == "Ibuprofen"
    assert not app.button(key="pareto_nav_mutations").disabled

    app.button(key="pareto_nav_mutations").click().run()
    app.button(key="pareto_generate_pool").click().run()
    assert int(app.session_state["pareto_pool"]["kept"].sum()) >= 8
    assert not app.button(key="pareto_nav_surrogate").disabled

    app.button(key="pareto_nav_surrogate").click().run()
    app.button(key="pareto_run_surrogate").click().run()
    assert len(app.session_state["pareto_surrogate"]["metrics"]) == 5
    assert not app.button(key="pareto_nav_front").disabled

    app.button(key="pareto_nav_front").click().run()
    app.button(key="pareto_calculate_front").click().run()
    assert bool(app.session_state["pareto_front"]["on_front"].any())
    assert not app.button(key="pareto_nav_loop").disabled

    app.button(key="pareto_nav_loop").click().run()
    app.button(key="pareto_run_loop").click().run()
    assert app.session_state["pareto_section"] == "Results"
    assert not app.session_state["pareto_loop"]["history"].empty
    assert not app.exception
