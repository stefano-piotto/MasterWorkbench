from pathlib import Path

from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().parents[1] / "app.py"


def test_seed_preset_callback_updates_keyed_widget_without_exception():
    app = AppTest.from_file(str(APP)).run(timeout=30)
    app.radio[0].set_value("Design lab").run(timeout=30)

    naproxen = next(button for button in app.button if button.label == "Naproxen")
    naproxen.click().run(timeout=30)

    assert app.text_area[0].value == "COc1ccc2cc(C(C)C(=O)O)ccc2c1"
    assert not app.exception


def test_docking_page_opens_without_registered_target():
    app = AppTest.from_file(str(APP)).run(timeout=30)
    app.radio[0].set_value("Docking").run(timeout=30)

    assert not app.exception
    assert any("No receptor targets" in item.value for item in app.info)
