from streamlit.testing.v1 import AppTest


def test_dashboard_renders_without_errors():
    at = AppTest.from_file("../app.py", default_timeout=180).run()
    assert not at.exception
    assert at.title[0].value.startswith("🎯 Customer Segments")
    labels = [m.label for m in at.metric]
    assert "Revenue from top 20% of customers" in labels
    assert "Buy-again AUC" in labels


def test_segment_picker_and_lookup():
    at = AppTest.from_file("../app.py", default_timeout=180).run()
    at.selectbox[0].set_value("Champions").run()
    at.number_input[0].set_value(7).run()
    assert not at.exception
