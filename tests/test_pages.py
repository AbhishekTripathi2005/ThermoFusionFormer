from pathlib import Path
from streamlit.testing.v1 import AppTest
import pytest

@pytest.mark.parametrize('page',['Infrared UAV Detection','Temporal Sampling','Research Results','Research Analysis','Architecture','About & Documentation'])
def test_page(page):
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py'),default_timeout=120)
    app.session_state['page']=page
    app.run()
    assert not app.exception


def test_navigation_and_research_scope():
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py'),default_timeout=120)
    app.session_state['page']='Overview'
    app.run()
    assert not app.exception
    assert app.sidebar.radio[0].value == 'Infrared UAV Detection'
    assert 'Overview' not in app.sidebar.radio[0].options
    app.sidebar.radio[0].set_value('Research Results').run()
    assert not app.exception
    assert '47.07%' in [metric.value for metric in app.metric]
    assert not any('YOLOv8' in heading.value for heading in app.subheader)
