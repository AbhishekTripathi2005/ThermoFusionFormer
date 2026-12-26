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


def test_render_demo_mode(monkeypatch):
    monkeypatch.setenv('THERMOFUSION_DEMO_ONLY','1')
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py'),default_timeout=120).run()
    assert not app.exception
    assert any('hosted edition' in item.value for item in app.info)
    app.sidebar.radio[0].set_value('Temporal Sampling').run()
    assert not app.exception
    assert 'Learned Gumbel' not in app.selectbox[0].options


def test_render_live_mode(monkeypatch):
    from src.model_files import missing_onnx_files
    if missing_onnx_files():
        pytest.skip('Authorized ONNX export absent')
    monkeypatch.setenv('THERMOFUSION_ONNX_MODE','1')
    monkeypatch.setenv('THERMOFUSION_DEMO_ONLY','0')
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py'),default_timeout=120).run()
    assert not app.exception
    assert any('Live model' in item.value for item in app.success)
    assert 'Live checkpoint inference' in app.radio[0].options or any('Live checkpoint inference' in item.options for item in app.radio)
