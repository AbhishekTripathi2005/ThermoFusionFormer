from pathlib import Path
from streamlit.testing.v1 import AppTest
import pytest

@pytest.mark.parametrize('page',['Overview','Infrared UAV Detection','Temporal Sampling','Research Results','Research Analysis','Architecture','About & Documentation'])
def test_page(page):
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py'),default_timeout=120)
    app.session_state['page']=page
    app.run()
    assert not app.exception
