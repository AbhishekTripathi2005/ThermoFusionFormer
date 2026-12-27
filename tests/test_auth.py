from pathlib import Path
import sqlite3

import pytest
from streamlit.testing.v1 import AppTest

from src.auth import AccountError, AccountStore, LOGIN_ATTEMPTS


def test_register_authenticate_and_persistence(tmp_path):
    db = tmp_path / 'accounts.db'
    store = AccountStore(sqlite_path=db)
    user = store.register('Test User', '  Test@Example.invalid ', 'a-long-password-for-testing')
    assert user.email == 'test@example.invalid'
    reopened = AccountStore(sqlite_path=db)
    assert reopened.authenticate('TEST@example.invalid','a-long-password-for-testing') == user
    with pytest.raises(AccountError, match='already exists'):
        reopened.register('Duplicate',user.email,'another-long-test-password')
    with sqlite3.connect(db) as conn:
        encoded = conn.execute('SELECT password_hash FROM accounts').fetchone()[0]
    assert encoded.startswith('$argon2id$') and 'a-long-password-for-testing' not in encoded


def test_invalid_inputs_and_rate_limit(tmp_path):
    store = AccountStore(sqlite_path=tmp_path / 'accounts.db')
    with pytest.raises(AccountError):
        store.register('Test User','invalid-email','short')
    with pytest.raises(AccountError):
        store.register('Test User','tester@example.invalid','short')
    store.register('Test User','tester@example.invalid','a-long-password-for-testing')
    for _ in range(LOGIN_ATTEMPTS):
        with pytest.raises(AccountError, match='Incorrect email or password'):
            store.authenticate('tester@example.invalid','incorrect-test-password')
    with pytest.raises(AccountError, match='Too many'):
        store.authenticate('tester@example.invalid','a-long-password-for-testing')


def test_login_signup_and_logout(monkeypatch,tmp_path):
    monkeypatch.delenv('DATABASE_URL', raising=False)
    monkeypatch.delenv('RENDER', raising=False)
    monkeypatch.setenv('THERMOFUSION_AUTH_SQLITE',str(tmp_path / 'accounts.db'))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py'),default_timeout=120).run()
    assert not app.exception
    assert not app.sidebar.radio
    app.radio[0].set_value('Sign up').run()
    app.text_input[0].set_value('Demo Tester')
    app.text_input[1].set_value('demo@example.invalid')
    app.text_input[2].set_value('long-demo-password-2026')
    app.text_input[3].set_value('long-demo-password-2026')
    app.button[0].click().run()
    assert not app.exception
    assert app.sidebar.radio[0].value == 'Infrared UAV Detection'
    app.session_state['detection_result']='private-result'
    app.sidebar.button[0].click().run()
    assert not app.exception
    assert 'auth_user' not in app.session_state
    assert 'detection_result' not in app.session_state
    assert not app.sidebar.radio
    app.text_input[0].set_value('demo@example.invalid')
    app.text_input[1].set_value('long-demo-password-2026')
    app.button[0].click().run()
    assert not app.exception
    assert app.sidebar.radio[0].value == 'Infrared UAV Detection'


def test_hosted_dashboard_available_before_database_setup(monkeypatch):
    monkeypatch.setenv('RENDER','true')
    monkeypatch.delenv('DATABASE_URL',raising=False)
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py'),default_timeout=120).run()
    assert not app.exception
    assert app.sidebar.radio[0].value == 'Infrared UAV Detection'
