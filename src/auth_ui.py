"""Sign-in, account registration, and session management for Streamlit."""
import os
import time

import streamlit as st

from .auth import AccountError, AccountStore


SESSION_SECONDS = 8 * 60 * 60


@st.cache_resource
def account_store(database_url, sqlite_path):
    return AccountStore(database_url, sqlite_path)


def sign_in(user):
    st.session_state.clear()
    st.session_state['auth_user'] = {'name': user.name, 'email': user.email, 'issued_at': time.time()}
    st.rerun()


def sign_out():
    st.session_state.clear()
    st.rerun()


def require_user():
    database_url = os.environ.get('DATABASE_URL')
    # Keep the existing hosted dashboard available until its account database
    # is connected. Local development always uses the SQLite account store.
    if os.getenv('RENDER') == 'true' and not database_url:
        return None
    user = st.session_state.get('auth_user')
    if user and time.time() - user['issued_at'] < SESSION_SECONDS:
        return user
    if user:
        st.session_state.clear()

    st.markdown('''<style>
    [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {display:none;}
    .auth-brand {background:linear-gradient(145deg,#142d48,#142236);border:1px solid #34526b;
      border-radius:18px; padding:36px;min-height:365px;}
    .auth-brand h1 {color:#e5eff8;font-size:clamp(1.2rem,3vw,2.5rem);line-height:1.1;margin:.8rem 0;overflow-wrap:normal;}
    .auth-brand p {color:#b4cbdf;line-height:1.65;font-size:1.05rem;}
    .auth-brand .auth-kicker {color:#5ce0ea;letter-spacing:.13em;font-size:.8rem;font-weight:700;}
    .auth-brand .auth-accent {width:52px;height:4px;background:#5ce0ea;border-radius:6px;margin:24px 0;}
    @media (max-width:900px) {.auth-brand {padding:24px;} }
    </style>''', unsafe_allow_html=True)
    left, right = st.columns([1, 1], gap='large', vertical_alignment='center')
    with left:
        st.markdown('''<div class="auth-brand"><span class="auth-kicker">KIET · COMPUTER VISION RESEARCH</span>
        <h1>ThermoFusionFormer</h1><div class="auth-accent"></div>
        <p>Gap-Conditioned Temporal Triplet Selection for Infrared UAV Small-Object Detection.</p>
        <p>Sign in to access live detection, temporal analysis, and research results.</p></div>''', unsafe_allow_html=True)

    with right:
        with st.container(border=True):
            st.subheader('Welcome')
            view = st.radio('Account', ['Sign in', 'Sign up'], horizontal=True, label_visibility='collapsed', key='auth_view')
            try:
                store = account_store(database_url, os.getenv('THERMOFUSION_AUTH_SQLITE'))
            except Exception:
                st.error('The account service is temporarily unavailable. Please try again.')
                st.stop()

            if view == 'Sign in':
                with st.form('sign_in_form', clear_on_submit=True):
                    email = st.text_input('Email address', max_chars=254)
                    password = st.text_input('Password', type='password', max_chars=128)
                    submitted = st.form_submit_button('Sign in', type='primary', width='stretch')
                if submitted:
                    try:
                        account = store.authenticate(email, password)
                    except AccountError as exc:
                        st.error(str(exc))
                    except Exception:
                        st.error('Unable to sign in at the moment. Please try again.')
                    else:
                        sign_in(account)
                st.caption('New here? Select Sign up to create your account.')
            else:
                with st.form('sign_up_form', clear_on_submit=True):
                    name = st.text_input('Full name', max_chars=80)
                    email = st.text_input('Email address', max_chars=254)
                    password = st.text_input('Password', type='password', max_chars=128, help='At least 12 characters.')
                    confirmation = st.text_input('Confirm password', type='password', max_chars=128)
                    submitted = st.form_submit_button('Create account', type='primary', width='stretch')
                if submitted:
                    try:
                        if password != confirmation:
                            raise AccountError('Passwords must match.')
                        account = store.register(name, email, password)
                    except AccountError as exc:
                        st.error(str(exc))
                    except Exception:
                        st.error('Unable to create an account at the moment. Please try again.')
                    else:
                        sign_in(account)
                st.caption('Already registered? Select Sign in.')
    st.stop()
