"""Account storage and password verification for the research application."""
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import re
import sqlite3
import threading
import time

from argon2 import PasswordHasher
from argon2.exceptions import VerificationError


ROOT = Path(__file__).resolve().parents[1]
PASSWORD_HASHER = PasswordHasher(time_cost=2, memory_cost=19456, parallelism=1, hash_len=32, salt_len=16)
HASH_LOCK = threading.Lock()
LOGIN_WINDOW = 15 * 60
LOGIN_ATTEMPTS = 5


class AccountError(ValueError):
    """A user-facing account validation or authentication error."""


@dataclass(frozen=True)
class User:
    email: str
    name: str


def normalize_email(email):
    email = email.strip().lower()
    if len(email) > 254 or not re.fullmatch(r'[^\s@]+@[^\s@]+\.[^\s@]+', email):
        raise AccountError('Enter a valid email address.')
    return email


def validate_password(password):
    if not 12 <= len(password) <= 128:
        raise AccountError('Use a password between 12 and 128 characters.')


def hash_password(password):
    with HASH_LOCK:
        return PASSWORD_HASHER.hash(password)


@lru_cache(maxsize=1)
def dummy_hash():
    return hash_password('nonexistent-account-' + os.urandom(16).hex())


def verify_password(encoded, password):
    with HASH_LOCK:
        try:
            return PASSWORD_HASHER.verify(encoded, password)
        except VerificationError:
            return False


class AccountStore:
    def __init__(self, database_url=None, sqlite_path=None):
        self.database_url = database_url
        self.sqlite_path = Path(sqlite_path or ROOT / '.runtime' / 'accounts.sqlite3')
        self.placeholder = '%s' if database_url else '?'
        if not database_url:
            self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as conn:
            conn.execute('''CREATE TABLE IF NOT EXISTS accounts (
                email TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                created_at BIGINT NOT NULL
            )''')
            conn.execute('''CREATE TABLE IF NOT EXISTS account_login_attempts (
                email TEXT PRIMARY KEY,
                window_start BIGINT NOT NULL,
                attempts INTEGER NOT NULL
            )''')

    @contextmanager
    def connection(self):
        if self.database_url:
            import psycopg
            conn = psycopg.connect(self.database_url, connect_timeout=10)
        else:
            conn = sqlite3.connect(str(self.sqlite_path), timeout=10)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def query(self, conn, statement, parameters=()):
        return conn.execute(statement.replace('?', self.placeholder), parameters)

    def register(self, name, email, password):
        name = name.strip()
        if not 2 <= len(name) <= 80:
            raise AccountError('Enter a name between 2 and 80 characters.')
        email = normalize_email(email)
        validate_password(password)
        encoded = hash_password(password)
        with self.connection() as conn:
            inserted = self.query(conn, '''INSERT INTO accounts (email, name, password_hash, created_at)
                VALUES (?, ?, ?, ?) ON CONFLICT(email) DO NOTHING''',
                (email, name, encoded, int(time.time())))
            if inserted.rowcount != 1:
                raise AccountError('An account with this email already exists. Sign in instead.')
        return User(email=email, name=name)

    def reserve_login_attempt(self, email, now):
        cutoff = now - LOGIN_WINDOW
        with self.connection() as conn:
            result = self.query(conn, '''INSERT INTO account_login_attempts (email, window_start, attempts)
                VALUES (?, ?, 1) ON CONFLICT(email) DO UPDATE SET
                    attempts = CASE WHEN account_login_attempts.window_start <= ? THEN 1 ELSE account_login_attempts.attempts + 1 END,
                    window_start = CASE WHEN account_login_attempts.window_start <= ? THEN excluded.window_start ELSE account_login_attempts.window_start END
                RETURNING attempts''', (email, now, cutoff, cutoff)).fetchone()
            # Remove stale entries, including attempted nonexistent accounts.
            self.query(conn, 'DELETE FROM account_login_attempts WHERE window_start <= ?', (cutoff,))
        if result[0] > LOGIN_ATTEMPTS:
            raise AccountError('Too many sign-in attempts. Please try again in 15 minutes.')

    def authenticate(self, email, password):
        email = normalize_email(email)
        if not password or len(password) > 128:
            raise AccountError('Incorrect email or password.')
        self.reserve_login_attempt(email, int(time.time()))
        with self.connection() as conn:
            account = self.query(conn, 'SELECT name, password_hash FROM accounts WHERE email = ?', (email,)).fetchone()
        encoded = account[1] if account else dummy_hash()
        if not verify_password(encoded, password) or account is None:
            raise AccountError('Incorrect email or password.')
        with self.connection() as conn:
            self.query(conn, 'DELETE FROM account_login_attempts WHERE email = ?', (email,))
        return User(email=email, name=account[0])
