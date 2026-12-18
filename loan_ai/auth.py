import hashlib
import hmac
import os
import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from loan_ai.config import AUTH_DB_PATH

_USERNAME_PATTERN = re.compile(r"[A-Za-z0-9_.-]{3,32}\Z")
_PIN_PATTERN = re.compile(r"[0-9]{6}\Z")
_PASSWORD_MIN_LENGTH = 6
_PASSWORD_MAX_LENGTH = 8
_SCRYPT_N = 2**14
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_KEY_LENGTH = 64
_RESET_MAX_ATTEMPTS = 5
_RESET_LOCK_SECONDS = 15 * 60


class AuthError(ValueError):
    """An expected registration input or account conflict."""


def _normalize_username(username: str) -> str:
    normalized = username.strip()
    if not _USERNAME_PATTERN.fullmatch(normalized):
        raise AuthError("Username must be 3–32 characters: letters, numbers, '.', '_' or '-'.")
    return normalized.casefold()


def _hash_password(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_KEY_LENGTH,
    )


def _validate_password(password: str) -> None:
    if not _PASSWORD_MIN_LENGTH <= len(password) <= _PASSWORD_MAX_LENGTH:
        raise AuthError(
            f"Password must be between {_PASSWORD_MIN_LENGTH} and {_PASSWORD_MAX_LENGTH} characters."
        )


def _initialize_user_store(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                username TEXT PRIMARY KEY,
                password_salt BLOB NOT NULL,
                password_hash BLOB NOT NULL,
                reset_pin_salt BLOB,
                reset_pin_hash BLOB,
                reset_failed_attempts INTEGER NOT NULL DEFAULT 0,
                reset_locked_until INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        columns = {
            row[1] for row in connection.execute("PRAGMA table_info(users)").fetchall()
        }
        migrations = {
            "reset_pin_salt": "BLOB",
            "reset_pin_hash": "BLOB",
            "reset_failed_attempts": "INTEGER NOT NULL DEFAULT 0",
            "reset_locked_until": "INTEGER NOT NULL DEFAULT 0",
        }
        for column, definition in migrations.items():
            if column not in columns:
                connection.execute(f"ALTER TABLE users ADD COLUMN {column} {definition}")
        connection.commit()


def register_user(username: str, password: str, reset_pin: str, db_path: Path = AUTH_DB_PATH) -> str:
    normalized = _normalize_username(username)
    _validate_password(password)
    if not _PIN_PATTERN.fullmatch(reset_pin):
        raise AuthError("Reset PIN must contain exactly 6 digits.")

    salt = os.urandom(16)
    password_hash = _hash_password(password, salt)
    reset_pin_salt = os.urandom(16)
    reset_pin_hash = _hash_password(reset_pin, reset_pin_salt)
    _initialize_user_store(db_path)
    try:
        with closing(sqlite3.connect(db_path)) as connection:
            with connection:
                connection.execute(
                    """
                    INSERT INTO users (
                        username, password_salt, password_hash, reset_pin_salt, reset_pin_hash
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (normalized, salt, password_hash, reset_pin_salt, reset_pin_hash),
                )
    except sqlite3.IntegrityError:
        raise AuthError("That username is already registered.") from None
    return normalized


def login_user(username: str, password: str, db_path: Path = AUTH_DB_PATH) -> bool:
    try:
        normalized = _normalize_username(username)
    except AuthError:
        return False
    if not password or len(password) > 1_024:
        return False

    _initialize_user_store(db_path)
    with closing(sqlite3.connect(db_path)) as connection:
        row = connection.execute(
            "SELECT password_salt, password_hash FROM users WHERE username = ?",
            (normalized,),
        ).fetchone()
    if row is None:
        return False
    salt, expected_hash = row
    return hmac.compare_digest(_hash_password(password, salt), expected_hash)


def has_reset_pin(username: str, db_path: Path = AUTH_DB_PATH) -> bool:
    try:
        normalized = _normalize_username(username)
    except AuthError:
        return False

    _initialize_user_store(db_path)
    with closing(sqlite3.connect(db_path)) as connection:
        row = connection.execute(
            "SELECT reset_pin_hash FROM users WHERE username = ?",
            (normalized,),
        ).fetchone()
    return row is not None and row[0] is not None


def update_account_security(
    username: str,
    current_password: str,
    new_password: str,
    reset_pin: str,
    db_path: Path = AUTH_DB_PATH,
) -> bool:
    _validate_password(new_password)
    if not _PIN_PATTERN.fullmatch(reset_pin):
        raise AuthError("Reset PIN must contain exactly 6 digits.")
    try:
        normalized = _normalize_username(username)
    except AuthError:
        return False

    _initialize_user_store(db_path)
    with closing(sqlite3.connect(db_path)) as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT password_salt, password_hash FROM users WHERE username = ?",
            (normalized,),
        ).fetchone()
        if row is None:
            connection.rollback()
            return False

        current_salt, current_hash = row
        if not hmac.compare_digest(_hash_password(current_password, current_salt), current_hash):
            connection.rollback()
            return False

        password_salt = os.urandom(16)
        password_hash = _hash_password(new_password, password_salt)
        reset_pin_salt = os.urandom(16)
        reset_pin_hash = _hash_password(reset_pin, reset_pin_salt)
        connection.execute(
            """
            UPDATE users
            SET password_salt = ?, password_hash = ?,
                reset_pin_salt = ?, reset_pin_hash = ?,
                reset_failed_attempts = 0, reset_locked_until = 0
            WHERE username = ?
            """,
            (password_salt, password_hash, reset_pin_salt, reset_pin_hash, normalized),
        )
        connection.commit()
        return True


def reset_password(
    username: str,
    reset_pin: str,
    new_password: str,
    db_path: Path = AUTH_DB_PATH,
) -> bool:
    _validate_password(new_password)
    try:
        normalized = _normalize_username(username)
    except AuthError:
        return False
    if not _PIN_PATTERN.fullmatch(reset_pin):
        return False

    _initialize_user_store(db_path)
    now = int(time.time())
    with closing(sqlite3.connect(db_path)) as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            """
            SELECT reset_pin_salt, reset_pin_hash, reset_failed_attempts, reset_locked_until
            FROM users WHERE username = ?
            """,
            (normalized,),
        ).fetchone()
        if row is None or row[0] is None or row[1] is None:
            connection.rollback()
            return False

        pin_salt, expected_pin_hash, attempts, locked_until = row
        if locked_until > now:
            connection.rollback()
            return False
        if locked_until:
            attempts = 0

        pin_matches = hmac.compare_digest(_hash_password(reset_pin, pin_salt), expected_pin_hash)
        if not pin_matches:
            attempts += 1
            new_locked_until = now + _RESET_LOCK_SECONDS if attempts >= _RESET_MAX_ATTEMPTS else 0
            connection.execute(
                """
                UPDATE users
                SET reset_failed_attempts = ?, reset_locked_until = ?
                WHERE username = ?
                """,
                (attempts, new_locked_until, normalized),
            )
            connection.commit()
            return False

        password_salt = os.urandom(16)
        password_hash = _hash_password(new_password, password_salt)
        connection.execute(
            """
            UPDATE users
            SET password_salt = ?, password_hash = ?,
                reset_failed_attempts = 0, reset_locked_until = 0
            WHERE username = ?
            """,
            (password_salt, password_hash, normalized),
        )
        connection.commit()
        return True
