import hashlib
import sqlite3

import pandas as pd
import pytest

from loan_ai.auth import (
    AuthError,
    has_reset_pin,
    login_user,
    register_user,
    reset_password,
    update_account_security,
)
from loan_ai.config import DEFAULT_APPLICANT
from loan_ai.safety import decision_from_probability, perturb_numeric_features, validate_applicant


def test_validation_rejects_impossible_values():
    applicant = DEFAULT_APPLICANT | {"AMT_INCOME_TOTAL": -500, "DAYS_BIRTH": -250 * 365.25}
    result = validate_applicant(applicant)
    assert not result.valid
    assert len(result.errors) == 2


@pytest.mark.parametrize(
    ("probability", "expected"),
    [(0.44, "APPROVE"), (0.45, "HUMAN REVIEW"), (0.55, "HUMAN REVIEW"), (0.56, "REJECT")],
)
def test_decision_confidence_band(probability, expected):
    assert decision_from_probability(probability) == expected


def test_perturbation_preserves_ranges():
    data = pd.DataFrame([DEFAULT_APPLICANT])
    perturbed = perturb_numeric_features(data, magnitude=0.05, seed=7)
    assert 0 <= perturbed.at[0, "EXT_SOURCE_1"] <= 1
    assert -100 * 365.25 <= perturbed.at[0, "DAYS_BIRTH"] <= -18 * 365.25


def test_registration_stores_password_and_pin_hashes_and_authenticates(tmp_path):
    db_path = tmp_path / "users.sqlite3"
    password = "abc123"
    reset_pin = "004207"

    assert register_user("  Example.User ", password, reset_pin, db_path) == "example.user"
    assert login_user("EXAMPLE.USER", password, db_path)
    assert not login_user("example.user", "wrong password", db_path)

    with sqlite3.connect(db_path) as connection:
        stored_password_hash, stored_pin_hash = connection.execute(
            "SELECT password_hash, reset_pin_hash FROM users WHERE username = ?",
            ("example.user",),
        ).fetchone()
    assert stored_password_hash != password.encode("utf-8")
    assert stored_pin_hash != reset_pin.encode("utf-8")


def test_registration_enforces_password_length_and_pin_format(tmp_path):
    db_path = tmp_path / "users.sqlite3"
    with pytest.raises(AuthError, match="between 6 and 8"):
        register_user("toosmall", "abcde", "123456", db_path)
    with pytest.raises(AuthError, match="between 6 and 8"):
        register_user("toolarge", "abcdefghi", "123456", db_path)
    register_user("eightchar", "abcdefgh", "123456", db_path)
    assert login_user("eightchar", "abcdefgh", db_path)
    with pytest.raises(AuthError, match="exactly 6 digits"):
        register_user("badpin", "abcdef", "12345x", db_path)


def test_password_reset_requires_correct_pin_and_changes_password(tmp_path):
    db_path = tmp_path / "users.sqlite3"
    register_user("example", "oldpass", "123456", db_path)

    assert not reset_password("example", "000000", "newpass", db_path)
    assert reset_password("EXAMPLE", "123456", "newpass", db_path)
    assert not login_user("example", "oldpass", db_path)
    assert login_user("example", "newpass", db_path)


def test_password_reset_locks_after_five_wrong_pins(tmp_path):
    db_path = tmp_path / "users.sqlite3"
    register_user("example", "oldpass", "123456", db_path)

    for _ in range(5):
        assert not reset_password("example", "000000", "newpass", db_path)
    assert not reset_password("example", "123456", "newpass", db_path)
    assert login_user("example", "oldpass", db_path)


def test_registration_rejects_duplicate_username(tmp_path):
    db_path = tmp_path / "users.sqlite3"
    register_user("example", "abcdef", "123456", db_path)
    with pytest.raises(AuthError, match="already registered"):
        register_user("EXAMPLE", "ghijkl", "654321", db_path)


def test_legacy_account_can_set_new_password_and_reset_pin(tmp_path):
    db_path = tmp_path / "users.sqlite3"
    salt = b"legacy-user-salt"
    old_password = "olderpassword"
    old_hash = hashlib.scrypt(
        old_password.encode("utf-8"),
        salt=salt,
        n=2**14,
        r=8,
        p=1,
        dklen=64,
    )
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            """
            CREATE TABLE users (
                username TEXT PRIMARY KEY,
                password_salt BLOB NOT NULL,
                password_hash BLOB NOT NULL
            )
            """
        )
        connection.execute(
            "INSERT INTO users (username, password_salt, password_hash) VALUES (?, ?, ?)",
            ("legacy", salt, old_hash),
        )

    assert login_user("legacy", old_password, db_path)
    assert not has_reset_pin("legacy", db_path)
    assert update_account_security("legacy", old_password, "newpass", "004207", db_path)
    assert login_user("legacy", "newpass", db_path)
    assert has_reset_pin("legacy", db_path)

