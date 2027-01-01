"""Dashboard sign-in: salted scrypt hashes from DASHBOARD_USERS and a limit on wrong guesses.

Pure code, no Streamlit and no database. Nothing here logs or returns a password or a hash.
Create an entry with: uv run python scripts/make_login.py NAME
"""

import hashlib
import hmac
import re
import secrets
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from threading import Lock

MIN_PASSWORD = 10
MAX_PASSWORD = 200
MAX_ATTEMPTS = 5
LOCK_SECONDS = 60.0

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._ -]{0,39}")
WRONG = "Wrong name or password."
LOCKED = "Too many attempts. Wait a minute and try again."


def _scrypt(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=5, dklen=32)


def hash_password(password: str) -> str:
    """`salt.key` in hex. Different every time, even for the same password."""
    salt = secrets.token_bytes(16)
    return f"{salt.hex()}.{_scrypt(password, salt).hex()}"


def verify_password(password: str, stored: str) -> bool:
    salt, _, key = stored.partition(".")
    return hmac.compare_digest(_scrypt(password, bytes.fromhex(salt)), bytes.fromhex(key))


_NOBODY = f"{'00' * 16}.{'00' * 32}"  # checked for unknown names, so they take just as long


@dataclass
class SignIn:
    """Checks a name and password. One instance per process, shared by all browser sessions."""

    clock: Callable[[], float] = time.monotonic
    _attempts: dict[str, tuple[int, float]] = field(default_factory=dict)  # count, last attempt
    _lock: Lock = field(default_factory=Lock)

    def _allowed(self, key: str) -> bool:
        """Count this attempt first, so parallel guesses can't get past the limit."""
        now = self.clock()
        with self._lock:
            self._attempts = {k: v for k, v in self._attempts.items() if now - v[1] < LOCK_SECONDS}
            count = self._attempts.get(key, (0, now))[0]
            if count >= MAX_ATTEMPTS:
                return False
            self._attempts[key] = (count + 1, now)
            return True

    def check(self, name: str, password: str, users: Mapping[str, str]) -> tuple[str | None, str]:
        """(the user's name as configured, "") or (None, what to tell them)."""
        key = name.strip().casefold()
        if not NAME.fullmatch(name.strip()) or not password or len(password) > MAX_PASSWORD:
            return None, WRONG
        if not self._allowed(key):
            return None, LOCKED
        known = next((n for n in users if n.casefold() == key), None)
        ok = verify_password(password, users[known] if known else _NOBODY)
        if known is None or not ok:
            return None, WRONG
        with self._lock:
            self._attempts.pop(key, None)
        return known, ""


sign_in = SignIn()
