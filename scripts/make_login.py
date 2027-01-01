"""Create a dashboard login. Asks for a password and prints the entry to put in .env.

Only a salted hash is printed, never the password, and .env is not touched.
Run: uv run python scripts/make_login.py NAME
"""

import argparse
import sys
from getpass import getpass

from ap_agent.login import MAX_PASSWORD, MIN_PASSWORD, NAME, hash_password


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Create a dashboard login.")
    p.add_argument("name", help="shown in the audit log next to every decision")
    name = p.parse_args(argv).name.strip()
    if not NAME.fullmatch(name):
        print("FAIL: use letters, digits, spaces, dots, dashes or underscores (at most 40).")
        return 1
    password = getpass("Password: ")
    if not MIN_PASSWORD <= len(password) <= MAX_PASSWORD:
        print(f"FAIL: use {MIN_PASSWORD} to {MAX_PASSWORD} characters.")
        return 1
    if getpass("Again: ") != password:
        print("FAIL: the passwords are not the same.")
        return 1
    print("\nAdd this line to .env (for more people, separate the entries with commas):\n")
    print(f"DASHBOARD_USERS={name}:{hash_password(password)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
