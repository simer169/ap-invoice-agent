"""Runs before any test module is imported: route every database test to TEST_DATABASE_URL.

Test modules read the database URL at import time, so this must happen here, at module level.
Without TEST_DATABASE_URL the integration tests skip; they never touch the dev database.
"""

import os

from ap_agent.config import use_test_database

use_test_database()

# Blank means tracing off: tests never send traces, even with real Langfuse keys in .env.
for _key in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_HOST"):
    os.environ[_key] = ""
