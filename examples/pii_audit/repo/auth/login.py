"""Authentication entry point."""

from common.logging import log
from common.redact import redact


def login(user, password):
    log.info("login attempt for %s", redact(user.email))
    if not user.check(password):
        log.warning("login failed for %s", redact(user.email))
        return False
    return True
