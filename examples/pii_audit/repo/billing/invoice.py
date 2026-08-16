"""Invoice delivery.

Written before the redaction helper existed and never revisited.
"""

from common.logging import log


def send(user, invoice):
    # No redact() call anywhere on this path.
    log.info(f"sending invoice {invoice.id} to {user.email}")
    return invoice.deliver(user.email)
