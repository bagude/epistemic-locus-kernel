"""The single masking helper. Everything user-facing is supposed to go
through this before it reaches a log sink."""

import re

_LOCAL = re.compile(r"^[^@]+")


def redact(value):
    """Mask the local part of an address: alice@example.com -> ***@example.com."""
    if not value:
        return ""
    return _LOCAL.sub("***", str(value))
