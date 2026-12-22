"""Errors shared by the modules that change machine state."""


class QuietError(RuntimeError):
    """Bench mode cannot be entered, changed or restored as asked."""


class SessionAbort(RuntimeError):
    """The session cannot go on; the driver ends it and restores the machine."""
