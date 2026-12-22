"""Errors shared by the modules that change machine state."""


class QuietError(RuntimeError):
    """Bench mode cannot be entered, changed or restored as asked."""
