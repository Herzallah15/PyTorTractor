"""Status messages of the package.

The numerical part of the package (loaders, operator construction, contraction) reports
what it does through the standard ``logging`` module, under the logger ``"pytortractor"``.
Nothing is shown by default.  ``set_verbose()`` prints the messages to the standard
output, which is what earlier versions did unconditionally::

    import pytortractor
    pytortractor.set_verbose()        # print status messages
    pytortractor.set_verbose(False)   # silent again (default)

Applications that configure ``logging`` themselves receive the messages through their
own handlers instead.
"""

import logging
import sys

LOGGER_NAME = "pytortractor"
logger = logging.getLogger(LOGGER_NAME)
logger.addHandler(logging.NullHandler())


class _StdoutHandler(logging.Handler):
    """Writes to whatever ``sys.stdout`` is at the time of the message, so that output
    redirected with ``contextlib.redirect_stdout`` is redirected as well."""

    def emit(self, record):
        try:
            sys.stdout.write(self.format(record) + "\n")
        except Exception:  # pragma: no cover - logging must never raise
            self.handleError(record)


_handler = None


def set_verbose(enabled=True, level=logging.INFO):
    """Print the status messages of the package to the standard output (or stop doing so)."""
    global _handler
    if _handler is not None:
        logger.removeHandler(_handler)
        _handler = None
    if enabled:
        _handler = _StdoutHandler()
        _handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(_handler)
        logger.setLevel(level)
    else:
        logger.setLevel(logging.NOTSET)


def get_logger(name):
    """Logger of a module of the package (a child of ``"pytortractor"``)."""
    if name == LOGGER_NAME or name.startswith(LOGGER_NAME + "."):
        return logging.getLogger(name)
    return logging.getLogger(f"{LOGGER_NAME}.{name}")
