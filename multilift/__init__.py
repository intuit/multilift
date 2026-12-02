import logging
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("multilift")
except PackageNotFoundError:  # running from a source tree that was never installed
    __version__ = "0.0.0.dev0"

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())
