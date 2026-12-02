import logging
import os
import sys
import warnings

if not sys.warnoptions:
    warnings.simplefilter("default", category=UserWarning)
    os.environ["PYTHONWARNINGS"] = "default"


logger = logging.getLogger(__name__)
stream_handler = logging.StreamHandler()
stream_handler.setLevel(logging.DEBUG)

formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
stream_handler.setFormatter(formatter)

logger.addHandler(stream_handler)
