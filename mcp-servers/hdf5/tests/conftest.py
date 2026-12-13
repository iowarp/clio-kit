"""Release process-global HDF5 handles so Windows can remove temporary files."""

import gc
import logging

import pytest

from hdf5_mcp import utils


@pytest.fixture(autouse=True)
def cleanup_hdf5_handles():
    yield
    utils.FileHandleCache.close_all_instances()
    root_logger = logging.getLogger()
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)
        handler.close()
    logging.shutdown()
    gc.collect()
