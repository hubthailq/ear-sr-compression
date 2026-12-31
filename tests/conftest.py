"""pytest configuration. Some tests need published weights or the Set5 set; they are
skipped when these are missing:

    EARSR_WEIGHTS=/path/weights  EARSR_SET5=/path/Set5_HR  pytest -q
"""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# The tests run very small models only. One thread is faster than many at this size and
# avoids thread contention on machines with few cores. Set EARSR_TEST_THREADS to change it.
try:
    import torch

    torch.set_num_threads(int(os.environ.get("EARSR_TEST_THREADS", "1")))
except ImportError:
    pass


@pytest.fixture(scope="session")
def weights_dir():
    d = Path(os.environ.get("EARSR_WEIGHTS", ROOT / "weights"))
    if not d.is_dir() or not any(d.iterdir()):
        pytest.skip("no weights folder (EARSR_WEIGHTS)")
    return d


@pytest.fixture(scope="session")
def set5_dir():
    d = os.environ.get("EARSR_SET5")
    if not d or not Path(d).is_dir():
        pytest.skip("no Set5 set (EARSR_SET5)")
    return Path(d)
