import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from padvisor.config import load_plant  # noqa: E402
from padvisor.onboard import onboard_plant  # noqa: E402
from padvisor.simulator import simulate  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    return load_plant("bakery_a")


@pytest.fixture(scope="session")
def sim_df(cfg):
    return simulate(cfg, 14, seed=5)


@pytest.fixture(scope="session")
def small_root(tmp_path_factory, cfg):
    """Two tiny onboarded versions of one plant in a temp artifacts folder (fast, independent of the real build)."""
    root = tmp_path_factory.mktemp("artifacts")
    tr = simulate(cfg, 16, seed=11)
    te = simulate(cfg, 8, seed=12)
    params = dict(depth=4, learning_rate=0.15, iterations=60, l2_leaf_reg=3.0)
    onboard_plant(cfg, tr, base=None, params=params, test_df=te, root=root, version="v1", n_eval=15, notes="tiny v1")
    onboard_plant(cfg, simulate(cfg, 20, seed=13), base=None, params=params, test_df=te, root=root, version="v2", n_eval=15, notes="tiny v2")
    yield root
    shutil.rmtree(root, ignore_errors=True)


@pytest.fixture(scope="session")
def test_frame(cfg):
    return simulate(cfg, 8, seed=12)
