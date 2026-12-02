import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pytest
from nepmatte.data.synth import build_synth_stores


@pytest.fixture(scope="session")
def synth_dir(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("synth"))
    build_synth_stores(d, n_train=48, n_val=16, h=128, w=96, n_bg=12)
    return d
