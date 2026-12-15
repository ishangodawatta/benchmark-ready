import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import pytest
from fakes import make_profile, standard_machine


@pytest.fixture
def machine(tmp_path):
    return standard_machine(str(tmp_path / "root"))


@pytest.fixture
def prof(tmp_path):
    return make_profile(str(tmp_path))
