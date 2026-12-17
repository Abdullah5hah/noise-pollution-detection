import pytest

from scripts.make_synthetic_dataset import make_synthetic_dataset


@pytest.fixture(scope="session")
def synthetic_dataset(tmp_path_factory):
    """Generated clips in the UrbanSound8K layout. Only checks that code runs."""
    return make_synthetic_dataset(tmp_path_factory.mktemp("synthetic"))
