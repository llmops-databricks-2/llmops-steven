"""What every test shares: a store of its own for the traces that a turn of the agent makes."""

from collections.abc import Iterator
from pathlib import Path

import mlflow
import pytest


@pytest.fixture(autouse=True, scope="session")
def local_store(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Keep the traces of the tests in a temporary store, never in the workspace or the repository.

    One store serves the whole run: tests find their trace by its ID, and a new database per test is slow.
    """
    previous = mlflow.get_tracking_uri()
    store: Path = tmp_path_factory.mktemp("mlflow") / "mlflow.db"
    mlflow.set_tracking_uri(f"sqlite:///{store}")
    mlflow.set_experiment("tests")
    yield
    mlflow.set_tracking_uri(previous)
