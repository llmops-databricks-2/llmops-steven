"""Trace the agent with MLflow: which version ran, and no plates in what a trace keeps.

A trace links what a turn sent and received to the session of the person asking. Plates are public in the RDW open
data, but a session ties one to that person, so every span has its plates masked before it is exported. The car's
facts stay: they are what an investigation needs.
"""

import hashlib
import os
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import mlflow
from mlflow.entities import LiveSpan
from mlflow.entities.trace_location import UnityCatalog

from vehicle_rules.config import ProjectConfig
from vehicle_rules.tools import SEARCH_GRANULARITY
from vehicle_rules.vehicles import mask_plates

PACKAGE = "arxiv-curator"
# The prefix of the trace tables in the environment's schema, as the course's onboarding created them.
TRACE_TABLE_PREFIX = "llmops"


def _masked(value: Any) -> Any:  # noqa: ANN401
    """Return a span's input or output with the plates in its strings masked, at any depth."""
    if isinstance(value, str):
        return mask_plates(value)
    if isinstance(value, dict):
        return {key: _masked(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_masked(item) for item in value]
    return value


def redact_plates(span: LiveSpan) -> None:
    """Mask the plates in a span's inputs and outputs, before it is exported."""
    if span.inputs is not None:
        span.set_inputs(_masked(span.inputs))
    if span.outputs is not None:
        span.set_outputs(_masked(span.outputs))


def configure_tracing() -> None:
    """Mask plates in every span of this process. The agent calls this, so that no caller can forget it."""
    mlflow.tracing.configure(span_processors=[redact_plates])


def set_trace_destination(config: ProjectConfig) -> str:
    """Send this process's traces to the environment's experiment, whose traces are kept in Unity Catalog.

    Onboarding created the experiment and bound it to the trace tables in the environment's schema. This checks that
    binding and changes nothing: an experiment that is missing, or keeps its traces elsewhere, is an error. Returns
    the experiment ID.
    """
    os.environ["MLFLOW_TRACING_SQL_WAREHOUSE_ID"] = config.warehouse_id
    mlflow.set_tracking_uri("databricks")
    experiment = mlflow.get_experiment_by_name(config.experiment_path)
    if experiment is None:
        raise ValueError(f"There is no experiment {config.experiment_path}.")
    expected = (config.catalog, config.schema, TRACE_TABLE_PREFIX)
    location = experiment.trace_location
    bound = (
        (location.catalog_name, location.schema_name, location.table_prefix)
        if isinstance(location, UnityCatalog)
        else None
    )
    if bound != expected:
        raise ValueError(
            f"Experiment {config.experiment_path} keeps its traces in {location}, not in the tables "
            f"{'.'.join(expected)}_* of this environment."
        )
    mlflow.set_experiment(experiment_id=experiment.experiment_id)
    return experiment.experiment_id


def _package_version() -> str:
    """Return the version of the installed package, or "unknown" when it runs from the source tree."""
    try:
        return version(PACKAGE)
    except PackageNotFoundError:
        return "unknown"


def version_tags(config: ProjectConfig, **settings: object) -> dict[str, str]:
    """Return the tags that say which version of the agent ran: code, model, prompt and settings."""
    prompt_sha = hashlib.sha256(config.system_prompt.encode()).hexdigest()[:12]
    tags = {
        "git_sha": os.getenv("GIT_SHA", "local"),
        "package_version": _package_version(),
        "llm_endpoint": config.llm_endpoint,
        "system_prompt_sha": prompt_sha,
        "search_granularity": SEARCH_GRANULARITY,
    }
    return tags | {name: str(value) for name, value in settings.items()}
