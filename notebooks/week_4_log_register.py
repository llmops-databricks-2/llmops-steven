# Databricks notebook source
# /// script
# dependencies = [
#   "..",
# ]
# [tool.databricks.environment]
# environment_version = "5"
# ///
# MAGIC %md
# MAGIC # Week 4: log and register the evaluated agent
# MAGIC
# MAGIC Homework 03. This logs the agent with its code and config, adds the scores of its evaluation runs, loads the
# MAGIC logged copy and asks it one question, and registers it in Unity Catalog with the alias `latest-model`. None
# MAGIC of this deploys an endpoint.
# MAGIC
# MAGIC The scores are those of the runs below, not of a new run: the notebook first checks that the agent it logs
# MAGIC has the same instructions as the agent those runs evaluated.
# MAGIC
# MAGIC The test question costs one agent turn, roughly 7,000 tokens of the chat model; MLflow may run the input
# MAGIC example once more when it logs the model. It adds a session to `session_messages`, a run to the experiment
# MAGIC and a version to the registered model.

# COMMAND ----------

import hashlib
import os
import subprocess
from importlib.metadata import version

import mlflow
from mlflow import MlflowClient

from vehicle_rules.config import get_env, load_config
from vehicle_rules.evaluation import find_cases_file, run_traces
from vehicle_rules.serving import model_config
from vehicle_rules.tracing import set_trace_destination, version_tags

# The evaluation runs of the instructions of commit f9d3468: 24 dev answers and 5 holdout answers.
EVALUATION_RUNS = {"dev": "72083ce71aca48e9ad6a3e73e90c48f8", "holdout": "b7a6a96a8f6c4465a13dde754b570202"}
ROOT = find_cases_file().parent.parent
QUESTION = "Does my car need seat belts in the back? Plate 00-TLN-9"


def git_sha() -> str:
    """Return the commit this runs from, when it runs from a clone; "local" otherwise."""
    try:
        command = ["git", "rev-parse", "--short", "HEAD"]
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "local"


os.environ.setdefault("GIT_SHA", git_sha())
config = load_config(env=get_env())
experiment_id = set_trace_destination(config)
model_name = f"{config.catalog}.{config.db_schema}.vehicle_rules_agent"
print(f"Logging {model_name} from {os.environ['GIT_SHA']}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. The agent to log is the agent that was evaluated
# MAGIC
# MAGIC Every trace records a hash of the instructions it ran with. The traces of both evaluation runs must have the
# MAGIC hash of the instructions in this config.

# COMMAND ----------

prompt_sha = hashlib.sha256(config.system_prompt.encode()).hexdigest()[:12]
client = MlflowClient()
evaluated = {}
for split, run_id in EVALUATION_RUNS.items():
    shas = {trace.info.tags.get("system_prompt_sha") for trace in run_traces(experiment_id, run_id)}
    if shas != {prompt_sha}:
        raise ValueError(f"The {split} run evaluated instructions {shas}, this config has {prompt_sha}")
    evaluated[split] = client.get_run(run_id)
    print(f"{split}: run {run_id} ({evaluated[split].info.run_name}) evaluated these instructions")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Log the agent
# MAGIC
# MAGIC `agent_model.py` builds the agent from the logged config, with the package from `code_paths`. The
# MAGIC requirements are the packages the agent imports, at the versions installed here.

# COMMAND ----------

requirements = [
    f"{package}=={version(package)}"
    for package in ("mlflow", "databricks-sdk", "databricks-mcp", "openai", "pydantic", "psycopg", "pyyaml")
] + [f"psycopg-binary=={version('psycopg-binary')}"]
example = {"input": [{"role": "user", "content": QUESTION}]}
tags = version_tags(config) | {f"evaluation_run_{split}": run_id for split, run_id in EVALUATION_RUNS.items()}

with mlflow.start_run(run_name=f"log-agent-{os.environ['GIT_SHA']}", tags=tags) as run:
    model_info = mlflow.pyfunc.log_model(
        name="agent",
        python_model=str(ROOT / "agent_model.py"),
        code_paths=[str(ROOT / "src" / "vehicle_rules")],
        model_config=model_config(config),
        input_example=example,
        pip_requirements=requirements,
    )
    for split, evaluation in evaluated.items():
        mlflow.log_metrics({f"{split}/{name}": value for name, value in evaluation.data.metrics.items()})
print(f"Logged {model_info.model_uri} in run {run.info.run_id}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Ask the logged copy one question
# MAGIC
# MAGIC It loads the agent the way serving does, from the artifact alone. The expected answer is no: a car of 1987
# MAGIC needs belts only on the driver's seat and the seats next to it.

# COMMAND ----------

loaded = mlflow.pyfunc.load_model(model_info.model_uri)
response = loaded.predict(example)
print(response["output"][0]["content"][0]["text"])
print(response["custom_outputs"])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Register it and point `latest-model` at it
# MAGIC
# MAGIC On Databricks serverless the dependencies are packed for Model Serving, as in the course; from a laptop
# MAGIC they are not, as the pack must be built in the serving environment.

# COMMAND ----------

on_databricks = "DATABRICKS_RUNTIME_VERSION" in os.environ
registered = mlflow.register_model(
    model_uri=model_info.model_uri,
    name=model_name,
    tags=tags,
    **({"env_pack": "databricks_model_serving"} if on_databricks else {}),
)
client.set_registered_model_alias(name=model_name, alias="latest-model", version=registered.version)
print(f"{model_name} version {registered.version} is latest-model (environment packed: {on_databricks})")
