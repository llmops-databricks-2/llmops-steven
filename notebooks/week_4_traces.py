# Databricks notebook source
# /// script
# dependencies = [
#   "..",
# ]
# [tool.databricks.environment]
# environment_version = "5"
# ///
# MAGIC %md
# MAGIC # Week 4: the agent's traces
# MAGIC
# MAGIC The evidence for homework 01: traces in Unity Catalog with a span for each step, the session and request IDs,
# MAGIC the version that ran, and no plates. One turn answers well; the other is the known failure of week 3, a car
# MAGIC of 1987 and its rear seat belts. `docs/week-4.md` explains which step caused each outcome.
# MAGIC
# MAGIC Run it on serverless in the workspace, or from VS Code with `DATABRICKS_CONFIG_PROFILE=llmops-new`. A run is
# MAGIC two turns: about 10,000 tokens of the chat model and a few embedding calls. It adds two sessions to
# MAGIC `session_messages`.

# COMMAND ----------

import json
import os
import subprocess
import time
from uuid import uuid4

import mlflow
from databricks.sdk import WorkspaceClient
from mlflow.entities import Trace

from vehicle_rules.agent import VehicleRulesAgent, gateway_client
from vehicle_rules.config import get_env, load_config
from vehicle_rules.memory import chat, ensure_table, new_session_id
from vehicle_rules.search import connect
from vehicle_rules.tools import genie_tools, make_tools
from vehicle_rules.tracing import set_trace_destination
from vehicle_rules.vehicles import PLATE_MASK, VEHICLES_TABLE, lookup_car


def git_sha() -> str:
    """Return the commit this runs from, when it runs from a clone; "local" otherwise."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "local"


os.environ.setdefault("GIT_SHA", git_sha())

config = load_config(env=get_env())
experiment_id = set_trace_destination(config)
w = WorkspaceClient()
conn = connect(config, w)
ensure_table(conn)
agent = VehicleRulesAgent(
    gateway_client(w),
    config,
    make_tools(conn, config, w) + genie_tools(config, w),
    lambda plate: lookup_car(config, w, plate),
)
OWNER = "notebook"
print(f"Experiment {config.experiment_path} ({experiment_id}), version tags: {agent.trace_tags}")

# COMMAND ----------


def ask(question: str) -> tuple[str, str, str]:
    """Ask in a new session; print the answer, and return the trace ID, the session ID and the request ID."""
    session_id, request_id = new_session_id(), f"req-{uuid4()}"
    turn = chat(conn, agent, session_id, OWNER, question, request_id=request_id)
    print(f"\nQ: {question}\nA: {turn.answer}")
    return mlflow.get_last_active_trace_id(), session_id, request_id


def stored_trace(trace_id: str, timeout: int = 120) -> Trace:
    """Return a trace as Unity Catalog holds it: export is asynchronous, so wait for it to arrive."""
    mlflow.flush_trace_async_logging()
    deadline = time.monotonic() + timeout
    while True:
        try:
            if (trace := mlflow.get_trace(trace_id)) and trace.data.spans:
                return trace
        except Exception:
            if time.monotonic() > deadline:
                raise
        if time.monotonic() > deadline:
            raise TimeoutError(f"Trace {trace_id} did not arrive within {timeout} seconds.")
        time.sleep(5)


def show(trace: Trace) -> None:
    """Print a trace's spans as a tree, with their type, status, duration and what they record about the turn."""
    spans = sorted(trace.data.spans, key=lambda span: span.start_time_ns)
    depth = {}
    for span in spans:
        depth[span.span_id] = depth.get(span.parent_id, -1) + 1
        notes = {k: v for k, v in span.attributes.items() if k in ("model_rounds", "finished", "found")}
        if usage := span.attributes.get("mlflow.chat.tokenUsage"):
            # Unity Catalog returns attributes as JSON text.
            notes["tokens"] = (json.loads(usage) if isinstance(usage, str) else usage)["total_tokens"]
        milliseconds = (span.end_time_ns - span.start_time_ns) // 1_000_000
        status = span.status.status_code.name if hasattr(span.status.status_code, "name") else span.status.status_code
        print(f"{'  ' * depth[span.span_id]}{span.name} [{span.span_type}] {status} {milliseconds} ms {notes or ''}")


def check(trace: Trace, session_id: str, request_id: str, plate: str | None = None) -> None:
    """Check what the homework asks a trace to carry, and that no plate is in it."""
    assert trace.info.trace_metadata.get("mlflow.trace.session") == session_id, "the session is not on the trace"
    assert trace.info.client_request_id == request_id, "the request ID is not on the trace"
    assert {"git_sha", "llm_endpoint", "system_prompt_sha", "search_granularity"} <= trace.info.tags.keys()
    if plate:
        stored = json.dumps([span.to_dict() for span in trace.data.spans])
        assert plate not in stored, "the plate is in the trace"
        assert PLATE_MASK in stored, "the plate was not masked"
    print("Session, request ID, version tags" + (" and masked plate" if plate else "") + ": as expected")


# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. A good answer
# MAGIC
# MAGIC Tinted front side windows: right in week 3, with the light transmission of article 5.2.42 and that the APK
# MAGIC does not check it.

# COMMAND ----------

good, good_session, good_request = ask("Is it allowed to have tinted front side windows, and does the APK check them?")
good_trace = stored_trace(good)
show(good_trace)
check(good_trace, good_session, good_request)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. The known failure
# MAGIC
# MAGIC A five-seat car of 1987, whose first admission is in the 1971 to 1989 band of article 5.2.47: rear seat belts
# MAGIC are not required. In week 3 half of the answers said otherwise.

# COMMAND ----------

plate = w.statement_execution.execute_statement(
    warehouse_id=config.warehouse_id,
    statement=f"""
        SELECT license_plate FROM {config.full_schema_name}.{VEHICLES_TABLE}
        WHERE YEAR(first_admission_date) = 1987 AND number_of_seats = 5 AND number_of_doors = 4
        ORDER BY license_plate LIMIT 1
    """,
    wait_timeout="50s",
).result.data_array[0][0]

failure, failure_session, failure_request = ask(f"Does my car need seat belts in the back? Plate {plate}")
failure_trace = stored_trace(failure)
show(failure_trace)
check(failure_trace, failure_session, failure_request, plate)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Finding a turn again
# MAGIC
# MAGIC By the request ID its caller knows, and by its session.

# COMMAND ----------

by_request = mlflow.search_traces(
    locations=[experiment_id], filter_string=f"trace.client_request_id = '{failure_request}'", return_type="list"
)
by_session = mlflow.search_traces(
    locations=[experiment_id],
    filter_string=f"metadata.`mlflow.trace.session` = '{failure_session}'",
    return_type="list",
)
print(f"By request ID: {[t.info.trace_id for t in by_request]}\nBy session: {[t.info.trace_id for t in by_session]}")
assert [t.info.trace_id for t in by_request] == [failure]
assert [t.info.trace_id for t in by_session] == [failure]
