# Databricks notebook source
# /// script
# dependencies = [
#   "..",
# ]
# [tool.databricks.environment]
# environment_version = "5"
# ///
# MAGIC %md
# MAGIC # Week 4: grade the first dev run again, with the corrected judges
# MAGIC
# MAGIC The human review of evaluation run `4f8678ae` found two faults in the judges: the groundedness judge took the
# MAGIC car's facts from the register for made up, and some cases lacked the articles the agent correctly quoted. Both
# MAGIC are corrected (commit a351d85). This grades the same 24 answers again, without running the agent, and compares
# MAGIC the judges with the human grades before and after.
# MAGIC
# MAGIC These answers were used to correct the judges, so agreement here shows the faults are gone, not that the
# MAGIC judges are now right on new answers: the holdout runs test that.
# MAGIC
# MAGIC A run is 48 judge calls: roughly 150,000 tokens of the chat model.

# COMMAND ----------

import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

import mlflow
from databricks.sdk import WorkspaceClient
from mlflow.entities import AssessmentSource, Feedback

from vehicle_rules.config import get_env, load_config
from vehicle_rules.evaluation import (
    JUDGES,
    agreement,
    find_cases_file,
    load_cases,
    load_review_sheet,
    run_traces,
    scorers,
    write_review_sheet,
)
from vehicle_rules.search import article_numbers, connect
from vehicle_rules.tracing import set_trace_destination

RUN = "4f8678ae6c4f4d2fac85422b7bb4953f"
REVIEWS = find_cases_file().parent / "reviews"


def git_sha() -> str:
    """Return the commit this runs from, when it runs from a clone; "local" otherwise."""
    try:
        command = ["git", "rev-parse", "--short", "HEAD"]
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "local"


config = load_config(env=get_env())
experiment_id = set_trace_destination(config)
known = article_numbers(connect(config, WorkspaceClient()), config)
graders = scorers(config, known)
cases = {case["id"]: case for case in load_cases()}
traces = {trace.info.trace_id: trace for trace in run_traces(experiment_id, RUN)}
reviewed = load_review_sheet(REVIEWS / "2026-12-03-dev.yml")
version = os.getenv("GIT_SHA") or git_sha()
print(f"{len(reviewed)} reviewed answers, {len(graders)} graders, judges of {version}")

# COMMAND ----------


def grade(entry: dict) -> dict:
    """Grade one stored answer with every grader; the question comes from the case, as the trace masks plates."""
    case = cases[entry["case_id"]]
    expectations = case["expectations"] | {"case_id": case["id"], "category": case["category"], "run": entry["run"]}
    arguments = {
        "inputs": case["inputs"],
        "outputs": entry["answer"],
        "expectations": expectations,
        "trace": traces[entry["trace_id"]],
    }
    results = {}
    for grader in graders:
        result = grader.run(**arguments)
        value, rationale = (result.value, result.rationale) if isinstance(result, Feedback) else (result, None)
        results[grader.name] = {"value": value, "rationale": rationale}
    return results


with ThreadPoolExecutor(max_workers=4) as pool:
    grades = list(pool.map(grade, reviewed))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Keep the new grades on the traces, and in a sheet next to the human grades

# COMMAND ----------

regraded = []
for entry, results in zip(reviewed, grades, strict=True):
    for name, result in results.items():
        if result["value"] is None:
            continue
        kind = "LLM_JUDGE" if name in JUDGES else "CODE"
        mlflow.log_feedback(
            trace_id=entry["trace_id"],
            name=name,
            value=result["value"],
            rationale=result["rationale"],
            source=AssessmentSource(source_type=kind, source_id=f"{name} at {version}"),
        )
    checks = {name: r["value"] for name, r in results.items() if name not in JUDGES}
    regraded.append(entry | {"checks": checks, "judges": {j: results[j] for j in JUDGES}})

write_review_sheet(regraded, REVIEWS / "2026-12-03-dev-regraded.yml")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Agreement with the human grades, before and after

# COMMAND ----------

for label, entries in (("before", reviewed), ("after", regraded)):
    for judge, summary in agreement(entries).items():
        print(f"{label:7} {judge:20} {summary['agree']}/{summary['labelled']}")
for judge, summary in agreement(regraded).items():
    for difference in summary["disagreements"]:
        entry = next(e for e in regraded if (e["case_id"], e["run"]) == (difference["case_id"], difference["run"]))
        print(
            f"\n{judge}: {difference['case_id']} run {difference['run']}: judge {difference['judge']}, human {difference['human']}"
        )
        print(f"  {entry['judges'][judge]['rationale']}")
