# Databricks notebook source
# /// script
# dependencies = [
#   "..",
# ]
# [tool.databricks.environment]
# environment_version = "5"
# ///
# MAGIC %md
# MAGIC # Week 4: evaluate the agent
# MAGIC
# MAGIC The evidence for homework 02 and 03: the cases of `evaluation/cases.yml`, scored by the code checks and
# MAGIC the two judges of `src/vehicle_rules/evaluation.py`, a review sheet to compare the judges with a person, and
# MAGIC the investigation of the known failure.
# MAGIC
# MAGIC `EVAL_SPLIT` chooses the cases: dev (the default) while improving the agent, holdout only to judge a change.
# MAGIC `EVAL_LABEL` names the version, such as baseline or improved, in the run and the review sheet.
# MAGIC
# MAGIC Run it on serverless in the workspace, or from VS Code with `DATABRICKS_CONFIG_PROFILE=llmops-new`. A dev run is
# MAGIC 26 agent turns (the 16 dev cases, the 4 seat belt cases twice more, one earlier question of a follow-up, and
# MAGIC one check call MLflow makes first) and 48 judge calls: roughly 350,000 tokens of the chat model. A holdout run
# MAGIC is 7 turns and 10 judge calls: roughly 60,000. It adds its sessions to `session_messages`, and an evaluation
# MAGIC run to the experiment.

# COMMAND ----------

import json
import os
import subprocess
from datetime import date

import mlflow

from vehicle_rules.config import get_env, load_config
from vehicle_rules.evaluation import (
    JUDGES,
    evaluation_rows,
    find_cases_file,
    load_cases,
    make_predict_fn,
    review_entries,
    run_traces,
    scorers,
    write_review_sheet,
)
from vehicle_rules.search import article_numbers
from vehicle_rules.serving import VehicleRulesResponsesAgent
from vehicle_rules.tracing import set_trace_destination


def git_sha() -> str:
    """Return the commit this runs from, when it runs from a clone; "local" otherwise."""
    try:
        command = ["git", "rev-parse", "--short", "HEAD"]
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "local"


os.environ.setdefault("GIT_SHA", git_sha())
# One case at a time: the agent has one Lakebase connection, and a session is saved in a transaction on it.
os.environ["MLFLOW_GENAI_EVAL_MAX_WORKERS"] = "1"

config = load_config(env=get_env())
experiment_id = set_trace_destination(config)
agent = VehicleRulesResponsesAgent.from_config(config)
known = article_numbers(agent.conn, config)
print(f"Experiment {config.experiment_path}, version {os.environ['GIT_SHA']}, {len(known)} articles in the regulation")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Run the cases
# MAGIC
# MAGIC In dev, the seat belt cases run three times: in week 3 the 1987 answer was right in 4 of 8 runs.

# COMMAND ----------

SPLIT = os.getenv("EVAL_SPLIT", "dev")
LABEL = os.getenv("EVAL_LABEL", "baseline")
REPEATS = {"article-5-2-47": 3, "belts-1995-rear": 3, "belts-2005-rear": 3, "belts-1987-rear": 3}
rows = evaluation_rows(load_cases(split=SPLIT), REPEATS if SPLIT == "dev" else None)

run_name = f"evaluation-{SPLIT}-{LABEL}-{os.environ['GIT_SHA']}"
with mlflow.start_run(run_name=run_name, tags={"split": SPLIT, "label": LABEL}) as run:
    results = mlflow.genai.evaluate(data=rows, predict_fn=make_predict_fn(agent), scorers=scorers(config, known))

# The stored traces are the record: a trace whose assessments failed to log is reported, not guessed.
mlflow.flush_trace_async_logging()
entries = review_entries(run_traces(experiment_id, run.info.run_id))
print(f"Run {run.info.run_id}: {len(entries)} answers")
for name, value in sorted(results.metrics.items()):
    print(f"{name:45} {value:.2f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Per case
# MAGIC
# MAGIC The code checks, then the judges. `None` is a check that does not apply to the case.

# COMMAND ----------

for entry in entries:
    checks = " ".join(f"{name}={value}" for name, value in entry["checks"].items())
    judges = " ".join(f"{judge}={entry['judges'][judge]['value']}" for judge in JUDGES)
    print(f"{entry['case_id']:28} run {entry['run']}  {judges}\n{'':37}{checks}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. The review sheet
# MAGIC
# MAGIC A person labels each answer in this file; `agreement` then compares the judges with those labels.

# COMMAND ----------

sheet = find_cases_file().parent / "reviews" / f"{date.today().isoformat()}-{SPLIT}-{LABEL}.yml"
sheet.parent.mkdir(exist_ok=True)
write_review_sheet(entries, sheet)
print(f"Wrote {sheet}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. A check that passes a wrong answer
# MAGIC
# MAGIC Answers that cite the expected article while the judge finds the conclusion wrong: citing the right article is
# MAGIC not the same as applying it.

# COMMAND ----------

for entry in entries:
    cites = entry["checks"].get("cites_expected_article")
    if cites is True and entry["judges"]["applies_conditions"]["value"] == "incorrect":
        print(f"{entry['case_id']} run {entry['run']}: cites the article, judged incorrect")
        print(f"  Judge: {entry['judges']['applies_conditions']['rationale']}\n")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. The known failure: rear seat belts on a car of 1987
# MAGIC
# MAGIC For each run: the answer and the judge. Then, for a wrong run, the trace: which step went wrong.

# COMMAND ----------

runs = [entry for entry in entries if entry["case_id"] == "belts-1987-rear"]
for entry in runs:
    print(f"Run {entry['run']}: {entry['judges']['applies_conditions']['value']}\n{entry['answer']}")

wrong = next((entry for entry in runs if entry["judges"]["applies_conditions"]["value"] == "incorrect"), None)
if wrong:
    trace = mlflow.get_trace(wrong["trace_id"])
    for span in sorted(trace.data.spans, key=lambda span: span.start_time_ns):
        if span.name == "search_regulations":
            results_ = span.outputs if isinstance(span.outputs, list) else json.loads(span.outputs or "[]")
            found = [result["reference"] for result in results_ if isinstance(result, dict)]
            print(f"search_regulations({span.inputs['arguments']}) found: {found}")
        elif span.name == "plate_lookup":
            car = span.outputs or {}
            print(f"plate_lookup: {car.get('make')} first admitted {car.get('first_admission_date')}")
        elif span.name == "model":
            print(f"model: {(span.outputs or {}).get('content') or (span.outputs or {}).get('tool_calls')}")
