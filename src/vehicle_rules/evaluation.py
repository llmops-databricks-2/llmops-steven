"""Evaluate the agent: the reviewed cases of evaluation/cases.yml, as rows that MLflow can evaluate.

A case is a question, with earlier questions of its session if it is a follow-up, and what a right answer does:
the articles it rests on, its verdict, the facts it contains and what it must not say, with the text of those
articles for a judge. The file explains each field. Dev cases are for improving the agent, holdout cases only for
judging a change.
"""

from pathlib import Path
from typing import Any

import yaml

CASES_FILE = Path("evaluation") / "cases.yml"
SPLITS = ("dev", "holdout")
CATEGORIES = (
    "general",
    "plate",
    "known_failure",
    "follow_up",
    "missing_evidence",
    "unknown",
    "out_of_scope",
    "fleet",
)
BEHAVIOURS = ("answer", "ask_for_facts", "say_unknown", "decline", "fleet_numbers")

Case = dict[str, Any]


def find_cases_file(path: str | Path = CASES_FILE) -> Path:
    """Return the cases file, looking up from the working directory as a notebook in notebooks/ needs."""
    path = Path(path)
    if path.is_absolute():
        return path
    for directory in [Path.cwd(), *Path.cwd().parents][:3]:
        if (candidate := directory / path).exists():
            return candidate
    raise FileNotFoundError(f"No {path} in {Path.cwd()} or the two directories above it.")


def check(cases: list[Case]) -> None:
    """Raise if a case is incomplete, or not what the file's header says a case is."""
    ids = [case["id"] for case in cases]
    if duplicates := {i for i in ids if ids.count(i) > 1}:
        raise ValueError(f"Duplicate case ids: {sorted(duplicates)}")
    for case in cases:
        where = f"Case {case['id']}"
        expectations = case["expectations"]
        if case["split"] not in SPLITS:
            raise ValueError(f"{where}: split {case['split']!r} is not one of {SPLITS}.")
        if case["category"] not in CATEGORIES:
            raise ValueError(f"{where}: category {case['category']!r} is not one of {CATEGORIES}.")
        if expectations["behaviour"] not in BEHAVIOURS:
            raise ValueError(f"{where}: behaviour {expectations['behaviour']!r} is not one of {BEHAVIOURS}.")
        if not case["inputs"]["question"].strip():
            raise ValueError(f"{where} has no question.")
        if not expectations["verdict"].strip() or not expectations["expected_facts"]:
            raise ValueError(f"{where} needs a verdict and expected facts.")
        if [a["reference"] for a in expectations["articles"]] != expectations["expected_articles"]:
            raise ValueError(f"{where}: the texts in articles must be those of expected_articles, in order.")


def load_cases(path: str | Path = CASES_FILE, split: str | None = None) -> list[Case]:
    """Return the checked cases, all of them or those of one split."""
    with find_cases_file(path).open() as f:
        cases = yaml.safe_load(f)
    check(cases)
    return [case for case in cases if split is None or case["split"] == split]


def evaluation_rows(cases: list[Case]) -> list[dict[str, Any]]:
    """Return the cases as rows of mlflow.genai.evaluate: the inputs go to the agent, the rest to the scorers."""
    return [
        {
            "inputs": case["inputs"],
            "expectations": case["expectations"] | {"case_id": case["id"], "category": case["category"]},
        }
        for case in cases
    ]
