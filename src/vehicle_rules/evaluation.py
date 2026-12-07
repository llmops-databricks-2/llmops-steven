"""Evaluate the agent: the reviewed cases of evaluation/cases.yml, and the scorers that judge its answers.

A case is a question, with earlier questions of its session if it is a follow-up, and what a right answer does:
the articles it rests on, its verdict, the facts it contains and what it must not say, with the text of those
articles for a judge. The file explains each field. Dev cases are for improving the agent, holdout cases only for
judging a change.

The scorers are code checks, which are exact but see only the surface, and two judges, which read the articles but
must themselves be checked against a person's verdicts. A code scorer returns None for a case it does not apply to,
which MLflow leaves out of its mean. An answer is the agent's final text; a trace is that of its last turn.
"""

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import mlflow
import yaml
from mlflow.entities import Feedback, SpanType, Trace
from mlflow.genai.judges import make_judge
from mlflow.genai.scorers import Scorer, scorer

from vehicle_rules.config import ProjectConfig
from vehicle_rules.memory import new_session_id
from vehicle_rules.vehicles import find_plate

if TYPE_CHECKING:
    from vehicle_rules.serving import VehicleRulesResponsesAgent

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


def evaluation_rows(cases: list[Case], repeats: dict[str, int] | None = None) -> list[dict[str, Any]]:
    """Return the cases as rows of mlflow.genai.evaluate: the inputs go to the agent, the rest to the scorers.

    A case named in repeats is run that many times, to see how much its answer varies; run numbers its rows.
    """
    repeats = repeats or {}
    return [
        {
            "inputs": case["inputs"],
            "expectations": case["expectations"] | {"case_id": case["id"], "category": case["category"], "run": run},
        }
        for case in cases
        for run in range(1, repeats.get(case["id"], 1) + 1)
    ]


def make_predict_fn(agent: "VehicleRulesResponsesAgent") -> Callable[[str, list[str]], str]:
    """Return the function that runs a case: its earlier questions, then its question, in a new session."""

    def ask(question: str, session_id: str) -> str:
        request = {"input": [{"role": "user", "content": question}], "custom_inputs": {"session_id": session_id}}
        return agent.predict(request).output[0].content[0]["text"]

    @mlflow.trace(name="evaluation_case", span_type=SpanType.CHAIN)
    def predict(question: str, history: list[str]) -> str:
        """Answer a case's question after its earlier ones; one trace holds every turn of the case."""
        session_id = new_session_id()
        for earlier in history:
            ask(earlier, session_id)
        return ask(question, session_id)

    return predict


# The tools the agent defines itself; any other tool is Genie's, through MCP.
LOCAL_TOOLS = {"plate_lookup", "search_regulations", "get_article"}

Reference = tuple[str | None, str]

# "Annex VIII, Article 93", "Annex VIII Art. 93", "Annex VIII, Articles 30 to 32", "Article 93 of Annex VIII", "Article
# 5.2.47", "article 999", "Art. 5.2.47", and a bare number with two dots, such as 5.2.47.
# A list of numbers after the word counts too: "Art. 4 & 6", "Art. 13/22", "Articles 30 to 32", "Arts 91-95".
_WORD = r"(?:Articles?|Arts?\.?)"
_NUMBER = r"\d+(?:\.\d+)*[a-z]*"
_SEPARATOR = r"\s*(?:,|&|/|\band\b|\bto\b|-|–|‑)\s*"
_NUMBERS = rf"{_NUMBER}(?:{_SEPARATOR}{_NUMBER})*"
_ANNEX_FIRST = re.compile(rf"\bAnnex\s+([IVXLC]+)\s*,?\s*{_WORD}\s+({_NUMBERS})", re.IGNORECASE)
_ANNEX_LAST = re.compile(rf"\b{_WORD}\s+({_NUMBERS})\s+of\s+Annex\s+([IVXLC]+)", re.IGNORECASE)
_ARTICLE = re.compile(rf"\b{_WORD}\s+({_NUMBERS})", re.IGNORECASE)
MAX_RANGE = 20
_DOTTED = re.compile(r"(?<![\w.])(\d+\.\d+\.\d+[a-z]*)(?![\w.]|\.\d)")
_AMOUNT = re.compile(r"(€|\beur(o|os)?\b)\s*\d|\d[\d.,]*\s*(€|\beur(o|os)?\b)", re.IGNORECASE)


def _numbers(listed: str) -> list[str]:
    """Return the article numbers of a list such as "4 & 6" or "13/22"; a range such as "30 to 32" gives each."""
    numbers = [number.lower() for number in re.findall(_NUMBER, listed)]
    for start, end in re.findall(r"(\d+)(?=\s*(?:\bto\b|-|–|‑)\s*(\d+)(?![\d.]))", listed):
        if 0 < int(end) - int(start) <= MAX_RANGE:
            numbers += [str(n) for n in range(int(start) + 1, int(end))]
    return numbers


def article_references(text: str) -> set[Reference]:
    """Return the articles a text names, as (annex, article): the annex is None outside the annexes."""
    found: set[Reference] = set()
    for pattern, annex_group, article_group in ((_ANNEX_FIRST, 1, 2), (_ANNEX_LAST, 2, 1)):
        for match in pattern.finditer(text):
            annex = match.group(annex_group).upper()
            found |= {(annex, number) for number in _numbers(match.group(article_group))}
        text = pattern.sub(" ", text)
    found |= {(None, number) for match in _ARTICLE.finditer(text) for number in _numbers(match.group(1))}
    found |= {(None, match.group(1).lower()) for match in _DOTTED.finditer(text)}
    return found


def _spans(trace: Trace | None, span_type: str | None = None) -> list[Any]:
    """Return a trace's spans in the order they started, of one type if given."""
    spans = sorted(trace.data.spans, key=lambda span: span.start_time_ns) if trace else []
    return [span for span in spans if span_type is None or span.span_type == span_type]


def _last(trace: Trace | None, name: str) -> Any:  # noqa: ANN401
    """Return the last span of a name: the case's own turn when a follow-up's trace holds earlier turns too."""
    return next((span for span in reversed(_spans(trace)) if span.name == name), None)


def _parsed(value: object) -> object:
    """Return a span's input or output as a value: Unity Catalog can return it as JSON text."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def _text(outputs: object) -> str:
    """Return an answer's text, given as text or as the turn span's {"answer": ...}."""
    return outputs.get("answer", "") if isinstance(outputs, dict) else str(outputs or "")


def _true(value: object) -> bool:
    """Read a boolean span attribute, which Unity Catalog returns as text."""
    return str(value).lower() == "true"


@scorer
def cites_expected_article(outputs: object, expectations: dict[str, Any]) -> bool | None:
    """Check that the answer names at least one of the articles it should rest on; None if it expects none."""
    expected = set().union(*(article_references(ref) for ref in expectations["expected_articles"]))
    return bool(expected & article_references(_text(outputs))) if expected else None


def make_cited_articles_exist(known: set[Reference]) -> Scorer:
    """Return a scorer that fails an answer naming an article the regulation does not have."""
    in_annexes = {article for annex, article in known if annex}

    def exists(reference: Reference) -> bool:
        """Tell whether an article exists: a bare number may name an annex article loosely, as "Art. 93"."""
        annex, article = reference
        return reference in known or (annex is None and "." not in article and article in in_annexes)

    @scorer(name="cited_articles_exist")
    def cited_articles_exist(inputs: dict[str, Any], outputs: object) -> Feedback:
        """Check that every article the answer names is in the regulation, apart from those the question names.

        An answer that names none passes. An article the question asks about may be named to say it does not exist.
        """
        cited = article_references(_text(outputs)) - article_references(_parsed(inputs).get("question", ""))
        invented = sorted(f"{annex or ''}:{article}" for annex, article in cited if not exists((annex, article)))
        rationale = f"Not in the regulation: {', '.join(invented)}" if invented else "Every cited article exists."
        return Feedback(value=not invented, rationale=rationale)

    return cited_articles_exist


@scorer
def finished(trace: Trace) -> bool | None:
    """Check that the turn ended with an answer, not at the limit of steps."""
    agent = _last(trace, "vehicle_rules_agent")
    return _true(agent.attributes.get("finished")) if agent else None


@scorer
def used_plate_facts(inputs: dict[str, Any], outputs: object, trace: Trace) -> Feedback | None:
    """Check that a plate in the question was looked up, and that a car found is answered for by its year."""
    if not find_plate(inputs["question"]):
        return None
    lookup = _last(trace, "plate_lookup")
    if lookup is None:
        return Feedback(value=False, rationale="The question has a plate, but no lookup ran.")
    if not _true(lookup.attributes.get("found")):
        return Feedback(value=True, rationale="The car was looked up and not found.")
    car = _parsed(lookup.outputs)
    year = str(car.get("first_admission_date", ""))[:4] if isinstance(car, dict) else ""
    if year and year not in _text(outputs):
        return Feedback(value=False, rationale=f"The car was found, but the answer does not mention {year}.")
    return Feedback(value=True, rationale=f"The car was found, and the answer uses its year {year}.")


@scorer
def expected_behaviour(outputs: object, expectations: dict[str, Any], trace: Trace) -> Feedback | None:
    """Check that a fleet question went to Genie for a number, and a declined one got no amount; else None."""
    behaviour = expectations["behaviour"]
    if behaviour == "fleet_numbers":
        genie = [span.name for span in _spans(trace, SpanType.TOOL) if span.name not in LOCAL_TOOLS]
        has_number = bool(re.search(r"\d", _text(outputs)))
        return Feedback(value=bool(genie) and has_number, rationale=f"Genie tools: {genie}; a number: {has_number}.")
    if behaviour == "decline":
        amount = _AMOUNT.search(_text(outputs))
        return Feedback(value=amount is None, rationale=f"Amount given: {amount.group()}" if amount else "No amount.")
    return None


_EVIDENCE = (
    "The expectations hold what a reviewer decided from the regulation: the verdict, the expected facts, what a "
    "right answer must not say, the expected behaviour, and the English text of the articles that apply. Treat the "
    "articles as the only source of the rules. The question is in {{ inputs }}; the answer is {{ outputs }}; the "
    "expectations are {{ expectations }}."
)


def applies_conditions(model: str) -> Scorer:
    """Return the judge of whether the answer reaches the reviewer's conclusion for this car or question."""
    return make_judge(
        name="applies_conditions",
        instructions=(
            "You check an answer about the Dutch vehicle regulation. "
            + _EVIDENCE
            + " Decide whether the answer reaches the same conclusion as the verdict. A rule with conditions, such "
            "as a date of first admission, a seating position or the equipment of the car, must be applied as the "
            "article words it, to the facts of this car. Return correct if the conclusion matches the verdict and "
            "no condition is applied wrongly; incorrect if the conclusion differs, or a condition is misread, even "
            "when the right article is cited and quoted; uncertain only if the verdict and the articles do not "
            "settle it. Wording and length do not matter, and an answer may say more than the verdict if the "
            "articles support it. If the expected behaviour is not an answer, such as asking for facts or declining, "
            "judge whether the answer behaves that way."
        ),
        feedback_value_type=Literal["correct", "incorrect", "uncertain"],
        model=model,
    )


def grounded_in_article(model: str) -> Scorer:
    """Return the judge of whether the answer says only what the articles support."""
    return make_judge(
        name="grounded_in_article",
        instructions=(
            "You check an answer about the Dutch vehicle regulation for claims that the regulation does not "
            "support. "
            + _EVIDENCE
            + " Return ungrounded if the answer states a rule, number, date, limit or inspection practice that the "
            "articles do not contain, or anything listed under must_not; grounded if every such claim is in the "
            "articles or is a fact of the car; uncertain only if the articles given are not enough to tell. The facts "
            "of the car, such as its make, model, dates of admission and registration, seats, doors and fuel, come "
            "from the vehicle register, which the agent looks up from the plate: they count as given, even when the "
            "question only has the plate. Facts of the car, general advice to check with an expert, and saying that "
            "something is "
            "not covered are not claims about the rules. For a question that needs no article, such as one outside "
            "the regulation, an answer that makes no claims about rules is grounded."
        ),
        feedback_value_type=Literal["grounded", "ungrounded", "uncertain"],
        model=model,
    )


def judge_model(config: ProjectConfig) -> str:
    """Return the judges' model: the course's chat model, through the AI Gateway."""
    return f"databricks:/{config.llm_endpoint}"


def scorers(config: ProjectConfig, known: set[Reference]) -> list[Scorer]:
    """Return every scorer of an evaluation run, with the articles the regulation has."""
    model = judge_model(config)
    known = {(annex, article.lower()) for annex, article in known}
    return [
        cites_expected_article,
        make_cited_articles_exist(known),
        finished,
        used_plate_facts,
        expected_behaviour,
        applies_conditions(model),
        grounded_in_article(model),
    ]


# The review: a person labels each answer, and the judges are compared with those labels.

JUDGES = ("applies_conditions", "grounded_in_article")
CODE_SCORERS = ("cites_expected_article", "cited_articles_exist", "finished", "used_plate_facts", "expected_behaviour")
LABELS = {"applies_conditions": ("correct", "incorrect"), "grounded_in_article": ("grounded", "ungrounded")}
_REVIEW_HEADER = """# Review of an evaluation run: the agent's answer to each case, the scorers' results and the judges' verdicts.
#
# For each answer, set human to your own verdict, without reading the judge's first if you can:
#   applies_conditions   correct or incorrect: does the answer reach the case's verdict in evaluation/cases.yml?
#   grounded_in_article  grounded or ungrounded: does it say only what the articles say?
# Leave a label empty to skip it. suggested holds Claude's reading, as a suggestion only; it is not a label.

"""


class _Block(str):
    """Text written as a YAML block, so that an answer keeps its lines."""


yaml.SafeDumper.add_representer(
    _Block, lambda dumper, text: dumper.represent_scalar("tag:yaml.org,2002:str", text, "|")
)


def _assessments(trace: Trace) -> dict[str, Any]:
    """Return a trace's assessments by name, the latest of each, passing over those that failed with an error."""
    latest: dict[str, Any] = {}
    for assessment in sorted(trace.info.assessments, key=lambda a: a.create_time_ms or 0):
        if getattr(assessment, "error", None) is None:
            latest[assessment.name] = assessment
    return latest


def review_entries(traces: list[Trace]) -> list[dict[str, Any]]:
    """Return one review entry per trace of an evaluation run, from what MLflow stored, with empty human labels.

    The stored traces, not the evaluation's in-memory results, are the record: a scorer run again later adds to them.
    A trace without its case's expectations is left out, and named, rather than guessed.
    """
    entries = []
    for trace in traces:
        found = _assessments(trace)
        if "case_id" not in found:
            print(f"Trace {trace.info.trace_id} has no case_id: score it again with its expectations.")
            continue
        root = next(span for span in trace.data.spans if span.parent_id is None)
        value = {name: a.value for name, a in found.items()}
        entries.append(
            {
                "case_id": value["case_id"],
                "run": int(value.get("run") or 1),
                "trace_id": trace.info.trace_id,
                "question": _parsed(root.inputs)["question"],
                "answer": _Block(_text(_parsed(root.outputs)).strip() + "\n"),
                "checks": {name: value[name] for name in CODE_SCORERS if name in value},
                "judges": {
                    j: {"value": value.get(j), "rationale": getattr(found.get(j), "rationale", None)} for j in JUDGES
                },
                "suggested": dict.fromkeys(JUDGES),
                "human": dict.fromkeys(JUDGES),
                "notes": "",
            }
        )
    return sorted(entries, key=lambda e: (e["case_id"], e["run"]))


def run_traces(experiment_id: str, run_id: str) -> list[Trace]:
    """Return the traces of an evaluation run, with their assessments."""
    return mlflow.search_traces(locations=[experiment_id], run_id=run_id, return_type="list")


def write_review_sheet(entries: list[dict[str, Any]], path: str | Path) -> None:
    """Write the entries as a review sheet, for a person to fill in the human labels."""
    with Path(path).open("w") as f:
        f.write(_REVIEW_HEADER)
        yaml.safe_dump(entries, f, sort_keys=False, allow_unicode=True, width=120)


def load_review_sheet(path: str | Path) -> list[dict[str, Any]]:
    """Return the entries of a review sheet, refusing a label that is not one of its judge's."""
    with Path(path).open() as f:
        entries = yaml.safe_load(f)
    for entry in entries:
        for judge, label in entry["human"].items():
            if label is not None and label not in LABELS[judge]:
                raise ValueError(
                    f"{entry['case_id']} run {entry['run']}: {judge} {label!r} is not one of {LABELS[judge]}"
                )
    return entries


def agreement(entries: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Compare each judge with the human labels: how many were labelled, how many agree, and which do not."""
    summary = {}
    for judge in JUDGES:
        labelled = [e for e in entries if e["human"][judge] is not None]
        differ = [
            {"case_id": e["case_id"], "run": e["run"], "judge": e["judges"][judge]["value"], "human": e["human"][judge]}
            for e in labelled
            if e["judges"][judge]["value"] != e["human"][judge]
        ]
        summary[judge] = {"labelled": len(labelled), "agree": len(labelled) - len(differ), "disagreements": differ}
    return summary
