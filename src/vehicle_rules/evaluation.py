"""Evaluate the agent: the reviewed cases of evaluation/cases.yml, and the scorers that judge its answers.

A case is a question, with earlier questions of its session if it is a follow-up, and what a right answer does:
the articles it rests on, its verdict, the facts it contains and what it must not say, with the text of those
articles for a judge. The file explains each field. Dev cases are for improving the agent, holdout cases only for
judging a change.

The scorers are code checks, which are exact but see only the surface, and two judges, which read the articles but
must themselves be checked against a person's verdicts. A code scorer returns None for a case it does not apply to,
which MLflow leaves out of its mean. An answer is the agent's final text; a trace is that of its last turn.
"""

import re
from pathlib import Path
from typing import Any, Literal

import yaml
from mlflow.entities import Feedback, SpanType, Trace
from mlflow.genai.judges import make_judge
from mlflow.genai.scorers import Scorer, scorer

from vehicle_rules.config import ProjectConfig
from vehicle_rules.vehicles import find_plate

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


# The tools the agent defines itself; any other tool is Genie's, through MCP.
LOCAL_TOOLS = {"plate_lookup", "search_regulations", "get_article"}

Reference = tuple[str | None, str]

# "Annex VIII, Article 93", "Annex VIII, Articles 30 to 32", "Article 93 of Annex VIII", "Article 5.2.47", "article
# 999", "Art. 5.2.47", and a bare number with two dots, such as 5.2.47.
_ANNEX_FIRST = re.compile(r"\bAnnex\s+([IVXLC]+)\s*,?\s*Articles?\s+(\d+[a-z]*)", re.IGNORECASE)
_ANNEX_LAST = re.compile(r"\bArticles?\s+(\d+[a-z]*)\s+of\s+Annex\s+([IVXLC]+)", re.IGNORECASE)
_ARTICLE = re.compile(r"\b(?:Articles?|Art\.)\s+(\d+(?:\.\d+)*[a-z]*)", re.IGNORECASE)
_DOTTED = re.compile(r"(?<![\w.])(\d+\.\d+\.\d+[a-z]*)(?![\w.]|\.\d)")
_AMOUNT = re.compile(r"(€|\beur(o|os)?\b)\s*\d|\d[\d.,]*\s*(€|\beur(o|os)?\b)", re.IGNORECASE)


def article_references(text: str) -> set[Reference]:
    """Return the articles a text names, as (annex, article): the annex is None outside the annexes."""
    found: set[Reference] = set()
    for pattern, annex_group, article_group in ((_ANNEX_FIRST, 1, 2), (_ANNEX_LAST, 2, 1)):
        for match in pattern.finditer(text):
            found.add((match.group(annex_group).upper(), match.group(article_group).lower()))
        text = pattern.sub(" ", text)
    found |= {(None, match.group(1).lower()) for match in _ARTICLE.finditer(text)}
    found |= {(None, match.group(1).lower()) for match in _DOTTED.finditer(text)}
    return found


def _spans(trace: Trace | None, span_type: str | None = None) -> list[Any]:
    """Return a trace's spans, of one type if given."""
    spans = trace.data.spans if trace else []
    return [span for span in spans if span_type is None or span.span_type == span_type]


def _true(value: object) -> bool:
    """Read a boolean span attribute, which Unity Catalog returns as text."""
    return str(value).lower() == "true"


@scorer
def cites_expected_article(outputs: str, expectations: dict[str, Any]) -> bool | None:
    """Check that the answer names at least one of the articles it should rest on; None if it expects none."""
    expected = set().union(*(article_references(ref) for ref in expectations["expected_articles"]))
    return bool(expected & article_references(outputs)) if expected else None


def make_cited_articles_exist(known: set[Reference]) -> Scorer:
    """Return a scorer that fails an answer naming an article the regulation does not have."""

    @scorer(name="cited_articles_exist")
    def cited_articles_exist(outputs: str) -> Feedback:
        """Check that every article the answer names is in the regulation; an answer that names none passes."""
        invented = sorted(f"{annex or ''}:{article}" for annex, article in article_references(outputs) - known)
        rationale = f"Not in the regulation: {', '.join(invented)}" if invented else "Every cited article exists."
        return Feedback(value=not invented, rationale=rationale)

    return cited_articles_exist


@scorer
def finished(trace: Trace) -> bool | None:
    """Check that the turn ended with an answer, not at the limit of steps."""
    agent = next((span for span in _spans(trace, SpanType.AGENT) if span.name == "vehicle_rules_agent"), None)
    return _true(agent.attributes.get("finished")) if agent else None


@scorer
def used_plate_facts(inputs: dict[str, Any], outputs: str, trace: Trace) -> Feedback | None:
    """Check that a plate in the question was looked up, and that a car found is answered for by its year."""
    if not find_plate(inputs["question"]):
        return None
    lookup = next((span for span in _spans(trace) if span.name == "plate_lookup"), None)
    if lookup is None:
        return Feedback(value=False, rationale="The question has a plate, but no lookup ran.")
    if not _true(lookup.attributes.get("found")):
        return Feedback(value=True, rationale="The car was looked up and not found.")
    year = str((lookup.outputs or {}).get("first_admission_date", ""))[:4]
    if year and year not in outputs:
        return Feedback(value=False, rationale=f"The car was found, but the answer does not mention {year}.")
    return Feedback(value=True, rationale=f"The car was found, and the answer uses its year {year}.")


@scorer
def expected_behaviour(outputs: str, expectations: dict[str, Any], trace: Trace) -> Feedback | None:
    """Check that a fleet question went to Genie for a number, and a declined one got no amount; else None."""
    behaviour = expectations["behaviour"]
    if behaviour == "fleet_numbers":
        genie = [span.name for span in _spans(trace, SpanType.TOOL) if span.name not in LOCAL_TOOLS]
        has_number = bool(re.search(r"\d", outputs))
        return Feedback(value=bool(genie) and has_number, rationale=f"Genie tools: {genie}; a number: {has_number}.")
    if behaviour == "decline":
        amount = _AMOUNT.search(outputs)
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
            "articles or is a fact of the car given in the question; uncertain only if the articles given are not "
            "enough to tell. Facts of the car, general advice to check with an expert, and saying that something is "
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
