"""The evaluation cases: complete, covering what the homework asks, and with a holdout."""

import copy

import pytest

from vehicle_rules.evaluation import CATEGORIES, check, evaluation_rows, load_cases

CASES = load_cases()


def test_every_case_is_complete() -> None:
    """load_cases checks each case, so loading the file is the test; a count catches a lost case."""
    assert len(CASES) >= 15


def test_every_category_is_in_the_dev_set() -> None:
    """Normal requests, follow-ups, missing evidence, out of scope and known failures, as the lecture lists."""
    assert {case["category"] for case in load_cases(split="dev")} == set(CATEGORIES)


def test_the_holdout_is_separate_and_not_empty() -> None:
    """A few cases that are only used to judge a change, of categories the dev set also has."""
    dev, holdout = load_cases(split="dev"), load_cases(split="holdout")
    assert len(holdout) >= 3
    assert {c["id"] for c in dev}.isdisjoint(c["id"] for c in holdout)
    assert {c["category"] for c in holdout} <= {c["category"] for c in dev}


def test_every_expected_article_has_its_text() -> None:
    """The judge compares an answer with the article, so the text must be there."""
    for case in CASES:
        for article in case["expectations"]["articles"]:
            assert article["text"].strip(), case["id"]


def test_a_follow_up_has_its_earlier_question() -> None:
    """Without it the follow-up cannot be answered from the session."""
    for case in CASES:
        if case["category"] == "follow_up":
            assert case["inputs"]["history"], case["id"]


def test_rows_give_the_agent_only_the_inputs() -> None:
    """The verdict and facts go to the scorers, never to the agent."""
    row = evaluation_rows(CASES[:1])[0]
    assert set(row["inputs"]) == {"history", "question"}
    assert row["expectations"]["case_id"] == CASES[0]["id"]
    assert "verdict" in row["expectations"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda cases: cases.append(copy.deepcopy(cases[0])), "Duplicate"),
        (lambda cases: cases[0].update(split="test"), "split"),
        (lambda cases: cases[0]["expectations"].update(behaviour="guess"), "behaviour"),
        (lambda cases: cases[0]["expectations"].update(expected_facts=[]), "expected facts"),
        (lambda cases: cases[0]["expectations"]["expected_articles"].append("Article 1.1"), "articles"),
    ],
)
def test_an_incomplete_case_is_refused(change: object, message: str) -> None:
    """Rather than evaluated as if it were right."""
    cases = copy.deepcopy(CASES)
    change(cases)
    with pytest.raises(ValueError, match=message):
        check(cases)
