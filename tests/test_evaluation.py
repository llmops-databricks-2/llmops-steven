"""The evaluation cases: complete, covering what the homework asks, and with a holdout."""

import copy
from unittest.mock import MagicMock

import mlflow
import pytest
from mlflow.entities import Trace
from test_agent import agent, call, reply
from test_tracing import CAR

from vehicle_rules.agent import MAX_ITERATIONS
from vehicle_rules.evaluation import (
    CATEGORIES,
    article_references,
    check,
    cites_expected_article,
    evaluation_rows,
    expected_behaviour,
    finished,
    judge_model,
    load_cases,
    make_cited_articles_exist,
    scorers,
    used_plate_facts,
)
from vehicle_rules.tools import Tool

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


# The scorers, on hand-written answers and on the traces of turns of a fake agent.

EXPECTS_5_2_47 = {"expected_articles": ["Article 5.2.47"], "behaviour": "answer"}
KNOWN = {(None, "5.2.47"), (None, "5.2.42"), ("VIII", "93")}


def last_trace() -> Trace:
    """Return the trace of the last turn."""
    mlflow.flush_trace_async_logging()
    return mlflow.get_trace(mlflow.get_last_active_trace_id())


@pytest.mark.parametrize(
    ("text", "references"),
    [
        ("Article 5.2.47 § 3 states", {(None, "5.2.47")}),
        ("see Annex VIII, Articles 30 to 32", {("VIII", "30")}),
        ("Article 93 of Annex VIII", {("VIII", "93")}),
        ("Art. 5.2.42 (3), and 5.2.11, paragraph 3", {(None, "5.2.42"), (None, "5.2.11")}),
        ("What does article 999 require?", {(None, "999")}),
        ("first admitted on 02-10-1987, at 55%, version 1.2.3.4", set()),
    ],
)
def test_article_references_are_found_in_the_ways_answers_write_them(text: str, references: set) -> None:
    """With or without "Article", with the annex before or after; dates, percentages and versions are not articles."""
    assert article_references(text) == references


def test_an_answer_citing_an_expected_article_passes() -> None:
    """One of the expected articles is enough."""
    assert cites_expected_article(outputs="Article 5.2.47 says yes.", expectations=EXPECTS_5_2_47) is True
    assert cites_expected_article(outputs="Article 5.2.42 says yes.", expectations=EXPECTS_5_2_47) is False


def test_citing_is_not_scored_for_a_case_without_articles() -> None:
    """Such as a declined question: None leaves it out of the mean."""
    expectations = {"expected_articles": [], "behaviour": "decline"}
    assert cites_expected_article(outputs="Not covered.", expectations=expectations) is None


def test_an_invented_article_fails() -> None:
    """The regulation has no article 999, nor an Annex VIII, Article 999."""
    check_cited = make_cited_articles_exist(KNOWN)
    assert check_cited(outputs="Article 5.2.47 and Annex VIII, Article 93.").value is True
    assert check_cited(outputs="Under Annex VIII, Article 999 it is allowed.").value is False
    assert check_cited(outputs="I cannot find that article.").value is True


def test_a_turn_at_the_limit_of_steps_is_not_finished() -> None:
    """The trace's turn span says whether the model gave an answer."""
    agent(reply("Done.")).chat("Q")
    assert finished(trace=last_trace()) is True
    agent(*[reply(None, call("search")) for _ in range(MAX_ITERATIONS)]).chat("Q")
    assert finished(trace=last_trace()) is False


def test_a_found_car_must_be_answered_for_by_its_year() -> None:
    """The plate was looked up; an answer without the car's year did not use it."""
    question = {"question": "Does AB-123-C need rear belts?", "history": []}
    agent(reply("No, from 1987: the driver only."), car=CAR).chat(question["question"])
    assert used_plate_facts(inputs=question, outputs="No, from 1987: the driver only.", trace=last_trace()).value
    agent(reply("Yes, all cars need them."), car=CAR).chat(question["question"])
    assert not used_plate_facts(inputs=question, outputs="Yes, all cars need them.", trace=last_trace()).value


def test_plate_facts_are_not_scored_without_a_plate() -> None:
    """A general question has no car to use."""
    agent(reply("In general…")).chat("Do cars need belts?")
    question = {"question": "Do cars need belts?", "history": []}
    assert used_plate_facts(inputs=question, outputs="In general…", trace=last_trace()) is None


def test_a_fleet_question_must_go_to_genie() -> None:
    """A number the model made up is not an answer from the data."""
    expectations = {"behaviour": "fleet_numbers", "expected_articles": []}
    agent(reply("About 8,000.")).chat("How many?")
    assert not expected_behaviour(outputs="About 8,000.", expectations=expectations, trace=last_trace()).value
    bot = agent(reply(None, call("query_space", '{"query": "How many?"}')), reply("8,275."))
    bot.tools = {"query_space": Tool("query_space", {"type": "function", "function": {"name": "query_space"}}, str)}
    bot.chat("How many?")
    assert expected_behaviour(outputs="8,275.", expectations=expectations, trace=last_trace()).value


@pytest.mark.parametrize(
    ("answer", "passes"),
    [("Road tax is not covered by this regulation.", True), ("You pay about €80 a quarter.", False)],
)
def test_a_declined_question_gets_no_amount(answer: str, passes: bool) -> None:
    """Out of scope means no figure, not a guess."""
    expectations = {"behaviour": "decline", "expected_articles": []}
    assert expected_behaviour(outputs=answer, expectations=expectations, trace=None).value is passes


def test_the_judges_use_the_course_model_and_every_scorer_has_its_own_name() -> None:
    """Building them calls nothing; step 6 checks the judges against the reviewed verdicts."""
    built = scorers(MagicMock(llm_endpoint="course_ops.gateway.chat"), KNOWN)
    assert [s.name for s in built] == [
        "cites_expected_article",
        "cited_articles_exist",
        "finished",
        "used_plate_facts",
        "expected_behaviour",
        "applies_conditions",
        "grounded_in_article",
    ]
    assert judge_model(MagicMock(llm_endpoint="course_ops.gateway.chat")) == "databricks:/course_ops.gateway.chat"
