"""The traces of a turn, on a fake model and a local MLflow store: their spans, their tags, and no plates."""

import json
from unittest.mock import MagicMock

import mlflow
import pytest
from mlflow.entities import Trace
from mlflow.entities.trace_location import UnityCatalog
from test_agent import agent, call, reply
from test_memory import connection

from vehicle_rules.memory import chat
from vehicle_rules.tracing import redact_plates, set_trace_destination, version_tags
from vehicle_rules.vehicles import PLATE_MASK, mask_plates

CAR = {"license_plate": "AB123C", "make": "VOLVO", "first_admission_date": "19870312"}


def last_trace() -> Trace:
    """Return the trace of the last turn."""
    mlflow.flush_trace_async_logging()
    return mlflow.get_trace(mlflow.get_last_active_trace_id())


def span_names(trace: Trace) -> list[str]:
    """Return the names of a trace's spans, in the order they started."""
    return [span.name for span in sorted(trace.data.spans, key=lambda span: span.start_time_ns)]


def test_a_turn_has_a_span_for_each_step() -> None:
    """The turn, the plate, each model call and each tool call."""
    bot = agent(reply(None, call("search", '{"query": "belts"}')), reply("No."), car=CAR)
    bot.chat("Does AB-123-C need rear belts?")
    assert span_names(last_trace()) == ["vehicle_rules_agent", "plate_lookup", "model", "search", "model"]


def test_a_trace_says_which_version_ran() -> None:
    """Code, model, prompt and settings are tags of the trace."""
    agent(reply("Hello.")).chat("Hi")
    tags = last_trace().info.tags
    assert tags["llm_endpoint"] == "m"
    assert tags["search_granularity"] == "article"
    assert tags["max_iterations"] == "10"
    assert {"git_sha", "package_version", "system_prompt_sha"} <= tags.keys()


def test_the_turn_span_says_how_it_ended() -> None:
    """How many times the model was asked, and whether it finished."""
    agent(reply(None, call("search")), reply("Done.")).chat("Q")
    root = last_trace().data.spans[0]
    assert root.attributes["model_rounds"] == 2
    assert root.attributes["finished"] is True
    assert root.outputs == {"answer": "Done."}


def test_a_failing_tool_marks_its_span_as_an_error() -> None:
    """The turn goes on, and the trace shows where it went wrong."""
    failing = MagicMock(side_effect=RuntimeError("database down"))
    agent(reply(None, call("search")), reply("Sorry."), run=failing).chat("Q")
    tool = next(span for span in last_trace().data.spans if span.name == "search")
    assert tool.status.status_code == "ERROR"
    assert tool.outputs == {"error": "search failed: database down"}


def test_no_plate_reaches_a_trace() -> None:
    """Not in the question, the lookup, the car's facts or what the model was sent, with dashes or without."""
    agent(reply("Yes, AB-123-C does."), car=CAR).chat("Does AB-123-C need rear belts?")
    trace = last_trace()
    stored = json.dumps([span.to_dict() for span in trace.data.spans])
    assert "AB-123-C" not in stored
    assert "AB123C" not in stored
    assert PLATE_MASK in stored
    assert "VOLVO" in stored


def test_a_session_turn_carries_the_session_and_the_request() -> None:
    """The session and request IDs are on the trace; the owner is not."""
    chat(connection(), agent(reply("Yes.")), "session-1", "ann@example.com", "Q", request_id="req-1")
    trace = last_trace()
    assert trace.info.client_request_id == "req-1"
    assert trace.info.trace_metadata["mlflow.trace.session"] == "session-1"
    assert span_names(trace) == ["session_turn", "memory_load", "vehicle_rules_agent", "model", "memory_save"]
    assert "ann@example.com" not in json.dumps([span.to_dict() for span in trace.data.spans])


@pytest.mark.parametrize(
    ("text", "masked"),
    [
        ("Is AB-123-C allowed?", f"Is {PLATE_MASK} allowed?"),
        ('{"license_plate": "AB123C"}', f'{{"license_plate": "{PLATE_MASK}"}}'),
        ("Article 5.2.47, from 1987", "Article 5.2.47, from 1987"),
    ],
)
def test_masking_replaces_plates_and_nothing_else(text: str, masked: str) -> None:
    """Article numbers, years and words stay."""
    assert mask_plates(text) == masked


def test_redaction_reaches_nested_values() -> None:
    """Plates inside lists and dictionaries are masked too."""
    span = MagicMock(inputs={"messages": [{"content": "AB-123-C"}]}, outputs="AB123C")
    redact_plates(span)
    span.set_inputs.assert_called_once_with({"messages": [{"content": PLATE_MASK}]})
    span.set_outputs.assert_called_once_with(PLATE_MASK)


def test_the_prompt_tag_changes_with_the_prompt() -> None:
    """A changed prompt is a different version."""
    first = version_tags(MagicMock(llm_endpoint="m", system_prompt="one"))
    second = version_tags(MagicMock(llm_endpoint="m", system_prompt="two"))
    assert first["system_prompt_sha"] != second["system_prompt_sha"]


def test_a_tool_mlflow_cannot_show_does_not_fail_the_turn() -> None:
    """A tool definition outside the OpenAI format, as an MCP server may give, only leaves the tools off the span."""
    bot = agent(reply("Hello."))
    bot.tools["search"] = bot.tools["search"].__class__("search", {"odd": "spec"}, MagicMock())
    assert bot.chat("Hi").answer == "Hello."
    model = next(span for span in last_trace().data.spans if span.name == "model")
    assert "tools_not_shown" in model.attributes


def destination(experiment: object) -> MagicMock:
    """Return a fake MLflow whose experiment is the one given."""
    fake = MagicMock()
    fake.get_experiment_by_name.return_value = experiment
    return fake


CONFIG = MagicMock(experiment_path="/llmops/me-dev", catalog="dev", schema="me", warehouse_id="w")


def test_the_destination_is_the_experiment_bound_to_the_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    """Its traces go to the environment's tables, and the warehouse that reads them is set."""
    fake = destination(MagicMock(experiment_id="7", trace_location=UnityCatalog("dev", "me", "llmops")))
    monkeypatch.setattr("vehicle_rules.tracing.mlflow", fake)
    assert set_trace_destination(CONFIG) == "7"
    fake.set_experiment.assert_called_once_with(experiment_id="7")


@pytest.mark.parametrize(
    "experiment",
    [None, MagicMock(trace_location=UnityCatalog("prd", "me", "llmops")), MagicMock(trace_location=None)],
)
def test_a_missing_or_elsewhere_bound_experiment_is_an_error(
    monkeypatch: pytest.MonkeyPatch, experiment: object
) -> None:
    """Nothing is created or moved: the traces would land where no one looks for them."""
    fake = destination(experiment)
    monkeypatch.setattr("vehicle_rules.tracing.mlflow", fake)
    with pytest.raises(ValueError, match="/llmops/me-dev"):
        set_trace_destination(CONFIG)
    fake.set_experiment.assert_not_called()
