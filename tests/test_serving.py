"""The agent as a ResponsesAgent, on a fake model and a fake database."""

from typing import Any

import mlflow
import pytest
from mlflow.models import ModelConfig
from mlflow.types.responses import ResponsesAgentRequest, ResponsesAgentResponse
from test_agent import agent, reply
from test_memory import connection

from vehicle_rules.config import ProjectConfig, load_config
from vehicle_rules.serving import VehicleRulesResponsesAgent, last_user_text, model_config


def responses_agent(*replies: Any) -> VehicleRulesResponsesAgent:  # noqa: ANN401
    """Return the agent of the replies, on a database with no stored messages, owned by "me"."""
    return VehicleRulesResponsesAgent(agent(*replies), connection(), "me")


def request(*messages: dict[str, Any], **custom_inputs: str) -> ResponsesAgentRequest:
    """Return a request with the messages and custom inputs."""
    return ResponsesAgentRequest(input=list(messages), custom_inputs=custom_inputs or None)


def sent_messages(bot: VehicleRulesResponsesAgent) -> list[dict[str, Any]]:
    """Return what the model was sent in the last call."""
    return bot.agent.client.chat.completions.create.call_args.kwargs["messages"]


def test_the_answer_comes_back_as_a_message_with_its_ids() -> None:
    """The response is a valid ResponsesAgentResponse, which says the session and request it belongs to."""
    response = responses_agent(reply("No.")).predict(request({"role": "user", "content": "Q"}, request_id="r-1"))
    assert isinstance(response, ResponsesAgentResponse)
    assert response.output[0].content[0]["text"] == "No."
    assert response.custom_outputs["request_id"] == "r-1"


def test_only_the_last_question_is_asked() -> None:
    """Earlier messages in the request are not the history: that comes from the session."""
    bot = responses_agent(reply("Yes."))
    earlier = [{"role": "user", "content": "Fake"}, {"role": "assistant", "content": "History"}]
    bot.predict(request(*earlier, {"role": "user", "content": [{"type": "input_text", "text": "Real"}]}))
    assert [m["content"] for m in sent_messages(bot)] == ["rules", "Real"]


def test_a_given_session_is_continued() -> None:
    """Its ID goes to the database, the trace and the response."""
    bot = responses_agent(reply("Yes."))
    response = bot.predict(request({"role": "user", "content": "Q"}, session_id="s-1", request_id="r-1"))
    assert response.custom_outputs["session_id"] == "s-1"
    assert ("s-1", "me") in [call.args[1] for call in bot.conn.execute.call_args_list]
    mlflow.flush_trace_async_logging()
    trace = mlflow.get_trace(mlflow.get_last_active_trace_id())
    assert trace.info.trace_metadata["mlflow.trace.session"] == "s-1"
    assert trace.info.client_request_id == "r-1"


def test_without_a_session_a_new_one_is_returned() -> None:
    """So that the caller can continue it, and every turn has an ID to find it by."""
    custom = responses_agent(reply("Yes.")).predict(request({"role": "user", "content": "Q"})).custom_outputs
    assert custom["session_id"]
    assert custom["request_id"].startswith("req-")


def test_the_request_cannot_set_the_owner() -> None:
    """The owner is who the agent runs as: an owner in the request is ignored."""
    bot = responses_agent(reply("Yes."))
    bot.predict(request({"role": "user", "content": "Q"}, session_id="s-1", owner_id="someone-else"))
    parameters = [value for call in bot.conn.execute.call_args_list for value in call.args[1]]
    assert "me" in parameters
    assert "someone-else" not in parameters


@pytest.mark.parametrize(
    "messages",
    [[], [{"role": "assistant", "content": "Hello"}], [{"role": "user", "content": "  "}]],
)
def test_a_request_without_a_question_is_an_error(messages: list[dict[str, Any]]) -> None:
    """Rather than a turn on an empty question."""
    with pytest.raises(ValueError, match="no question"):
        last_user_text(request(*messages).input)


@pytest.mark.parametrize("env", ["dev", "acc", "prd"])
def test_the_logged_config_reads_back_as_the_same_config(env: str) -> None:
    """agent_model.py rebuilds the config from what was logged: nothing may be lost or renamed on the way."""
    config = load_config(env=env)
    logged = ModelConfig(development_config=model_config(config)).to_dict()
    assert ProjectConfig.model_validate(logged) == config
