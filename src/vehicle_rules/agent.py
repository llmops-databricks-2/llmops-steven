"""The agent: fixed steps for the plate around a loop in which the model chooses its tools.

Code finds the plate and looks up the car, so that the facts of a car never depend on what the model chooses. The
model then reads the regulation and applies it. docs/week-3.md has the design. A turn cannot crash on a tool: what
goes wrong in a call goes back to the model as the result of that call.

Each turn is an MLflow trace: a span for the turn, the plate lookup, each model call and each tool call, tagged with
the version that ran. docs/week-4.md has what a span keeps and why.
"""

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import mlflow
from databricks.sdk import WorkspaceClient
from mlflow.entities import LiveSpan, SpanType
from mlflow.tracing import set_span_chat_tools
from mlflow.tracing.constant import SpanAttributeKey
from openai import OpenAI

from vehicle_rules.config import ProjectConfig
from vehicle_rules.tools import Tool, tool_error
from vehicle_rules.tracing import configure_tracing, version_tags
from vehicle_rules.vehicles import find_plate

MAX_ITERATIONS = 10
UNFINISHED = "I could not finish this within the limit of steps, so I have no complete answer. Please ask it again."

Message = dict[str, Any]


@dataclass(frozen=True)
class Turn:
    """What a turn produced: the answer, and the messages to keep for the next turn."""

    answer: str
    messages: list[Message]


def gateway_client(workspace: WorkspaceClient) -> OpenAI:
    """Return an OpenAI client on the AI Gateway, with the current Databricks credential."""
    token = workspace.config.authenticate()["Authorization"].removeprefix("Bearer ")
    return OpenAI(api_key=token, base_url=f"{workspace.config.host.rstrip('/')}/ai-gateway/mlflow/v1")


def car_message(plate: str, car: dict[str, Any] | None) -> Message:
    """Return what the register says about a plate, as a system message: only code writes it."""
    if car is None:
        content = f"Plate {plate} is not in the register, which holds passenger cars only. This car is not known."
    else:
        content = f"Facts of the owner's car, from the vehicle register: {json.dumps(car, ensure_ascii=False)}"
    return {"role": "system", "content": content}


def assistant_message(message: Any) -> Message:  # noqa: ANN401
    """Return a model's reply as a plain message, which can be sent back and stored."""
    calls = [
        {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}}
        for c in message.tool_calls or []
    ]
    return {"role": "assistant", "content": message.content} | ({"tool_calls": calls} if calls else {})


def token_usage(response: Any) -> dict[str, int] | None:  # noqa: ANN401
    """Return the tokens a model call used, in MLflow's terms; None if the response does not say."""
    usage = getattr(response, "usage", None)
    counts = [getattr(usage, name, None) for name in ("prompt_tokens", "completion_tokens", "total_tokens")]
    if not all(isinstance(count, int) for count in counts):
        return None
    return dict(zip(("input_tokens", "output_tokens", "total_tokens"), counts, strict=True))


class VehicleRulesAgent:
    """Answer one turn of a conversation about the rules for a car."""

    def __init__(
        self,
        client: OpenAI,
        config: ProjectConfig,
        tools: list[Tool],
        lookup: Callable[[str], dict[str, Any] | None],
    ) -> None:
        self.client = client
        self.model = config.llm_endpoint
        self.system_prompt = config.system_prompt
        self.tools = {tool.name: tool for tool in tools}
        self.lookup = lookup
        self.trace_tags = version_tags(config, max_iterations=MAX_ITERATIONS)
        configure_tracing()

    def chat(self, message: str, history: Iterable[Message] = ()) -> Turn:
        """Answer a message after the earlier messages of its session; return the answer and the new messages."""
        history = list(history)
        with mlflow.start_span(name="vehicle_rules_agent", span_type=SpanType.AGENT) as span:
            span.set_inputs({"message": message, "earlier_messages": len(history)})
            mlflow.update_current_trace(tags=self.trace_tags)
            turn, rounds = self._turn(message, history)
            span.set_attributes({"model_rounds": rounds, "finished": turn.answer != UNFINISHED})
            span.set_outputs({"answer": turn.answer})
        return turn

    def _turn(self, message: str, history: list[Message]) -> tuple[Turn, int]:
        """Run the plate step and the tool loop; return the turn and how many times the model was asked."""
        new = []
        if plate := find_plate(message):
            new.append(car_message(plate, self._lookup(plate)))
        new.append({"role": "user", "content": message})
        earlier = [{"role": "system", "content": self.system_prompt}, *history]

        for round_ in range(1, MAX_ITERATIONS + 1):
            reply = self._ask([*earlier, *new])
            new.append(assistant_message(reply))
            if not reply.tool_calls:
                return Turn(reply.content or "", new), round_
            new += [self._result(call) for call in reply.tool_calls]

        new.append({"role": "assistant", "content": UNFINISHED})
        return Turn(UNFINISHED, new), MAX_ITERATIONS

    def _lookup(self, plate: str) -> dict[str, Any] | None:
        """Look up the car of a plate, in a span of its own: a wrong answer can start with a car not found."""
        with mlflow.start_span(name="plate_lookup", span_type=SpanType.TOOL) as span:
            span.set_inputs({"plate": plate})
            car = self.lookup(plate)
            span.set_attribute("found", car is not None)
            span.set_outputs(car)
        return car

    def _ask(self, messages: list[Message]) -> Any:  # noqa: ANN401
        """Return the model's reply, which is an answer or a request for tool calls."""
        specs = [tool.spec for tool in self.tools.values()]
        with mlflow.start_span(name="model", span_type=SpanType.CHAT_MODEL) as span:
            span.set_inputs({"model": self.model, "messages": messages})
            self._attach_tools(span, specs)
            response = self.client.chat.completions.create(
                model=self.model, messages=messages, tools=specs, temperature=0
            )
            reply = response.choices[0].message
            if usage := token_usage(response):
                span.set_attribute(SpanAttributeKey.CHAT_USAGE, usage)
            span.set_outputs(assistant_message(reply))
        return reply

    @staticmethod
    def _attach_tools(span: LiveSpan, specs: list[dict[str, Any]]) -> None:
        """Show the tools on a model span, unless MLflow cannot read them.

        MLflow checks them against the OpenAI format. A tool that does not fit, such as one whose schema comes from an
        MCP server, must not fail the turn, so the span then goes without.
        """
        try:
            set_span_chat_tools(span, specs)
        except Exception as error:
            span.set_attribute("tools_not_shown", str(error)[:200])

    def _result(self, call: Any) -> Message:  # noqa: ANN401
        """Run a tool call and return its result, which is an error if anything went wrong."""
        return {
            "role": "tool",
            "tool_call_id": call.id,
            "content": self._run(call.function.name, call.function.arguments),
        }

    def _run(self, name: str, arguments: str) -> str:
        """Run a tool call in a span named after the tool. A result that reports a problem marks the span as an error."""
        with mlflow.start_span(name=name, span_type=SpanType.TOOL) as span:
            span.set_inputs({"arguments": arguments})
            result = self._call(name, arguments)
            span.set_outputs(result)
            if result.startswith('{"error"'):
                span.set_status("ERROR")
        return result

    def _call(self, name: str, arguments: str) -> str:
        """Run a tool by name, with arguments that come from the model and are not to be trusted."""
        if name not in self.tools:
            return tool_error(f"There is no tool called {name}.")
        try:
            return self.tools[name].run(**json.loads(arguments or "{}"))
        except json.JSONDecodeError:
            return tool_error(f"The arguments of {name} are not valid JSON.")
        except Exception as error:
            return tool_error(f"{name} failed: {error}")
