"""The agent as an MLflow ResponsesAgent: the one entry point for evaluation, logging and serving.

A request carries one question. The conversation before it comes from the session in Lakebase, not from the request,
so a caller cannot hand the agent a history it did not have. The owner of a session is the identity the agent runs
as, never a value in the request: in a notebook that is the user, once served it is the endpoint's service principal,
so every caller then shares one owner. A per-caller owner needs the caller's verified identity, which comes with
deployment.
"""

from typing import Any
from uuid import uuid4

import psycopg
from databricks.sdk import WorkspaceClient
from mlflow.pyfunc import ResponsesAgent
from mlflow.types.responses import ResponsesAgentRequest, ResponsesAgentResponse

from vehicle_rules.agent import VehicleRulesAgent, gateway_client
from vehicle_rules.config import ProjectConfig
from vehicle_rules.memory import chat, ensure_table, new_session_id
from vehicle_rules.search import connect
from vehicle_rules.tools import genie_tools, make_tools
from vehicle_rules.vehicles import lookup_car


def model_config(config: ProjectConfig) -> dict[str, Any]:
    """Return the config as the model_config to log with the agent, which agent_model.py reads back."""
    return config.model_dump(by_alias=True, mode="json")


def last_user_text(items: list[Any]) -> str:
    """Return the text of the last user message of a request; an error if it has none."""
    for item in reversed(items):
        if getattr(item, "role", None) != "user":
            continue
        content = item.content
        text = content if isinstance(content, str) else "".join(getattr(part, "text", "") for part in content)
        if text.strip():
            return text
    raise ValueError("The request has no question: it needs a user message with text.")


class VehicleRulesResponsesAgent(ResponsesAgent):
    """Answer one question in its session, as a ResponsesAgent."""

    def __init__(self, agent: VehicleRulesAgent, conn: psycopg.Connection, owner_id: str) -> None:
        self.agent = agent
        self.conn = conn
        self.owner_id = owner_id

    @classmethod
    def from_config(cls, config: ProjectConfig) -> "VehicleRulesResponsesAgent":
        """Build the agent with its tools, its database and its owner, as the identity this process runs as."""
        workspace = WorkspaceClient()
        conn = connect(config, workspace)
        ensure_table(conn)
        agent = VehicleRulesAgent(
            gateway_client(workspace),
            config,
            make_tools(conn, config, workspace) + genie_tools(config, workspace),
            lambda plate: lookup_car(config, workspace, plate),
        )
        return cls(agent, conn, workspace.current_user.me().user_name)

    def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        """Answer the request's question in its session, a new one if it names none; return the answer and IDs."""
        question = last_user_text(request.input)
        custom = request.custom_inputs or {}
        session_id = custom.get("session_id") or new_session_id()
        request_id = custom.get("request_id") or f"req-{uuid4()}"
        turn = chat(self.conn, self.agent, session_id, self.owner_id, question, request_id=request_id)
        return ResponsesAgentResponse(
            output=[self.create_text_output_item(turn.answer, id=f"msg-{uuid4()}")],
            custom_outputs={"session_id": session_id, "request_id": request_id},
        )
