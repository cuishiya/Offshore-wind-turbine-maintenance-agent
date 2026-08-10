from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain.tools import BaseTool
from langchain_deepseek import ChatDeepSeek
from pydantic import SecretStr

from wind_agent.agent.prompt import SYSTEM_PROMPT
from wind_agent.schemas import AgentDraft


def build_model(model_name: str, api_key: SecretStr):
    """Create the deterministic DeepSeek chat model used by the agent."""
    return ChatDeepSeek(
        model=model_name,
        api_key=api_key,
        temperature=0,
        timeout=60,
        max_retries=0,
        extra_body={"thinking": {"type": "disabled"}},
    )


def build_agent(model, tools: list[BaseTool]):
    """Build the single evidence-grounded LangChain agent."""
    return create_agent(
        model=model,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        response_format=ToolStrategy(AgentDraft, handle_errors=False),
    )
