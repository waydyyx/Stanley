"""Agent incarné Stanley : outils de perception/mouvement, boucle LLM, curiosité."""

from .loop import AgentResult, StanleyAgent, parse_agent_output
from .tools import AgentContext, ToolError, ToolRegistry, ToolSpec, build_tool_registry

__all__ = [
    "AgentContext",
    "AgentResult",
    "StanleyAgent",
    "ToolError",
    "ToolRegistry",
    "ToolSpec",
    "build_tool_registry",
    "parse_agent_output",
]
