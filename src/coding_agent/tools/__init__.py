"""Local tools exposed to the coding model."""

from coding_agent.tools.base import Tool, ToolContext, ToolRegistry
from coding_agent.tools.command import make_command_tool
from coding_agent.tools.files import make_file_tools
from coding_agent.tools.search import make_search_tool

__all__ = [
    "Tool",
    "ToolContext",
    "ToolRegistry",
    "make_command_tool",
    "make_file_tools",
    "make_search_tool",
]
