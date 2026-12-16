"""CrewAI + Gemini + Alpha Vantage MCP, with Observra tracing.

Install: pip install observra-sdk-python[examples] crewai
Set GEMINI_API_KEY, GATEWAY_KEY, and ALPHAVANTAGE_API_KEY in the SDK root .env.
"""

import os
import sys
from pathlib import Path
from urllib.parse import urlencode

# CrewAI emits Unicode status glyphs; use UTF-8 in Windows terminals.
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")

from crewai import LLM, Agent, Crew, Task
from crewai.events.event_listener import event_listener
from crewai.mcp import MCPServerHTTP, StaticToolFilter
from dotenv import load_dotenv

import observra

# CrewAI's default MCP event output prints full URLs; Alpha Vantage key is in query.
event_listener.formatter.verbose = False

load_dotenv(Path(__file__).resolve().parent / ".env", override=True)

gateway_url = os.environ["PROXY_BASE_URL"]
observra.configure(
    gateway_url=gateway_url,
    gateway_key=os.environ["GATEWAY_KEY"],
    insecure=True,
)
observra.instrument()

api_key = os.environ["ALPHAVANTAGE_API_KEY"]
mcp_url = f"https://mcp.alphavantage.co/mcp?{urlencode({'apikey': api_key})}"
mcp_server = MCPServerHTTP(
    url=mcp_url,
    # CrewAI normalizes tool names to lowercase before applying filters.
    tool_filter=StaticToolFilter(allowed_tool_names=["time_series_daily"]),
    cache_tools_list=True,
)
llm = LLM(
    model="gemini/gemini-3.5-flash-lite",
    api_key=os.environ["GEMINI_API_KEY"],
    timeout=60,
)
agent = Agent(
    role="Market data analyst",
    goal="Retrieve and summarize current IBM daily stock observations using the MCP tool.",
    backstory="You verify market data by calling the available Alpha Vantage tool.",
    llm=llm,
    max_iter=4,
    max_execution_time=120,
    verbose=False,
)
task = Task(
    description=(
        "Use TIME_SERIES_DAILY to retrieve IBM's daily stock data. "
        "Summarize the latest available observations; do not answer from memory."
    ),
    expected_output="A concise summary of the latest IBM daily observations returned by the tool.",
    agent=agent,
)
mcp_tools = agent.get_mcp_tools([mcp_server])
if not mcp_tools:
    raise RuntimeError("CrewAI discovered no TIME_SERIES_DAILY MCP tool.")
agent.tools.extend(mcp_tools)

result = Crew(agents=[agent], tasks=[task], verbose=False).kickoff()
print(result)
