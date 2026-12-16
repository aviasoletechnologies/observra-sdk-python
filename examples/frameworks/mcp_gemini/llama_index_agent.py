"""LlamaIndex + Gemini + Alpha Vantage MCP, with Observra tracing.

Install: pip install "observra-sdk-python[examples]" llama-index-core \
    llama-index-llms-google-genai llama-index-tools-mcp
Set GEMINI_API_KEY, GATEWAY_KEY, and ALPHAVANTAGE_API_KEY in the SDK root .env.
"""

import asyncio
import logging
import os
from pathlib import Path
from urllib.parse import urlencode

from dotenv import load_dotenv
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.tools.mcp import BasicMCPClient, McpToolSpec

import observra

load_dotenv(Path(__file__).resolve().parent / ".env", override=True)

gateway_url = os.environ["PROXY_BASE_URL"]
observra.configure(
    gateway_url=gateway_url,
    gateway_key=os.environ["GATEWAY_KEY"],
    insecure=True,
)
observra.instrument()
logging.getLogger("mcp.client.streamable_http").setLevel(logging.ERROR)


async def main() -> None:
    api_key = os.environ["ALPHAVANTAGE_API_KEY"]
    mcp_url = f"https://mcp.alphavantage.co/mcp?{urlencode({'apikey': api_key})}"
    client = BasicMCPClient(mcp_url)
    tools = [
        tool
        for tool in await McpToolSpec(client=client).to_tool_list_async()
        if tool.metadata.name.lower().endswith("time_series_daily")
    ]
    if not tools:
        raise RuntimeError("Alpha Vantage TIME_SERIES_DAILY tool was not discovered.")
    agent = FunctionAgent(
        tools=tools,
        llm=GoogleGenAI(model="gemini-3.1-flash-lite", api_key=os.environ["GEMINI_API_KEY"]),
        system_prompt=(
            "Use the available Alpha Vantage tool for current market data. "
            "Do not answer from memory."
        ),
    )
    result = await agent.run(
        "Use TIME_SERIES_DAILY to retrieve IBM's daily stock data. "
        "Summarize the latest available observations."
    )
    print(result)


asyncio.run(main())
