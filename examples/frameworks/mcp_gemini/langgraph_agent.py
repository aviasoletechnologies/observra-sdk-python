"""LangGraph + Gemini + Alpha Vantage MCP, with Observra tracing.

Install: from SDK root run `python -m pip install -e ".[examples,langgraph]" langchain-google-genai`.
Set GEMINI_API_KEY, GATEWAY_KEY, and ALPHAVANTAGE_API_KEY in the SDK root .env.
"""

import asyncio
import logging
import os
from pathlib import Path
from urllib.parse import urlencode

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent

try:
    from langchain_mcp_adapters.client import MultiServerMCPClient
except ModuleNotFoundError as error:
    if error.name != "langchain_mcp_adapters":
        raise
    raise SystemExit(
        'Missing MCP adapter. From SDK root run: '
        'python -m pip install -e ".[examples,langgraph]" langchain-google-genai'
    ) from None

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
    client = MultiServerMCPClient(
        {"alphavantage": {"transport": "streamable_http", "url": mcp_url}}
    )
    tools = [
        tool
        for tool in await client.get_tools()
        if tool.name.lower().endswith("time_series_daily")
    ]
    if not tools:
        raise RuntimeError("Alpha Vantage TIME_SERIES_DAILY tool was not discovered.")
    agent = create_react_agent(
        ChatGoogleGenerativeAI(
            model="gemini-3.5-flash-lite"
        ),
        tools,
        prompt=(
            "Use the available Alpha Vantage tool for current market data. "
            "Do not answer from memory."
        ),
    )
    result = await agent.ainvoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Use TIME_SERIES_DAILY to retrieve IBM's daily stock data. "
                    "Summarize the latest available observations.",
                }
            ]
        }
    )
    print(result["messages"][-1].content)


asyncio.run(main())
