"""Call Alpha Vantage MCP directly; no LLM or agent involved.

Install from SDK root with `python -m pip install -e ".[examples]" mcp`.
Run from any directory. Reads credentials from the SDK root `.env`.
Observra automatically records the direct MCP tool-call duration.
"""

import asyncio
import logging
import os
import time
from pathlib import Path
from urllib.parse import urlencode

import httpx
from dotenv import load_dotenv
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

import observra

load_dotenv(Path(__file__).resolve().parent / ".env", override=True)

gateway_url = os.environ["PROXY_BASE_URL"]
observra.configure(
    gateway_url=gateway_url,
    gateway_key=os.environ["GATEWAY_KEY"],
    insecure=True,
)
logging.getLogger("mcp.client.streamable_http").setLevel(logging.ERROR)


async def main() -> None:
    mcp_url = "https://mcp.alphavantage.co/mcp?" + urlencode(
        {"apikey": os.environ["ALPHAVANTAGE_API_KEY"]}
    )

    async with httpx.AsyncClient(timeout=60) as http_client, streamable_http_client(  # noqa: SIM117
        mcp_url,
        http_client=http_client,
    ) as (read_stream, write_stream, _):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools
            tool = next(
                (
                    item
                    for item in tools
                    if item.name.lower().endswith("time_series_daily")
                ),
                None,
            )
            if tool is None:
                raise RuntimeError("Alpha Vantage TIME_SERIES_DAILY tool was not found.")

            print(f"Calling MCP tool: {tool.name}", flush=True)
            started = time.perf_counter()
            result = await session.call_tool(
                tool.name,
                {"symbol": "IBM", "outputsize": "compact"},
            )
            elapsed_ms = (time.perf_counter() - started) * 1000
            print(f"Tool call returned in {elapsed_ms:.0f} ms", flush=True)
            print(f"MCP result: {'error' if result.isError else 'success'}", flush=True)
            for item in result.content:
                if hasattr(item, "text"):
                    print(item.text)


asyncio.run(main())
