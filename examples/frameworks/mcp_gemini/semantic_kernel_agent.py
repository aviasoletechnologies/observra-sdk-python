"""Semantic Kernel + Gemini + Alpha Vantage MCP, with Observra tracing.

Install: pip install observra-sdk-python[examples,semantic-kernel] mcp
Set GEMINI_API_KEY, GATEWAY_KEY, and ALPHAVANTAGE_API_KEY in the SDK root .env.
"""

import asyncio
import logging
import os
from pathlib import Path
from urllib.parse import urlencode

from dotenv import load_dotenv
from semantic_kernel import Kernel
from semantic_kernel.connectors.ai.function_choice_behavior import FunctionChoiceBehavior
from semantic_kernel.connectors.ai.google.google_ai import (
    GoogleAIChatPromptExecutionSettings,
)
from semantic_kernel.connectors.ai.google.google_ai.services.google_ai_chat_completion import (
    GoogleAIChatCompletion,
)
from semantic_kernel.connectors.mcp import MCPStreamableHttpPlugin
from semantic_kernel.functions.kernel_arguments import KernelArguments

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
    async with MCPStreamableHttpPlugin(
        name="AlphaVantage", url=mcp_url, load_prompts=False
    ) as plugin:
        kernel = Kernel()
        kernel.add_service(
            GoogleAIChatCompletion(
                service_id="gemini",
                gemini_model_id="gemini-3.5-flash-lite",
                api_key=os.environ["GEMINI_API_KEY"],
            )
        )
        kernel.add_plugin(plugin)
        settings = GoogleAIChatPromptExecutionSettings(service_id="gemini")
        settings.function_choice_behavior = FunctionChoiceBehavior.Auto(
            filters={"included_functions": ["AlphaVantage-TIME_SERIES_DAILY"]}
        )
        result = await kernel.invoke_prompt(
            "Use the AlphaVantage TIME_SERIES_DAILY tool to retrieve IBM's daily "
            "stock data. Summarize the latest available observations; do not "
            "answer from memory.",
            arguments=KernelArguments(settings=settings),
        )
        print(result)


asyncio.run(main())
