"""Capture the real duration of direct MCP Python client tool calls."""

from __future__ import annotations

import importlib
import logging
import threading
from functools import wraps
from typing import Any

from observra.config import get_config
from observra.tracing.conventions import Attr, SpanKind
from observra.tracing.tracer import ObservraTracer, get_tracer, safe_set_attributes

logger = logging.getLogger("observra")
_patched = False
_patch_lock = threading.Lock()


def _tracer_or_none() -> ObservraTracer | None:
    try:
        return get_tracer(get_config())
    except Exception:  # noqa: BLE001
        return None


def patch() -> None:
    """Patch public ``ClientSession.call_tool`` when the optional MCP SDK exists."""
    global _patched
    with _patch_lock:
        if _patched:
            return
        try:
            session_module = importlib.import_module("mcp.client.session")
            client_session = session_module.ClientSession
            original = client_session.call_tool
        except (ImportError, AttributeError, ModuleNotFoundError):
            return

        if getattr(original, "__observra_mcp_patch__", False):
            _patched = True
            return

        @wraps(original)
        async def call_tool(self: Any, name: str, *args: Any, **kwargs: Any) -> Any:
            tracer = _tracer_or_none()
            if tracer is None:
                return await original(self, name, *args, **kwargs)

            tool_name = str(name)[:256]
            with tracer.start_span(
                f"tool.mcp.{tool_name[:128]}",
                SpanKind.TOOL,
                {Attr.TOOL_NAME: tool_name, "mcp.protocol": "MCP"},
            ) as span:
                result = await original(self, name, *args, **kwargs)
                if getattr(result, "isError", getattr(result, "is_error", False)):
                    safe_set_attributes(span, {"mcp.is_error": True})
                    try:
                        from opentelemetry import trace as trace_api

                        if span is not None:
                            span.set_status(
                                trace_api.Status(
                                    trace_api.StatusCode.ERROR,
                                    "MCP tool returned an error",
                                )
                            )
                    except Exception:
                        logger.debug("observra: could not mark MCP tool result as error", exc_info=True)
                return result

        call_tool.__observra_mcp_patch__ = True  # type: ignore[attr-defined]
        client_session.call_tool = call_tool
        _patched = True

