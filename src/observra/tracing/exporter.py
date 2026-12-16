"""Export completed OpenTelemetry spans to the Observra gateway."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import httpx
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

logger = logging.getLogger("observra")


def _span_to_dict(span: ReadableSpan) -> dict[str, Any]:
    context = span.get_span_context()
    if context is None or not context.is_valid:
        raise ValueError("cannot export span without a valid span context")
    if span.start_time is None or span.end_time is None:
        raise ValueError("cannot export span without start and end timestamps")

    parent = span.parent
    status = span.status

    return {
        "traceId": format(context.trace_id, "032x"),
        "spanId": format(context.span_id, "016x"),
        "parentSpanId": (
            format(parent.span_id, "016x")
            if parent is not None and parent.is_valid
            else None
        ),
        "name": span.name,
        "kind": int(span.kind.value),
        "startTime": span.start_time / 1_000_000,
        "endTime": span.end_time / 1_000_000,
        "attributes": dict(span.attributes or {}),
        "status": {
            "code": int(status.status_code.value),
            **({"message": status.description} if status.description else {}),
        },
    }


class GatewayExporter(SpanExporter):
    """Send Observra SDK spans to the gateway's span-ingest endpoint.

    Export runs on OpenTelemetry's batch processor thread. Failures are
    reported but never escape into provider or framework calls.
    """

    def __init__(self, gateway_url: str, gateway_key: str) -> None:
        self._url = f"{gateway_url.rstrip('/')}/__observability/spans"
        self._gateway_key = gateway_key
        from observra.providers.httpx_patch import bypass_provider_mounts

        with bypass_provider_mounts():
            self._client = httpx.Client(timeout=10.0)

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        if not spans:
            return SpanExportResult.SUCCESS

        try:
            response = self._client.post(
                self._url,
                json=[_span_to_dict(span) for span in spans],
                headers={"X-Gateway-Key": self._gateway_key},
            )
            response.raise_for_status()
            result = response.json()
            rejected = result.get("rejected", 0) if isinstance(result, dict) else 0
            if rejected:
                logger.warning("observra: gateway rejected %d span(s)", rejected)
                return SpanExportResult.FAILURE
            return SpanExportResult.SUCCESS
        except Exception:
            logger.warning("observra: failed to export spans to gateway", exc_info=True)
            return SpanExportResult.FAILURE

    def shutdown(self) -> None:
        self._client.close()
