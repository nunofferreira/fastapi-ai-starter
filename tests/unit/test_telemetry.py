import json
import logging
import sys

from opentelemetry.sdk.trace import TracerProvider

from app.core.telemetry import CorrelationFilter, JsonFormatter


def test_json_formatter_renders_message_extras_and_exception() -> None:
    record = logging.LogRecord(
        "app.test", logging.ERROR, __file__, 10, "job %s failed", ("42",), None
    )
    record.__dict__["attempt"] = 3
    try:
        raise ValueError("boom")
    except ValueError:
        record.exc_info = sys.exc_info()

    payload = json.loads(JsonFormatter().format(record))

    assert payload["level"] == "ERROR"
    assert payload["logger"] == "app.test"
    assert payload["message"] == "job 42 failed"
    assert payload["attempt"] == 3
    assert "ValueError: boom" in payload["exception"]
    assert payload["timestamp"].endswith("+00:00")


def test_correlation_filter_stamps_the_active_trace_context() -> None:
    tracer = TracerProvider(shutdown_on_exit=False).get_tracer("test")
    record = logging.LogRecord("app.test", logging.INFO, __file__, 10, "hello", None, None)

    with tracer.start_as_current_span("operation") as span:
        assert CorrelationFilter().filter(record)

    context = span.get_span_context()
    assert record.__dict__["trace_id"] == f"{context.trace_id:032x}"
    assert record.__dict__["span_id"] == f"{context.span_id:016x}"
