"""Отправка событий одного запуска в локальный Langfuse через OTLP/HTTP."""
import json
import logging
import os
from time import time_ns
from uuid import uuid4

import httpx


class TimedEvents(list):
    """Журнал событий одного запуска с временными метками для трассировки."""
    def append(self, event):
        """Добавляет событие с временем в наносекундах, сохраняя явно заданную метку."""
        super().append({"time_ns": time_ns(), **event})


def span(trace_id, name, start, end, attributes, parent=None):
    """Структура одного наблюдения в формате OTLP/JSON."""
    result = {"traceId": trace_id, "spanId": uuid4().hex[:16], "name": name,
              "startTimeUnixNano": str(start), "endTimeUnixNano": str(end),
              "attributes": [{"key": key, "value": {"stringValue": str(value)}}
                             for key, value in attributes.items() if value is not None]}
    if parent:
        result["parentSpanId"] = parent
    return result


def trace_payload(run, mode, started_ns):
    """Собирает дерево наблюдений OTLP для Langfuse и связывает трассы реплик общим session_id."""
    trace_id = run["run_id"]
    root = span(trace_id, "agent.run", started_ns, time_ns(), {
        "langfuse.trace.name": f"agent.run · {mode} · {run['status']}",
        "session.id": run["session_id"],
        "langfuse.trace.metadata.run_id": trace_id,
        "langfuse.trace.metadata.previous_run_id": run.get("previous_run_id"),
        "langfuse.trace.metadata.mode": mode,
        "langfuse.trace.output": json.dumps({"status": run["status"], "skill": run.get("skill")}),
        "langfuse.observation.type": "agent",
    })
    spans = [root]
    for event in run["trace"]:
        name = event["event"]
        kind = {"hook": "guardrail", "skill_attempt": "tool", "tool_attempt": "tool"}.get(name, "event")
        # Тексты диалога, reasoning и HTTP-заголовки остаются за границей экспорта.
        fields = {f"langfuse.observation.metadata.{key}": event[key]
                  for key in ("round", "stage", "decision", "attempt", "tool", "skill", "call_id", "status",
                              "http_status", "provider_code", "model_retries")
                  if key in event}
        label = event.get("stage") or event.get("tool") or event.get("skill") or event.get("status")
        if name == "model_call":
            kind = "generation" if mode == "live" else "span"
            label = event.get("model", mode)
            fields["langfuse.observation.model.name"] = event.get("model")
            usage = event.get("usage", {})
            if usage:
                tokens = {key: usage[source] for key, source in (("input", "prompt_tokens"),
                          ("output", "completion_tokens"), ("total", "total_tokens")) if source in usage}
                fields["langfuse.observation.usage_details"] = json.dumps(tokens)
        fields["langfuse.observation.type"] = kind
        start = event.get("time_ns", started_ns)
        spans.append(span(trace_id, f"{name} · {label}" if label else name, start,
                          event.get("end_ns", start), fields, parent=root["spanId"]))
    return {"resourceSpans": [{"resource": {"attributes": [
        {"key": "service.name", "value": {"stringValue": "agent-seminar"}}]},
        "scopeSpans": [{"scope": {"name": "seminar.graph"}, "spans": spans}]}]}


async def export_run(run, *, mode, started_ns):
    """Отправляет наблюдения в Langfuse и возвращает статус экспорта и ссылку на трассу."""
    host = os.getenv("LANGFUSE_HOST")
    public, secret = os.getenv("LANGFUSE_PUBLIC_KEY"), os.getenv("LANGFUSE_SECRET_KEY")
    if not all((host, public, secret)):
        return {"langfuse_status": "disabled", "trace_url": None}
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            response = await client.post(host.rstrip("/") + "/api/public/otel/v1/traces",
                                         auth=(public, secret), json=trace_payload(run, mode, started_ns))
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict):
                raise ValueError("Некорректный ответ OTLP")
            partial = data.get("partialSuccess") or {}
            if not isinstance(partial, dict) or str(partial.get("rejectedSpans", 0)) != "0":
                raise ValueError("Langfuse отклонил часть наблюдений")
    except (httpx.HTTPError, ValueError) as exc:
        status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else type(exc).__name__
        logging.getLogger(__name__).warning("Langfuse export %s: %s", run["run_id"], status)
        return {"langfuse_status": "unavailable", "trace_url": None}
    ui = os.environ.get("LANGFUSE_PUBLIC_URL", host).rstrip("/")
    project = os.environ.get("LANGFUSE_PROJECT_ID", "agent-systems")
    return {"langfuse_status": "accepted", "trace_url": f"{ui}/project/{project}/traces/{run['run_id']}"}
