"""REST API запускает граф и подключает его к отдельному MCP-серверу по HTTP."""
import os
from collections import OrderedDict
from time import time_ns
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from .course_skills import SkillName
from .graph import Mode, Scenario, archive_session, finish, run_agent
from .observability import export_run


class RunRequest(BaseModel):
    """Одна реплика для POST /runs. previous_run_id связывает ответ на уточнение с предыдущим запуском."""
    prompt: str = Field(min_length=1, max_length=4000)
    mode: Mode = "live"
    scenario: Scenario = "search"
    skill: SkillName | None = None
    previous_run_id: str | None = None
    max_steps: int = Field(default=4, ge=0, le=8)


MCP_URL = os.getenv("MCP_URL", "http://mcp:8001/mcp")
PUBLIC_MCP_URL = os.getenv("PUBLIC_MCP_URL", "http://127.0.0.1:18766/mcp")
app = FastAPI(title="Учебный агент")
runs = OrderedDict()  # Последние 100 завершённых запусков текущего локального процесса.


@app.get("/health")
async def health():
    """Возвращает состояние API и признак наличия ключа для live-режима."""
    return {"status": "ok", "live_configured": bool(os.getenv("OPENAI_API_KEY"))}


@app.post("/runs")
async def create_run(request: RunRequest):
    """Запускает граф для новой реплики или продолжает уточнение, затем сохраняет результат и экспортирует трассу."""
    previous = None
    options = request.model_dump(exclude={"prompt", "previous_run_id"})
    if request.previous_run_id:
        previous = runs.get(request.previous_run_id)
        if previous is None:
            raise HTTPException(404, "Предыдущий запуск отсутствует в локальной истории.")
        if previous["status"] != "needs_input":
            raise HTTPException(409, "Продолжить можно только диалог, ожидающий уточнения.")
        options = {**previous["settings"], "skill": previous["skill"], "previous_slots": previous["slots"],
                   "dialogue": previous["dialogue"]}
    started_ns = time_ns()
    try:
        async with archive_session(MCP_URL) as client:
            result = await run_agent(client, request.prompt, **options)
    except Exception as exc:
        failed = finish("tool_error", "Ошибка подключения к MCP-серверу.",
                        [{"event": "mcp_error", "error_type": type(exc).__name__}])
        result = {"run_id": uuid4().hex, **failed}
    if previous:
        result["previous_run_id"] = request.previous_run_id
    if result["status"] == "needs_input":
        result["settings"] = {k: options[k] for k in ("mode", "scenario", "max_steps")}
    result["session_id"] = previous["session_id"] if previous else result["run_id"]
    result.update(await export_run(result, mode=options["mode"], started_ns=started_ns))
    runs[result["run_id"]] = result
    if len(runs) > 100:
        runs.popitem(last=False)
    return result


@app.get("/runs/{run_id}")
async def get_run(run_id: str):
    """Возвращает результат и полную трассу из памяти API. Для неизвестного run_id возвращает HTTP 404."""
    if run_id not in runs:
        raise HTTPException(404, "Запуск отсутствует в локальной истории.")
    return runs[run_id]


@app.api_route("/mcp", methods=["GET", "POST", "DELETE"], include_in_schema=False)
async def legacy_mcp(request: Request):
    """Перенаправляет прежний адрес MCP на сервер архива с сохранением метода и тела."""
    inside = request.url.hostname == "agent" or (request.client and request.client.host in {"127.0.0.1", "::1"})
    url = MCP_URL if inside else PUBLIC_MCP_URL
    return RedirectResponse(url, status_code=307)
