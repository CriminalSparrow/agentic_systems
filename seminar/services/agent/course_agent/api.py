"""REST API запусков LangGraph и точка подключения MCP в одном процессе."""
import os
from collections import OrderedDict
from contextlib import asynccontextmanager
from time import time_ns
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .course_skills import SkillName
from .graph import Mode, Scenario, archive_session, finish, run_agent
from .mcp_server import mcp
from .observability import export_run


class RunRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    mode: Mode = "live"
    scenario: Scenario = "search"
    skill: SkillName | None = None
    previous_run_id: str | None = None
    max_steps: int = Field(default=4, ge=0, le=8)


mcp_app = mcp.streamable_http_app()


@asynccontextmanager
async def lifespan(app):
    async with mcp.session_manager.run():
        yield


app = FastAPI(title="Учебный агент", lifespan=lifespan)
runs = OrderedDict()  # Последние 100 завершённых запусков текущего локального процесса.


@app.get("/health")
async def health():
    return {"status": "ok", "live_configured": bool(os.getenv("OPENAI_API_KEY"))}


@app.post("/runs")
async def create_run(request: RunRequest):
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
        async with archive_session("http://127.0.0.1:8000/mcp") as client:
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
    if run_id not in runs:
        raise HTTPException(404, "Запуск отсутствует в локальной истории.")
    return runs[run_id]


app.mount("/", mcp_app)
