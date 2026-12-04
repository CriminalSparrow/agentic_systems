"""Точки входа стенда: внешний REST API и MCP-сервер новостного архива."""
import os
from collections import OrderedDict
from contextlib import asynccontextmanager
from datetime import date, timedelta
from time import time_ns
from typing import Annotated
from uuid import uuid4

import psycopg
from fastapi import FastAPI, HTTPException
from mcp.server.fastmcp import FastMCP
from psycopg.rows import dict_row
from pydantic import BaseModel, Field

from course_skills import SkillName, SkillResult, activate_skill, skill_description

from agent import Mode, Scenario, archive_session, finish, run_agent
from observability import export_run


mcp = FastMCP("Учебный архив", stateless_http=True, json_response=True, streamable_http_path="/mcp")


class NewsHit(BaseModel):
    id: str
    title: str
    url: str


class NewsCard(NewsHit):
    summary: str


class SearchResult(BaseModel):
    items: list[NewsHit]


class CardResult(BaseModel):
    item: NewsCard | None


class DatedCard(NewsCard):
    published_on: date = Field(description="Календарная дата в пути ссылки издателя.")


class PeriodResult(BaseModel):
    topic: str
    days: int
    as_of: date
    date_from: date
    archive_total: int
    archive_dated: int
    total: int = Field(description="Число совпадений за период до ограничения выдачи.")
    items: list[DatedCard]


Topic = Annotated[str, Field(min_length=1, max_length=200, pattern=r"\S", description="Тема, названная пользователем.")]
Days = Annotated[int, Field(ge=1, le=365, description="Число календарных дней.")]


@mcp.tool(description=skill_description("digest"))
def digest(topic: Topic, days: Days) -> SkillResult:
    return activate_skill("digest", topic, days)


@mcp.tool(description=skill_description("trends"))
def trends(topic: Topic, days: Days = 7) -> SkillResult:
    return activate_skill("trends", topic, days)


@asynccontextmanager
async def archive_db():
    async with await psycopg.AsyncConnection.connect(os.environ["DATABASE_URL"], row_factory=dict_row,
                                                      connect_timeout=5) as db:
        await db.execute("SET TRANSACTION READ ONLY")
        await db.execute("SET LOCAL statement_timeout = '5s'")
        yield db


@mcp.tool()
async def search_news(query: Annotated[str, Field(min_length=1, max_length=200)],
                      limit: Annotated[int, Field(ge=1, le=5)] = 3) -> SearchResult:
    """Найти новости по словам в заголовке или саммари. Возвращает ID, заголовки и ссылки."""
    async with archive_db() as db:
        cursor = await db.execute("""
            SELECT id, title, url FROM news,
                   plainto_tsquery('simple', %s) AS terms
            WHERE to_tsvector('simple', title || ' ' || summary) @@ terms
            ORDER BY ts_rank(to_tsvector('simple', title || ' ' || summary), terms) DESC, id
            LIMIT %s
        """, (query, limit))
        return SearchResult(items=await cursor.fetchall())


@mcp.tool()
async def get_news(id: Annotated[str, Field(pattern=r"^N[0-9]{3}$")]) -> CardResult:
    """Прочитать карточку новости по ID из поиска. Отсутствующая запись возвращает item=null."""
    async with archive_db() as db:
        cursor = await db.execute("SELECT id, title, url, summary FROM news WHERE id = %s", (id,))
        return CardResult(item=await cursor.fetchone())


@mcp.tool()
async def search_news_period(
    topic: Annotated[str, Field(min_length=1, max_length=200)],
    days: Annotated[int, Field(ge=1, le=365)],
) -> PeriodResult:
    """Найти карточки по теме за N календарных дней, включая последний датированный день среза.

    Дата взята из пути URL издателя. Карточки без такой даты исключены.
    total учитывает все совпадения, items содержит до 12 наиболее релевантных.
    """
    # PostgreSQL применяет русскую морфологию. Синонимы внутри фразы обозначаем одним словом.
    aliases = (r"\m(дата[-‑– ]?центр[а-яё]*|центр[а-яё]* (обработки )?данных|"
               r"data[- ]?cent(er|re)s?|цод[а-яё]*)\M")
    async with archive_db() as db:
        cursor = await db.execute("""
            WITH dated AS (
                SELECT news.*, COALESCE(
                    to_date(translate(substring(url FROM
                        '/(20[0-9]{2}[-/]?[01][0-9][-/]?[0-3][0-9])[/_]'), '-/', ''), 'YYYYMMDD'),
                    to_date(substring(url FROM '/([0-3][0-9]/[01][0-9]/20[0-9]{2})/'), 'DD/MM/YYYY')
                ) AS published_on FROM news
            ), snapshot AS (
                SELECT max(published_on) AS as_of, count(*) AS archive_total,
                       count(published_on) AS archive_dated FROM dated
            ), matches AS (
                SELECT id, title, url, summary, published_on, ts_rank(document, query) AS relevance
                FROM dated CROSS JOIN snapshot,
                     plainto_tsquery('russian', regexp_replace(%(topic)s, %(aliases)s, 'цод', 'gi')) AS query,
                     LATERAL (SELECT
                         setweight(to_tsvector('russian', regexp_replace(title, %(aliases)s, 'цод', 'gi')), 'A') ||
                         to_tsvector('russian', regexp_replace(summary, %(aliases)s, 'цод', 'gi')) AS document
                     ) AS search
                WHERE published_on BETWEEN as_of - (%(days)s::int - 1) AND as_of
                  AND document @@ query
            )
            SELECT snapshot.*, (SELECT count(*) FROM matches) AS total,
                   ARRAY(SELECT to_jsonb(m) - 'relevance' FROM matches m
                         ORDER BY relevance DESC, published_on DESC, id LIMIT 12) AS items
            FROM snapshot
        """, {"topic": topic, "aliases": aliases, "days": days})
        row = await cursor.fetchone()
    return PeriodResult(topic=topic, days=days, date_from=row["as_of"] - timedelta(days=days - 1), **row)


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
