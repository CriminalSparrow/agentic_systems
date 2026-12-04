"""MCP-навыки и инструменты чтения новостного архива."""
import os
from contextlib import asynccontextmanager
from datetime import date, timedelta
from pathlib import Path
from typing import Annotated, Literal

import psycopg
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from psycopg.rows import dict_row
from pydantic import BaseModel, Field
from starlette.requests import Request
from starlette.responses import JSONResponse


mcp = FastMCP(
    "Учебный архив", stateless_http=True, json_response=True, streamable_http_path="/mcp",
    transport_security=TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=["mcp:8001", "localhost:*", "127.0.0.1:*", "[::1]:*"],
        allowed_origins=["http://localhost:*", "http://127.0.0.1:*", "http://[::1]:*"],
    ),
)
SKILL_DIR = Path(__file__).with_name("skills")


@mcp.custom_route("/health", methods=["GET"])
async def health(request: Request):
    """Подтверждает готовность HTTP-приложения MCP для проверки Docker Compose."""
    return JSONResponse({"status": "ok"})


class SkillResult(BaseModel):
    """Ответ инструмента активации. Содержит имя навыка, его параметры и инструкции для следующего шага модели."""
    skill: Literal["digest", "trends"]
    slots: dict[str, str | int]
    instructions: str


def skill_description(name):
    """Читает описание навыка из заголовка SKILL.md для каталога tools/list."""
    header = (SKILL_DIR / name / "SKILL.md").read_text(encoding="utf-8").split("---", 2)[1]
    return next(line.removeprefix("description: ").strip() for line in header.splitlines()
                if line.startswith("description: "))


def activate_skill(name, topic, days):
    """Читает SKILL.md и возвращает модели инструкцию вместе с проверенными параметрами."""
    instructions = (SKILL_DIR / name / "SKILL.md").read_text(encoding="utf-8")
    return SkillResult(skill=name, slots={"topic": topic.strip(), "days": days}, instructions=instructions)


class NewsHit(BaseModel):
    """Краткая запись поисковой выдачи с ID, заголовком и ссылкой."""
    id: str
    title: str
    url: str


class NewsCard(NewsHit):
    """Полная карточка одной новости, включая краткое содержание."""
    summary: str


class SearchResult(BaseModel):
    """Список совпадений, который search_news возвращает MCP-клиенту."""
    items: list[NewsHit]


class CardResult(BaseModel):
    """Результат get_news. Пустое поле item означает, что ID отсутствует в архиве."""
    item: NewsCard | None


class DatedCard(NewsCard):
    """Карточка для анализа за период с датой, извлечённой из URL источника."""
    published_on: date = Field(description="Календарная дата в пути ссылки издателя.")


class PeriodResult(BaseModel):
    """Выдача за период с границами окна, размером архива и числом совпадений до ограничения."""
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
    """Возвращает инструкцию личного дайджеста по указанной теме за выбранное число дней."""
    return activate_skill("digest", topic, days)


@mcp.tool(description=skill_description("trends"))
def trends(topic: Topic, days: Days = 7) -> SkillResult:
    """Возвращает инструкцию для сопоставления публикаций по теме. Период по умолчанию — семь дней."""
    return activate_skill("trends", topic, days)


@asynccontextmanager
async def archive_db():
    """Открывает соединение с PostgreSQL для чтения и ограничивает время выполнения SQL-запроса."""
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


app = mcp.streamable_http_app()
