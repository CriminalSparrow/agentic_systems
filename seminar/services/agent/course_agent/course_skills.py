"""Два навыка семинара. Инструкции получает модель, хуки исполняет приложение."""
import re
from typing import Literal, get_args

from pydantic import BaseModel

SkillName = Literal["digest", "trends"]
SKILL_NAMES = frozenset(get_args(SkillName))
PERIOD_TOOL = "search_news_period"
FIXTURE_PREFIX = re.compile(r"дайджест\w*|подборк\w*|тренд\w*|тенденци\w*", re.I)
PERIOD = re.compile(r"(?<![\w-])(-?\d+)\s*(день|дня|дней|дни|сутки|суток|недел[яиюь]|месяц(?:а|ев)?)\b", re.I)
WORD_DAYS = {"день": 1, "два": 2, "две": 2, "три": 3, "четыре": 4, "пять": 5,
             "шесть": 6, "семь": 7, "десять": 10, "неделю": 7, "месяц": 30}
CITATION = re.compile(r"\[(N\d{3})\]")


class SkillResult(BaseModel):
    """Контракт клиента MCP. Граф проверяет имя навыка, согласованные параметры и полученную инструкцию."""
    skill: SkillName
    slots: dict[str, str | int]
    instructions: str


def fixture_slots(prompt, previous):
    """Разбор обычных учебных формулировок без LLM. В live параметры извлекает модель."""
    phrase = prompt.casefold().strip(" .?!")
    slots = {}
    match = PERIOD.search(phrase)
    if match:
        unit = match[2]
        slots["days"] = int(match[1]) * (7 if unit.startswith("недел") else 30 if unit.startswith("месяц") else 1)
    else:
        match = re.search(r"\b(два|две|три|четыре|пять|шесть|семь|десять)\s+(?:дня|дней|суток|недели|недель)\b|\b(неделю|недели|неделя|месяц)\b|\b(?:один\s+)?(день)\b", phrase)
        if match:
            word = next(group for group in match.groups() if group)
            slots["days"] = WORD_DAYS.get(word, 7)
            if match[1] and "недел" in match[0]:
                slots["days"] *= 7
        elif re.fullmatch(r"-?\d+", phrase):
            return {"days": int(phrase)}
    if match:
        before = re.sub(r"(?:\bза\s+)?(?:последни[еийхюя]+\s+)?$", "", phrase[:match.start()])
        phrase = before + " " + phrase[match.end():]
    # «Составь дайджест по теме ЦОД», «тренды дата-центров» и ответ «дата-центры».
    intent = FIXTURE_PREFIX.search(phrase)
    if intent:
        phrase = phrase[intent.end():]
    phrase = re.sub(r"^\s*(?:(?:новост[иейьях]+|публикаций|материалов|развития|рынка|пожалуйста)\b[,: ]*)+", "", phrase)
    phrase = re.sub(r"^\s*(?:(?:по|на)\s+тем[еу]|тематика|тема|по|про|об|о|в области|в сфере)\b[\s:—-]*", "", phrase)
    phrase = phrase.strip(" \t«»\"'.,!?;:—")
    if phrase and phrase not in ("новости", "за", "пожалуйста", "хочу", "мне") and len(phrase) <= 200:
        if intent or not previous.get("topic") or not slots:
            slots["topic"] = phrase
    return slots


def fixture_question(skill, slots):
    """Только для режима без LLM: воспроизводим уточняющую реплику модели."""
    missing = []
    if not isinstance(slots.get("topic"), str) or not 1 <= len(slots["topic"].strip()) <= 200:
        missing.append("Какая тема вас интересует?")
    if skill == "digest" or "days" in slots:
        if type(slots.get("days")) is not int or not 1 <= slots["days"] <= 365:
            missing.append("За сколько последних дней собрать материалы (от 1 до 365)?")
    return " ".join(missing)


def check_citations(answer, evidence_ids, *, min_sources=1):
    """Сверяет ссылки вида [N001] с прочитанными карточками. Возвращает причину отказа или None."""
    cited = set(CITATION.findall(answer))
    unknown = cited.difference(evidence_ids)
    if unknown:
        return "В ответе есть ID вне выдачи: " + ", ".join(sorted(unknown)) + "."
    if len(cited) < min_sources:
        return f"Нужно сослаться минимум на {min_sources} разных карточек из выдачи."


class SkillHooks:
    """Три точки расширения цикла. Базовые права и JSON Schema проверяются отдельно."""
    def before_tool(self, name, args, slots):
        """Разрешает поиск по теме и периоду из параметров навыка. Возвращает причину отказа при расхождении."""
        if name != PERIOD_TOOL:
            return "Для этого навыка разрешён поиск по периоду."
        same_topic = args["topic"].strip().casefold() == slots["topic"].strip().casefold()
        if not same_topic or args["days"] != slots["days"]:
            return "Тема или период вызова расходятся с запросом пользователя."

    def after_tool(self, data):
        """Сохраняет выдачу поиска и ID карточек в состоянии графа для последующей проверки ответа."""
        return {"period_result": data, "evidence_ids": [item["id"] for item in data["items"]]}

    def before_answer(self, skill, answer, state):
        """Проверяет, что поиск выполнен и ответ ссылается на нужное число карточек из его выдачи."""
        if "period_result" not in state:
            return "Сначала нужно получить выдачу по теме и периоду."
        ids = set(state["evidence_ids"])
        minimum = min(2 if skill == "trends" else 1, len(ids))
        return check_citations(answer, ids, min_sources=minimum)


def log_hook(trace, stage, decision, reason, **details):
    """Добавляет в трассу этап проверки, решение, причину и сведения о связанном вызове."""
    trace.append({"event": "hook", "stage": stage, "decision": decision, "reason": reason, **details})


def fixture_summary(skill, rows):
    """Контролируемый ответ модели для занятия; читает только полученные карточки."""
    if not rows:
        return "По заданной теме в этом интервале карточек не найдено."
    if skill == "digest":
        return "\n\n".join(f'{row["title"]}. {row["summary"].partition(". ")[0].rstrip(".")}. [{row["id"]}]' for row in rows[:5])
    ids = {row["id"] for row in rows}
    if {"N004", "N044"} <= ids:
        lines = ["Доступ к электромощности влияет на планы строительства ЦОД. Участники опроса сообщают о дефиците и переносе сроков [N044]. Инвестор Crusoe рассматривает солнечную генерацию и накопители как способ ускорить подключение новых площадок [N004]."]
        if "N041" in ids:
            lines.append("У охлаждения другое ограничение. BMI предупреждает о возможной нехватке воды в Юго-Восточной Азии. Это региональный прогноз, тогда как опрос описывает уже возникшие трудности [N041] [N044].")
        lines.append("Эти материалы показывают несколько инфраструктурных ограничений. Для оценки изменения их частоты во времени нужен сопоставимый ряд наблюдений.")
        return "\n\n".join(lines)
    lines = [f'{r["published_on"]} · {r["summary"].partition(". ")[0].rstrip(".")}. [{r["id"]}]' for r in rows[:3]]
    lines.append("В выборке одна карточка, сравнить независимые свидетельства пока нельзя." if len(rows) == 1 else
                 "Это наблюдения в выбранных материалах. Для вывода о динамике нужна сопоставимая выборка за другой период.")
    return "\n\n".join(lines)


def display_result(answer, result):
    """Дополняет ответ периодом поиска, охватом архива и URL процитированных карточек."""
    heading = (f'Период: {result["date_from"]} — {result["as_of"]}. В архиве датировано по URL '
               f'{result["archive_dated"]} из {result["archive_total"]} карточек. '
               f'По теме найдено: {result["total"]}, в выдаче: {len(result["items"])}.')
    cited = set(CITATION.findall(answer))
    sources = [f'[{row["id"]}] {row["url"]}' for row in result["items"] if row["id"] in cited]
    return heading + "\n\n" + answer + ("\n\nИсточники:\n" + "\n".join(sources) if sources else "")
