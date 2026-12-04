"""Локальный транспорт для одного личного чата. n8n передаёт реплики агенту."""
import json
import os
from pathlib import Path
import time

import httpx


STATE_DIR = Path("/state")
WORKFLOW = "http://n8n:5678/webhook/telegram-agent"
WELCOME = ("Я работаю с архивом семинара. Например, напишите «Собери дайджест о "
           "дата-центрах» или «Какие тренды видны в новостях о ЦОД?». "
           "Ответьте на уточнение в этом же чате. /reset начинает новый запрос.")


def save(path, state):
    """Атомарно сохраняет привязку чата, ожидающий run_id, очередь ответов и позицию чтения Telegram."""
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(state, ensure_ascii=False))
    temp.replace(path)


def allowed(message, owner, username):
    """Проверяет отправителя личного сообщения по username при первом контакте, затем по числовому ID."""
    sender, chat = message.get("from", {}), message.get("chat", {})
    if sender.get("is_bot") or chat.get("type") != "private" or chat["id"] != sender.get("id"):
        return False
    if owner is not None:
        return sender["id"] == owner
    return sender.get("username", "").casefold() == username


def reply(http, prompt, pending):
    """Обрабатывает команду или передаёт реплику в n8n. Возвращает текст ответа и ID ожидающего уточнения."""
    if prompt.split(maxsplit=1)[0] in ("/start", "/reset"):
        return WELCOME, None
    if len(prompt) > 4000:
        return "Сократите сообщение до 4000 символов.", pending
    body = {"prompt": prompt}
    if pending:
        body["previous_run_id"] = pending
    response = http.post(WORKFLOW, json=body, timeout=480)
    response.raise_for_status()
    upstream = response.json()
    if upstream["statusCode"] in (404, 409) and pending:
        return "Сессия агента завершилась. Отправьте исходный запрос ещё раз.", None
    if upstream["statusCode"] != 200:
        raise ValueError("agent unavailable")
    run = upstream["body"]
    if run["status"] == "model_error":
        return run["answer"], pending
    return run["answer"], run["run_id"] if run["status"] == "needs_input" else None


def main():
    """Читает обновления Telegram по одному, сохраняет состояние диалога и отправляет подготовленные ответы."""
    username = os.environ["TELEGRAM_ALLOWED_USERNAME"].strip().lstrip("@").casefold()
    token = os.environ["TELEGRAM_BOT_TOKEN"].strip()
    if not username or not token:
        raise SystemExit("Заполните TELEGRAM_ALLOWED_USERNAME и TELEGRAM_BOT_TOKEN в .env")
    bot_id, _, secret = token.partition(":")
    if not bot_id.isdecimal() or not secret or not username.replace("_", "").isalnum():
        raise SystemExit("Проверьте формат токена и username в .env")
    path = STATE_DIR / f"{bot_id}-{username}.json"
    state = json.loads(path.read_text()) if path.exists() else {}
    with httpx.Client(base_url=f"https://api.telegram.org/bot{token}/", timeout=40) as tg, httpx.Client() as http:
        while True:
            try:
                # Сохраняем готовый ответ до отправки, чтобы сбой связи не повторял вызов LLM.
                if state.get("outbox"):
                    part = state["outbox"][0]
                    try:
                        sent = tg.post("sendMessage", json={"chat_id": state["owner"], "text": part})
                    except (httpx.ReadError, httpx.ReadTimeout, httpx.WriteError, httpx.WriteTimeout):
                        # Telegram мог принять отправку. У sendMessage нет ключа идемпотентности.
                        print("Доставка не подтверждена. Повторите запрос в чате.", flush=True)
                        state["outbox"].clear()
                        save(path, state)
                        continue
                    if sent.status_code in (400, 403):  # Получатель недоступен или Telegram отклонил текст.
                        state["outbox"].clear()
                        save(path, state)
                        continue
                    if sent.status_code == 429:
                        time.sleep(sent.json()["parameters"]["retry_after"])
                        continue
                    sent.raise_for_status()
                    state["outbox"].pop(0)
                    save(path, state)
                    continue
                batch = tg.post("getUpdates", json={"offset": state.get("offset", 0),
                                "limit": 1, "timeout": 25, "allowed_updates": ["message"]})
                batch.raise_for_status()
                for update in batch.json()["result"]:
                    message = update.get("message", {})
                    if allowed(message, state.get("owner"), username):
                        state["owner"] = message["from"]["id"]
                        prompt = (message.get("text") or "").strip()
                        answer = "Пришлите запрос текстом."
                        if prompt:
                            try:
                                answer, state["pending"] = reply(http, prompt, state.get("pending"))
                            except (httpx.HTTPError, KeyError, ValueError, TypeError):
                                answer = "Не удалось получить ответ от учебного стенда. Повторите реплику или отправьте /reset."
                        answer = answer.strip() or "Агент вернул пустой ответ. Попробуйте уточнить запрос."
                        state["outbox"] = [chunk for i in range(0, len(answer), 2000)
                                           if (chunk := answer[i:i + 2000].strip())]
                    state["offset"] = update["update_id"] + 1
                    save(path, state)
            except httpx.HTTPError as exc:
                # URL запросов Telegram содержит токен. В лог выводим только класс ошибки.
                print("Telegram:", type(exc).__name__, flush=True)
                time.sleep(5)


if __name__ == "__main__":
    main()
