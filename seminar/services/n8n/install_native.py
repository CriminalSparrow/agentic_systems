"""Устанавливает чат-агента в локальный n8n с настройками работающего стенда."""
import json
from pathlib import Path
import subprocess
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = Path(__file__).with_name("workflows") / "native-agent.json"


def compose(*args, data=None, capture=False):
    """Выполняет Compose из каталога семинара. Данные для импорта передаёт через stdin."""
    return subprocess.run(["docker", "compose", *args], cwd=ROOT, input=data,
                          stdout=subprocess.PIPE if capture else None, check=True)


def install():
    """Создаёт credentials и публикует отдельный workflow с моделью выбранного провайдера."""
    # Конфигурация остаётся в памяти установщика. В JSON из Git хранятся только ID credentials.
    config = json.loads(compose("config", "--format", "json", capture=True).stdout)
    env = config["services"]["agent"]["environment"]
    if not env.get("OPENAI_API_KEY"):
        raise SystemExit("Заполните OPENAI_API_KEY и OPENAI_BASE_URL в .env.")
    url = env["OPENAI_BASE_URL"].rstrip("/")
    # Тот же выбор модели при установке, что и в учебном API. При обработке реплик работает n8n.
    resolver = """
import asyncio, json, sys
import httpx
from course_agent.graph import choose_model

async def resolve():
    key, url = json.load(sys.stdin)
    async with httpx.AsyncClient(headers={"Authorization": "Bearer " + key}) as client:
        return await choose_model(client, url)

print(asyncio.run(resolve()))
"""
    model = compose("exec", "-T", "-e", "OPENAI_MODEL=" + env.get("OPENAI_MODEL", ""), "agent",
                    "python", "-c", resolver, data=json.dumps([env["OPENAI_API_KEY"], url]).encode(),
                    capture=True).stdout.decode().strip()
    workflow = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    workflow["versionId"] = str(uuid4())
    llm = next(n for n in workflow["nodes"] if n["type"].endswith(".lmChatOpenAi"))
    llm["parameters"]["model"]["value"] = model
    if url != "https://api.z.ai/api/coding/paas/v4":
        llm["parameters"]["options"].pop("extraBody", None)
    credentials = [
        {"id":"courseNativeChatModel", "name":"Семинар · модель агента", "type":"openAiApi",
         "data":{"apiKey":env["OPENAI_API_KEY"], "url":url}},
        {"id":"courseNativeTrace", "name":"Семинар · трассы Langfuse", "type":"httpBasicAuth",
         "data":{"user":env["LANGFUSE_PUBLIC_KEY"], "password":env["LANGFUSE_SECRET_KEY"]}},
    ]
    for kind, document in [("credentials", credentials), ("workflow", workflow)]:
        compose("exec", "-T", "n8n", "n8n", "import:"+kind, "--input=/dev/stdin",
                data=json.dumps(document, ensure_ascii=False).encode())
    compose("exec", "-T", "n8n", "n8n", "publish:workflow", "--id="+workflow["id"])
    compose("restart", "n8n")
    base = config["services"]["n8n"]["environment"]["N8N_EDITOR_BASE_URL"].rstrip("/")
    chat = next(n for n in workflow["nodes"] if n["type"].endswith(".chatTrigger"))
    print(f"Редактор: {base}/workflow/{workflow['id']}\nЧат: {base}/webhook/{chat['webhookId']}/chat")


if __name__ == "__main__":
    install()
