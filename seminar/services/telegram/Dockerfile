FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir httpx==0.28.1
COPY telegram_bot.py .
CMD ["python", "-u", "telegram_bot.py"]
