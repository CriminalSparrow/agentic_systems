FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml .
COPY course_agent/ ./course_agent/
RUN pip install --no-cache-dir .
CMD ["uvicorn", "course_agent.api:app", "--host", "0.0.0.0", "--port", "8000"]
