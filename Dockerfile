FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.9.26 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --extra cpu --no-install-project
COPY src ./src
COPY README.md LICENSE ./
RUN uv sync --locked --no-dev --extra cpu --no-editable

FROM python:3.12-slim
WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" WORKBENCH_RUNS=/runs
COPY --from=build /app/.venv /app/.venv
USER 65532:65532
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "workbench.ui.app:app", "--host", "0.0.0.0", "--port", "8000"]
