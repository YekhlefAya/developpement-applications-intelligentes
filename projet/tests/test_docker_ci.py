"""Tests de conformité Docker, secrets, dépendances figées et CI GitHub Actions (audit M7)."""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def _lines(rel: str) -> list[str]:
    text = (ROOT / rel).read_text(encoding="utf-8")
    return [line.split("#")[0].strip() for line in text.splitlines() if line.split("#")[0].strip()]


def test_requirements_docker_are_pinned_and_lean():
    reqs = _lines("requirements-docker.txt")
    assert all("==" in r for r in reqs)
    assert any(r.startswith("lightgbm==") for r in reqs)
    assert any(r.startswith("shap==") for r in reqs)
    assert not any(r.startswith(("mlflow", "pytest", "ruff")) for r in reqs)


def test_dockerfile_and_dockerignore_protect_secrets_and_data():
    lines = _lines("Dockerfile")
    assert lines[0].startswith("FROM python:3.11")
    pip_i = next(i for i, line in enumerate(lines) if "pip install" in line)
    copy_i = next(i for i, line in enumerate(lines) if line.startswith("COPY olist_delay"))
    assert pip_i < copy_i

    ignored = _lines(".dockerignore")
    for item in (".venv/", "data/", "models/", "index/", ".env", "logs/", "mlflow.db"):
        assert item in ignored, f"{item} doit être exclu dans .dockerignore"


def test_compose_uses_env_file_and_volumes():
    compose = (ROOT / "compose.yaml").read_text(encoding="utf-8")
    assert "env_file: .env" in compose
    assert "./models:/app/models:ro" in compose
    assert "http://api:8000" in compose
    assert "host.docker.internal:11434" in compose


def test_ci_projet_workflow_is_valid():
    repo_root = ROOT.parent
    ci_path = repo_root / ".github" / "workflows" / "ci-projet.yml"
    assert ci_path.exists()
    wf = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
    assert wf["defaults"]["run"]["working-directory"] == "projet"
    assert wf["jobs"]["image"]["needs"] == "test"
    runs = "\n".join(s.get("run", "") for j in wf["jobs"].values() for s in j["steps"])
    for cmd in ("ruff check olist_delay tests ui", "pytest", "docker build"):
        assert cmd in runs
