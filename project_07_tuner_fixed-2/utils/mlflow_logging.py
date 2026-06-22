"""
utils/mlflow_logging.py
=======================
Единые функции для логирования prompt tuning и серии MAS-запусков в MLflow.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

import mlflow

from config.settings import (
    BASE_LLM_MODEL_NAME,
    FRONTEND_JUDGE_MODEL_NAME,
    PROMPT_TUNER_MODEL_NAME,
    MLFLOW_EXPERIMENT_NAME,
    PROMPT_TUNING_HISTORY_PATH,
    MAS_RUN_HISTORY_PATH,
    MAS_SUMMARY_PATH,
)


def _safe_log_artifact(path: str | Path, artifact_path: str | None = None) -> None:
    try:
        path = Path(path)
        if path.exists():
            mlflow.log_artifact(str(path), artifact_path=artifact_path)
    except Exception as exc:
        print(f"⚠️ MLflow artifact не сохранён ({path}): {exc}")


def setup_mlflow_experiment() -> None:
    try:
        mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    except Exception as exc:
        print(f"⚠️ Не удалось установить MLflow experiment {MLFLOW_EXPERIMENT_NAME}: {exc}")


def log_prompt_tuning_to_mlflow(
    tuning_payload: dict[str, Any],
    best_prompts: dict[str, str] | None = None,
    run_name: str = "PROMPT_TUNING_SUMMARY",
) -> None:
    """Логирует в MLflow историю тюнинга, лучший prompt и модели."""
    setup_mlflow_experiment()

    history = tuning_payload.get("history", []) if isinstance(tuning_payload, dict) else []
    improved_rounds = [r for r in history if r.get("improved")]
    candidates_count = sum(len(r.get("candidates", [])) for r in history)
    best_scores = [r.get("best") for r in history if isinstance(r.get("best"), (int, float))]
    baseline_scores = [r.get("baseline") for r in history if isinstance(r.get("baseline"), (int, float))]

    with mlflow.start_run(run_name=run_name):
        mlflow.log_param("base_llm_model", BASE_LLM_MODEL_NAME)
        mlflow.log_param("frontend_judge_model", FRONTEND_JUDGE_MODEL_NAME)
        mlflow.log_param("prompt_tuner_model", PROMPT_TUNER_MODEL_NAME)
        mlflow.log_param("n_variants", tuning_payload.get("n_variants"))
        mlflow.log_param("n_iterations", tuning_payload.get("n_iterations"))

        mlflow.log_metric("tuning_rounds", len(history))
        mlflow.log_metric("improved_rounds", len(improved_rounds))
        mlflow.log_metric("prompt_candidates_total", candidates_count)
        if best_scores:
            mlflow.log_metric("best_prompt_score", max(best_scores))
        if baseline_scores and best_scores:
            mlflow.log_metric("best_improvement_delta", max(best_scores) - min(baseline_scores))

        payload_path = Path(PROMPT_TUNING_HISTORY_PATH)
        payload_path.parent.mkdir(parents=True, exist_ok=True)
        payload_path.write_text(json.dumps(tuning_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        _safe_log_artifact(payload_path, artifact_path="prompt_tuning")

        if best_prompts:
            mlflow.log_text(json.dumps(best_prompts, ensure_ascii=False, indent=2), "prompt_tuning/best_prompts.json")


def build_mas_summary(run_history: list[dict[str, Any]], total_elapsed: float | None = None, workers: int | None = None) -> dict[str, Any]:
    total = len(run_history)
    ok = [r for r in run_history if r.get("status") == "ok" or r.get("status") == "success"]
    failed = [r for r in run_history if r not in ok]
    durations = [r.get("elapsed") or r.get("duration_sec") for r in run_history]
    durations = [float(x) for x in durations if isinstance(x, (int, float))]

    summary = {
        "total_runs": total,
        "successful_runs": len(ok),
        "failed_runs": len(failed),
        "success_rate": round(len(ok) / total, 4) if total else 0.0,
        "workers": workers,
        "total_elapsed_sec": round(total_elapsed, 1) if total_elapsed is not None else None,
        "avg_duration_sec": round(statistics.mean(durations), 2) if durations else None,
        "min_duration_sec": round(min(durations), 2) if durations else None,
        "max_duration_sec": round(max(durations), 2) if durations else None,
        "failed_statuses": {},
    }

    for r in failed:
        status = r.get("status", "unknown")
        summary["failed_statuses"][status] = summary["failed_statuses"].get(status, 0) + 1

    return summary


def log_mas_summary_to_mlflow(
    run_history: list[dict[str, Any]],
    total_elapsed: float | None = None,
    workers: int | None = None,
    query: str | None = None,
    run_name: str = "MAS_10_RUNS_SUMMARY",
) -> dict[str, Any]:
    """Логирует summary серии запусков MAS и JSON-артефакты в MLflow."""
    setup_mlflow_experiment()
    summary = build_mas_summary(run_history, total_elapsed=total_elapsed, workers=workers)

    Path(MAS_RUN_HISTORY_PATH).parent.mkdir(parents=True, exist_ok=True)
    Path(MAS_RUN_HISTORY_PATH).write_text(json.dumps(run_history, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(MAS_SUMMARY_PATH).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    with mlflow.start_run(run_name=run_name):
        mlflow.log_param("base_llm_model", BASE_LLM_MODEL_NAME)
        mlflow.log_param("frontend_judge_model", FRONTEND_JUDGE_MODEL_NAME)
        mlflow.log_param("prompt_tuner_model", PROMPT_TUNER_MODEL_NAME)
        mlflow.log_param("workers", workers)
        if query:
            mlflow.log_param("query", query[:250])

        for key in [
            "total_runs", "successful_runs", "failed_runs", "success_rate",
            "total_elapsed_sec", "avg_duration_sec", "min_duration_sec", "max_duration_sec",
        ]:
            value = summary.get(key)
            if isinstance(value, (int, float)):
                mlflow.log_metric(key, value)

        _safe_log_artifact(MAS_RUN_HISTORY_PATH, artifact_path="mas_parallel_runs")
        _safe_log_artifact(MAS_SUMMARY_PATH, artifact_path="mas_parallel_runs")

    return summary
