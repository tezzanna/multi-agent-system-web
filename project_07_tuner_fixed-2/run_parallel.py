"""
run_parallel.py
===============
Запускает N экспериментов параллельно через subprocess.

Каждый эксперимент — отдельный процесс python main.py со своими:
  - OUTPUT_DIR  → scripts/demo_01, scripts/demo_02...
  - PORT        → 8001, 8002, 8003...
  - контейнером → weather-app-01, weather-app-02...

Никаких конфликтов с глобальными переменными.

Запуск:
    python run_parallel.py              # 10 экспериментов, 3 одновременно
    python run_parallel.py --n 5        # 5 экспериментов
    python run_parallel.py --workers 2  # 2 параллельных процесса
    python run_parallel.py --start 6    # начать с demo_06 / порта 8006
"""

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import mlflow
from dotenv import load_dotenv
import os

load_dotenv()

from config.settings import (
    BASE_LLM_MODEL_NAME,
    FRONTEND_JUDGE_MODEL_NAME,
    PROMPT_TUNER_MODEL_NAME,
    MLFLOW_EXPERIMENT_NAME,
)
from utils.prompt_storage import append_mas_run_history
from utils.mlflow_logging import log_mas_summary_to_mlflow

mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

# ── Аргументы ─────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--n",       type=int, default=10,
    help="Количество экспериментов")
parser.add_argument("--workers", type=int, default=3,
    help="Одновременных процессов")
parser.add_argument("--start",   type=int, default=1,
    help="Начальный номер (default: 1 → demo_01, порт 8001)")
parser.add_argument("--query",   type=str,
    default="Создай веб-приложение которое показывает погоду в Москве на ближайшие 3 дня.")
args, _ = parser.parse_known_args()

TOTAL   = args.n
WORKERS = args.workers
START   = args.start
query   = args.query

# Базовый порт: эксперимент 1 → 8001, эксперимент 2 → 8002 и т.д.
BASE_PORT = 8000


# ── Функция запуска одного эксперимента ───────────────────────────────────────

def run_experiment(run_num: int) -> dict:
    """
    Запускает main.py как отдельный изолированный процесс.

    Передаёт:
      --run-num N       → номер эксперимента
      --output-dir      → своя папка scripts/demo_NN
      --port XXXX       → свой порт (8001, 8002...)

    Каждый процесс:
      - имеет свою память и свой OUTPUT_DIR
      - создаёт свой контейнер weather-app-NN
      - слушает на своём порту
      - не мешает другим экспериментам
    """
    time.sleep(run_num * 10)  # exp_01 стартует сразу, exp_02 через 10с, exp_03 через 20с
    port       = BASE_PORT + run_num
    output_dir = f"scripts/demo_{run_num:02d}"
    log_file   = Path(f"logs/exp_{run_num:02d}.log")
    log_file.parent.mkdir(exist_ok=True)

    print(f"[Exp {run_num:02d}] 🚀 Старт → папка: {output_dir}, порт: {port}")

    cmd = [
        sys.executable, "main.py",
        "--run-num",    str(run_num),
        "--output-dir", output_dir,
        "--port",       str(port),
        "--query",      query,
    ]

    t0 = time.time()

    with open(log_file, "w", encoding="utf-8") as log:
        process = subprocess.Popen(cmd, stdout=log, stderr=log, text=True)
        returncode = process.wait()

    elapsed = time.time() - t0
    status_icon = "✅" if returncode == 0 else "❌"
    print(f"[Exp {run_num:02d}] {status_icon} Завершён за {elapsed:.0f}с "
          f"(код: {returncode}, порт: {port}) → лог: {log_file}")

    # Читаем метрики сохранённые main.py
    metrics_file = Path(output_dir) / "metrics_result.json"
    if metrics_file.exists():
        try:
            result = json.loads(metrics_file.read_text(encoding="utf-8"))
            result["elapsed"] = round(elapsed, 1)
            result["port"]    = port
            result["url"]     = f"http://localhost:{port}"
            return result
        except Exception as e:
            return {"run": run_num, "status": "json_error", "error": str(e),
                    "port": port, "elapsed": round(elapsed, 1)}

    return {
        "run":     run_num,
        "status":  "crashed" if returncode != 0 else "no_metrics",
        "port":    port,
        "elapsed": round(elapsed, 1),
    }


# ── Главный блок ──────────────────────────────────────────────────────────────

if __name__ == "__main__":

    run_numbers = list(range(START, START + TOTAL))

    print(f"\n{'='*60}")
    print(f"  Параллельный запуск (subprocess)")
    print(f"  Всего:        {TOTAL} экспериментов ({run_numbers[0]}..{run_numbers[-1]})")
    print(f"  Одновременно: {WORKERS} процессов")
    print(f"  Порты:        {BASE_PORT + run_numbers[0]}..{BASE_PORT + run_numbers[-1]}")
    print(f"  Запрос: {query[:50]}...")
    print(f"  Модели: base={BASE_LLM_MODEL_NAME}, front_judge={FRONTEND_JUDGE_MODEL_NAME}, tuner={PROMPT_TUNER_MODEL_NAME}")
    print(f"  Логи:   папка logs/")
    print(f"{'='*60}\n")

    start_time  = time.time()
    all_results = []

    # ThreadPoolExecutor используется ТОЛЬКО для управления очередью запуска.
    # Сами процессы полностью изолированы через subprocess.
    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        futures = {
            executor.submit(run_experiment, run_num): run_num
            for run_num in run_numbers
        }
        for future in as_completed(futures):
            run_num = futures[future]
            try:
                result = future.result()
                all_results.append(result)
                append_mas_run_history(result)
            except Exception as e:
                print(f"[Exp {run_num:02d}] ❌ Исключение: {e}")
                exception_result = {"run": run_num, "status": "exception", "error": str(e)}
                all_results.append(exception_result)
                append_mas_run_history(exception_result)

    total_elapsed = time.time() - start_time

    # ── Итоговая статистика ────────────────────────────────────────────────────
    print(f"\n\n{'='*60}")
    print(f"  ИТОГИ ЗА {TOTAL} ЭКСПЕРИМЕНТОВ")
    print(f"  Общее время: {total_elapsed:.0f}с ({total_elapsed/60:.1f} мин)")
    print(f"{'='*60}")

    ok_results     = [r for r in all_results if r.get("status") == "ok"]
    failed_results = [r for r in all_results if r.get("status") != "ok"]

    print(f"\n  Успешных : {len(ok_results)} / {TOTAL}")
    print(f"  Упавших  : {len(failed_results)} / {TOTAL}")

    if ok_results:
        print(f"\n  🌐 URL успешных экспериментов:")
        for r in sorted(ok_results, key=lambda x: x["run"]):
            print(f"     Exp {r['run']:02d} → {r.get('url','?')}")

    if failed_results:
        print(f"\n  ⚠️  Упавшие:")
        for r in sorted(failed_results, key=lambda x: x["run"]):
            print(f"     Exp {r['run']:02d}: {r.get('status')} — "
                  f"{r.get('error','')[:60]}")
            print(f"             лог: logs/exp_{r['run']:02d}.log")

    if ok_results:
        metric_names = set()
        for r in ok_results:
            metric_names.update(r.get("metrics", {}).keys())

        print(f"\n  📊 Средние метрики по {len(ok_results)} успешным экспериментам:")
        summary = {}
        for metric in sorted(metric_names):
            values = [r["metrics"][metric] for r in ok_results
                      if metric in r.get("metrics", {})]
            if values:
                avg = sum(values) / len(values)
                mn  = min(values)
                mx  = max(values)
                summary[metric] = {"avg": avg, "min": mn, "max": mx,
                                   "count": len(values)}
                print(f"     {metric:.<45} avg={avg:.0%}  "
                      f"min={mn:.0%}  max={mx:.0%}")
    else:
        summary = {}

    # Полный отчёт в JSON сохраняется локально, как и раньше
    report = {
        "total":          TOTAL,
        "successful":     len(ok_results),
        "failed":         len(failed_results),
        "success_rate":   round(len(ok_results) / TOTAL, 4) if TOTAL else 0,
        "total_time_sec": round(total_elapsed, 1),
        "workers":        WORKERS,
        "base_port":      BASE_PORT,
        "models": {
            "base_llm": BASE_LLM_MODEL_NAME,
            "frontend_judge": FRONTEND_JUDGE_MODEL_NAME,
            "prompt_tuner": PROMPT_TUNER_MODEL_NAME,
        },
        "summary":        summary,
        "runs":           sorted(all_results, key=lambda x: x["run"]),
    }
    out = Path("parallel_results.json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Логируем summary 10 запусков в MLflow + сохраняем logs/mas_run_history.json и logs/mas_summary.json
    mas_summary = log_mas_summary_to_mlflow(
        sorted(all_results, key=lambda x: x["run"]),
        total_elapsed=total_elapsed,
        workers=WORKERS,
        query=query,
        run_name="MAS_10_RUNS_SUMMARY" if TOTAL == 10 else "MAS_PARALLEL_RUNS_SUMMARY",
    )

    # Старый MLflow run PARALLEL_SUMMARY оставлен для совместимости с предыдущей визуализацией
    with mlflow.start_run(run_name="PARALLEL_SUMMARY"):
        mlflow.log_param("base_llm_model", BASE_LLM_MODEL_NAME)
        mlflow.log_param("frontend_judge_model", FRONTEND_JUDGE_MODEL_NAME)
        mlflow.log_param("prompt_tuner_model", PROMPT_TUNER_MODEL_NAME)
        mlflow.log_param("total_experiments", TOTAL)
        mlflow.log_param("successful_experiments", len(ok_results))
        mlflow.log_param("failed_experiments", len(failed_results))
        mlflow.log_param("workers", WORKERS)
        mlflow.log_param("total_time_sec", round(total_elapsed, 1))
        mlflow.log_param("base_port", BASE_PORT)
        mlflow.log_param("query", query[:200])
        mlflow.log_metric("success_rate", round(len(ok_results) / TOTAL, 4) if TOTAL else 0)
        for metric, stats in summary.items():
            mlflow.log_metric(f"{metric}_avg", stats["avg"])
            mlflow.log_metric(f"{metric}_min", stats["min"])
            mlflow.log_metric(f"{metric}_max", stats["max"])
        mlflow.log_artifact(str(out))
        for log_path in sorted(Path("logs").glob("exp_*.log")):
            mlflow.log_artifact(str(log_path), artifact_path="parallel_logs")

    print(f"\n  💾 Отчёт: {out}")
    print(f"  💾 MAS history: logs/mas_run_history.json")
    print(f"  💾 MAS summary: logs/mas_summary.json")
    print(f"  📈 MLflow: runs 'MAS_10_RUNS_SUMMARY' и 'PARALLEL_SUMMARY'")
    print(f"  📊 Summary: {mas_summary}")

    print(f"\n{'='*60}\n")