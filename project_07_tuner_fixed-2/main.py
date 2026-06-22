"""
main.py
=======
Точка входа. Запускает полный пайплайн:
  1. Мультиагентная система (supervisor)
  2. Сбор сгенерированных файлов
  3. Оценка через MLflow + 8 метрик

Запуск одиночный:
    python main.py
    python main.py --query "Создай todo-приложение"

Запуск из run_parallel.py (автоматически):
    python main.py --run-num 3 --output-dir scripts/demo_03 --port 8003
"""

import argparse
import json
import os
import sys

import mlflow

# ── Аргументы командной строки ────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--query", type=str,
    default="Создай веб-приложение, которое показывает погоду в Москве на ближайшие 3 дня. Данные бери с openweathermap.org.")
parser.add_argument("--run-num",    type=int, default=None,
    help="Номер эксперимента (при параллельном запуске)")
parser.add_argument("--output-dir", type=str, default=None,
    help="Папка для файлов (переопределяет OUTPUT_DIR из .env)")
parser.add_argument("--port",       type=int, default=8080,
    help="Порт Docker-контейнера (8080, 8001, 8002...)")
args, _ = parser.parse_known_args()

query   = args.query
run_num = args.run_num
out_dir = args.output_dir
port    = args.port

# ── Устанавливаем переменные окружения ДО импорта config ─────────────────────
# Каждый процесс устанавливает свои значения ДО того как config их прочитает.
# Это гарантирует что каждый процесс работает со своей папкой и своим портом.
if out_dir:
    os.environ["OUTPUT_DIR"] = out_dir
if run_num:
    os.environ["RUN_NUM"] = str(run_num)
os.environ["PORT"] = str(port)

# ── Теперь импортируем — config подхватит правильные значения ─────────────────
from config import init_dirs, OUTPUT_DIR, DOCKER_DIR, run_cmd, BASE_LLM_MODEL_NAME, FRONTEND_JUDGE_MODEL_NAME, PROMPT_TUNER_MODEL_NAME
from agents import supervisor
from metrics import LLM_JUDGES, timed_run
import metrics.scorers as _scorers

run_name = f"llm_evaluation_{run_num:02d}" if run_num else "llm_evaluation"

print(f"\n{'='*60}")
if run_num:
    print(f"  ЭКСПЕРИМЕНТ #{run_num:02d} | порт: {port}")
print(f"  Папка: {OUTPUT_DIR}")
print(f"{'='*60}")

# ── Шаг 1: Директории ─────────────────────────────────────────────────────────
init_dirs()

# ── Шаг 2: Агенты ─────────────────────────────────────────────────────────────
print("\nЗапуск мультиагентной системы...")
print("=" * 60)

result = timed_run(
    "supervisor",
    supervisor.invoke,
    {"messages": [{"role": "user", "content": query}]},
    config={"recursion_limit": 80}
)

current_timings = dict(_scorers.AGENT_TIMINGS)
print(f"⏱️  Тайминги: {current_timings}")
print("\n✅ Supervisor завершил работу:")
print(result["messages"][-1].content)

# ── Шаг 3: Показ файлов ───────────────────────────────────────────────────────
saved = list(OUTPUT_DIR.iterdir())
if saved:
    print("\n📁 Файлы проекта:")
    for f in sorted(saved):
        if f.is_file():
            print(f"   • {f.name}")

saved_docker = list(DOCKER_DIR.iterdir())
if saved_docker:
    print("\n🐳 Docker-файлы:")
    for f in sorted(saved_docker):
        print(f"   • {f.name}")

# ── Шаг 4: Статус контейнера ──────────────────────────────────────────────────
print("\n" + "=" * 60)
_, status, _ = run_cmd("docker-compose ps", cwd=DOCKER_DIR.resolve())
print(f"\n📊 Контейнеры:\n{status}")
url = f"http://localhost:{port}"
print(f"\n🌐 URL: {url}")

# ── Шаг 5: Сбор файлов для оценки ────────────────────────────────────────────
generated_files = {}
if OUTPUT_DIR.exists():
    print(f"\n📂 Папка: {OUTPUT_DIR}")
    for file_path in sorted(OUTPUT_DIR.iterdir()):
        if file_path.is_file():
            try:
                content = file_path.read_text(encoding="utf-8")
                generated_files[file_path.name] = content
                print(f"  ✓ {file_path.name:20} | {len(content):6} символов")
            except Exception as e:
                print(f"  ❌ {file_path.name}: {e}")

all_code = "\n\n".join([
    f"{'='*60}\nFILE: {fn}\n{'='*60}\n{ct}"
    for fn, ct in generated_files.items()
])
print(f"\n✓ Файлов: {len(generated_files)}, размер: {len(all_code):,} символов")

# ── Шаг 6: Оценка через MLflow ────────────────────────────────────────────────
with mlflow.start_run(run_name=run_name):
    mlflow.log_param("evaluation_type", "llm_based")
    mlflow.log_param("base_llm_model", BASE_LLM_MODEL_NAME)
    mlflow.log_param("frontend_judge_model", FRONTEND_JUDGE_MODEL_NAME)
    mlflow.log_param("prompt_tuner_model", PROMPT_TUNER_MODEL_NAME)
    mlflow.log_param("files_count",     len(generated_files))
    mlflow.log_param("total_code_size", len(all_code))
    mlflow.log_param("query",           query[:200])
    mlflow.log_param("port",            port)
    mlflow.log_param("url",             url)
    if run_num:
        mlflow.log_param("run_number",  run_num)
        mlflow.log_param("output_dir",  str(OUTPUT_DIR))

    try:
        results = mlflow.genai.evaluate(
            data=[{
                "inputs": {"query": query},
                "outputs": {
                    "response":      "\n".join(generated_files.values()),
                    "files":         generated_files,
                    "agent_timings": current_timings,
                    "url":           url,
                }
            }],
            scorers=LLM_JUDGES
        )

        print("\n✅ ОЦЕНКА ЗАВЕРШЕНА!")
        print("\n📊 РЕЗУЛЬТАТЫ:")

        metrics_out = {}
        if hasattr(results, "metrics") and results.metrics:
            for name, value in results.metrics.items():
                if isinstance(value, (int, float)) and 0 <= value <= 1:
                    print(f"  {name:.<50} {value:.0%}")
                    metrics_out[name] = value
                else:
                    print(f"  {name:.<50} {value}")

        if run_num:
            result_file = OUTPUT_DIR / "metrics_result.json"
            result_file.write_text(
                json.dumps({"run": run_num, "status": "ok", "metrics": metrics_out,
                            "url": url, "port": port,
                            "models": {
                                "base_llm": BASE_LLM_MODEL_NAME,
                                "frontend_judge": FRONTEND_JUDGE_MODEL_NAME,
                                "prompt_tuner": PROMPT_TUNER_MODEL_NAME,
                            }}, ensure_ascii=False),
                encoding="utf-8"
            )

        if hasattr(results, "tables") and "eval_results" in results.tables:
            df = results.tables["eval_results"]
            print("\n📋 ОБЪЯСНЕНИЯ СУДЬИ:")
            for col in df.columns:
                if col in ["inputs", "outputs"]:
                    continue
                value = df.iloc[0][col]
                if value is None or str(value) in ("nan", "", "None"):
                    continue
                print(f"\n  📌 {col}\n     {str(value)[:400]}")

        print(f"\n✅ Сохранено в MLflow: {os.getenv('MLFLOW_TRACKING_URI', 'https://mlflow.aicorex.tech')}")

    except Exception as e:
        print(f"\n❌ ОШИБКА: {e}")
        import traceback
        traceback.print_exc()
        if run_num:
            result_file = OUTPUT_DIR / "metrics_result.json"
            result_file.write_text(
                json.dumps({"run": run_num, "status": "error", "error": str(e)[:200],
                            "models": {
                                "base_llm": BASE_LLM_MODEL_NAME,
                                "frontend_judge": FRONTEND_JUDGE_MODEL_NAME,
                                "prompt_tuner": PROMPT_TUNER_MODEL_NAME,
                            }}),
                encoding="utf-8"
            )
        sys.exit(1)