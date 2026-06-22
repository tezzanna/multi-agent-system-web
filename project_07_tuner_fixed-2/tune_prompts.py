"""
tune_prompts.py
===============
Точка входа для автоподбора промптов.

Запуск:
    python tune_prompts.py
    python tune_prompts.py --targets PLANNER_PROMPT DEVELOPER_PROMPT
    python tune_prompts.py --variants 5 --iterations 3
    python tune_prompts.py --query "Создай todo-приложение"

Что сохраняется:
  - prompt_tuner_results/tune_results_YYYYMMDD_HHMMSS.json — полный лог
  - prompt_tuner_results/prompts_optimized_YYYYMMDD_HHMMSS.py — файл промптов
  - agents/prompts_active.py — active prompt после успешного tuning
  - logs/prompt_tuning_history.json — история tuning
  - MLflow run PROMPT_TUNING_SUMMARY — summary и артефакты tuning
"""

import argparse
import warnings

warnings.filterwarnings("ignore")

from dotenv import load_dotenv
load_dotenv()

from config.settings import (
    model,
    prompt_tuner_model,
    BASE_LLM_MODEL_NAME,
    FRONTEND_JUDGE_MODEL_NAME,
    PROMPT_TUNER_MODEL_NAME,
)
from agents.prompts import (
    PLANNER_PROMPT,
    DEVELOPER_PROMPT,
    EXECUTOR_PROMPT,
    DEPLOY_PROMPT,
    SUPERVISOR_PROMPT,
    PLANNER_TOOL_SYSTEM,
    DEVELOPER_TOOL_SYSTEM,
    EXECUTOR_TOOL_SYSTEM,
)
from prompt_tuner import PromptTuner
from utils.prompt_storage import save_active_prompts, append_prompt_tuning_history
from utils.mlflow_logging import log_prompt_tuning_to_mlflow


parser = argparse.ArgumentParser(description="Автоподбор промптов для мультиагентной системы")
parser.add_argument("--variants", type=int, default=3,
    help="Количество вариантов на каждый промпт (default: 3)")
parser.add_argument("--iterations", type=int, default=2,
    help="Количество итераций тюнинга (default: 2)")
parser.add_argument("--targets", nargs="+", default=None,
    help="Промпты для тюнинга (default: все)")
parser.add_argument("--query", type=str,
    default="Создай веб-приложение, которое показывает погоду в Москве на ближайшие 3 дня. Данные бери с openweathermap.org.",
    help="Задача для тестирования промптов")
args = parser.parse_args()


CURRENT_PROMPTS = {
    "PLANNER_PROMPT": PLANNER_PROMPT,
    "DEVELOPER_PROMPT": DEVELOPER_PROMPT,
    "EXECUTOR_PROMPT": EXECUTOR_PROMPT,
    "DEPLOY_PROMPT": DEPLOY_PROMPT,
    "SUPERVISOR_PROMPT": SUPERVISOR_PROMPT,
    "PLANNER_TOOL_SYSTEM": PLANNER_TOOL_SYSTEM,
    "DEVELOPER_TOOL_SYSTEM": DEVELOPER_TOOL_SYSTEM,
    "EXECUTOR_TOOL_SYSTEM": EXECUTOR_TOOL_SYSTEM,
}


if __name__ == "__main__":
    print("\nИспользуемые модели из config/settings.py:")
    print(f"  BASE_LLM_MODEL_NAME:       {BASE_LLM_MODEL_NAME}")
    print(f"  FRONTEND_JUDGE_MODEL_NAME: {FRONTEND_JUDGE_MODEL_NAME}")
    print(f"  PROMPT_TUNER_MODEL_NAME:   {PROMPT_TUNER_MODEL_NAME}")

    tuner = PromptTuner(
        # Основная MAS-модель остаётся Qwen 3.5, но генерация/оценка промптов
        # идёт через отдельную модель prompt_tuner_model из settings.py.
        model=prompt_tuner_model,
        judge_model=prompt_tuner_model,
        current_prompts=CURRENT_PROMPTS,
        n_variants=args.variants,
        n_iterations=args.iterations,
    )

    best = tuner.tune(
        target_prompts=args.targets,
        query=args.query,
    )

    tuner.print_summary()

    print(f"\n{'='*70}")
    print("  ИЗМЕНЁННЫЕ ПРОМПТЫ")
    print(f"{'='*70}")
    for name, text in best.items():
        if text != CURRENT_PROMPTS.get(name):
            print(f"\n  📝 {name}:")
            print(f"     БЫЛО: {CURRENT_PROMPTS[name][:80]}...")
            print(f"     СТАЛО: {text[:80]}...")

    tuning_payload = tuner.last_results or {
        "best_prompts": best,
        "history": [],
        "n_variants": args.variants,
        "n_iterations": args.iterations,
        "query": args.query,
    }
    tuning_payload["models"] = {
        "base_llm": BASE_LLM_MODEL_NAME,
        "frontend_judge": FRONTEND_JUDGE_MODEL_NAME,
        "prompt_tuner": PROMPT_TUNER_MODEL_NAME,
    }

    active_path = save_active_prompts(
        best,
        metadata={
            "query": args.query,
            "n_variants": args.variants,
            "n_iterations": args.iterations,
            "models": tuning_payload["models"],
        },
    )
    append_prompt_tuning_history(tuning_payload)
    log_prompt_tuning_to_mlflow(tuning_payload, best_prompts=best)

    print(f"\n✅ Active prompt сохранён: {active_path}")
    print("✅ История prompt tuning сохранена: logs/prompt_tuning_history.json")
    print("✅ Summary prompt tuning отправлен в MLflow")
    print("\nФайлы также сохранены в prompt_tuner_results/")
