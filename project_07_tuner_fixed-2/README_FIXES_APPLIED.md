# Что исправлено в этой версии

Структура исходного проекта сохранена: `scripts/demo_01...demo_10`, `logs/exp_01.log...exp_10.log`, `parallel_results.json`, `mlflow.db`, существующие агенты, prompt_tuner и остальные файлы не удалялись.

## 1. Модели вынесены в единый файл

Все используемые модели теперь задаются в `config/settings.py`:

```python
BASE_LLM_MODEL_NAME = "Qwen/Qwen3.5-27B"
FRONTEND_JUDGE_MODEL_NAME = "google/gemma-4-E4B-it"
PROMPT_TUNER_MODEL_NAME = "openai/gpt-oss-120b"
```

Также оставлены алиасы для ноутбуков:

```python
BASE_LLM_MODEL
FRONTEND_JUDGE_MODEL
PROMPT_TUNER_MODEL
MODEL_NAMES
```

## 2. Исправлено подключение моделей

- `agents/agents.py` продолжает брать основную модель через `from config import model`.
- `metrics/scorers.py` теперь использует `frontend_judge_model` из `config/settings.py`, а не жёстко прописанную модель внутри функции.
- `tune_prompts.py` использует `prompt_tuner_model` из `config/settings.py`, а не создаёт модели вручную.
- `main.py` и `run_parallel.py` логируют названия моделей в MLflow.

## 3. Добавлено хранение active prompt

Добавлен файл:

```text
agents/prompts_active.py
```

После запуска `python tune_prompts.py` лучший набор промптов автоматически сохраняется туда как active prompt.

## 4. Добавлено хранение истории prompt tuning

Добавлен файл:

```text
logs/prompt_tuning_history.json
```

В него сохраняется история генерации промтов, кандидаты, оценки, baseline/best score, улучшения и используемые модели.

## 5. Добавлено хранение истории 10 запусков MAS

Добавлены файлы:

```text
logs/mas_run_history.json
logs/mas_summary.json
```

Они сформированы на основе текущего `parallel_results.json` и будут обновляться при следующих запусках `run_parallel.py`.

## 6. Добавлено MLflow-логирование

Добавлены функции:

```text
utils/mlflow_logging.py
utils/prompt_storage.py
```

Теперь логируется:

- история prompt tuning в MLflow;
- лучший prompt;
- summary серии из 10 MAS-запусков;
- `mas_run_history.json` и `mas_summary.json` как артефакты;
- старые `logs/exp_*.log` как артефакты в `PARALLEL_SUMMARY`.

## 7. Как запускать

Prompt tuning:

```bash
python tune_prompts.py --variants 3 --iterations 2
```

10 параллельных запусков:

```bash
python run_parallel.py --n 10 --workers 3
```

После этого смотреть:

```text
logs/prompt_tuning_history.json
logs/mas_run_history.json
logs/mas_summary.json
agents/prompts_active.py
MLflow: PROMPT_TUNING_SUMMARY, MAS_10_RUNS_SUMMARY, PARALLEL_SUMMARY
```

## Важное исправление: автоматическая замена промптов после tuning

После успешного запуска `tune_prompts.py` лучший набор промптов сохраняется в:

```text
agents/prompts_active.py
```

Файл `agents/prompts.py` теперь в конце автоматически проверяет наличие `agents/prompts_active.py` и, если он есть, подменяет базовые промпты на active-версию. Поэтому обычные запуски `main.py`, `run_parallel.py`, а также tools (`planner_tools.py`, `developer_tools.py`, `executor_tools.py`) продолжают импортировать `agents.prompts`, но фактически получают уже лучшие промпты после тюнинга.

Если `agents/prompts_active.py` отсутствует или повреждён, проект безопасно использует старые базовые промпты из `agents/prompts.py`.
