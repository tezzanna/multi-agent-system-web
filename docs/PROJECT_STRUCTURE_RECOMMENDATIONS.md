# Чек-лист подготовки репозитория к GitHub

## Общая оценка текущей структуры

Кодовая часть проекта выглядит содержательной: есть финальная версия, история экспериментов, ноутбуки, Prompt Tuner, MLflow-логирование, Docker-запуск и результаты серии запусков. Но текущая структура архива больше похожа на рабочую папку во время разработки, чем на аккуратно оформленный GitHub-репозиторий.

Главные проблемы:

- в архиве есть несколько версий проекта одновременно: `project`, `project_02`–`project_07`, `project_07_tuner`, `project_07_tuner_fixed-2`;
- есть дубликаты ноутбуков в `notebooks/`, `Agents/notebooks/`, `Agents/files/`;
- присутствуют вложенные `.git`;
- присутствуют `.env` с заполненными значениями;
- есть системные файлы macOS: `.DS_Store`, `__MACOSX`;
- есть `__pycache__`, `.ipynb_checkpoints`, `mlflow.db`, логи и сгенерированные demo-папки;
- нет единого `requirements.txt` или `pyproject.toml` в финальной версии;
- финальная папка называется `project_07_tuner_fixed-2`, что нормально для личной разработки, но не очень красиво для публичного репозитория.

## Что обязательно сделать перед публикацией

1. Удалить все `.env` из репозитория.

Если ключи уже попадали в GitHub, лучше перевыпустить ключи, потому что простого удаления из последнего коммита может быть недостаточно.

2. Оставить только `.env.example`.

В `.env.example` должны быть только названия переменных без реальных значений.

3. Удалить технический мусор:

```bash
find . -name ".DS_Store" -delete
find . -name "__MACOSX" -type d -prune -exec rm -rf {} +
find . -name "__pycache__" -type d -prune -exec rm -rf {} +
find . -name ".ipynb_checkpoints" -type d -prune -exec rm -rf {} +
find . -name "*.pyc" -delete
```

4. Удалить вложенные `.git`.

В репозитории должна быть только одна `.git`-папка — в корне проекта.

5. Не коммитить локальные базы и временные результаты:

```text
mlflow.db
logs/*.log
scripts/demo_*/
parallel_results.json
```

Исключение: если результаты нужны для диплома, лучше перенести их в отдельную папку `experiments/results/` и оставить только аккуратно отобранные JSON/таблицы.

## Рекомендуемая структура

Вариант для красивого GitHub-репозитория:

```text
multi-agent-web/
├── README.md
├── .gitignore
├── .env.example
├── requirements.txt
│
├── src/
│   └── multi_agent_web/
│       ├── agents/
│       ├── config/
│       ├── metrics/
│       ├── prompt_tuner/
│       ├── tools/
│       ├── utils/
│       ├── main.py
│       ├── run_parallel.py
│       ├── tune_prompts.py
│       └── evaluate_only.py
│
├── notebooks/
│   ├── 01_simple_code.ipynb
│   ├── 02_simple_code.ipynb
│   ├── 03_baseline_graph.ipynb
│   ├── 04_simple_code_react.ipynb
│   ├── 05_docker_automation.ipynb
│   ├── 06_mlflow_logging.ipynb
│   ├── 07_metrics_experiments.ipynb
│   └── 08_final_experiment.ipynb
│
├── experiments/
│   ├── results/
│   └── figures/
│
├── examples/
│   └── weather_app/
│
├── docs/
│   └── architecture.md
│
└── archive/
    └── iterations/
        ├── project_02/
        ├── project_03/
        ├── project_04/
        ├── project_05/
        ├── project_06/
        ├── project_07/
        └── project_07_tuner/
```

## Что можно оставить как есть

- Папку `project_07_tuner_fixed-2` можно оставить, если не хочется сейчас переносить код. Но для GitHub лучше переименовать её во что-то нейтральное: `src/`, `app/`, `multi_agent_web/` или `final_project/`.
- Старые версии можно оставить, но лучше положить их в `archive/iterations/`, чтобы было понятно, что это история разработки.
- Ноутбуки стоит оставить в `notebooks/`, потому что они хорошо показывают эволюцию исследования.

## Рекомендуемый `.gitignore`

```gitignore
# environment
.env
.venv/
venv/

# Python
__pycache__/
*.py[cod]
*.pyo
*.pyd
.pytest_cache/
.mypy_cache/
.ruff_cache/

# Jupyter
.ipynb_checkpoints/

# macOS
.DS_Store
__MACOSX/

# MLflow / local artifacts
mlflow.db
mlruns/
logs/*.log

# Generated apps
scripts/demo/
scripts/demo_*/

# local archives
*.zip

# IDE
.idea/
.vscode/
```

## Итоговая оценка оформления

Сейчас проект по содержанию сильный, но структура требует чистки. Если оценивать как GitHub-репозиторий, текущая иерархия примерно на **6/10**: видно много работы и экспериментов, но слишком много временных файлов, дублей и промежуточных папок.

После чистки, переименования финальной папки, удаления `.env` и добавления `README.md`/`requirements.txt` проект будет выглядеть примерно на **8.5–9/10** для дипломного GitHub-репозитория.
