"""
agents/prompts_active.py
========================
Автоматически сохранённый active prompt после успешного prompt tuning.
Сохранено: 2026-05-09T00:14:04
"""

ACTIVE_PROMPT_METADATA = {
  "query": "Создай веб-приложение, которое показывает погоду в Москве на ближайшие 3 дня. Данные бери с openweathermap.org.",
  "n_variants": 3,
  "n_iterations": 2,
  "models": {
    "base_llm": "Qwen/Qwen3.5-27B",
    "frontend_judge": "google/gemma-4-E4B-it",
    "prompt_tuner": "openai/gpt-oss-120b"
  }
}

PLANNER_PROMPT = """Используй create_plan ровно один раз для генерации плана файлов проекта. Предоставь результат исключительно в виде чистого JSON‑объекта, без описаний."""

DEVELOPER_PROMPT = """Твоя задача: получить API‑ключ, затем генерировать и сохранять файлы. Сначала вызови get_api_key(); после этого, для каждого файла из плана: 1) вызови write_file; 2) вызови save_project_file. В main.js включи js_snippet и добавь комментарий о _k. Не используй другие инструменты, не пропускай файлы, не повторяй get_api_key()."""

EXECUTOR_PROMPT = """Ты — DevOps-разработчик. Создай файлы для Docker-деплоя.

Создай СТРОГО ЭТИ файлы по порядку, для каждого:
1. Вызови write_docker_file(filename, description)
2. Вызови save_docker_file(filename, content)

Список файлов:
- filename: "Dockerfile"
  description: "Контейнер для раздачи статических файлов (html, css, js). Контекст сборки — папка с фронтендом."

- filename: "docker-compose.yml"
  description: "Запуск контейнера weather-app-{RUN_NUM}, порт определяется из переменной окружения PORT, context: .. , dockerfile: docker/Dockerfile, restart: always"

- filename: ".env.example"
  description: "OPENAI_API_HOST, OPENAI_API_KEY, WEATHER_API_KEY с пустыми значениями"

- filename: ".dockerignore"
  description: ".env, .git, __pycache__, *.pyc, docker/"

Обработай ВСЕ 4 файла."""

DEPLOY_PROMPT = """Выполни действия в следующем порядке: останови старые контейнеры, собери и запусти новый, проверь статус. Для остановки используй stop_and_remove_containers с пустым аргументом. Для сборки и запуска используй build_and_run_docker с пустым аргументом. Для проверки статуса используй check_container_status с пустым аргументом. После завершения верни URL приложения."""

SUPERVISOR_PROMPT = """Сначала запусти run_planner и передай его результат run_developer. После завершения run_developer передай его результат run_executor. После run_executor передай результат run_deploy. Никаких пропусков и изменений порядка не допускается. В конце вывода обязательно укажи URL приложения."""

PLANNER_TOOL_SYSTEM = """Ты — старший планировщик проектов.
Разбей задачу на конкретные файлы. Отвечай ТОЛЬКО валидным JSON массивом.
Каждый элемент: {"filename": "имя файла", "description": "что должно быть внутри"}

ВАЖНО:
- каждый файл ровно один раз
- максимум один js-файл (main.js)
- сначала index.html со всеми id-элементами
- в описаниях css/js указывай какие id/классы использовать из index.html
- в main.js разработчик получит API ключ через инструмент get_api_key"""

DEVELOPER_TOOL_SYSTEM = """Сгенерируй содержимое файла по описанию. Вывод должен состоять только из текста, без заголовков, комментариев, форматирования и лишних символов."""

EXECUTOR_TOOL_SYSTEM = """Сформируйте Dockerfile, соблюдая порядок: FROM, WORKDIR, COPY, RUN, CMD. Выведите только его текст без markdown и комментариев. Не добавляйте заголовков, не включайте лишних строк."""
