"""
prompt_tuner/generator.py
=========================
Генерация вариантов промптов через LLM (мета-промптинг).

Для каждого агентного промпта:
1. Отправляет текущий промпт + описание роли + обратную связь от прошлых запусков
2. Просит LLM сгенерировать N улучшенных вариантов
3. Возвращает список строк-кандидатов
"""

import json
import re
from dataclasses import dataclass, field

from langchain_core.messages import SystemMessage, HumanMessage


# ── Описание каждого промпта для мета-генератора ─────────────────────────────

PROMPT_ROLES = {
    "PLANNER_PROMPT": {
        "role": "агент-планировщик",
        "goal": "вызвать create_plan и вернуть JSON-план файлов проекта",
        "tools": ["create_plan"],
        "constraints": [
            "промпт должен быть коротким (1-5 предложений)",
            "агент должен вызвать create_plan ровно один раз",
            "результат — JSON-план, не текст",
        ],
    },
    "DEVELOPER_PROMPT": {
        "role": "агент-разработчик",
        "goal": "для каждого файла из плана: получить API-ключ, сгенерировать код, сохранить",
        "tools": ["write_file", "save_project_file", "get_api_key"],
        "constraints": [
            "ОБЯЗАТЕЛЬНО сначала вызвать get_api_key()",
            "для каждого файла: write_file → save_project_file",
            "для main.js включить js_snippet из get_api_key в описание",
            "обработать ВСЕ файлы из плана",
        ],
    },
    "EXECUTOR_PROMPT": {
        "role": "DevOps-агент",
        "goal": "создать Docker-файлы (Dockerfile, docker-compose.yml, .env.example, .dockerignore)",
        "tools": ["write_docker_file", "save_docker_file"],
        "constraints": [
            "для каждого файла: write_docker_file → save_docker_file",
            "строго 4 файла: Dockerfile, docker-compose.yml, .env.example, .dockerignore",
            "порядок важен",
        ],
    },
    "DEPLOY_PROMPT": {
        "role": "агент деплоя",
        "goal": "остановить старые контейнеры, собрать и запустить новый, проверить статус",
        "tools": ["stop_and_remove_containers", "build_and_run_docker", "check_container_status"],
        "constraints": [
            "строго по порядку: stop → build → check",
            "вернуть URL приложения",
        ],
    },
    "SUPERVISOR_PROMPT": {
        "role": "менеджер команды (supervisor)",
        "goal": "вызвать 4 агента строго по порядку: planner → developer → executor → deploy",
        "tools": ["run_planner", "run_developer", "run_executor", "run_deploy"],
        "constraints": [
            "НЕ пропускать агентов",
            "НЕ менять порядок",
            "передавать результат предыдущего агента следующему",
            "в конце указать URL",
        ],
    },
    "PLANNER_TOOL_SYSTEM": {
        "role": "системный промпт внутри инструмента create_plan",
        "goal": "разбить задачу на конкретные файлы, вернуть ТОЛЬКО JSON-массив",
        "tools": [],
        "constraints": [
            "ответ — ТОЛЬКО валидный JSON массив",
            "каждый элемент: {filename, description}",
            "максимум один js-файл (main.js)",
            "в описании main.js упомянуть get_api_key",
        ],
    },
    "DEVELOPER_TOOL_SYSTEM": {
        "role": "системный промпт внутри инструмента write_file",
        "goal": "по описанию файла вернуть ТОЛЬКО его содержимое, без пояснений",
        "tools": [],
        "constraints": [
            "ответ — ТОЛЬКО содержимое файла",
            "никакого markdown, никаких ```",
            "никаких пояснений до/после кода",
        ],
    },
    "EXECUTOR_TOOL_SYSTEM": {
        "role": "системный промпт внутри инструмента write_docker_file",
        "goal": "вернуть ТОЛЬКО содержимое Docker-файла",
        "tools": [],
        "constraints": [
            "ответ — ТОЛЬКО содержимое файла",
            "никакого markdown",
        ],
    },
}


META_SYSTEM_PROMPT = """Ты — эксперт по prompt engineering для мультиагентных LLM-систем.

Твоя задача: улучшить системный промпт для LLM-агента.
Агент работает внутри мультиагентной системы на базе LangChain (create_agent).
Агент вызывает инструменты (@tool) для выполнения задач.

ПРАВИЛА ГЕНЕРАЦИИ:
1. Промпт должен быть КОНКРЕТНЫМ и ИМПЕРАТИВНЫМ (приказы, не пожелания)
2. Промпт должен чётко указывать ПОРЯДОК вызова инструментов
3. Промпт должен содержать ОГРАНИЧЕНИЯ (что НЕ делать)
4. Промпт должен быть на РУССКОМ языке
5. Промпт НЕ должен содержать примеров вывода или шаблонов кода
6. Каждый вариант должен быть СУЩЕСТВЕННО отличен от других

Возвращай ТОЛЬКО JSON-массив строк. Без пояснений."""


@dataclass
class PromptCandidate:
    """Один вариант промпта с его оценками."""
    name: str                                # имя промпта (PLANNER_PROMPT и т.д.)
    text: str                                # текст промпта
    scores: dict = field(default_factory=dict)  # {metric_name: score}
    overall: float = 0.0                     # итоговый балл
    feedback: str = ""                       # текстовая обратная связь


class PromptGenerator:
    """Генерирует варианты промптов через мета-промптинг."""

    def __init__(self, model):
        self.model = model

    def generate_variants(
        self,
        prompt_name: str,
        current_text: str,
        n_variants: int = 3,
        feedback: str = "",
    ) -> list[str]:
        """
        Сгенерировать n_variants улучшенных вариантов промпта.

        Args:
            prompt_name: ключ из PROMPT_ROLES (например "PLANNER_PROMPT")
            current_text: текущий текст промпта
            n_variants: сколько вариантов сгенерировать
            feedback: обратная связь от предыдущих запусков (ошибки, проблемы)

        Returns:
            Список строк — новые варианты промпта
        """
        role_info = PROMPT_ROLES.get(prompt_name, {})

        user_prompt = f"""Промпт для агента: {role_info.get('role', prompt_name)}
Цель агента: {role_info.get('goal', 'не указана')}
Доступные инструменты: {', '.join(role_info.get('tools', [])) or 'нет (это системный промпт внутри инструмента)'}

Ограничения:
{chr(10).join('- ' + c for c in role_info.get('constraints', []))}

ТЕКУЩИЙ ПРОМПТ:
\"\"\"
{current_text}
\"\"\"

{f'ОБРАТНАЯ СВЯЗЬ ОТ ПРЕДЫДУЩИХ ЗАПУСКОВ:{chr(10)}{feedback}' if feedback else ''}

Сгенерируй {n_variants} УЛУЧШЕННЫХ вариантов этого промпта.
Каждый вариант должен решать выявленные проблемы и быть существенно другим.

Верни JSON-массив из {n_variants} строк:
["вариант 1", "вариант 2", ...]"""

        messages = [
            SystemMessage(content=META_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]

        try:
            response = self.model.invoke(messages)
            raw = response.content.strip()

            # Извлекаем JSON из ответа
            start = raw.find("[")
            end = raw.rfind("]") + 1
            if start == -1 or end == 0:
                print(f"   ⚠️  Не удалось найти JSON в ответе: {raw[:200]}")
                return []

            variants = json.loads(raw[start:end])
            if not isinstance(variants, list):
                return []

            # Фильтруем: только строки, непустые
            variants = [v for v in variants if isinstance(v, str) and len(v.strip()) > 20]
            print(f"   ✅ Сгенерировано {len(variants)} вариантов для {prompt_name}")
            return variants[:n_variants]

        except Exception as e:
            print(f"   ❌ Ошибка генерации вариантов: {e}")
            return []

    def generate_all_variants(
        self,
        current_prompts: dict[str, str],
        n_variants: int = 3,
        feedback: str = "",
        target_prompts: list[str] | None = None,
    ) -> dict[str, list[str]]:
        """
        Сгенерировать варианты для всех (или указанных) промптов.

        Args:
            current_prompts: {name: text} текущие промпты
            n_variants: вариантов на каждый промпт
            feedback: общая обратная связь
            target_prompts: если указано — генерировать только для этих промптов

        Returns:
            {name: [variant1, variant2, ...]}
        """
        targets = target_prompts or list(current_prompts.keys())
        all_variants = {}

        for name in targets:
            if name not in current_prompts:
                continue
            print(f"\n🔄 Генерация вариантов для {name}...")
            variants = self.generate_variants(
                prompt_name=name,
                current_text=current_prompts[name],
                n_variants=n_variants,
                feedback=feedback,
            )
            all_variants[name] = variants

        return all_variants
