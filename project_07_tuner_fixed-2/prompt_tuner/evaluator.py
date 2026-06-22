"""
prompt_tuner/evaluator.py
=========================
Оценка набора промптов через запуск упрощённого пайплайна.

Quick-режим: только planner + developer + LLM-judge (без Docker).
Нужен для быстрого отсева плохих вариантов перед полным прогоном.
"""

import json
import re
import time
import traceback
from pathlib import Path
from dataclasses import dataclass, field

from langchain_core.messages import SystemMessage, HumanMessage


@dataclass
class EvalResult:
    """Результат оценки одного набора промптов."""
    prompt_name: str
    prompt_text: str
    scores: dict = field(default_factory=dict)
    overall: float = 0.0
    error: str = ""
    elapsed: float = 0.0
    generated_files: list = field(default_factory=list)


class PromptEvaluator:
    """Оценивает промпт через: planner → developer → LLM-judge."""

    def __init__(self, model, judge_model):
        self.model = model
        self.judge_model = judge_model

    def evaluate_quick(
        self,
        prompt_name: str,
        prompt_text: str,
        all_prompts: dict[str, str],
        query: str = "Создай веб-приложение, которое показывает погоду в Москве "
                     "на ближайшие 3 дня. Данные бери с openweathermap.org.",
    ) -> EvalResult:
        """
        Быстрая оценка без Docker: planner → developer → LLM-judge.
        """
        t0 = time.time()
        result = EvalResult(prompt_name=prompt_name, prompt_text=prompt_text)

        prompts = dict(all_prompts)
        prompts[prompt_name] = prompt_text

        try:
            # ── Шаг 1: Planner ────────────────────────────────────────────
            plan_json = self._run_planner(query, prompts)
            if not plan_json:
                result.error = "Planner вернул пустой план"
                result.overall = 0.0
                result.elapsed = time.time() - t0
                return result

            # ── Шаг 2: Developer (первые 2 файла) ────────────────────────
            code_samples = self._run_developer_sample(plan_json, prompts)
            if not code_samples:
                result.error = "Developer не сгенерировал код"
                result.overall = 0.1
                result.elapsed = time.time() - t0
                return result

            result.generated_files = list(code_samples.keys())

            # ── Шаг 3: LLM-Judge ─────────────────────────────────────────
            all_code = "\n\n".join(
                f"=== {fn} ===\n{ct}" for fn, ct in code_samples.items()
            )
            scores = self._judge_code(query, all_code)
            result.scores = scores
            result.overall = sum(scores.values()) / len(scores) if scores else 0.3

        except Exception as e:
            result.error = f"{type(e).__name__}: {str(e)[:200]}"
            result.overall = 0.0
            traceback.print_exc()

        result.elapsed = time.time() - t0
        return result

    # ── Внутренние методы ─────────────────────────────────────────────────────

    def _run_planner(self, query: str, prompts: dict) -> str:
        try:
            messages = [
                SystemMessage(content=prompts.get("PLANNER_TOOL_SYSTEM", "")),
                HumanMessage(content=query),
            ]
            response = self.model.invoke(messages)
            raw = response.content.strip()

            start = raw.find("[")
            end = raw.rfind("]") + 1
            if start >= 0 and end > start:
                plan = json.loads(raw[start:end])
                if isinstance(plan, list) and len(plan) > 0:
                    print(f"      📋 План: {len(plan)} файлов")
                    return raw[start:end]

            print("      ⚠️ Planner не вернул валидный JSON")
            return ""
        except Exception as e:
            print(f"      ❌ Planner ошибка: {e}")
            return ""

    def _run_developer_sample(
        self, plan_json: str, prompts: dict, max_files: int = 2
    ) -> dict[str, str]:
        try:
            plan = json.loads(plan_json)
            files = {}

            for item in plan[:max_files]:
                filename = item.get("filename", "unknown")
                description = item.get("description", "")

                messages = [
                    SystemMessage(content=prompts.get("DEVELOPER_TOOL_SYSTEM", "")),
                    HumanMessage(content=f"Файл: {filename}\n{description}"),
                ]
                response = self.model.invoke(messages)
                content = response.content.strip()
                content = re.sub(r'^```[\w]*\n?', '', content)
                content = re.sub(r'\n?```$', '', content)

                if len(content) > 50:
                    files[filename] = content
                    print(f"      💻 {filename}: {len(content)} символов")
            return files
        except Exception as e:
            print(f"      ❌ Developer ошибка: {e}")
            return {}

    def _judge_code(self, query: str, code: str) -> dict[str, float]:
        prompt = f"""Ты — эксперт по оценке веб-кода. Оцени сгенерированный код.

ЗАДАЧА: {query}

КОД:
{code[:3000]}

Оцени по шкале 0-10:
1. completeness — полнота реализации требований
2. code_quality — читаемость, структура, best practices
3. correctness — будет ли код работать без ошибок
4. prompt_following — точность соответствия описанию

ТОЛЬКО JSON: {{"completeness": 7, "code_quality": 8, "correctness": 6, "prompt_following": 8}}"""

        try:
            response = self.judge_model.invoke(prompt)
            raw = response.content.strip()

            start = raw.find("{")
            end = raw.rfind("}") + 1
            if start >= 0 and end > start:
                scores_raw = json.loads(raw[start:end])
                return {
                    k: min(max(v / 10.0, 0.0), 1.0)
                    for k, v in scores_raw.items()
                    if isinstance(v, (int, float))
                }
            print(f"      ⚠️ Judge не вернул JSON: {raw[:100]}")
            return {"overall": 0.5}
        except Exception as e:
            print(f"      ❌ Judge ошибка: {e}")
            return {"overall": 0.5}
