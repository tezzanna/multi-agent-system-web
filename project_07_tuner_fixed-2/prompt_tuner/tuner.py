"""
prompt_tuner/tuner.py
=====================
Главный оркестратор автоподбора промптов.

Алгоритм:
  1. Загружает текущие промпты как baseline
  2. Для каждого целевого промпта:
     a. Генерирует N вариантов через LLM (мета-промптинг)
     b. Оценивает каждый вариант (quick-режим)
     c. Сравнивает с baseline
     d. Если лучший вариант > baseline — заменяет
  3. Опционально: итерирует (лучший → новый baseline → новые варианты)
  4. Сохраняет результаты в JSON и обновляет prompts.py
"""

import json
import time
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, field, asdict

from .generator import PromptGenerator, PromptCandidate
from .evaluator import PromptEvaluator, EvalResult


@dataclass
class TuningRound:
    """Результаты одного раунда тюнинга."""
    round_num: int
    prompt_name: str
    baseline_score: float
    candidates: list[dict] = field(default_factory=list)
    best_score: float = 0.0
    best_text: str = ""
    improved: bool = False


class PromptTuner:
    """
    Автоматический подбор промптов через:
    generate → evaluate → compare → select → iterate.
    """

    def __init__(
        self,
        model,
        judge_model,
        current_prompts: dict[str, str],
        n_variants: int = 3,
        n_iterations: int = 2,
        results_dir: str = "prompt_tuner_results",
    ):
        self.generator = PromptGenerator(model)
        self.evaluator = PromptEvaluator(model, judge_model)
        self.current_prompts = dict(current_prompts)
        self.n_variants = n_variants
        self.n_iterations = n_iterations
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.history: list[TuningRound] = []
        self.last_results: dict | None = None
        self.last_results_path: Path | None = None
        self.last_prompts_path: Path | None = None

    def tune(
        self,
        target_prompts: list[str] | None = None,
        query: str = "Создай веб-приложение, которое показывает погоду в Москве "
                     "на ближайшие 3 дня. Данные бери с openweathermap.org.",
    ) -> dict[str, str]:
        """
        Запустить автоподбор промптов.

        Args:
            target_prompts: список промптов для тюнинга (None = все)
            query: задача для тестирования

        Returns:
            Обновлённый словарь промптов (лучшие найденные)
        """
        targets = target_prompts or list(self.current_prompts.keys())
        best_prompts = dict(self.current_prompts)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        print("=" * 70)
        print("  АВТОПОДБОР ПРОМПТОВ")
        print(f"  Целевые промпты: {', '.join(targets)}")
        print(f"  Вариантов на промпт: {self.n_variants}")
        print(f"  Итераций: {self.n_iterations}")
        print("=" * 70)

        for iteration in range(1, self.n_iterations + 1):
            print(f"\n{'='*70}")
            print(f"  ИТЕРАЦИЯ {iteration}/{self.n_iterations}")
            print(f"{'='*70}")

            feedback_parts = []

            for prompt_name in targets:
                if prompt_name not in best_prompts:
                    continue

                round_result = self._tune_single_prompt(
                    prompt_name=prompt_name,
                    current_text=best_prompts[prompt_name],
                    all_prompts=best_prompts,
                    query=query,
                    round_num=iteration,
                    feedback="\n".join(feedback_parts),
                )

                self.history.append(round_result)

                if round_result.improved:
                    best_prompts[prompt_name] = round_result.best_text
                    print(f"\n  ✅ {prompt_name}: УЛУЧШЕН "
                          f"({round_result.baseline_score:.0%} → {round_result.best_score:.0%})")
                    feedback_parts.append(
                        f"{prompt_name}: улучшен с {round_result.baseline_score:.0%} "
                        f"до {round_result.best_score:.0%}"
                    )
                else:
                    print(f"\n  ➖ {prompt_name}: baseline лучше "
                          f"({round_result.baseline_score:.0%} >= {round_result.best_score:.0%})")
                    feedback_parts.append(
                        f"{prompt_name}: baseline ({round_result.baseline_score:.0%}) "
                        f"лучше всех вариантов"
                    )

        # ── Сохранение результатов ────────────────────────────────────────────
        self._save_results(best_prompts, timestamp, query=query)
        self._generate_prompts_py(best_prompts, timestamp)

        return best_prompts

    def _tune_single_prompt(
        self,
        prompt_name: str,
        current_text: str,
        all_prompts: dict[str, str],
        query: str,
        round_num: int,
        feedback: str = "",
    ) -> TuningRound:
        """Подобрать лучший вариант для одного промпта."""

        print(f"\n{'─'*60}")
        print(f"  🔍 Тюнинг: {prompt_name}")
        print(f"{'─'*60}")

        round_result = TuningRound(
            round_num=round_num,
            prompt_name=prompt_name,
            baseline_score=0.0,
        )

        # ── 1. Оценка baseline ────────────────────────────────────────────────
        print(f"\n  📊 Оценка baseline...")
        baseline_eval = self.evaluator.evaluate_quick(
            prompt_name=prompt_name,
            prompt_text=current_text,
            all_prompts=all_prompts,
            query=query,
        )
        round_result.baseline_score = baseline_eval.overall
        print(f"     Baseline: {baseline_eval.overall:.0%} "
              f"({baseline_eval.scores})")

        # ── 2. Генерация вариантов ────────────────────────────────────────────
        print(f"\n  🔄 Генерация {self.n_variants} вариантов...")

        error_feedback = ""
        if baseline_eval.error:
            error_feedback = f"Ошибка baseline: {baseline_eval.error}\n"
        if feedback:
            error_feedback += feedback

        variants = self.generator.generate_variants(
            prompt_name=prompt_name,
            current_text=current_text,
            n_variants=self.n_variants,
            feedback=error_feedback,
        )

        if not variants:
            print("     ⚠️ Не удалось сгенерировать варианты")
            round_result.best_score = baseline_eval.overall
            round_result.best_text = current_text
            return round_result

        # ── 3. Оценка каждого варианта ────────────────────────────────────────
        best_score = baseline_eval.overall
        best_text = current_text

        for i, variant in enumerate(variants, 1):
            print(f"\n  🧪 Вариант {i}/{len(variants)}:")
            print(f"     {variant[:100]}...")

            eval_result = self.evaluator.evaluate_quick(
                prompt_name=prompt_name,
                prompt_text=variant,
                all_prompts=all_prompts,
                query=query,
            )

            candidate_info = {
                "variant_num": i,
                "text": variant,
                "scores": eval_result.scores,
                "overall": eval_result.overall,
                "error": eval_result.error,
                "elapsed": eval_result.elapsed,
            }
            round_result.candidates.append(candidate_info)

            status = "✅" if eval_result.overall > best_score else "➖"
            print(f"     {status} Score: {eval_result.overall:.0%} "
                  f"({eval_result.scores})"
                  f"{f' | ❌ {eval_result.error}' if eval_result.error else ''}")

            if eval_result.overall > best_score:
                best_score = eval_result.overall
                best_text = variant

        # ── 4. Результат ──────────────────────────────────────────────────────
        round_result.best_score = best_score
        round_result.best_text = best_text
        round_result.improved = best_score > round_result.baseline_score

        return round_result

    def _save_results(self, best_prompts: dict, timestamp: str, query: str = ""):
        """Сохранить результаты в JSON и оставить payload для MLflow/history."""
        results = {
            "timestamp": timestamp,
            "query": query,
            "n_variants": self.n_variants,
            "n_iterations": self.n_iterations,
            "best_prompts": best_prompts,
            "history": [
                {
                    "round": r.round_num,
                    "prompt": r.prompt_name,
                    "baseline": r.baseline_score,
                    "best": r.best_score,
                    "improved": r.improved,
                    "n_candidates": len(r.candidates),
                    "candidates": r.candidates,
                }
                for r in self.history
            ],
        }

        path = self.results_dir / f"tune_results_{timestamp}.json"
        path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        self.last_results = results
        self.last_results_path = path
        print(f"\n💾 Результаты: {path}")

    def _generate_prompts_py(self, best_prompts: dict, timestamp: str):
        """Сгенерировать обновлённый agents/prompts.py."""

        lines = [
            '"""',
            'agents/prompts.py',
            '=================',
            f'Автоматически оптимизированные промпты ({timestamp})',
            f'Сгенерировано prompt_tuner ({self.n_variants} вариантов, '
            f'{self.n_iterations} итераций)',
            '"""',
            '',
        ]

        # Порядок промптов
        order = [
            "PLANNER_PROMPT", "DEVELOPER_PROMPT", "EXECUTOR_PROMPT",
            "DEPLOY_PROMPT", "SUPERVISOR_PROMPT",
            "PLANNER_TOOL_SYSTEM", "DEVELOPER_TOOL_SYSTEM", "EXECUTOR_TOOL_SYSTEM",
        ]

        for name in order:
            if name not in best_prompts:
                continue
            text = best_prompts[name]
            # Экранируем тройные кавычки внутри текста
            escaped = text.replace('"""', '\\"\\"\\"')
            lines.append(f'{name} = """{escaped}"""')
            lines.append('')

        content = "\n".join(lines)
        path = self.results_dir / f"prompts_optimized_{timestamp}.py"
        path.write_text(content, encoding="utf-8")
        self.last_prompts_path = path
        print(f"💾 Промпты: {path}")

    def print_summary(self):
        """Вывести итоговую сводку по всем раундам."""
        print(f"\n{'='*70}")
        print("  ИТОГИ АВТОПОДБОРА ПРОМПТОВ")
        print(f"{'='*70}")

        for r in self.history:
            delta = r.best_score - r.baseline_score
            sign = "+" if delta > 0 else ""
            icon = "✅" if r.improved else "➖"
            print(f"  {icon} [{r.round_num}] {r.prompt_name:.<35} "
                  f"baseline={r.baseline_score:.0%}  best={r.best_score:.0%}  "
                  f"({sign}{delta:.0%})")

        improved = [r for r in self.history if r.improved]
        print(f"\n  Улучшено: {len(improved)}/{len(self.history)} промптов")
