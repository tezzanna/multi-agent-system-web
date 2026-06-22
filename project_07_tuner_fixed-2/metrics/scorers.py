"""
metrics/scorers.py
==================
Все 8 метрик оценки мультиагентной системы.

Каждый скорер:
- декорирован @scorer для интеграции с MLflow
- пишет свой балл в SCORES_CACHE для агрегации в llm_overall_assessment
- возвращает Feedback(value=0..1, rationale="текст")
"""

import json
import subprocess
import time as _time
import re as _re
import base64
import os

import mlflow
from mlflow.entities import Feedback
from mlflow.genai.scorers import scorer
from langchain_core.messages import HumanMessage

from config import judge_model, frontend_judge_model, model, OUTPUT_DIR, DOCKER_DIR, run_cmd

# ── Глобальные состояния ──────────────────────────────────────────────────────

SCORES_CACHE: dict = {}       # {metric_name: score} — заполняется скорерами, читается агрегатором
AGENT_TIMINGS: dict = {}      # {agent_name: elapsed_sec} — заполняется через timed_run()


def timed_run(agent_name: str, agent_fn, *args, **kwargs):
    """
    Обёртка для запуска агента с замером времени.
    Сохраняет elapsed в AGENT_TIMINGS.

    Пример:
        result = timed_run("planner", run_planner, task)
    """
    t0 = _time.time()
    result = agent_fn(*args, **kwargs)
    elapsed = _time.time() - t0
    AGENT_TIMINGS[agent_name] = round(elapsed, 2)
    print(f"   ⏱️  {agent_name}: {elapsed:.1f}с")
    return result


# ── 1. Expert Code Review ─────────────────────────────────────────────────────

@scorer
def expert_code_review(outputs) -> Feedback:
    """Читаемость, безопасность, производительность, best practices кода."""
    code = str(outputs)

    if not code or len(code) < 100:
        return Feedback(value=0.0, rationale="Code too short")

    try:
        prompt = f"""Ты опытный разработчик. Проанализируй этот веб-код:

{code[:2000]}

Оцени по шкале 0-10:
1. Читаемость кода
2. Безопасность
3. Производительность
4. Следование best practices

JSON: {{"readability": 8, "security": 7, "performance": 8, "best_practices": 7}}

ТОЛЬКО JSON!"""

        response = judge_model.invoke(prompt)
        response_text = response.content.strip()

        try:
            scores = json.loads(response_text)
            avg_score = (
                scores.get("readability", 0) +
                scores.get("security", 0) +
                scores.get("performance", 0) +
                scores.get("best_practices", 0)
            ) / 4 / 10

            SCORES_CACHE['expert_code_review'] = avg_score
            return Feedback(
                value=avg_score,
                rationale=f"Expert review: Read:{scores.get('readability')}/10, "
                         f"Sec:{scores.get('security')}/10, "
                         f"Perf:{scores.get('performance')}/10, "
                         f"BP:{scores.get('best_practices')}/10"
            )
        except json.JSONDecodeError:
            return Feedback(value=0.6, rationale=f"Model: {response_text[:100]}")

    except Exception as e:
        return Feedback(value=0.5, rationale=f"Error: {str(e)[:50]}")


# ── 2. Functionality Check ────────────────────────────────────────────────────

@scorer
def llm_functionality_check(inputs, outputs) -> Feedback:
    """
    Визуальная оценка фронтенда:
    1. Selenium открывает URL и делает скриншот
    2. Скриншот кодируется в base64
    3. LLM с vision смотрит на скриншот и оценивает UI/UX
    """
    # ── Шаг 1: определяем URL ─────────────────────────────────────────────────
    url = None

    # Пробуем взять URL из outputs
    if isinstance(outputs, dict):
        url = outputs.get("url")

    # Если не передан — определяем из docker-compose
    if not url:
        try:
            code, port_out, _ = run_cmd(
                "docker-compose port weather-app 80",
                cwd=DOCKER_DIR.resolve()
            )
            if ":" in port_out:
                port = port_out.split(":")[-1]
                url = f"http://localhost:{port}"
            else:
                url = "http://localhost:8080"
        except Exception:
            url = "http://localhost:8080"

    print(f"   🌐 [visual_check] URL: {url}")

    # ── Шаг 2: скриншот через selenium ────────────────────────────────────────
    screenshot_b64 = None
    screenshot_path = OUTPUT_DIR / "screenshot.png"

    try:
        from selenium import webdriver
        from selenium.webdriver.chrome.options import Options
        from selenium.webdriver.chrome.service import Service
        from selenium.webdriver.support.ui import WebDriverWait
        from selenium.webdriver.support import expected_conditions as EC
        from selenium.webdriver.common.by import By

        options = Options()
        options.add_argument("--headless")          # без GUI
        options.add_argument("--no-sandbox")
        options.add_argument("--disable-dev-shm-usage")
        options.add_argument("--window-size=1280,900")

        from webdriver_manager.chrome import ChromeDriverManager

        driver = webdriver.Chrome(
            service=Service(ChromeDriverManager().install()),
            options=options
        )

        try:
            driver.get(url)
            # Ждём максимум 10 сек пока страница загрузится
            _time.sleep(3)

            driver.save_screenshot(str(screenshot_path))
            print(f"   📸 Скриншот сохранён: {screenshot_path}")

            # Кодируем в base64 для передачи в LLM
            with open(screenshot_path, "rb") as f:
                screenshot_b64 = base64.b64encode(f.read()).decode("utf-8")

        finally:
            driver.quit()

    except ImportError:
        print("   ⚠️  selenium не установлен: pip install selenium")
        return Feedback(
            value=0.0,
            rationale="selenium не установлен. Запусти: pip install selenium"
        )
    except Exception as e:
        print(f"   ❌ Ошибка selenium: {e}")
        return Feedback(
            value=0.0,
            rationale=f"Не удалось сделать скриншот: {str(e)[:150]}"
        )

    if not screenshot_b64:
        return Feedback(value=0.0, rationale="Скриншот пустой")

    # ── Шаг 3: LLM оценивает скриншот ────────────────────────────────────────
    # Берём требование из inputs
    if isinstance(inputs, dict):
        requirement = inputs.get("query", str(inputs))
    else:
        requirement = str(inputs) if inputs else "веб-приложение"

    try:
        # Судья фронта берётся из config/settings.py: FRONTEND_JUDGE_MODEL_NAME.
        vision_judge = frontend_judge_model

        prompt_text = (
            f"Ты UX-эксперт. Оцени веб-приложение по скриншоту.\n\n"
            f"ТРЕБОВАНИЕ К ПРИЛОЖЕНИЮ: {requirement}\n\n"
            "Оцени по шкале 0-10 каждый критерий:\n"
            "- visual_design: внешний вид, цвета, шрифты, общая эстетика\n"
            "- layout: структура страницы, расположение элементов\n"
            "- content_visible: виден ли контент (данные, текст, блоки)\n"
            "- meets_requirements: соответствует ли требованию\n"
            "- overall_impression: общее впечатление\n\n"
            "Также напиши:\n"
            "- что хорошо\n"
            "- что надо улучшить\n\n"
            "ТОЛЬКО JSON:\n"
            '{"visual_design": 7, "layout": 8, "content_visible": 9, '
            '"meets_requirements": 8, "overall_impression": 7, '
            '"good": "...", "improve": "..."}'
        )

        message = HumanMessage(
            content=[
                {
                    "type": "text",
                    "text": prompt_text,
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{screenshot_b64}"
                    }
                }
            ]
        )

        response = vision_judge.invoke([message])
        response_text = response.content.strip()
        print(f"   📥 Ответ судьи: {response_text[:200]}")

        try:
            result = json.loads(response_text)

            avg = (
                result.get("visual_design", 5) +
                result.get("layout", 5) +
                result.get("content_visible", 5) +
                result.get("meets_requirements", 5) +
                result.get("overall_impression", 5)
            ) / 5 / 10

            rationale = (
                f"[Visual] "
                f"Design:{result.get('visual_design','?')}/10, "
                f"Layout:{result.get('layout','?')}/10, "
                f"Content:{result.get('content_visible','?')}/10, "
                f"Req:{result.get('meets_requirements','?')}/10, "
                f"Overall:{result.get('overall_impression','?')}/10 | "
                f"Good: {result.get('good','')[:100]} | "
                f"Improve: {result.get('improve','')[:100]}"
            )

            # Логируем скриншот в MLflow как артефакт
            try:
                mlflow.log_artifact(str(screenshot_path), artifact_path="screenshots")
            except Exception:
                pass

            SCORES_CACHE['llm_functionality_check'] = round(avg, 3)
            return Feedback(value=round(avg, 3), rationale=rationale)

        except json.JSONDecodeError:
            # Модель ответила текстом — берём как rationale
            return Feedback(value=0.5, rationale=f"[Visual] {response_text[:200]}")

    except Exception as e:
        print(f"   ❌ Ошибка vision judge: {e}")
        return Feedback(
            value=0.0,
            rationale=f"Vision judge error: {str(e)[:150]}"
        )


# ── 3. Architecture Assessment ────────────────────────────────────────────────

@scorer
def llm_architecture_assessment(outputs) -> Feedback:
    """Модульность, масштабируемость, поддерживаемость, DRY."""
    code = str(outputs)

    if not code or len(code) < 200:
        return Feedback(value=0.3, rationale="Code too short for architecture assessment")

    try:
        prompt = f"""Ты архитектор. Оцени архитектуру этого кода:

{code[:2000]}

Оцени (1-10):
- Модульность (разделение на части)
- Масштабируемость (легко ли добавлять новое)
- Поддерживаемость (легко ли менять/исправлять)
- Повторное использование (DRY принцип)

JSON формат:
{{"modularity": 7, "scalability": 6, "maintainability": 8, "reusability": 7}}

ТОЛЬКО JSON!"""

        response = model.invoke(prompt)
        response_text = response.content.strip()

        try:
            scores = json.loads(response_text)
            avg = (
                scores.get("modularity", 5) +
                scores.get("scalability", 5) +
                scores.get("maintainability", 5) +
                scores.get("reusability", 5)
            ) / 4 / 10

            SCORES_CACHE['llm_architecture_assessment'] = avg
            return Feedback(
                value=avg,
                rationale=f"Architecture: Modularity {scores.get('modularity')}/10, "
                         f"Scalability {scores.get('scalability')}/10, "
                         f"Maintainability {scores.get('maintainability')}/10, "
                         f"Reusability {scores.get('reusability')}/10"
            )
        except json.JSONDecodeError:
            return Feedback(value=0.5, rationale=response_text[:100])

    except Exception as e:
        return Feedback(value=0.5, rationale=f"Error: {str(e)[:50]}")


# ── 4. Overall Assessment (агрегатор) ─────────────────────────────────────────

@scorer
def llm_overall_assessment(inputs, outputs) -> Feedback:
    """Взвешенный агрегат всех метрик + финальный verdict LLM."""
    WEIGHTS = {
        "expert_code_review":          0.20,
        "llm_functionality_check":     0.20,
        "llm_architecture_assessment": 0.15,
        "docker_build_assessment":     0.15,
        "webpage_quality_assessment":  0.15,
        "agent_timing_metric":         0.08,
        "test_results_metric":         0.07,
    }

    scores_used = {}
    weighted_sum = 0.0
    total_weight = 0.0

    for metric, weight in WEIGHTS.items():
        if metric in SCORES_CACHE:
            scores_used[metric] = SCORES_CACHE[metric]
            weighted_sum += SCORES_CACHE[metric] * weight
            total_weight += weight

    # Fallback: кэш пуст — просим LLM дать оценку напрямую
    if not scores_used:
        code = str(outputs)[:2000] if outputs else "No code"
        requirement = str(inputs) if inputs else "No requirement"
        try:
            prompt = (
                "Ты senior разработчик. Оцени проект от 0 до 100.\n\n"
                f"ТРЕБОВАНИЕ:\n{requirement}\n\nКОД:\n{code}\n\n"
                'ТОЛЬКО JSON: {"overall_score": 75, "summary": "...", "main_issues": "..."}'
            )
            response = judge_model.invoke(prompt)
            result = json.loads(response.content.strip())
            score = result.get("overall_score", 50) / 100
            return Feedback(
                value=round(score, 3),
                rationale=(
                    f"[Fallback LLM] {result.get('summary', '')} | "
                    f"Issues: {result.get('main_issues', 'None')}"
                )
            )
        except Exception as e:
            return Feedback(value=0.5, rationale=f"Fallback error: {str(e)[:60]}")

    aggregate = weighted_sum / total_weight if total_weight > 0 else 0.0

    scores_str = "\n".join(f"  {k}: {v:.0%}" for k, v in scores_used.items())
    code_snippet = str(outputs)[:1000] if outputs else ""
    requirement = str(inputs)[:500] if inputs else "No requirement"

    try:
        prompt = (
            "Ты senior разработчик. Дай финальный вывод по проекту.\n\n"
            f"ТРЕБОВАНИЕ:\n{requirement}\n\n"
            f"БАЛЛЫ МЕТРИК:\n{scores_str}\n\n"
            f"ФРАГМЕНТ КОДА:\n{code_snippet}\n\n"
            "Учти все баллы выше и дай краткий синтез: что хорошо, что надо исправить в первую очередь.\n"
            'ТОЛЬКО JSON: {"summary": "...", "priority_fix": "...", "verdict": "production_ready|needs_work|critical_issues"}'
        )
        response = judge_model.invoke(prompt)
        result = json.loads(response.content.strip())
        rationale = (
            f"Aggregate {aggregate:.0%} (weighted) | "
            f"Verdict: {result.get('verdict', '?')} | "
            f"{result.get('summary', '')} | "
            f"Fix first: {result.get('priority_fix', 'None')}"
        )
    except Exception as e:
        rationale = f"Aggregate {aggregate:.0%} (weighted) | Comment error: {str(e)[:60]}"

    try:
        mlflow.log_metric("overall_weighted_score", aggregate)
    except Exception:
        pass

    return Feedback(value=round(aggregate, 3), rationale=rationale)


# ── 5. Docker Build Assessment ────────────────────────────────────────────────

@scorer
def docker_build_assessment(outputs) -> Feedback:
    """Качество Docker-файлов (LLM) + время сборки образа."""
    docker_files = {}
    build_time = None

    if isinstance(outputs, dict):
        docker_files = outputs.get("docker_files", {})
        build_time = outputs.get("build_time_seconds")

    if not docker_files and DOCKER_DIR.exists():
        for fp in DOCKER_DIR.iterdir():
            if fp.is_file():
                try:
                    docker_files[fp.name] = fp.read_text(encoding="utf-8")
                except Exception:
                    pass

    if not docker_files:
        return Feedback(value=0.0, rationale="Docker files not found")

    files_text = "\n\n".join(
        f"=== {name} ===\n{content}"
        for name, content in docker_files.items()
    )

    try:
        prompt = (
            "Ты DevOps-эксперт. Оцени эти Docker-файлы по шкале 0-10:\n\n"
            + files_text[:3000]
            + "\n\nКритерии:\n"
            "- correctness: корректность синтаксиса и конфигурации\n"
            "- security: безопасность (нет root, минимальный образ)\n"
            "- best_practices: best practices (layer caching, .dockerignore, restart)\n"
            "- completeness: наличие всех нужных файлов\n\n"
            'ТОЛЬКО JSON: {"correctness": 8, "security": 6, "best_practices": 7, "completeness": 9}'
        )
        response = judge_model.invoke(prompt)
        scores = json.loads(response.content.strip())
        quality = (
            scores.get("correctness", 5)
            + scores.get("security", 5)
            + scores.get("best_practices", 5)
            + scores.get("completeness", 5)
        ) / 4 / 10
    except Exception:
        quality = 0.5
        scores = {}

    if build_time is None:
        t0 = _time.time()
        code, _, err = run_cmd("docker-compose build --no-cache", cwd=DOCKER_DIR.resolve())
        build_time = _time.time() - t0
        build_ok = (code == 0)
    else:
        build_ok = True

    time_score = max(0.0, min(1.0, 1.0 - (build_time - 30) / 270))
    build_status = "✅ успешно" if build_ok else "❌ ошибка"
    final = quality * 0.7 + time_score * 0.3

    rationale = (
        f"Docker quality: Corr {scores.get('correctness','?')}/10, "
        f"Sec {scores.get('security','?')}/10, "
        f"BP {scores.get('best_practices','?')}/10, "
        f"Compl {scores.get('completeness','?')}/10 | "
        f"Build: {build_status} за {build_time:.1f}с"
    )
    SCORES_CACHE['docker_build_assessment'] = round(final, 3)
    return Feedback(value=round(final, 3), rationale=rationale)


# ── 6. Webpage Quality Assessment ────────────────────────────────────────────

@scorer
def webpage_quality_assessment(outputs) -> Feedback:
    """UI/UX, адаптивность, функционал страницы (Gemma-судья)."""
    web_files = {}
    if isinstance(outputs, dict):
        files = outputs.get("files", {})
        web_files = {k: v for k, v in files.items()
                     if k.endswith((".html", ".css", ".js"))}

    if not web_files and OUTPUT_DIR.exists():
        for fp in OUTPUT_DIR.iterdir():
            if fp.is_file() and fp.suffix in (".html", ".css", ".js"):
                try:
                    web_files[fp.name] = fp.read_text(encoding="utf-8")
                except Exception:
                    pass

    if not web_files:
        return Feedback(value=0.0, rationale="No web files found")

    files_text = "\n\n".join(
        f"=== {name} ===\n{content[:1500]}"
        for name, content in web_files.items()
    )

    try:
        prompt = (
            "Ты UX/frontend эксперт. Оцени веб-страницу по шкале 0-10:\n\n"
            + files_text[:4000]
            + "\n\nКритерии:\n"
            "- ui_design: визуальное оформление и структура\n"
            "- ux_usability: удобство использования\n"
            "- responsiveness: адаптивность (mobile-friendly)\n"
            "- functionality: правильность реализации функционала\n"
            "- code_quality: чистота и читаемость кода\n\n"
            'ТОЛЬКО JSON: {"ui_design": 7, "ux_usability": 8, "responsiveness": 6, "functionality": 8, "code_quality": 7}'
        )
        response = judge_model.invoke(prompt)
        scores = json.loads(response.content.strip())

        avg = (
            scores.get("ui_design", 5)
            + scores.get("ux_usability", 5)
            + scores.get("responsiveness", 5)
            + scores.get("functionality", 5)
            + scores.get("code_quality", 5)
        ) / 5 / 10

        rationale = (
            f"[Gemma judge] UI {scores.get('ui_design','?')}/10, "
            f"UX {scores.get('ux_usability','?')}/10, "
            f"Responsive {scores.get('responsiveness','?')}/10, "
            f"Func {scores.get('functionality','?')}/10, "
            f"Code {scores.get('code_quality','?')}/10"
        )
        SCORES_CACHE['webpage_quality_assessment'] = round(avg, 3)
        return Feedback(value=round(avg, 3), rationale=rationale)

    except Exception as e:
        return Feedback(value=0.5, rationale=f"Gemma judge error: {str(e)[:80]}")


# ── 7. Agent Timing Metric ────────────────────────────────────────────────────

@scorer
def agent_timing_metric(outputs) -> Feedback:
    """Время работы каждого агента, логируется в MLflow."""

    # Берём тайминги из outputs (переданы из main.py)
    timings = {}
    if isinstance(outputs, dict):
        timings = outputs.get("agent_timings", {})

    # Fallback — глобальный словарь (если запускается вручную)
    if not timings:
        timings = AGENT_TIMINGS

    if not timings:
        return Feedback(value=0.5, rationale="No agent timing data.")

    scores = []
    parts  = []
    for agent_name, elapsed in timings.items():
        s = max(0.0, min(1.0, 1.0 - (elapsed - 120) / 480))
        scores.append(s)
        parts.append(f"{agent_name}: {elapsed:.1f}с")
        try:
            mlflow.log_metric(f"agent_time_{agent_name}", elapsed)
        except Exception:
            pass

    avg_score  = sum(scores) / len(scores)
    total_time = sum(timings.values())
    rationale  = "Времена: " + ", ".join(parts) + f" | Итого: {total_time:.1f}с"

    SCORES_CACHE['agent_timing_metric'] = round(avg_score, 3)
    return Feedback(value=round(avg_score, 3), rationale=rationale)


# ── 8. Test Results Metric ────────────────────────────────────────────────────

@scorer
def test_results_metric(outputs) -> Feedback:
    """Пройдено/провалено тестов (pytest или smoke-тесты)."""
    test_files = []
    if OUTPUT_DIR.exists():
        test_files = (
            list(OUTPUT_DIR.glob("test_*.py")) +
            list(OUTPUT_DIR.glob("*_test.py"))
        )

    passed = failed = errors = 0

    if test_files:
        result = subprocess.run(
            ["python", "-m", "pytest", "--tb=no", "-q", str(OUTPUT_DIR)],
            capture_output=True, text=True
        )
        output = result.stdout + result.stderr
        m_passed = _re.search(r"(\d+) passed", output)
        m_failed = _re.search(r"(\d+) failed", output)
        m_error  = _re.search(r"(\d+) error",  output)
        passed = int(m_passed.group(1)) if m_passed else 0
        failed = int(m_failed.group(1)) if m_failed else 0
        errors = int(m_error.group(1))  if m_error  else 0
    else:
        checks = [
            ("index.html exists",     (OUTPUT_DIR / "index.html").exists()),
            ("Dockerfile exists",     (DOCKER_DIR / "Dockerfile").exists()),
            ("docker-compose exists", (DOCKER_DIR / "docker-compose.yml").exists()),
        ]
        code, out, _ = run_cmd("docker-compose ps", cwd=DOCKER_DIR.resolve())
        checks.append(("container running", "Up" in out))

        for name, ok in checks:
            if ok:
                passed += 1
            else:
                failed += 1

    total = passed + failed + errors
    if total == 0:
        return Feedback(value=0.0, rationale="No tests found or run")

    score = passed / total

    try:
        mlflow.log_metric("tests_passed", passed)
        mlflow.log_metric("tests_failed", failed)
        mlflow.log_metric("tests_errors", errors)
        mlflow.log_metric("tests_total",  total)
    except Exception:
        pass

    rationale = f"Тесты: ✅ {passed} пройдено / ❌ {failed} провалено / ⚠️ {errors} ошибок | Итого: {total}"
    SCORES_CACHE['test_results_metric'] = round(score, 3)
    return Feedback(value=round(score, 3), rationale=rationale)


# ── Список всех метрик для передачи в mlflow.genai.evaluate ──────────────────

LLM_JUDGES = [
    expert_code_review,            # читаемость, безопасность, производительность, best practices кода
    llm_functionality_check,       # соответствие требованиям, наличие багов, работоспособность
    llm_architecture_assessment,   # модульность, масштабируемость, поддерживаемость, DRY
    llm_overall_assessment,        # взвешенный агрегат всех метрик + финальный verdict LLM
    docker_build_assessment,       # качество Docker-файлов (LLM) + время сборки образа
    webpage_quality_assessment,    # UI/UX, адаптивность, функционал страницы (Gemma-судья)
    agent_timing_metric,           # время работы каждого агента, логируется в MLflow
    test_results_metric,           # пройдено/провалено тестов (pytest или smoke-тесты)
]