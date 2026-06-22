"""
config/settings.py
==================
Единое место для всех настроек проекта:
- переменные окружения
- инициализация MLflow
- создание моделей
- настройка директорий
"""

import os
import re
import subprocess
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

from dotenv import load_dotenv
load_dotenv()

from langchain_openai import ChatOpenAI
import mlflow

# ── Единый список моделей проекта ────────────────────────────────────────────
# Все ноутбуки и скрипты должны брать названия моделей отсюда,
# чтобы не дублировать строки с model id в разных местах проекта.
BASE_LLM_MODEL_NAME = os.getenv("BASE_LLM_MODEL_NAME", "Qwen/Qwen3.5-27B")
FRONTEND_JUDGE_MODEL_NAME = os.getenv("FRONTEND_JUDGE_MODEL_NAME", "google/gemma-4-E4B-it")
PROMPT_TUNER_MODEL_NAME = os.getenv("PROMPT_TUNER_MODEL_NAME", "openai/gpt-oss-120b")

# Обратная совместимость со старыми названиями из ноутбуков.
BASE_LLM_MODEL = BASE_LLM_MODEL_NAME
FRONTEND_JUDGE_MODEL = FRONTEND_JUDGE_MODEL_NAME
PROMPT_TUNER_MODEL = PROMPT_TUNER_MODEL_NAME

MODEL_NAMES = {
    "base_llm": BASE_LLM_MODEL_NAME,
    "frontend_judge": FRONTEND_JUDGE_MODEL_NAME,
    "prompt_tuner": PROMPT_TUNER_MODEL_NAME,
}

MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT", "demo_07")
ACTIVE_PROMPTS_PATH = os.getenv("ACTIVE_PROMPTS_PATH", "agents/prompts_active.py")
PROMPT_TUNING_HISTORY_PATH = os.getenv("PROMPT_TUNING_HISTORY_PATH", "logs/prompt_tuning_history.json")
MAS_RUN_HISTORY_PATH = os.getenv("MAS_RUN_HISTORY_PATH", "logs/mas_run_history.json")
MAS_SUMMARY_PATH = os.getenv("MAS_SUMMARY_PATH", "logs/mas_summary.json")

# ── MLflow ────────────────────────────────────────────────────────────────────
os.environ["MLFLOW_TRACKING_USERNAME"] = os.getenv("MLFLOW_TRACKING_USERNAME", "")
os.environ["MLFLOW_TRACKING_PASSWORD"] = os.getenv("MLFLOW_TRACKING_PASSWORD", "")

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "https://mlflow.aicorex.tech"))
mlflow.set_registry_uri(os.getenv("MLFLOW_REGISTRY_URI", os.getenv("MLFLOW_TRACKING_URI", "https://mlflow.aicorex.tech")))
mlflow.set_workspace(os.getenv("MLFLOW_WORKSPACE", "multi-agent-web-development"))
mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
mlflow.langchain.autolog()

# ── Директории ────────────────────────────────────────────────────────────────
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "scripts/demo"))
DOCKER_DIR = OUTPUT_DIR / "docker"

def init_dirs():
    """Очистить и пересоздать рабочие директории."""
    if OUTPUT_DIR.exists():
        for f in OUTPUT_DIR.iterdir():
            if f.is_file():
                f.unlink()
        print(f"🗑️  Папка очищена: {OUTPUT_DIR}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if DOCKER_DIR.exists():
        for f in DOCKER_DIR.iterdir():
            if f.is_file():
                f.unlink()
        print(f"🗑️  Папка очищена: {DOCKER_DIR}")
    DOCKER_DIR.mkdir(parents=True, exist_ok=True)

# ── Основная модель (генерация кода) ──────────────────────────────────────────
model = ChatOpenAI(
    base_url=os.getenv("OPENAI_API_HOST"),
    api_key=os.getenv("OPENAI_API_KEY"),
    model=BASE_LLM_MODEL_NAME,
    timeout=300,
    temperature=0.7,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)

# ── Судья-модель (оценка метрик) ──────────────────────────────────────────────
judge_model = ChatOpenAI(
    base_url=os.getenv("OPENAI_API_HOST"),
    api_key=os.getenv("OPENAI_API_KEY"),
    model=FRONTEND_JUDGE_MODEL_NAME,
    temperature=0.7,
)

# ── Модель для генерации и оценки вариантов prompt tuning ────────────────────
prompt_tuner_model = ChatOpenAI(
    base_url=os.getenv("OPENAI_API_HOST"),
    api_key=os.getenv("OPENAI_API_KEY"),
    model=PROMPT_TUNER_MODEL_NAME,
    timeout=300,
    temperature=0.3,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)

# Явный alias для метрик фронтенда. Старый judge_model оставлен для совместимости.
frontend_judge_model = judge_model

# ── Утилиты ───────────────────────────────────────────────────────────────────
def save_file(filename: str, content: str) -> str:
    """Сохранить файл в OUTPUT_DIR, очистив markdown-обёртки."""
    content = re.sub(r'^```[\w]*\n?', '', content.strip())
    content = re.sub(r'\n?```$', '', content.strip())
    filepath = OUTPUT_DIR / filename
    filepath.write_text(content, encoding="utf-8")
    print(f"   💾 Сохранено: {filepath}")
    return str(filepath)

def save_file_docker(filename: str, content: str) -> str:
    """Сохранить файл в DOCKER_DIR, очистив markdown-обёртки."""
    content = re.sub(r'^```[\w]*\n?', '', content.strip())
    content = re.sub(r'\n?```$', '', content.strip())
    filepath = DOCKER_DIR / filename
    filepath.write_text(content, encoding="utf-8")
    print(f"   💾 Сохранено: {filepath}")
    return str(filepath)

def run_cmd(cmd: str, cwd: Path = None) -> tuple[int, str, str]:
    """Выполнить shell-команду, вернуть (returncode, stdout, stderr)."""
    result = subprocess.run(
        cmd, shell=True, cwd=cwd,
        capture_output=True, text=True
    )
    return result.returncode, result.stdout.strip(), result.stderr.strip()

def invoke_with_retry(messages, retries: int = 5, delay: int = 10) -> str:
    """Вызвать основную модель с повторными попытками."""
    for attempt in range(1, retries + 1):
        try:
            result = model.invoke(messages)
            return result.content
        except Exception as e:
            err_str = str(e)
            retry_errors = [
                "Connection error",
                "RemoteProtocolError",
                "Server disconnected",
                "APIConnectionError",
                "504",           
                "Timeout",       
                "timeout",       
            ]
            if attempt < retries and any(x in err_str for x in retry_errors):
                print(f"   ⚠️  Ошибка API (попытка {attempt}/{retries}), жду {delay}с... [{err_str[:60]}]")
                time.sleep(delay)
            else:
                raise
    raise RuntimeError("Превышено число попыток подключения к API")