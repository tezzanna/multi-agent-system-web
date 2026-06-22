"""
tools/deploy_tools.py
=====================
Инструменты для агента деплоя.
Каждый эксперимент управляет СВОИМ контейнером через RUN_NUM и PORT.
"""

import os
from langchain.tools import tool
from config import run_cmd, DOCKER_DIR, OUTPUT_DIR


def _get_service_name() -> str:
    """Имя сервиса в docker-compose для текущего эксперимента."""
    run_num = os.getenv("RUN_NUM", "01")
    return f"weather-app-{run_num}"


def _get_container_name() -> str:
    """Имя контейнера для текущего эксперимента."""
    run_num = os.getenv("RUN_NUM", "01")
    return f"weather-app-{run_num}"


@tool
def stop_and_remove_containers(placeholder: str = "") -> str:
    """Остановить и удалить контейнер ТОЛЬКО этого эксперимента."""
    container = _get_container_name()
    run_num   = os.getenv("RUN_NUM", "01")
    print(f"\n🛑 [Deploy] Останавливаю контейнер {container}...")

    abs_docker_dir = DOCKER_DIR.resolve()

    # Останавливаем через docker-compose (только свой сервис)
    code, out, err = run_cmd("docker-compose down --remove-orphans", cwd=abs_docker_dir)
    if code == 0:
        print(f"   ✅ Контейнер {container} остановлен")
    else:
        # Пробуем принудительно через docker stop
        run_cmd(f"docker stop {container}")
        run_cmd(f"docker rm {container}")
        print(f"   ✅ Контейнер {container} удалён принудительно")

    return f"Контейнер {container} остановлен"


@tool
def build_and_run_docker(placeholder: str = "") -> str:
    """Собрать образ и запустить контейнер этого эксперимента."""
    container  = _get_container_name()
    service    = _get_service_name()
    port       = os.getenv("PORT", "8080")
    run_num    = os.getenv("RUN_NUM", "01")

    print(f"\n🐳 [Deploy] Собираю контейнер {container} на порту {port}...")

    abs_docker_dir = DOCKER_DIR.resolve()
    abs_output_dir = OUTPUT_DIR.resolve()
    compose_file   = abs_docker_dir / "docker-compose.yml"
    dockerfile     = abs_docker_dir / "Dockerfile"

    if not compose_file.exists():
        return f"❌ Ошибка: docker-compose.yml не найден в {abs_docker_dir}"
    if not dockerfile.exists():
        return f"❌ Ошибка: Dockerfile не найден в {abs_docker_dir}"

    print(f"   📂 DOCKER_DIR : {abs_docker_dir}")
    print(f"   📂 OUTPUT_DIR : {abs_output_dir}")
    print(f"   🔖 Контейнер  : {container}")
    print(f"   🌐 Порт       : {port}")

    # Сборка образа
    print(f"\n   🔨 Сборка образа...")
    code, out, err = run_cmd("docker-compose build --no-cache", cwd=abs_docker_dir)
    print(f"   stdout: {out[:200]}")
    if code != 0:
        print(f"   stderr: {err[:300]}")
        return f"❌ Ошибка сборки:\n{err[:300]}"
    print(f"   ✅ Образ собран")

    # Запуск контейнера
    print(f"\n   🚀 Запуск контейнера...")
    code, out, err = run_cmd("docker-compose up -d", cwd=abs_docker_dir)
    if code != 0:
        print(f"   stderr: {err[:300]}")
        return f"❌ Ошибка запуска:\n{err[:300]}"
    print(f"   ✅ Контейнер {container} запущен")

    url = f"http://localhost:{port}"
    print(f"   🌐 URL: {url}")
    return f"✅ Контейнер {container} запущен. URL: {url}"


@tool
def check_container_status(placeholder: str = "") -> str:
    """Проверить статус контейнера этого эксперимента."""
    code, out, err = run_cmd("docker-compose ps", cwd=DOCKER_DIR.resolve())
    if code != 0:
        return f"Ошибка: {err}"
    return out if out else "Контейнер не запущен"
