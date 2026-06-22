"""
tools/executor_tools.py
=======================
Инструменты для DevOps-агента.
docker-compose.yml генерируется с динамическим именем контейнера и портом
через переменные окружения RUN_NUM и PORT.
"""

import os
import re
from langchain.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage
from config import invoke_with_retry, save_file_docker
from agents.prompts import EXECUTOR_TOOL_SYSTEM


@tool
def write_docker_file(filename: str, description: str) -> str:
    """
    Написать содержимое одного Docker-файла.
    Аргументы: filename — имя файла, description — подробное ТЗ.
    """
    run_num = os.getenv("RUN_NUM", "01")
    port    = os.getenv("PORT", "8080")

    # Жёстко заданные шаблоны — LLM не трогает эти файлы
    HARDCODED = {
        "Dockerfile": (
            "FROM nginx:1.27-alpine\n"
            "COPY . /usr/share/nginx/html\n"
            "EXPOSE 80\n"
        ),
        "docker-compose.yml": (
            # Каждый эксперимент получает уникальное имя контейнера и свой порт.
            # RUN_NUM и PORT подставляются из переменных окружения каждого процесса.
            f'version: "3.9"\n\n'
            f"services:\n"
            f"  weather-app-{run_num}:\n"
            f"    container_name: weather-app-{run_num}\n"
            f"    build:\n"
            f"      context: ..\n"
            f"      dockerfile: docker/Dockerfile\n"
            f"    ports:\n"
            f'      - "{port}:80"\n'
            f"    restart: always\n"
        ),
    }

    if filename in HARDCODED:
        content = HARDCODED[filename]
        print(f"   ✍️  {filename}: шаблон для эксп. {run_num}, порт {port} ({len(content)} символов)")
        return content

    # Остальные файлы генерирует LLM
    messages = [
        SystemMessage(content=EXECUTOR_TOOL_SYSTEM),
        HumanMessage(content=f"Файл: {filename}\nОписание: {description}")
    ]
    content = invoke_with_retry(messages)
    content = re.sub(r'^```[\w]*\n?', '', content.strip())
    content = re.sub(r'\n?```$', '', content.strip())
    print(f"   ✍️  {filename}: написан ({len(content)} символов)")
    return content


@tool
def save_docker_file(filename: str, content: str) -> str:
    """Сохранить Docker-файл на диск в папку docker."""
    saved = save_file_docker(filename, content)
    return f"Файл {filename} сохранён: {saved}"
