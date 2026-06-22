"""
utils/prompt_storage.py
=======================
Хранение active prompt, истории prompt tuning и истории запусков MAS.

Файл не запускает модели. Он только аккуратно дописывает JSON-историю
и сохраняет лучший набор промптов в agents/prompts_active.py.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from config.settings import (
    ACTIVE_PROMPTS_PATH,
    PROMPT_TUNING_HISTORY_PATH,
    MAS_RUN_HISTORY_PATH,
)


PROMPT_ORDER = [
    "PLANNER_PROMPT",
    "DEVELOPER_PROMPT",
    "EXECUTOR_PROMPT",
    "DEPLOY_PROMPT",
    "SUPERVISOR_PROMPT",
    "PLANNER_TOOL_SYSTEM",
    "DEVELOPER_TOOL_SYSTEM",
    "EXECUTOR_TOOL_SYSTEM",
]


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _read_json_list(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else [data]
    except Exception:
        return []


def append_json_record(path: str | Path, record: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    history = _read_json_list(path)
    history.append(record)
    path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")


def append_prompt_tuning_history(record: dict[str, Any]) -> None:
    record = {"logged_at": _now(), **record}
    append_json_record(PROMPT_TUNING_HISTORY_PATH, record)


def append_mas_run_history(record: dict[str, Any]) -> None:
    record = {"logged_at": _now(), **record}
    append_json_record(MAS_RUN_HISTORY_PATH, record)


def save_active_prompts(best_prompts: dict[str, str], metadata: dict[str, Any] | None = None) -> str:
    """Сохранить лучший набор промптов как active prompt."""
    metadata = metadata or {}
    path = Path(ACTIVE_PROMPTS_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        '"""',
        'agents/prompts_active.py',
        '========================',
        'Автоматически сохранённый active prompt после успешного prompt tuning.',
        f'Сохранено: {_now()}',
        '"""',
        '',
        f'ACTIVE_PROMPT_METADATA = {json.dumps(metadata, ensure_ascii=False, indent=2)}',
        '',
    ]

    for name in PROMPT_ORDER:
        if name not in best_prompts:
            continue
        escaped = best_prompts[name].replace('"""', '\\\"\\\"\\\"')
        lines.append(f'{name} = """{escaped}"""')
        lines.append('')

    path.write_text("\n".join(lines), encoding="utf-8")
    return str(path)
