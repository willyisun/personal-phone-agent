"""配置加载模块：读取模型预设、外围框架开关、应用包名映射和本地密钥文件。"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_env_file(env_path: Path | None = None) -> Dict[str, str]:
    """从本地 keys.env 加载环境变量（不覆盖系统已存在的环境变量）。"""
    path = env_path or (REPO_ROOT / "keys.env")
    loaded: Dict[str, str] = {}
    if not path.exists():
        return loaded
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and v and k not in os.environ:
            os.environ[k] = v
            loaded[k] = "***"
    return loaded


def load_yaml(path: Path) -> Any:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_model_preset(name: str, models_path: Path | None = None) -> Dict[str, Any]:
    path = models_path or (REPO_ROOT / "config" / "models.yaml")
    data = load_yaml(path) or {}
    if name not in data:
        avail = ", ".join(sorted(data.keys()))
        raise KeyError(f"未找到模型预设 {name}，可用预设：{avail}")
    cfg = dict(data[name])
    cfg["preset_name"] = name
    return cfg


def load_harness_config(name_or_path: str) -> Dict[str, Any]:
    p = Path(name_or_path)
    if not p.exists():
        candidate = REPO_ROOT / "config" / f"harness_{name_or_path}.yaml"
        if candidate.exists():
            p = candidate
        else:
            candidate2 = REPO_ROOT / "config" / name_or_path
            if candidate2.exists():
                p = candidate2
            else:
                raise FileNotFoundError(f"未找到外围框架配置：{name_or_path}")
    return dict(load_yaml(p) or {})


def load_apps_map(apps_path: Path | None = None) -> Dict[str, str]:
    path = apps_path or (REPO_ROOT / "config" / "apps.yaml")
    if not path.exists():
        return {}
    return dict(load_yaml(path) or {})


def load_benchmark_tasks(tasks_path: Path | None = None) -> list[Dict[str, Any]]:
    path = tasks_path or (REPO_ROOT / "tasks" / "benchmark_10.yaml")
    return list(load_yaml(path) or [])
