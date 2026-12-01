"""双域长期记忆与上下文压缩模块。

设计说明：
1. 用户域记忆（user_profile.yaml / user_profile.local.yaml）：存用户事实、偏好与底线，支持工具写入更新。
2. 智能体域记忆（agent_experience.md）：存历史踩坑沉淀的经验，仅在开启 use_agent_experience 时注入。
3. 本地个人备忘（memory/local_notes.json）：供本地确定性工具直接读写，验证“接口优先、看屏兜底”。
4. 上下文压缩（compact_history）：当步骤数超出窗口时，把较早步骤压成紧凑摘要，保留关键事实不丢信息。
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import yaml

from .config import REPO_ROOT


class MemoryStore:
    def __init__(self, memory_dir: Path | None = None):
        self.memory_dir = Path(memory_dir) if memory_dir else (REPO_ROOT / "memory")
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self.default_profile_path = self.memory_dir / "user_profile.yaml"
        self.local_profile_path = self.memory_dir / "user_profile.local.yaml"
        self.experience_path = self.memory_dir / "agent_experience.md"
        self.notes_path = self.memory_dir / "local_notes.json"

    def load_user_profile(self) -> Dict[str, Any]:
        profile: Dict[str, Any] = {}
        if self.default_profile_path.exists():
            profile.update(yaml.safe_load(self.default_profile_path.read_text(encoding="utf-8")) or {})
        if self.local_profile_path.exists():
            profile.update(yaml.safe_load(self.local_profile_path.read_text(encoding="utf-8")) or {})
        return profile

    def update_user_profile(self, key: str, value: Any) -> Dict[str, Any]:
        """写入用户域长期记忆（优先写入本地忽略文件 user_profile.local.yaml，避免提交隐私）。"""
        current: Dict[str, Any] = {}
        if self.local_profile_path.exists():
            current = yaml.safe_load(self.local_profile_path.read_text(encoding="utf-8")) or {}
        current[key] = value
        self.local_profile_path.write_text(
            yaml.safe_dump(current, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        return self.load_user_profile()

    def load_agent_experience(self) -> str:
        if not self.experience_path.exists():
            return ""
        return self.experience_path.read_text(encoding="utf-8").strip()

    def append_agent_experience(self, lesson: str) -> None:
        existing = self.load_agent_experience()
        line = f"- [{datetime.now().strftime('%Y-%m-%d')}] {lesson.strip()}"
        content = (existing + "\n" + line).strip() + "\n"
        self.experience_path.write_text(content, encoding="utf-8")

    def list_notes(self) -> List[Dict[str, str]]:
        if not self.notes_path.exists():
            return []
        try:
            data = json.loads(self.notes_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except json.JSONDecodeError:
            return []

    def add_note(self, content: str, tag: str = "通用") -> Dict[str, str]:
        notes = self.list_notes()
        item = {
            "id": f"N{len(notes) + 1:03d}",
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "tag": tag,
            "content": content.strip(),
        }
        notes.append(item)
        self.notes_path.write_text(
            json.dumps(notes, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return item

    def format_user_profile_prompt(self) -> str:
        prof = self.load_user_profile()
        if not prof:
            return "（暂无用户档案）"
        lines = []
        for k, v in prof.items():
            if isinstance(v, list):
                lines.append(f"- {k}：" + "；".join(str(x) for x in v))
            else:
                lines.append(f"- {k}：{v}")
        return "\n".join(lines)


def compact_history(
    history: List[Dict[str, Any]],
    window_steps: int = 5,
    enabled: bool = True,
    show_screen_change: bool = True,
) -> str:
    """将多步执行历史格式化为上下文文本，超长时自动将早期步骤压缩为摘要。"""
    if not history:
        return "（尚无历史步骤）"

    def _fmt(entry: Dict[str, Any]) -> str:
        step = entry["step"]
        tool = entry["tool"]
        args = json.dumps(entry.get("args", {}), ensure_ascii=False)
        res = str(entry.get("result", ""))[:160]
        change_note = ""
        if show_screen_change and entry.get("screen_changed") is not None:
            change_note = "｜界面已变" if entry["screen_changed"] else "｜界面未变（注意避免原地重复点击）"
        return f"第{step}步：调用 {tool}({args}) -> {res}{change_note}"

    if not enabled or len(history) <= window_steps:
        return "\n".join(_fmt(x) for x in history)

    older = history[:-window_steps]
    recent = history[-window_steps:]
    tools_used = [f"第{x['step']}步:{x['tool']}" for x in older]
    key_obs = [
        f"第{x['step']}步({str(x.get('result', ''))[:45]})"
        for x in older
        if x.get("result")
    ]
    summary = (
        f"[已压缩前 {len(older)} 步历史] 轨迹概览：{' -> '.join(tools_used)}；"
        f"关键返回：{'；'.join(key_obs[-3:])}"
    )
    return summary + "\n" + "\n".join(_fmt(x) for x in recent)
