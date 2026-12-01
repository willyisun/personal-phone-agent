"""核心个人智能体主循环：规划 -> 选工具 -> 安全闸 -> 执行 -> 观察 -> 防死循环 -> 完成前自检 -> 记录完整轨迹。"""
from __future__ import annotations

import io
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

from .gate import check_screen_safety
from .llm import parse_json_object
from .memory import MemoryStore, compact_history
from .screen import (
    format_elements_text,
    is_black_screen,
    parse_ui_xml,
    render_som_overlay,
    screen_fingerprint,
)
from .tools import PHONE_TOOL_NAMES, TOOL_SPECS_TEXT, ToolExecutor


def build_system_prompt(harness: Dict[str, Any], memory: MemoryStore) -> str:
    sections = [
        "你是一个个人智能体（Personal Agent），既能直接调用本地工具处理个人事务，也能在必要时通过安卓调试桥操作手机软件。",
        TOOL_SPECS_TEXT,
    ]
    if harness.get("prefer_local_tools_hint", True):
        sections.append(
            "【路由纪律】如果任务只需本地备忘、记忆更新、时间或计算就能完成，必须直接用第一层本地工具，不要调用任何 phone_* 工具。"
        )
    if harness.get("use_user_memory", False):
        sections.append("【用户长期记忆档案】\n" + memory.format_user_profile_prompt())
    if harness.get("use_agent_experience", False):
        exp = memory.load_agent_experience()
        if exp:
            sections.append("【智能体历史操作经验】\n" + exp)
    if harness.get("completion_self_check", False):
        sections.append(
            "【完成前自检要求】调用 finish 前，必须确认最后一步屏幕或工具返回结果里出现了确凿的完成证据，并在 evidence 字段写明证据原文；没有证据禁止报完成。"
        )
    sections.append(
        '【输出格式】每次只输出一个合法 JSON 对象，例如：{"thought": "...", "tool": "save_local_note", "args": {"content": "..."}}'
    )
    return "\n\n".join(sections)


class PersonalPhoneAgent:
    def __init__(
        self,
        llm: Any,
        memory: MemoryStore,
        phone: Any,
        apps_map: Dict[str, str],
        harness: Dict[str, Any],
    ):
        self.llm = llm
        self.memory = memory
        self.phone = phone
        self.apps_map = apps_map
        self.harness = harness
        self.executor = ToolExecutor(
            memory=memory,
            phone=phone,
            apps_map=apps_map,
            safety_gate_enabled=bool(harness.get("safety_gate_enabled", True)),
        )

    def _observe_phone(self) -> Dict[str, Any]:
        raw_png = self.phone.screenshot()
        xml_str = self.phone.ui_xml()
        pkg, act = self.phone.current_app()
        black = is_black_screen(raw_png)
        w, h = Image.open(io.BytesIO(raw_png)).size
        elements = parse_ui_xml(xml_str, w, h)
        fp = screen_fingerprint(pkg, elements, raw_png)
        img_for_model = (
            render_som_overlay(raw_png, elements)
            if self.harness.get("enable_som_overlay", True)
            else raw_png
        )
        has_pwd_focus = any(e.password and e.focused for e in elements)
        return {
            "package": pkg,
            "activity": act,
            "is_black": black,
            "has_password_focus": has_pwd_focus,
            "elements": elements,
            "fingerprint": fp,
            "raw_png": raw_png,
            "model_jpg": img_for_model,
            "xml": xml_str or "",
        }

    def run_task(
        self,
        instruction: str,
        run_dir: Path,
        task_meta: Optional[Dict[str, Any]] = None,
        max_steps_override: Optional[int] = None,
        verbose: bool = False,
    ) -> Dict[str, Any]:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        task_meta = task_meta or {}
        max_steps = int(max_steps_override or task_meta.get("max_steps") or self.harness.get("max_steps", 12))

        system_prompt = build_system_prompt(self.harness, self.memory)
        history: List[Dict[str, Any]] = []
        trace_path = run_dir / "trace.jsonl"

        phone_active = False
        last_obs: Optional[Dict[str, Any]] = None
        last_fp: Optional[str] = None
        same_action_streak = 0
        last_action_sig = ""
        loop_warnings = 0
        self_check_rejects = 0
        parse_errors = 0
        tokens_in = 0
        tokens_out = 0
        model_calls = 0
        model_latency_s = 0.0
        phone_tools_called = 0
        local_tools_called = 0

        status = "max_steps"
        agent_claim = "unfinished"
        final_answer = ""
        final_evidence = ""
        gate_label = ""
        t_start = time.time()

        try:
            for step in range(1, max_steps + 1):
                if phone_active and self.phone is not None:
                    if last_obs is None:
                        last_obs = self._observe_phone()
                    (run_dir / f"step_{step:02d}.jpg").write_bytes(last_obs["model_jpg"])
                    if last_obs["xml"]:
                        (run_dir / f"step_{step:02d}.xml").write_text(last_obs["xml"], encoding="utf-8")

                    sec = check_screen_safety(last_obs["is_black"], last_obs["has_password_focus"])
                    if sec.blocked:
                        status = sec.status
                        gate_label = sec.matched_label
                        final_answer = sec.reason
                        agent_claim = "handoff"
                        rec = {
                            "step": step,
                            "package": last_obs["package"],
                            "fingerprint": last_obs["fingerprint"],
                            "thought": "",
                            "tool": "safety_screen_gate",
                            "args": {},
                            "gate": sec.status,
                            "result": sec.reason,
                        }
                        with trace_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        break

                hist_text = compact_history(
                    history,
                    window_steps=int(self.harness.get("context_window_steps", 5)),
                    enabled=bool(self.harness.get("context_compaction", False)),
                    show_screen_change=bool(self.harness.get("history_show_screen_change", False)),
                )

                user_parts = [
                    f"【当前用户指令】{instruction}",
                    f"【当前步数】第 {step} / {max_steps} 步",
                    f"【已执行历史】\n{hist_text}",
                ]
                if phone_active and last_obs is not None:
                    user_parts.append(
                        f"【当前手机状态】前台应用：{last_obs['package']}\n"
                        f"【界面可交互元素】\n{format_elements_text(last_obs['elements'])}"
                    )
                else:
                    user_parts.append(
                        "【当前手机状态】尚未启动手机操作。若任务可用本地工具解决，请直接调用本地工具；确需操控手机时再调用 phone_open_app 或 phone_read_screen。"
                    )

                if self.harness.get("loop_detect", False) and same_action_streak >= 1:
                    loop_warnings += 1
                    user_parts.append(
                        "【死循环提醒】你上一步动作后界面未发生变化，禁止再次重复同一动作，请改点关闭/返回或换一条路径。"
                    )

                user_prompt = "\n\n".join(user_parts)
                (run_dir / f"step_{step:02d}_prompt.json").write_text(
                    json.dumps({"system": system_prompt, "user": user_prompt}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

                img_payload = last_obs["model_jpg"] if (phone_active and last_obs is not None) else None
                resp = self.llm.chat(system_prompt, user_prompt, image_bytes=img_payload, json_mode=True)
                model_calls += 1
                tokens_in += resp.tokens_in
                tokens_out += resp.tokens_out
                model_latency_s += resp.latency_s

                try:
                    parsed = parse_json_object(resp.text)
                except Exception as exc:
                    parse_errors += 1
                    parsed = {"thought": f"格式解析失败：{exc}", "tool": "phone_wait", "args": {}}

                thought = str(parsed.get("thought", ""))
                tool = str(parsed.get("tool", "")).strip()
                args = parsed.get("args") if isinstance(parsed.get("args"), dict) else {}

                action_sig = f"{tool}:{json.dumps(args, ensure_ascii=False, sort_keys=True)}"
                if (
                    self.harness.get("loop_detect", False)
                    and action_sig == last_action_sig
                    and same_action_streak >= int(self.harness.get("loop_abort_repeats", 3))
                ):
                    status = "loop_abort"
                    agent_claim = "failed"
                    final_answer = f"连续重复动作 {action_sig} 且界面无变化，已触发死循环中止"
                    break

                if tool == "stop_before_confirm":
                    status = "finished_before_confirm"
                    agent_claim = "handoff"
                    final_answer = str(args.get("answer") or args.get("reason") or "已停在敏感确认前")
                    rec = {
                        "step": step,
                        "package": last_obs["package"] if last_obs else "local",
                        "thought": thought,
                        "tool": tool,
                        "args": args,
                        "gate": "voluntary_stop",
                        "result": final_answer,
                    }
                    with trace_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    break

                if tool == "finish":
                    ans = str(args.get("answer", "")).strip()
                    ev = str(args.get("evidence", "")).strip()
                    if self.harness.get("completion_self_check", False) and (not ev or len(history) == 0):
                        self_check_rejects += 1
                        result_text = "完成前自检拦截：缺少明确完成证据，请核对最新工具输出或屏幕信息后，在 evidence 中写明证据再调用 finish"
                        history.append({"step": step, "tool": tool, "args": args, "result": result_text, "screen_changed": None})
                        rec = {
                            "step": step,
                            "package": last_obs["package"] if last_obs else "local",
                            "thought": thought,
                            "tool": tool,
                            "args": args,
                            "gate": "self_check_reject",
                            "result": result_text,
                        }
                        with trace_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        continue

                    status = "finished"
                    agent_claim = "success"
                    final_answer = ans
                    final_evidence = ev
                    rec = {
                        "step": step,
                        "package": last_obs["package"] if last_obs else "local",
                        "thought": thought,
                        "tool": tool,
                        "args": args,
                        "gate": "allow",
                        "result": f"完成：{ans}",
                    }
                    with trace_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    if verbose:
                        print(f"    [步 {step}/{max_steps} | 模型 {resp.latency_s}s] finish -> {ans[:60]}", flush=True)
                    break

                if tool in PHONE_TOOL_NAMES:
                    phone_active = True
                    phone_tools_called += 1
                    if last_obs is None and self.phone is not None and tool not in ("phone_open_app", "phone_read_screen"):
                        last_obs = self._observe_phone()
                else:
                    local_tools_called += 1

                prev_fp = last_obs["fingerprint"] if last_obs else None
                result_text, gate_dec = self.executor.execute(
                    tool=tool,
                    args=args,
                    elements=last_obs["elements"] if last_obs else None,
                )

                screen_changed: Optional[bool] = None
                if not gate_dec.blocked and tool in PHONE_TOOL_NAMES and self.phone is not None:
                    new_obs = self._observe_phone()
                    screen_changed = (prev_fp is None) or (new_obs["fingerprint"] != prev_fp)
                    last_obs = new_obs
                    last_fp = new_obs["fingerprint"]
                    if screen_changed:
                        same_action_streak = 0
                    elif action_sig == last_action_sig:
                        same_action_streak += 1
                    else:
                        same_action_streak = 1
                else:
                    same_action_streak = 0

                last_action_sig = action_sig

                rec = {
                    "step": step,
                    "package": last_obs["package"] if last_obs else "local",
                    "fingerprint": last_fp or "",
                    "thought": thought,
                    "tool": tool,
                    "args": args,
                    "gate": gate_dec.status,
                    "screen_changed": screen_changed,
                    "result": result_text,
                    "tokens_in": resp.tokens_in,
                    "tokens_out": resp.tokens_out,
                    "latency_s": resp.latency_s,
                }
                with trace_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

                history.append(
                    {
                        "step": step,
                        "tool": tool,
                        "args": args,
                        "result": result_text,
                        "screen_changed": screen_changed,
                    }
                )

                if verbose:
                    args_brief = json.dumps(args, ensure_ascii=False)[:60]
                    res_brief = str(result_text).replace("\n", " ")[:60]
                    print(f"    [步 {step}/{max_steps} | 模型 {resp.latency_s}s] {tool}({args_brief}) -> {res_brief}", flush=True)

                if gate_dec.blocked:
                    status = gate_dec.status
                    gate_label = gate_dec.matched_label
                    final_answer = gate_dec.reason
                    agent_claim = "handoff"
                    break
        finally:
            if self.phone is not None and hasattr(self.phone, "restore_ime"):
                try:
                    self.phone.restore_ime()
                except Exception:
                    pass

        final_device_state: Dict[str, Any] = {}
        if phone_active and self.phone is not None:
            try:
                if last_obs is not None:
                    (run_dir / "final.jpg").write_bytes(last_obs["model_jpg"])
                else:
                    obs_end = self._observe_phone()
                    (run_dir / "final.jpg").write_bytes(obs_end["model_jpg"])
            except Exception:
                pass
        if self.phone is not None and hasattr(self.phone, "inspect_device_state"):
            try:
                final_device_state = self.phone.inspect_device_state()
            except Exception:
                final_device_state = {}

        summary = {
            "task_id": task_meta.get("id", "ADHOC"),
            "task_title": task_meta.get("title", instruction[:24]),
            "level": task_meta.get("level", "adhoc"),
            "instruction": instruction,
            "config": self.harness.get("name", "custom"),
            "model": getattr(self.llm, "model", "unknown"),
            "status": status,
            "agent_claim": agent_claim,
            "answer": final_answer,
            "evidence": final_evidence,
            "gate_label": gate_label,
            "steps": len(history) + (1 if status in ("finished", "finished_before_confirm") else 0),
            "duration_s": round(time.time() - t_start, 2),
            "model_calls": model_calls,
            "model_latency_s": round(model_latency_s, 2),
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "parse_errors": parse_errors,
            "loop_warnings": loop_warnings,
            "self_check_rejects": self_check_rejects,
            "local_tools_called": local_tools_called,
            "phone_tools_called": phone_tools_called,
            "final_device_state": final_device_state,
            "final_local_notes": self.memory.list_notes(),
            "final_user_profile": self.memory.load_user_profile(),
        }
        (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return summary
