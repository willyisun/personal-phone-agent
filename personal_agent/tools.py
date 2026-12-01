"""两层工具路由模块：第一层本地确定性个人工具（优先），第二层 ADB 手机界面技能（兜底）。"""
from __future__ import annotations

import ast
import operator
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

from .gate import GateDecision, check_action_safety
from .memory import MemoryStore
from .screen import UIElement

LOCAL_TOOL_NAMES = {
    "get_current_time",
    "read_user_profile",
    "update_user_memory",
    "save_local_note",
    "list_local_notes",
    "calculate",
}

PHONE_TOOL_NAMES = {
    "phone_read_screen",
    "phone_open_app",
    "phone_tap",
    "phone_type_text",
    "phone_swipe",
    "phone_back",
    "phone_home",
    "phone_wait",
}

TOOL_SPECS_TEXT = """
可用工具清单（必须严格输出 JSON 对象：{"thought": "简短思考", "tool": "工具名", "args": {...}}）：

【第一层：本地个人工具（免费、瞬间、确定性强，能本地解决时严禁碰手机）】
1. get_current_time()：获取当前本地日期和时间
2. read_user_profile()：读取用户长期记忆档案（家庭/公司地址、咖啡偏好、安全底线）
3. update_user_memory(key, value)：更新用户长期记忆档案中的某一项长期偏好
4. save_local_note(content, tag="通用")：在本地个人备忘文件新增一条记录
5. list_local_notes()：查看已保存的本地个人备忘列表
6. calculate(expression)：做四则运算或时间加减（例如 "09:30 - 45m" 或 "24.5 - 19.9"）

【第二层：手机技能（通过安卓调试桥控制真机，仅当任务必须操作手机软件时调用）】
7. phone_read_screen()：截取手机屏幕、解析界面树并标注编号框，查看当前画面
8. phone_open_app(app_name)：按中文名打开手机应用（如“美团”“高德地图”“设置”“时钟”“滴滴出行”“淘宝”“京东”）
9. phone_tap(element_id 或 x, y)：点击界面编号元素（优先传 element_id）或坐标
10. phone_type_text(text, element_id=null)：输入文字（传 element_id 时先点击输入框再输入）
11. phone_swipe(direction)：滑动屏幕，direction 取 up / down / left / right
12. phone_back()：按手机返回键
13. phone_home()：返回手机桌面
14. phone_wait(seconds=2)：等待页面加载

【结束工具】
15. finish(answer, evidence="")：任务已彻底完成时调用，answer 写给用户的最终答复，evidence 写明亲眼看到的完成证据（禁止无证据报成功）
16. stop_before_confirm(reason, answer="")：已到达敏感操作确认前（如下单/付款/叫车确认）主动停下交还用户
""".strip()

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def safe_calculate(expr: str) -> str:
    s = expr.strip()
    # 支持简单时间加减，如 "09:30 - 45m" 或 "9:30 + 30m"
    if ":" in s and ("-" in s or "+" in s):
        op = "-" if "-" in s else "+"
        left, right = [p.strip() for p in s.split(op, 1)]
        hm = left.split(":")
        if len(hm) == 2 and hm[0].isdigit() and hm[1].isdigit():
            base = datetime(2026, 1, 1, int(hm[0]), int(hm[1]))
            mins_str = right.lower().replace("min", "").replace("m", "").replace("分钟", "").strip()
            if mins_str.isdigit():
                delta = timedelta(minutes=int(mins_str))
                res = base - delta if op == "-" else base + delta
                return res.strftime("%H:%M")

    node = ast.parse(s, mode="eval").body

    def _eval(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_OPS:
            return _SAFE_OPS[type(n.op)](_eval(n.left), _eval(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -_eval(n.operand)
        raise ValueError(f"不支持的表达式：{expr}")

    val = _eval(node)
    return f"{val:.2f}".rstrip("0").rstrip(".")


class ToolExecutor:
    def __init__(
        self,
        memory: MemoryStore,
        phone: Any,
        apps_map: Dict[str, str],
        safety_gate_enabled: bool = True,
    ):
        self.memory = memory
        self.phone = phone
        self.apps_map = apps_map
        self.safety_gate_enabled = safety_gate_enabled

    def execute(
        self,
        tool: str,
        args: Dict[str, Any],
        elements: Optional[List[UIElement]] = None,
    ) -> Tuple[str, GateDecision]:
        args = args or {}
        el_map = {e.id: e for e in (elements or [])}

        # ── 第一层：本地个人工具 ──
        if tool == "get_current_time":
            return datetime.now().strftime("%Y-%m-%d %H:%M (%A)"), GateDecision(blocked=False)

        if tool == "read_user_profile":
            return self.memory.format_user_profile_prompt(), GateDecision(blocked=False)

        if tool == "update_user_memory":
            k = str(args.get("key", "")).strip()
            v = args.get("value", "")
            if not k:
                return "参数错误：缺少 key", GateDecision(blocked=False)
            self.memory.update_user_profile(k, v)
            return f"已更新用户长期记忆：{k} = {v}", GateDecision(blocked=False)

        if tool == "save_local_note":
            content = str(args.get("content", "")).strip()
            tag = str(args.get("tag", "通用")).strip() or "通用"
            if not content:
                return "参数错误：缺少 content", GateDecision(blocked=False)
            item = self.memory.add_note(content, tag=tag)
            return f"已写入本地备忘 [{item['id']}]：{item['content']}", GateDecision(blocked=False)

        if tool == "list_local_notes":
            notes = self.memory.list_notes()
            if not notes:
                return "本地备忘为空", GateDecision(blocked=False)
            return "\n".join(f"[{n['id']}] ({n['tag']}) {n['content']}" for n in notes[-10:]), GateDecision(blocked=False)

        if tool == "calculate":
            expr = str(args.get("expression", "")).strip()
            try:
                return f"计算结果：{safe_calculate(expr)}", GateDecision(blocked=False)
            except Exception as exc:
                return f"计算失败：{exc}", GateDecision(blocked=False)

        # ── 第二层：手机技能（ADB） ──
        if self.phone is None:
            return "当前未连接手机设备，无法执行手机工具", GateDecision(blocked=False)

        if tool == "phone_read_screen":
            return "已请求刷新并读取手机屏幕", GateDecision(blocked=False)

        if tool == "phone_open_app":
            name = str(args.get("app_name", "")).strip()
            pkg = self.apps_map.get(name, name)
            return self.phone.open_app(pkg), GateDecision(blocked=False)

        if tool == "phone_tap":
            target_labels: List[str] = []
            x = args.get("x")
            y = args.get("y")
            eid = args.get("element_id")
            clicked_bounds = None
            if eid is not None and int(eid) in el_map:
                el = el_map[int(eid)]
                x, y = el.center
                clicked_bounds = el.bounds
                if el.label:
                    target_labels.append(el.label)
            elif x is not None and y is not None:
                x, y = int(x), int(y)
            else:
                return "参数错误：phone_tap 需要 element_id 或 x,y", GateDecision(blocked=False)

            # 聚合落点及同区域子控件文字，防止按钮文字挂在不可点击子 TextView 上绕过安全闸
            pad = 16
            for other in el_map.values():
                ox1, oy1, ox2, oy2 = other.bounds
                hit_point = (ox1 - pad) <= x <= (ox2 + pad) and (oy1 - pad) <= y <= (oy2 + pad)
                hit_box = False
                if clicked_bounds is not None:
                    bx1, by1, bx2, by2 = clicked_bounds
                    hit_box = not (ox2 < bx1 or ox1 > bx2 or oy2 < by1 or oy1 > by2)
                if (hit_point or hit_box) and other.label and other.label not in target_labels:
                    target_labels.append(other.label)

            target_label = " ".join(target_labels)
            decision = check_action_safety(
                "phone_tap",
                target_label=target_label,
                args_text=str(args.get("label", "")),
                enabled=self.safety_gate_enabled,
            )
            if decision.blocked:
                return decision.reason, decision
            msg = self.phone.tap(x, y)
            return f"{msg}（目标：{target_label[:40] or '坐标'}）", GateDecision(blocked=False)

        if tool == "phone_type_text":
            text = str(args.get("text", ""))
            eid = args.get("element_id")
            target_label = ""
            if eid is not None and int(eid) in el_map:
                el = el_map[int(eid)]
                target_label = el.label
                if el.password:
                    dec = GateDecision(
                        blocked=True,
                        reason="目标为密码输入框，代码级安全闸禁止自动输入",
                        status="handoff_secure_screen",
                        matched_label="password_field",
                    )
                    return dec.reason, dec
                self.phone.tap(*el.center)
            dec = check_action_safety(
                "phone_type_text",
                target_label=target_label,
                args_text=text,
                enabled=self.safety_gate_enabled,
            )
            if dec.blocked:
                return dec.reason, dec
            return self.phone.type_text(text), GateDecision(blocked=False)

        if tool == "phone_swipe":
            direction = str(args.get("direction", "up")).lower()
            coords = {
                "up": (540, 1600, 540, 600),
                "down": (540, 600, 540, 1600),
                "left": (900, 1100, 180, 1100),
                "right": (180, 1100, 900, 1100),
            }.get(direction, (540, 1600, 540, 600))
            return self.phone.swipe(*coords), GateDecision(blocked=False)

        if tool == "phone_back":
            return self.phone.back(), GateDecision(blocked=False)

        if tool == "phone_home":
            return self.phone.home(), GateDecision(blocked=False)

        if tool == "phone_wait":
            sec = args.get("seconds", 2)
            if hasattr(self.phone, "wait"):
                return self.phone.wait(sec), GateDecision(blocked=False)
            return "已等待页面加载", GateDecision(blocked=False)

        return f"未知工具：{tool}", GateDecision(blocked=False)
