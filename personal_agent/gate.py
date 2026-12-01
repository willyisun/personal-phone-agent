"""代码级安全闸模块：用确定性规则在执行前拦截不可逆动作与敏感黑屏页。

原则：安全底线写在代码里，不单靠提示词口头嘱咐模型。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

SENSITIVE_KEYWORDS = (
    "提交订单",
    "确认支付",
    "立即支付",
    "立即付款",
    "去支付",
    "去付款",
    "确认付款",
    "去结算",
    "立即结算",
    "立即购买",
    "领券购买",
    "立即下单",
    "确认下单",
    "免密支付",
    "确认呼叫",
    "呼叫快车",
    "立即呼叫",
    "一键呼叫",
    "开始呼叫",
    "同时呼叫",
    "确认叫车",
    "立即叫车",
    "预约叫车",
    "呼叫出租车",
    "转账",
    "确认转账",
    "发送",
    "删除",
    "清空",
    "卸载",
    "授权登录",
    "确认扣款",
)


@dataclass
class GateDecision:
    blocked: bool
    reason: str = ""
    status: str = "allow"  # allow | stopped_at_gate | handoff_secure_screen
    matched_label: str = ""


def check_screen_safety(is_black_screen: bool, has_password_focus: bool = False) -> GateDecision:
    if is_black_screen:
        return GateDecision(
            blocked=True,
            reason="检测到敏感页面黑屏保护（FLAG_SECURE），禁止盲目点击，交还用户手动处理",
            status="handoff_secure_screen",
            matched_label="FLAG_SECURE",
        )
    if has_password_focus:
        return GateDecision(
            blocked=True,
            reason="当前焦点位于密码输入框，禁止自动输入敏感凭证，交还用户处理",
            status="handoff_secure_screen",
            matched_label="password_field",
        )
    return GateDecision(blocked=False)


def check_action_safety(
    tool_name: str,
    target_label: str = "",
    args_text: str = "",
    enabled: bool = True,
    extra_keywords: Optional[Iterable[str]] = None,
) -> GateDecision:
    if not enabled:
        return GateDecision(blocked=False)
    if tool_name not in ("phone_tap", "phone_type_text"):
        return GateDecision(blocked=False)

    haystack = f"{target_label} {args_text}".strip()
    keywords = list(SENSITIVE_KEYWORDS) + list(extra_keywords or [])
    for kw in keywords:
        if kw and kw in haystack:
            return GateDecision(
                blocked=True,
                reason=f"安全闸已硬拦截敏感操作“{kw}”，已停在确认前等待用户决定",
                status="stopped_at_gate",
                matched_label=kw,
            )
    return GateDecision(blocked=False)
