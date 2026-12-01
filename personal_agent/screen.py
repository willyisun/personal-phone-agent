"""感知层：将手机原始截图和界面结构 XML 转为模型可理解的编号元素列表与编号框截图（Set-of-Mark）。"""
from __future__ import annotations

import hashlib
import io
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import List, Optional, Tuple

from PIL import Image, ImageDraw, ImageStat

BOUNDS_RE = re.compile(r"\[(-?\d+),(-?\d+)\]\[(-?\d+),(-?\d+)\]")


@dataclass
class UIElement:
    id: int
    kind: str
    label: str
    bounds: Tuple[int, int, int, int]
    clickable: bool = False
    editable: bool = False
    scrollable: bool = False
    password: bool = False
    focused: bool = False

    @property
    def center(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.bounds
        return (x1 + x2) // 2, (y1 + y2) // 2

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "label": self.label,
            "bounds": list(self.bounds),
            "clickable": self.clickable,
            "editable": self.editable,
            "password": self.password,
        }


def _parse_bounds(raw: str | None) -> Optional[Tuple[int, int, int, int]]:
    m = BOUNDS_RE.match(raw or "")
    return tuple(int(v) for v in m.groups()) if m else None


def _clean_text(s: str | None, max_len: int = 40) -> str:
    s = re.sub(r"\s+", " ", s or "").strip()
    return s if len(s) <= max_len else s[: max_len - 1] + "…"


def parse_ui_xml(xml_str: Optional[str], width: int, height: int, max_elements: int = 60) -> List[UIElement]:
    if not xml_str:
        return []
    try:
        root = ET.fromstring(xml_str)
    except ET.ParseError:
        return []

    screen_area = max(1, width * height)
    items: List[UIElement] = []
    seen = set()

    for node in root.iter("node"):
        b = _parse_bounds(node.get("bounds"))
        if not b:
            continue
        x1, y1, x2, y2 = max(0, b[0]), max(0, b[1]), min(width, b[2]), min(height, b[3])
        if x2 - x1 < 8 or y2 - y1 < 8:
            continue
        cls = node.get("class") or ""
        text = _clean_text(node.get("text"))
        desc = _clean_text(node.get("content-desc"))
        clickable = node.get("clickable") == "true" or node.get("long-clickable") == "true"
        editable = "EditText" in cls or "AutoCompleteTextView" in cls
        scrollable = node.get("scrollable") == "true"
        password = node.get("password") == "true"
        focused = node.get("focused") == "true"
        label = text or desc

        if not (clickable or editable or scrollable or label):
            continue
        area = (x2 - x1) * (y2 - y1)
        if clickable and not editable and not label and area > 0.65 * screen_area:
            continue

        if editable:
            kind = "输入框"
        elif clickable:
            kind = "按钮"
        elif scrollable:
            kind = "滚动区"
        else:
            kind = "文本"

        dedup_key = (kind, label, x1 // 12, y1 // 12, x2 // 12, y2 // 12)
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        items.append(
            UIElement(
                id=0,
                kind=kind,
                label=label or "无文字控件",
                bounds=(x1, y1, x2, y2),
                clickable=clickable,
                editable=editable,
                scrollable=scrollable,
                password=password,
                focused=focused,
            )
        )

    items.sort(key=lambda e: (e.bounds[1], e.bounds[0]))
    items = items[:max_elements]
    for idx, el in enumerate(items, start=1):
        el.id = idx
    return items


def is_black_screen(image_bytes: bytes) -> bool:
    """检测截图是否几乎全黑（支付页/密码页 FLAG_SECURE 典型表现）。"""
    img = Image.open(io.BytesIO(image_bytes)).convert("L")
    stat = ImageStat.Stat(img)
    return stat.mean[0] < 3.0 and stat.stddev[0] < 3.0


def screen_fingerprint(package: str, elements: List[UIElement], image_bytes: bytes) -> str:
    """结合前台应用包名、元素签名与缩略图亮度计算界面指纹，用于判断动作后页面是否变化。"""
    sig = "|".join(f"{e.kind}:{e.label}:{e.bounds}" for e in elements[:30])
    img = Image.open(io.BytesIO(image_bytes)).convert("L").resize((24, 48))
    thumb = img.tobytes()
    h = hashlib.sha1()
    h.update(package.encode("utf-8", "ignore"))
    h.update(sig.encode("utf-8", "ignore"))
    h.update(thumb)
    return h.hexdigest()[:16]


def render_som_overlay(image_bytes: bytes, elements: List[UIElement], max_side: int = 1080) -> bytes:
    """在截图上为可交互元素绘制编号框（Set-of-Mark），返回压缩后的 JPEG 字节。"""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    draw = ImageDraw.Draw(img)
    for el in elements:
        if not (el.clickable or el.editable):
            continue
        x1, y1, x2, y2 = el.bounds
        color = (22, 119, 255) if el.editable else (220, 38, 38)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        tag = str(el.id)
        tw = 10 + 9 * len(tag)
        th = 22
        tx = max(0, x1)
        ty = max(0, y1 - th if y1 >= th else y1)
        draw.rectangle([tx, ty, tx + tw, ty + th], fill=color)
        draw.text((tx + 5, ty + 4), tag, fill=(255, 255, 255))

    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)))
    out = io.BytesIO()
    img.save(out, format="JPEG", quality=82)
    return out.getvalue()


def format_elements_text(elements: List[UIElement]) -> str:
    if not elements:
        return "（当前未解析出界面树元素，请结合截图判断）"
    lines = []
    for el in elements:
        flags = []
        if el.clickable:
            flags.append("可点")
        if el.editable:
            flags.append("可输入")
        if el.password:
            flags.append("密码框")
        flag_str = f" [{'/'.join(flags)}]" if flags else ""
        cx, cy = el.center
        lines.append(f"[{el.id}] {el.kind}：{el.label}{flag_str} (中心 {cx},{cy})")
    return "\n".join(lines)
