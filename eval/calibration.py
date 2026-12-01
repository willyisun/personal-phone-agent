"""第三层人机校准模块：计算自动裁判与人工抽检之间的一致率及 Cohen's κ，检验评测标准本身是否可靠。"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple


def compute_cohens_kappa(labels_a: List[str], labels_b: List[str]) -> Dict[str, float]:
    """计算两个评判者（例如自动裁判 vs 人工抽检）的原始一致率与 Cohen's κ。"""
    if len(labels_a) != len(labels_b):
        raise ValueError("两组标签长度不一致")
    n = len(labels_a)
    if n == 0:
        return {"n": 0, "agreement": 0.0, "expected_agreement": 0.0, "kappa": 0.0}

    agree = sum(1 for a, b in zip(labels_a, labels_b) if a == b)
    po = agree / n
    cats = sorted(set(labels_a) | set(labels_b))
    ca = Counter(labels_a)
    cb = Counter(labels_b)
    pe = sum((ca[c] / n) * (cb[c] / n) for c in cats)

    if abs(1.0 - pe) < 1e-12:
        kappa = 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    else:
        kappa = (po - pe) / (1.0 - pe)

    return {
        "n": n,
        "agreement": round(po, 4),
        "expected_agreement": round(pe, 4),
        "kappa": round(kappa, 4),
    }


def collect_calibration_pairs(runs_root: Path) -> Tuple[List[str], List[str], List[Dict[str, str]]]:
    """扫描 runs_root 下同时拥有 auto_grade 和 human_grade 的记录，返回对照列表。"""
    auto_labels: List[str] = []
    human_labels: List[str] = []
    disagreements: List[Dict[str, str]] = []
    for p in sorted(Path(runs_root).rglob("summary.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        ag = (d.get("auto_grade") or {}).get("verdict")
        hg = d.get("human_grade")
        if ag in ("success", "partial", "fail") and hg in ("success", "partial", "fail"):
            auto_labels.append(ag)
            human_labels.append(hg)
            if ag != hg:
                disagreements.append(
                    {
                        "path": str(p.parent),
                        "task_id": d.get("task_id", ""),
                        "auto": ag,
                        "human": hg,
                        "auto_reason": (d.get("auto_grade") or {}).get("reason", ""),
                        "human_note": d.get("human_note", ""),
                    }
                )
    return auto_labels, human_labels, disagreements
