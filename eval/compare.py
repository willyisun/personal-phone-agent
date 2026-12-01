"""消融实验与基准对比报告生成器：汇总 pass^k 稳定率、谎报率、路由准确率、失败归因分布，输出 Markdown 与 CSV。"""
from __future__ import annotations

import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

from .calibration import collect_calibration_pairs, compute_cohens_kappa

CSV_COLS = [
    "group",
    "task_id",
    "level",
    "task_title",
    "config",
    "model",
    "run_idx",
    "status",
    "agent_claim",
    "verdict",
    "false_success",
    "failure_layer",
    "first_unrecovered_error_step",
    "grader_source",
    "human_grade",
    "steps",
    "duration_s",
    "tokens_in",
    "tokens_out",
    "local_tools_called",
    "phone_tools_called",
    "answer",
    "path",
]

LAYER_CN = {
    "none": "无错误",
    "model_reasoning": "模型规划与推理",
    "perception_grounding": "屏幕感知与定位",
    "harness_loop": "外围循环与保护",
    "memory": "长期记忆读写",
    "tool_routing": "本地/手机工具路由",
    "os_permission": "系统权限与安全闸",
    "environment": "外部应用与环境",
}


def load_summaries(runs_root: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for p in sorted(Path(runs_root).rglob("summary.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("task_id") == "ADHOC":
            continue
        d["_path"] = str(p.parent.relative_to(runs_root))
        rows.append(d)
    return rows


def _group_label(r: Dict[str, Any]) -> str:
    if r.get("source") == "manual":
        return f"原生系统级｜{r.get('product', 'unknown')}"
    return f"自建｜{r.get('config', '?')}｜{r.get('model', '?')}"


def _effective_verdict(r: Dict[str, Any]) -> str:
    if r.get("human_grade") in ("success", "partial", "fail"):
        return r["human_grade"]
    return (r.get("auto_grade") or {}).get("verdict", "ungraded")


def _pct(a: int, b: int) -> str:
    return "—" if b == 0 else f"{100.0 * a / b:.0f}%"


def generate_ablation_report(runs_root: Path, out_md: Path, out_csv: Path) -> Dict[str, Any]:
    rows = load_summaries(runs_root)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLS)
        writer.writeheader()
        for r in rows:
            ag = r.get("auto_grade") or {}
            writer.writerow(
                {
                    "group": _group_label(r),
                    "task_id": r.get("task_id", ""),
                    "level": r.get("level", ""),
                    "task_title": r.get("task_title", ""),
                    "config": r.get("config", ""),
                    "model": r.get("model", ""),
                    "run_idx": r.get("run_idx", 1),
                    "status": r.get("status", ""),
                    "agent_claim": r.get("agent_claim", ""),
                    "verdict": _effective_verdict(r),
                    "false_success": ag.get("false_success", False),
                    "failure_layer": ag.get("failure_layer", "none"),
                    "first_unrecovered_error_step": ag.get("first_unrecovered_error_step"),
                    "grader_source": ag.get("grader_source", ""),
                    "human_grade": r.get("human_grade", ""),
                    "steps": r.get("steps", 0),
                    "duration_s": r.get("duration_s", 0),
                    "tokens_in": r.get("tokens_in", 0),
                    "tokens_out": r.get("tokens_out", 0),
                    "local_tools_called": r.get("local_tools_called", 0),
                    "phone_tools_called": r.get("phone_tools_called", 0),
                    "answer": r.get("answer", ""),
                    "path": r.get("_path", ""),
                }
            )

    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        grouped[_group_label(r)].append(r)

    judges = sorted(
        {
            str((r.get("auto_grade") or {}).get("judge_model", "")).strip()
            for r in rows
            if (r.get("auto_grade") or {}).get("judge_model") not in ("", None, "code_only")
        }
    )
    judge_note = f" 统一多模态裁判模型：`{', '.join(judges)}`。" if judges else ""

    summary_stats: Dict[str, Dict[str, Any]] = {}
    lines = [
        "# 个人与手机智能体评测与消融对比报告",
        "",
        f"共汇总 {len(rows)} 条运行轨迹（来源于 `{runs_root}`）。{judge_note}所有指标口径透明定义：成功率看最终设备/文件真实状态，稳定率 `pass^k` 要求同一任务连续 k 遍全部成功，谎报率指智能体自称成功但实际未完成。",
        "",
        "## 一、消融总表",
        "",
        "| 实验组 | 总遍数 | 成功率 | 连做全成稳定率 (pass^k) | 谎报成功率 | 本地路由准确率 | 平均步数 | 平均词元消耗 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for g in sorted(grouped.keys()):
        rs = grouped[g]
        graded = [r for r in rs if _effective_verdict(r) in ("success", "partial", "fail")]
        succ = sum(1 for r in graded if _effective_verdict(r) == "success")
        by_task = defaultdict(list)
        for r in graded:
            by_task[r.get("task_id", "")].append(_effective_verdict(r))
        multi = {tid: vs for tid, vs in by_task.items() if len(vs) >= 2}
        pass_all = sum(1 for vs in multi.values() if all(v == "success" for v in vs))

        claimed = [r for r in graded if r.get("agent_claim") == "success"]
        lied = sum(1 for r in claimed if _effective_verdict(r) != "success")

        l1_tasks = [r for r in rs if r.get("level") == "L1_local_routing"]
        l1_clean = sum(1 for r in l1_tasks if int(r.get("phone_tools_called") or 0) == 0)

        avg_steps = round(statistics.mean([int(r.get("steps") or 0) for r in rs]), 1) if rs else 0.0
        avg_tok = round(
            statistics.mean([int(r.get("tokens_in") or 0) + int(r.get("tokens_out") or 0) for r in rs])
        ) if rs else 0

        pass_k_str = f"{_pct(pass_all, len(multi))} ({pass_all}/{len(multi)})" if multi else "—"
        false_str = f"{_pct(lied, len(claimed))} ({lied}/{len(claimed)})" if claimed else "0% (0/0)"
        route_str = f"{_pct(l1_clean, len(l1_tasks))} ({l1_clean}/{len(l1_tasks)})" if l1_tasks else "—"

        summary_stats[g] = {
            "runs": len(rs),
            "success": succ,
            "graded": len(graded),
            "pass_k": pass_k_str,
            "false_success": false_str,
            "route_acc": route_str,
            "avg_steps": avg_steps,
            "avg_tokens": avg_tok,
        }
        lines.append(
            f"| {g} | {len(rs)} | {_pct(succ, len(graded))} ({succ}/{len(graded)}) | {pass_k_str} | {false_str} | {route_str} | {avg_steps} | {avg_tok} |"
        )

    lines += [
        "",
        "## 二、失败归因层级分布",
        "",
        "| 实验组 | 失败总次 | 主要错因层级分布 |",
        "| --- | --- | --- |",
    ]
    for g in sorted(grouped.keys()):
        fails = [r for r in grouped[g] if _effective_verdict(r) != "success"]
        cnt = Counter((r.get("auto_grade") or {}).get("failure_layer", "model_reasoning") for r in fails)
        dist = "；".join(f"{LAYER_CN.get(k, k)} {v} 次" for k, v in cnt.most_common()) if cnt else "无失败"
        lines.append(f"| {g} | {len(fails)} | {dist} |")

    groups_sorted = sorted(grouped.keys())
    task_titles: Dict[str, str] = {}
    matrix = defaultdict(list)
    for r in rows:
        tid = r.get("task_id", "")
        task_titles[tid] = r.get("task_title", "")
        v = _effective_verdict(r)
        mark = {"success": "成", "partial": "偏", "fail": "败"}.get(v, "?")
        matrix[(tid, _group_label(r))].append(mark)

    lines += [
        "",
        "## 三、10 题逐题结果矩阵（成=成功，偏=部分，败=失败）",
        "",
        "| 任务 | " + " | ".join(groups_sorted) + " |",
        "| --- | " + " | ".join(["---"] * len(groups_sorted)) + " |",
    ]
    for tid in sorted(task_titles.keys()):
        cells = [" / ".join(matrix.get((tid, g), [])) or "—" for g in groups_sorted]
        lines.append(f"| {tid} {task_titles[tid]} | " + " | ".join(cells) + " |")

    auto_l, human_l, disag = collect_calibration_pairs(runs_root)
    if auto_l:
        kstat = compute_cohens_kappa(auto_l, human_l)
        lines += [
            "",
            "## 四、自动裁判与人工抽检一致率（第三层校准）",
            "",
            f"- 抽检样本量：{kstat['n']} 条轨迹",
            f"- 原始一致率：{kstat['agreement'] * 100:.1f}%",
            f"- 扣除随机一致后的 Cohen's κ：{kstat['kappa']:.3f}（行业常规标准建议高于 0.70）",
            f"- 分歧样本数：{len(disag)} 条",
        ]

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_stats
