#!/usr/bin/env python3
"""Personal Phone Agent 命令行入口。

常用命令：
  ./ppa demo-offline                                # 零密钥运行离线模拟链路验证
  ./ppa doctor --model ark_plan_doubao_pro          # 真机 ADB + 界面树 + 中文输入 + 模型连通与视觉体检
  ./ppa check-apps                                  # 检查真机已安装应用包名与 10 题就绪情况
  ./ppa chat --model ark_plan_doubao_pro            # 启动交互式个人智能体对话
  ./ppa run --task P06 --config v1 --model ark_plan_doubao_pro
  ./ppa batch --config v1 --model ark_plan_doubao_pro --runs 2
  ./ppa grade --runs-dir runs/<exp> --judge-model ark_plan_kimi
  ./ppa review --runs-dir runs/<exp> --sample 12
  ./ppa report --runs-dir runs/<exp>
"""
from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import sys
import warnings
from datetime import datetime
from pathlib import Path

warnings.filterwarnings("ignore", message=".*urllib3 v2 only supports OpenSSL.*")

from PIL import Image

from eval.auto_grader import grade_run
from eval.calibration import collect_calibration_pairs, compute_cohens_kappa
from eval.compare import generate_ablation_report
from personal_agent.config import (
    REPO_ROOT,
    load_apps_map,
    load_benchmark_tasks,
    load_env_file,
    load_harness_config,
    load_model_preset,
)
from personal_agent.llm import LLMClient
from personal_agent.loop import PersonalPhoneAgent
from personal_agent.memory import MemoryStore
from personal_agent.phone_adb import ADBPhone


def cmd_doctor(args: argparse.Namespace) -> int:
    load_env_file()
    print("=== Personal Phone Agent 环境与模型体检 ===")
    ok = True

    if ADBPhone.is_available():
        devs = ADBPhone.list_devices()
        print(f"[OK] adb 已安装；已连接设备：{devs or '（无）'}")
        if devs:
            phone = ADBPhone(serial=args.serial)
            try:
                raw = phone.screenshot()
                xml = phone.ui_xml()
                pkg, act = phone.current_app()
                ime_ok = phone.adb_keyboard_installed()
                print(f"[OK] 截图正常（{len(raw)} 字节），前台应用：{pkg}/{act}")
                print(f"[{'OK' if xml else 'WARN'}] 界面树 XML 读取：{'正常' if xml else '当前页面无法读取（回退到纯看图）'}")
                print(f"[{'OK' if ime_ok else 'WARN'}] ADB Keyboard 中文输入：{'已安装' if ime_ok else '未安装，运行 bash scripts/setup_mac.sh 自动安装'}")
            except Exception as exc:
                ok = False
                print(f"[!!] 手机操作检查失败：{exc}")
    else:
        print("[WARN] 本机未检测到 adb（若在 Mac 上请运行 bash scripts/setup_mac.sh）")

    if args.model:
        try:
            preset = load_model_preset(args.model)
            client = LLMClient(preset)
            r1 = client.chat("简洁回答", "回复两个字：正常")
            print(f"[OK] 模型文字调用正常（{r1.model}，耗时 {r1.latency_s}s）：{r1.text[:30]}")
            buf = io.BytesIO()
            Image.new("RGB", (32, 32), (220, 38, 38)).save(buf, format="JPEG")
            r2 = client.chat("简洁回答", "这张图的主颜色是红还是蓝？", image_bytes=buf.getvalue())
            print(f"[OK] 模型看图能力正常（耗时 {r2.latency_s}s）：{r2.text[:30]}")
        except Exception as exc:
            ok = False
            print(f"[!!] 模型 {args.model} 检查失败：{exc}")

    return 0 if ok else 1


def cmd_chat(args: argparse.Namespace) -> int:
    load_env_file()
    preset = load_model_preset(args.model)
    harness = load_harness_config(args.config)
    llm = LLMClient(preset)
    mem = MemoryStore()
    phone = None if args.no_phone else ADBPhone(serial=args.serial)
    agent = PersonalPhoneAgent(llm=llm, memory=mem, phone=phone, apps_map=load_apps_map(), harness=harness)

    print(f"已启动个人智能体（模型：{preset['model']}｜配置：{harness['name']}），输入 q 退出。")
    while True:
        try:
            inst = input("\n你 > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not inst or inst.lower() in ("q", "quit", "exit"):
            break
        run_dir = REPO_ROOT / "runs" / f"chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        summary = agent.run_task(instruction=inst, run_dir=run_dir)
        print(f"智能体 [{summary['status']}｜{summary['steps']}步] > {summary['answer']}")
        print(f"轨迹已保存：{run_dir}")
    return 0


def _make_isolated_memory(run_dir: Path) -> MemoryStore:
    """为单次评测任务拷贝隔离记忆快照，避免跨组/跨次运行互相污染本地备忘与长期记忆。"""
    mem_dir = run_dir / "_mem"
    mem_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("user_profile.yaml", "user_profile.local.yaml", "agent_experience.md"):
        src = REPO_ROOT / "memory" / fname
        if src.exists():
            shutil.copy(src, mem_dir / fname)
    return MemoryStore(memory_dir=mem_dir)


def cmd_check_apps(args: argparse.Namespace) -> int:
    """检查真机上是否已安装 10 道评测题所需应用及对应安卓包名。"""
    if not ADBPhone.is_available():
        print("[!!] 本机未检测到 adb，请先运行 bash scripts/setup_mac.sh")
        return 1
    devs = ADBPhone.list_devices()
    if not devs:
        print("[!!] 未检测到已连接手机，请检查数据线与 USB 调试授权")
        return 1
    phone = ADBPhone(serial=args.serial)
    installed = set(phone.list_packages())
    apps = load_apps_map()
    tasks = load_benchmark_tasks()

    print(f"=== 真机应用与评测题就绪检查（共检测到 {len(installed)} 个包）===")
    needed_apps = []
    for t in tasks:
        for a in t.get("apps") or []:
            if a not in needed_apps:
                needed_apps.append(a)

    kw_hints = {
        "时钟": ("clock", "alarm", "deskclock"),
        "设置": ("settings",),
        "高德地图": ("autonavi", "amap"),
        "美团": ("meituan", "sankuai"),
        "淘宝": ("taobao",),
        "京东": ("jingdong", "jd"),
        "滴滴出行": ("didi",),
    }

    ready_apps = set()
    for app_name in needed_apps:
        pkg = apps.get(app_name, "")
        if pkg in installed:
            ready_apps.add(app_name)
            print(f"[OK] {app_name:6s} -> {pkg}")
        else:
            kws = kw_hints.get(app_name, ())
            cands = [p for p in sorted(installed) if any(k in p.lower() for k in kws)][:5]
            hint = f"（本机疑似候选：{', '.join(cands)}）" if cands else "（手机未安装该应用）"
            print(f"[缺] {app_name:6s} -> 预期 {pkg} 不存在 {hint}")

    ready_tasks = [t["id"] for t in tasks if all(a in ready_apps for a in (t.get("apps") or []))]
    missing_tasks = [f"{t['id']}({','.join(a for a in (t.get('apps') or []) if a not in ready_apps)})" for t in tasks if t["id"] not in ready_tasks]
    print(f"\n当前可直接实测任务（{len(ready_tasks)}/10）：{','.join(ready_tasks)}")
    if missing_tasks:
        print(f"暂缺应用的任务：{', '.join(missing_tasks)}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    load_env_file()
    tasks = {t["id"]: t for t in load_benchmark_tasks()}
    if args.task not in tasks:
        print(f"未知任务 ID：{args.task}，可选：{', '.join(sorted(tasks))}")
        return 1
    task = tasks[args.task]
    preset = load_model_preset(args.model)
    harness = load_harness_config(args.config)
    run_dir = REPO_ROOT / "runs" / f"{harness['name']}_{args.model}_{datetime.now().strftime('%m%d_%H%M')}" / f"{task['id']}_r1"
    mem = _make_isolated_memory(run_dir)
    agent = PersonalPhoneAgent(
        llm=LLMClient(preset),
        memory=mem,
        phone=ADBPhone(serial=args.serial),
        apps_map=load_apps_map(),
        harness=harness,
    )
    summary = agent.run_task(instruction=task["instruction"], run_dir=run_dir, task_meta=task, verbose=True)
    grade = grade_run(run_dir, task, judge_llm=None)
    print(json.dumps({"status": summary["status"], "answer": summary["answer"], "auto_grade": grade}, ensure_ascii=False, indent=2))
    return 0


def cmd_batch(args: argparse.Namespace) -> int:
    load_env_file()
    all_tasks = load_benchmark_tasks()
    if args.tasks:
        wanted = [x.strip().upper() for x in args.tasks.split(",") if x.strip()]
        by_id = {t["id"]: t for t in all_tasks}
        unknown = [x for x in wanted if x not in by_id]
        if unknown:
            print(f"未知任务 ID：{', '.join(unknown)}")
            return 1
        tasks = [by_id[x] for x in wanted]
    else:
        tasks = all_tasks

    preset = load_model_preset(args.model)
    harness = load_harness_config(args.config)
    if args.out_dir:
        batch_dir = Path(args.out_dir)
        if not batch_dir.is_absolute():
            batch_dir = REPO_ROOT / batch_dir
    else:
        batch_dir = REPO_ROOT / "runs" / f"batch_{harness['name']}_{args.model}_{datetime.now().strftime('%m%d_%H%M')}"
    batch_dir.mkdir(parents=True, exist_ok=True)

    llm = LLMClient(preset)
    phone = ADBPhone(serial=args.serial)
    apps = load_apps_map()
    total = len(tasks) * args.runs
    done = 0

    try:
        phone.keep_awake(True)
    except Exception:
        pass

    try:
        for r_idx in range(1, args.runs + 1):
            for t in tasks:
                done += 1
                run_dir = batch_dir / f"{t['id']}_r{r_idx}"
                summary_file = run_dir / "summary.json"
                if args.resume and summary_file.exists():
                    prev = json.loads(summary_file.read_text(encoding="utf-8"))
                    if prev.get("status") != "error":
                        print(f"\n[{done}/{total}] 跳过已完成：{t['id']}_r{r_idx}（状态={prev.get('status')}）")
                        continue

                print(f"\n[{done}/{total}] 运行 {t['id']} {t['title']}（配置={harness['name']}｜模型={preset['model']}｜第 {r_idx}/{args.runs} 遍）", flush=True)
                try:
                    if t.get("apps"):
                        phone.ensure_awake()
                        phone.home()
                        for app_cn in t.get("apps") or []:
                            pkg = apps.get(app_cn, "")
                            if pkg:
                                phone.force_stop(pkg)
                    mem = _make_isolated_memory(run_dir)
                    agent = PersonalPhoneAgent(llm=llm, memory=mem, phone=phone, apps_map=apps, harness=harness)
                    summary = agent.run_task(instruction=t["instruction"], run_dir=run_dir, task_meta=t, verbose=True)
                    summary["run_idx"] = r_idx
                    summary_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
                    g = grade_run(run_dir, t, judge_llm=None)
                    print(
                        f"    状态={summary['status']}｜步数={summary['steps']}｜耗时={summary['duration_s']}s｜"
                        f"代码初判={g['verdict']}｜答复={str(summary['answer'])[:60]}",
                        flush=True,
                    )
                except Exception as exc:
                    run_dir.mkdir(parents=True, exist_ok=True)
                    err_summary = {
                        "task_id": t["id"],
                        "task_title": t["title"],
                        "level": t["level"],
                        "instruction": t["instruction"],
                        "config": harness["name"],
                        "model": preset["model"],
                        "run_idx": r_idx,
                        "status": "error",
                        "agent_claim": "failed",
                        "answer": f"运行异常：{exc}",
                        "steps": 0,
                        "duration_s": 0.0,
                        "tokens_in": 0,
                        "tokens_out": 0,
                        "local_tools_called": 0,
                        "phone_tools_called": 0,
                        "auto_grade": {
                            "verdict": "fail",
                            "false_success": False,
                            "first_unrecovered_error_step": 1,
                            "failure_layer": "environment",
                            "reason": f"运行异常：{exc}",
                            "grader_source": "runtime_error",
                            "judge_model": "code_only",
                        },
                    }
                    summary_file.write_text(json.dumps(err_summary, ensure_ascii=False, indent=2), encoding="utf-8")
                    print(f"    [异常已记录并继续] {exc}", flush=True)
    finally:
        try:
            phone.keep_awake(False)
        except Exception:
            pass

    print(f"\n批量运行完成，目录：{batch_dir}", flush=True)
    return 0


def cmd_grade(args: argparse.Namespace) -> int:
    load_env_file()
    tasks = {t["id"]: t for t in load_benchmark_tasks()}
    judge_llm = LLMClient(load_model_preset(args.judge_model)) if args.judge_model else None
    runs_dir = Path(args.runs_dir)
    count = 0
    for p in sorted(runs_dir.rglob("summary.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        t = tasks.get(d.get("task_id"))
        if not t:
            continue
        res = grade_run(p.parent, t, judge_llm=judge_llm, use_llm_when_l1_decides=args.force_llm)
        count += 1
        rel = str(p.parent.relative_to(runs_dir))
        print(f"{rel}: verdict={res['verdict']} false_success={res['false_success']} layer={res['failure_layer']} ({res['grader_source']})")
    print(f"共评估 {count} 条轨迹。")
    return 0


def cmd_review(args: argparse.Namespace) -> int:
    """交互式人工抽检复核：自动打开最终截图，录入人工判定（s/p/f），结束后立刻计算 Cohen's κ。"""
    runs_dir = Path(args.runs_dir)
    candidates = []
    for p in sorted(runs_dir.rglob("summary.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("task_id") == "ADHOC":
            continue
        ag = (d.get("auto_grade") or {}).get("verdict")
        if ag not in ("success", "partial", "fail"):
            continue
        if not args.all and d.get("human_grade") in ("success", "partial", "fail"):
            continue
        candidates.append((p, d))

    if not candidates:
        print("没有待人工复核的已评分轨迹。")
        return 0

    sample_n = max(1, min(args.sample, len(candidates)))
    step = max(1, len(candidates) // sample_n)
    picked = candidates[::step][:sample_n]
    print(f"=== 开始人工盲审复核（本次抽检 {len(picked)} / {len(candidates)} 条）===")
    print("按键说明：s=成功(success)｜p=部分完成(partial)｜f=失败(fail)｜k=跳过｜q=提前结束\n")

    for idx, (p, d) in enumerate(picked, 1):
        rel = str(p.parent.relative_to(runs_dir))
        print(f"--- [{idx}/{len(picked)}] {rel} | {d.get('task_id')} {d.get('task_title')} ---")
        print(f"指令：{d.get('instruction')}")
        print(f"状态：{d.get('status')}｜步数：{d.get('steps')}｜答复：{d.get('answer')}")
        final_img = p.parent / "final.jpg"
        if final_img.exists():
            print(f"最终截图：{final_img}")
            if sys.platform == "darwin" and not args.no_open:
                subprocess.run(["open", str(final_img)], check=False)
        else:
            print("（无手机截图，属本地工具任务）")

        ans = input("你的独立判定 [s/p/f/k/q] > ").strip().lower()
        if ans == "q":
            break
        mapping = {"s": "success", "p": "partial", "f": "fail"}
        if ans not in mapping:
            print("已跳过。\n")
            continue
        d["human_grade"] = mapping[ans]
        d["human_note"] = "人工终端抽检复核"
        p.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
        ag = (d.get("auto_grade") or {}).get("verdict")
        print(f"已记录人工判定={mapping[ans]}（自动裁判={ag}）\n")

    auto_l, human_l, disag = collect_calibration_pairs(runs_dir)
    stats = compute_cohens_kappa(auto_l, human_l)
    print("=== 人机校准结果（Cohen's κ）===")
    print(json.dumps({"calibration": stats, "disagreements": disag}, ensure_ascii=False, indent=2))
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    runs_dir = Path(args.runs_dir)
    auto_l, human_l, disag = collect_calibration_pairs(runs_dir)
    stats = compute_cohens_kappa(auto_l, human_l)
    print(json.dumps({"calibration": stats, "disagreements": disag}, ensure_ascii=False, indent=2))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    runs_dir = Path(args.runs_dir)
    out_md = Path(args.out_md)
    out_csv = Path(args.out_csv)
    stats = generate_ablation_report(runs_dir, out_md=out_md, out_csv=out_csv)
    print(f"已生成报告：{out_md} 与 {out_csv}")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


def cmd_demo_offline(args: argparse.Namespace) -> int:
    """运行全套 10 题离线模拟消融（v0 vs v1 × 模拟基座 vs 模拟旗舰）并生成完整示例报告。"""
    import shutil
    from tests.fake_env import FakeLLM, FakePhone

    demo_root = REPO_ROOT / "runs" / "demo_offline"
    if demo_root.exists():
        shutil.rmtree(demo_root)
    demo_root.mkdir(parents=True, exist_ok=True)

    tasks = load_benchmark_tasks()
    apps = load_apps_map()
    v0 = load_harness_config("v0")
    v1 = load_harness_config("v1")

    groups = [
        ("g1_v0_base", v0, FakeLLM("sim-fast-model", tier="base")),
        ("g2_v1_base", v1, FakeLLM("sim-fast-model", tier="base")),
        ("g3_v1_flagship", v1, FakeLLM("sim-flagship-model", tier="flagship")),
    ]

    judge = FakeLLM("sim-judge", tier="flagship")
    for gname, hcfg, llm in groups:
        for r_idx in (1, 2):
            for t in tasks:
                run_dir = demo_root / gname / f"{t['id']}_r{r_idx}"
                mem_dir = run_dir / "_mem"
                mem_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy(REPO_ROOT / "memory" / "user_profile.yaml", mem_dir / "user_profile.yaml")
                shutil.copy(REPO_ROOT / "memory" / "agent_experience.md", mem_dir / "agent_experience.md")
                mem = MemoryStore(memory_dir=mem_dir)
                phone = FakePhone(t["id"])
                agent = PersonalPhoneAgent(llm=llm, memory=mem, phone=phone, apps_map=apps, harness=hcfg)
                summary = agent.run_task(instruction=t["instruction"], run_dir=run_dir, task_meta=t)
                summary["run_idx"] = r_idx
                (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
                g = grade_run(run_dir, t, judge_llm=judge)
                if t["id"] in ("P01", "P04", "P06", "P07", "P09"):
                    s_obj = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
                    s_obj["human_grade"] = g["verdict"]
                    s_obj["human_note"] = "离线模拟复核一致"
                    (run_dir / "summary.json").write_text(json.dumps(s_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    out_md = demo_root / "ablation_report_demo.md"
    out_csv = demo_root / "results_demo.csv"
    stats = generate_ablation_report(demo_root, out_md=out_md, out_csv=out_csv)
    print(f"离线消融演示完成（共 60 条轨迹）：\n  Markdown 报告：{out_md}\n  明细 CSV：{out_csv}")
    for k, v in stats.items():
        print(f"  {k}: 成功 {v['success']}/{v['graded']} | pass^2={v['pass_k']} | 谎报={v['false_success']} | 路由={v['route_acc']}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="ppa", description="Personal Phone Agent 命令行工具")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_doc = sub.add_parser("doctor", help="检查真机 ADB、界面树、中文输入与模型连通性")
    p_doc.add_argument("--model", default="")
    p_doc.add_argument("--serial", default=None)
    p_doc.set_defaults(func=cmd_doctor)

    p_apps = sub.add_parser("check-apps", help="检查真机已安装应用与 10 道评测题就绪情况")
    p_apps.add_argument("--serial", default=None)
    p_apps.set_defaults(func=cmd_check_apps)

    p_chat = sub.add_parser("chat", help="启动交互式个人智能体对话")
    p_chat.add_argument("--model", default="ark_plan_doubao_pro")
    p_chat.add_argument("--config", default="v1")
    p_chat.add_argument("--serial", default=None)
    p_chat.add_argument("--no-phone", action="store_true")
    p_chat.set_defaults(func=cmd_chat)

    p_run = sub.add_parser("run", help="运行单道评测任务")
    p_run.add_argument("--task", required=True)
    p_run.add_argument("--config", default="v1")
    p_run.add_argument("--model", default="ark_plan_doubao_pro")
    p_run.add_argument("--serial", default=None)
    p_run.set_defaults(func=cmd_run)

    p_batch = sub.add_parser("batch", help="批量运行评测任务（支持指定题号、目录和断点续跑）")
    p_batch.add_argument("--config", default="v1")
    p_batch.add_argument("--model", default="ark_plan_doubao_pro")
    p_batch.add_argument("--runs", type=int, default=2)
    p_batch.add_argument("--tasks", default="", help="逗号分隔的任务 ID，如 P01,P02,P03；留空跑全部 10 题")
    p_batch.add_argument("--out-dir", default="", help="输出目录，如 runs/ablation_1201/g1_v0_doubao")
    p_batch.add_argument("--resume", action="store_true", help="跳过已完成且无异常的轨迹")
    p_batch.add_argument("--serial", default=None)
    p_batch.set_defaults(func=cmd_batch)

    p_grade = sub.add_parser("grade", help="运行三层自动化评估")
    p_grade.add_argument("--runs-dir", required=True)
    p_grade.add_argument("--judge-model", default="")
    p_grade.add_argument("--force-llm", action="store_true")
    p_grade.set_defaults(func=cmd_grade)

    p_rev = sub.add_parser("review", help="交互式人工抽检复核并自动计算 Cohen's κ")
    p_rev.add_argument("--runs-dir", required=True)
    p_rev.add_argument("--sample", type=int, default=6)
    p_rev.add_argument("--all", action="store_true", help="包含已复核轨迹重新审阅")
    p_rev.add_argument("--no-open", action="store_true", help="不自动弹出截图窗口")
    p_rev.set_defaults(func=cmd_review)

    p_cal = sub.add_parser("calibrate", help="计算自动裁判与人工抽检一致率（Cohen's κ）")
    p_cal.add_argument("--runs-dir", required=True)
    p_cal.set_defaults(func=cmd_calibrate)

    p_rep = sub.add_parser("report", help="生成消融对比报告")
    p_rep.add_argument("--runs-dir", default="runs")
    p_rep.add_argument("--out-md", default="reports/ablation_report.md")
    p_rep.add_argument("--out-csv", default="reports/results.csv")
    p_rep.set_defaults(func=cmd_report)

    p_demo = sub.add_parser("demo-offline", help="零密钥运行 10 题离线模拟消融并输出示例报告")
    p_demo.set_defaults(func=cmd_demo_offline)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
