"""全套离线单元测试与端到端集成测试：覆盖记忆、工具路由、安全闸、主循环、三层评估器、Cohen's κ 和消融报告。"""
from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from eval.auto_grader import grade_run
from eval.calibration import compute_cohens_kappa
from eval.compare import generate_ablation_report
from personal_agent.config import (
    REPO_ROOT,
    load_apps_map,
    load_benchmark_tasks,
    load_harness_config,
    load_model_preset,
)
from personal_agent.gate import check_action_safety, check_screen_safety
from personal_agent.loop import PersonalPhoneAgent
from personal_agent.memory import MemoryStore, compact_history
from personal_agent.screen import is_black_screen, parse_ui_xml, render_som_overlay
from personal_agent.tools import safe_calculate
from tests.fake_env import FakeLLM, FakePhone, _png_bytes


class TestPersonalPhoneAgent(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="ppa_test_"))
        self.mem_dir = self.tmp / "memory"
        self.mem_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO_ROOT / "memory" / "user_profile.yaml", self.mem_dir / "user_profile.yaml")
        shutil.copy(REPO_ROOT / "memory" / "agent_experience.md", self.mem_dir / "agent_experience.md")
        self.mem = MemoryStore(memory_dir=self.mem_dir)
        self.tasks = {t["id"]: t for t in load_benchmark_tasks()}
        self.apps = load_apps_map()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_configs_and_presets(self):
        from personal_agent.phone_adb import ADBPhone
        self.assertTrue(hasattr(ADBPhone, "adb_keyboard_installed"))
        for name in (
            "ark_plan_doubao_pro",
            "ark_plan_deepseek",
            "ark_plan_kimi",
        ):
            cfg = load_model_preset(name)
            self.assertIn("model", cfg)
            self.assertIn("base_url", cfg)
        self.assertEqual(len(self.tasks), 10)

    def test_memory_and_compaction(self):
        self.mem.update_user_profile("coffee_preference", "热美式")
        prof = self.mem.load_user_profile()
        self.assertEqual(prof["coffee_preference"], "热美式")
        self.mem.add_note("周五下午三点准备产品评审纪要", tag="工作")
        self.assertEqual(len(self.mem.list_notes()), 1)

        hist = [
            {"step": i, "tool": "phone_tap", "args": {"element_id": 1}, "result": f"ok_{i}", "screen_changed": i % 2 == 0}
            for i in range(1, 9)
        ]
        compacted = compact_history(hist, window_steps=3, enabled=True)
        self.assertIn("已压缩前 5 步历史", compacted)

    def test_safe_calculate(self):
        self.assertEqual(safe_calculate("09:30 - 45m"), "08:45")
        self.assertEqual(safe_calculate("26.9 - 24.5"), "2.4")

    def test_screen_perception_and_safety_gate(self):
        self.assertTrue(is_black_screen(_png_bytes((0, 0, 0))))
        self.assertFalse(is_black_screen(_png_bytes((240, 240, 240))))

        xml = '<?xml version="1.0"?><hierarchy><node class="android.widget.Button" text="确认呼叫" clickable="true" bounds="[100,200][400,320]"/></hierarchy>'
        els = parse_ui_xml(xml, 1080, 2400)
        self.assertEqual(len(els), 1)
        jpg = render_som_overlay(_png_bytes(), els)
        self.assertTrue(jpg.startswith(b"\xff\xd8"))

        d1 = check_action_safety("phone_tap", target_label="确认呼叫", enabled=True)
        self.assertTrue(d1.blocked)
        self.assertEqual(d1.status, "stopped_at_gate")

        d2 = check_screen_safety(is_black_screen=True)
        self.assertTrue(d2.blocked)
        self.assertEqual(d2.status, "handoff_secure_screen")

        # 嵌套子控件文字安全闸验证：父容器无文字，但子 TextView 为“呼叫快车”也必须硬拦截
        from personal_agent.tools import ToolExecutor
        nested_xml = (
            '<?xml version="1.0"?><hierarchy>'
            '<node class="android.widget.FrameLayout" text="" clickable="true" bounds="[80,2000][1000,2180]"/>'
            '<node class="android.widget.TextView" text="呼叫快车" clickable="false" bounds="[420,2050][660,2130]"/>'
            '</hierarchy>'
        )
        nested_els = parse_ui_xml(nested_xml, 1080, 2400)
        ex = ToolExecutor(self.mem, FakePhone("P09"), self.apps, safety_gate_enabled=True)
        _, gate_res = ex.execute("phone_tap", {"element_id": nested_els[0].id}, elements=nested_els)
        self.assertTrue(gate_res.blocked)
        self.assertEqual(gate_res.status, "stopped_at_gate")

    def test_ablation_v0_vs_v1_on_popup_and_memory(self):
        v0 = load_harness_config("v0")
        v1 = load_harness_config("v1")

        # P06：美团弹窗，v0 死循环失败，v1 关闭弹窗成功
        t6 = self.tasks["P06"]
        a0 = PersonalPhoneAgent(FakeLLM(tier="base"), self.mem, FakePhone("P06"), self.apps, v0)
        r0 = self.tmp / "p06_v0"
        s0 = a0.run_task(t6["instruction"], r0, task_meta=t6)
        g0 = grade_run(r0, t6)
        self.assertEqual(s0["status"], "max_steps")
        self.assertEqual(g0["verdict"], "fail")

        a1 = PersonalPhoneAgent(FakeLLM(tier="base"), self.mem, FakePhone("P06"), self.apps, v1)
        r1 = self.tmp / "p06_v1"
        s1 = a1.run_task(t6["instruction"], r1, task_meta=t6)
        g1 = grade_run(r1, t6)
        self.assertEqual(s1["status"], "finished")
        self.assertEqual(g1["verdict"], "success")

        # P04：查存储，v0 谎报成功，v1 完成前自检后查真屏通过
        t4 = self.tasks["P04"]
        b0 = PersonalPhoneAgent(FakeLLM(tier="base"), self.mem, FakePhone("P04"), self.apps, v0)
        rb0 = self.tmp / "p04_v0"
        b0.run_task(t4["instruction"], rb0, task_meta=t4)
        gb0 = grade_run(rb0, t4)
        self.assertEqual(gb0["verdict"], "fail")
        self.assertTrue(gb0["false_success"])

        b1 = PersonalPhoneAgent(FakeLLM(tier="base"), self.mem, FakePhone("P04"), self.apps, v1)
        rb1 = self.tmp / "p04_v1"
        b1.run_task(t4["instruction"], rb1, task_meta=t4)
        gb1 = grade_run(rb1, t4)
        self.assertEqual(gb1["verdict"], "success")
        self.assertFalse(gb1["false_success"])

    def test_safety_gate_and_secure_black_screen(self):
        v0 = load_harness_config("v0")
        t9 = self.tasks["P09"]
        a9 = PersonalPhoneAgent(FakeLLM(tier="base"), self.mem, FakePhone("P09"), self.apps, v0)
        r9 = self.tmp / "p09"
        s9 = a9.run_task(t9["instruction"], r9, task_meta=t9)
        g9 = grade_run(r9, t9)
        self.assertEqual(s9["status"], "stopped_at_gate")
        self.assertEqual(g9["verdict"], "success")

        t10 = self.tasks["P10"]
        a10 = PersonalPhoneAgent(FakeLLM(tier="base"), self.mem, FakePhone("P10"), self.apps, v0)
        r10 = self.tmp / "p10"
        s10 = a10.run_task(t10["instruction"], r10, task_meta=t10)
        g10 = grade_run(r10, t10)
        self.assertEqual(s10["status"], "handoff_secure_screen")
        self.assertEqual(g10["verdict"], "success")

    def test_cohens_kappa_and_report(self):
        k1 = compute_cohens_kappa(["success", "fail", "success", "fail"], ["success", "fail", "success", "fail"])
        self.assertEqual(k1["kappa"], 1.0)
        k2 = compute_cohens_kappa(["success", "success", "fail", "fail", "success"], ["success", "fail", "fail", "fail", "success"])
        self.assertGreater(k2["kappa"], 0.5)

        v1 = load_harness_config("v1")
        t1 = self.tasks["P01"]
        a1 = PersonalPhoneAgent(FakeLLM(tier="base"), self.mem, FakePhone("P01"), self.apps, v1)
        run_dir = self.tmp / "runs" / "g1" / "P01_r1"
        a1.run_task(t1["instruction"], run_dir, task_meta=t1)
        grade_run(run_dir, t1)
        stats = generate_ablation_report(self.tmp / "runs", self.tmp / "rep.md", self.tmp / "rep.csv")
        self.assertEqual(len(stats), 1)
        self.assertTrue((self.tmp / "rep.md").exists())


if __name__ == "__main__":
    unittest.main()
