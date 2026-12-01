"""安卓调试桥（ADB）手机控制层：封装截图、界面树读取、点击、滑动、中文输入与设备状态检查。"""
from __future__ import annotations

import base64
import re
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple

ADB_IME = "com.android.adbkeyboard/.AdbIME"


class ADBError(RuntimeError):
    pass


class ADBPhone:
    def __init__(self, serial: Optional[str] = None, adb_path: str = "adb"):
        self.serial = serial
        self.adb = adb_path
        self.orig_ime: Optional[str] = None
        self._ime_switched = False
        self.calls = 0

    def _cmd(self, args: List[str]) -> List[str]:
        base = [self.adb]
        if self.serial:
            base += ["-s", self.serial]
        return base + args

    def run(self, args: List[str], timeout: int = 20, binary: bool = False, check: bool = True):
        self.calls += 1
        try:
            proc = subprocess.run(self._cmd(args), capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise ADBError("ADB 执行超时：" + " ".join(args)[:120])
        if check and proc.returncode != 0:
            err = (proc.stderr or proc.stdout or b"").decode("utf-8", "ignore").strip()
            raise ADBError(f"ADB 命令失败：{' '.join(args[:4])} -> {err[:240]}")
        return proc.stdout if binary else (proc.stdout or b"").decode("utf-8", "ignore")

    def shell(self, cmd: str, timeout: int = 20, check: bool = True) -> str:
        return self.run(["shell", cmd], timeout=timeout, check=check)

    @staticmethod
    def is_available(adb_path: str = "adb") -> bool:
        return shutil.which(adb_path) is not None

    @staticmethod
    def list_devices(adb_path: str = "adb") -> List[Tuple[str, str]]:
        p = subprocess.run([adb_path, "devices"], capture_output=True, text=True, timeout=15)
        devices = []
        for line in p.stdout.splitlines()[1:]:
            parts = line.split()
            if len(parts) >= 2:
                devices.append((parts[0], parts[1]))
        return devices

    def screenshot(self) -> bytes:
        raw = self.run(["exec-out", "screencap", "-p"], timeout=25, binary=True)
        if not raw.startswith(b"\x89PNG"):
            raise ADBError("截图返回的不是有效 PNG，请确认手机已解锁")
        return raw

    def ui_xml(self, retries: int = 0) -> Optional[str]:
        path = "/sdcard/ppa_ui.xml"
        for _ in range(retries + 1):
            try:
                out = self.shell(f"uiautomator dump --compressed {path}", timeout=8, check=False)
                if "dumped" in out.lower():
                    xml = self.run(["exec-out", "cat", path], timeout=8, binary=True).decode("utf-8", "ignore")
                    if "<hierarchy" in xml:
                        return xml
            except ADBError:
                pass
            if retries > 0:
                time.sleep(0.4)
        return None

    def current_app(self) -> Tuple[str, str]:
        out = self.shell("dumpsys window | grep -E 'mCurrentFocus|mFocusedApp'", timeout=15, check=False)
        for pat in (
            r"mCurrentFocus=Window\{\S+ \S+ ([\w.]+)/([\w.$]+)",
            r"mFocusedApp=.*?\s([\w.]+)/([\w.$]+)",
        ):
            m = re.search(pat, out)
            if m:
                return m.group(1), m.group(2)
        return "unknown", ""

    def open_app(self, package: str) -> str:
        out = self.shell(f"monkey -p {package} -c android.intent.category.LAUNCHER 1", check=False)
        time.sleep(2.2)
        return f"已请求启动应用 {package}（{out.strip()[:80]}）"

    def force_stop(self, package: str) -> None:
        if package:
            self.shell(f"am force-stop {package}", timeout=10, check=False)
            time.sleep(0.3)

    def keep_awake(self, enabled: bool = True) -> None:
        val = "usb" if enabled else "false"
        self.shell(f"svc power stayon {val}", timeout=10, check=False)

    def ensure_awake(self) -> None:
        out = self.shell("dumpsys power | grep mWakefulness", timeout=10, check=False)
        if "Awake" not in out:
            self.shell("input keyevent 224", timeout=10, check=False)
            time.sleep(0.5)
            self.shell("wm dismiss-keyguard", timeout=10, check=False)
            time.sleep(0.4)

    def wait(self, seconds: float = 2.0) -> str:
        sec = min(max(float(seconds), 0.5), 6.0)
        time.sleep(sec)
        return f"已等待 {sec:.1f} 秒"

    def list_packages(self) -> List[str]:
        out = self.shell("pm list packages", timeout=20, check=False)
        pkgs = []
        for line in out.splitlines():
            s = line.strip()
            if s.startswith("package:"):
                pkgs.append(s[len("package:"):].strip())
        return sorted(pkgs)

    def tap(self, x: int, y: int) -> str:
        self.shell(f"input tap {int(x)} {int(y)}")
        time.sleep(0.6)
        return f"已点击坐标 ({int(x)}, {int(y)})"

    def swipe(self, x1: int, y1: int, x2: int, y2: int, ms: int = 450) -> str:
        self.shell(f"input swipe {int(x1)} {int(y1)} {int(x2)} {int(y2)} {int(ms)}")
        time.sleep(0.6)
        return f"已滑动 ({x1},{y1}) -> ({x2},{y2})"

    def back(self) -> str:
        self.shell("input keyevent 4")
        time.sleep(0.5)
        return "已按返回键"

    def home(self) -> str:
        self.shell("input keyevent 3")
        time.sleep(0.5)
        return "已返回桌面"

    def adb_keyboard_installed(self) -> bool:
        return ADB_IME in self.shell("ime list -a -s", check=False)

    def _ensure_adb_ime(self) -> bool:
        if self._ime_switched:
            return True
        if not self.adb_keyboard_installed():
            return False
        cur = self.shell("settings get secure default_input_method", check=False).strip()
        if cur and cur != "null" and cur != ADB_IME:
            self.orig_ime = cur
        self.shell(f"ime enable {ADB_IME}", check=False)
        self.shell(f"ime set {ADB_IME}", check=False)
        time.sleep(0.3)
        self._ime_switched = True
        return True

    def restore_ime(self) -> None:
        if self._ime_switched and self.orig_ime:
            self.shell(f"ime set {self.orig_ime}", check=False)
            self._ime_switched = False

    def type_text(self, text: str) -> str:
        is_ascii = all(32 <= ord(c) < 127 for c in text)
        if not is_ascii and self._ensure_adb_ime():
            b64 = base64.b64encode(text.encode("utf-8")).decode("ascii")
            self.shell(f"am broadcast -a ADB_INPUT_B64 --es msg '{b64}'")
            time.sleep(0.4)
            return f"已通过 ADB Keyboard 输入中文文本：{text}"
        safe = text.replace(" ", "%s").replace("'", "")
        self.shell(f"input text '{safe}'")
        time.sleep(0.4)
        return f"已输入文本：{text}"

    def inspect_device_state(self) -> Dict[str, Any]:
        """读取部分可通过 ADB 验证的真实设备状态，供第一层代码自动评估使用。"""
        pkg, act = self.current_app()
        dnd_raw = self.shell("settings get global zen_mode", check=False).strip()
        df_raw = self.shell("df -h /data | tail -n 1", check=False).strip()
        return {
            "foreground_package": pkg,
            "foreground_activity": act,
            "dnd_enabled": dnd_raw in ("1", "2", "3"),
            "storage_df_line": df_raw,
        }
