#!/usr/bin/env python3
"""cat_monitor 自检脚本（供会话/人快速定位问题）。

用法:
    ./.venv/bin/python src/selfcheck.py            # 离线自检（不调用 VLM、不动补光灯）
    ./.venv/bin/python src/selfcheck.py --online   # 额外探测 VLM 网关 /v1/models 与补光灯登录

检查项：进程/代码新鲜度、配置(.env)、RTSP 取帧与当前画面彩色状态（按昼夜预期判断）、
补光灯相机配置基线、数据库健康（pending/error/断档/今日统计）、日志近期告警。
每项输出 PASS / WARN / FAIL；有 FAIL 时退出码 1。
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sqlite3
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timedelta

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE) if os.path.basename(BASE) == "src" else BASE
sys.path.insert(0, BASE)

import main as m  # noqa: E402

RESULTS: list[tuple[str, str, str]] = []  # (level, name, detail)


def add(level: str, name: str, detail: str) -> None:
    RESULTS.append((level, name, detail))
    print(f"[{level:4}] {name}: {detail}")


def ok(name: str, detail: str) -> None:
    add("PASS", name, detail)


def warn(name: str, detail: str) -> None:
    add("WARN", name, detail)


def fail(name: str, detail: str) -> None:
    add("FAIL", name, detail)


# ---------------- 进程 / 代码 ----------------
def check_process() -> tuple[int | None, float | None]:
    try:
        out = subprocess.run(["pgrep", "-f", r"main\.py"], capture_output=True, text=True, timeout=5)
        pids = [int(x) for x in out.stdout.split()]
    except Exception as e:
        warn("进程", f"无法执行 pgrep: {e}")
        return None, None
    pids = [p for p in pids if p != os.getpid()]
    # pgrep -f 也会匹配到 tmux 启动命令，优先取真正的 python 进程
    real = []
    for p in pids:
        try:
            cmd = open(f"/proc/{p}/cmdline", "rb").read().replace(b"\0", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        if "python" in cmd and "tmux" not in cmd:
            real.append(p)
    if not real:
        fail("进程", f"未发现 main.py 的 python 进程（候选 pids={pids}，监控未运行）")
        return None, None
    pid = real[0]
    try:
        et = float(subprocess.run(["ps", "-o", "etimes=", "-p", str(pid)],
                                  capture_output=True, text=True, timeout=5).stdout.strip())
        start_ts = time.time() - et
        ok("进程", f"main.py 运行中 pid={pid} 已运行 {et/3600:.2f}h")
    except Exception:
        start_ts = None
        ok("进程", f"main.py 运行中 pid={pid}")
    try:
        out = subprocess.run(["tmux", "has-session", "-t", "cat_monitor"], capture_output=True)
        if out.returncode == 0:
            ok("tmux", "会话 cat_monitor 存在")
        else:
            warn("tmux", "会话 cat_monitor 不存在（进程可能不是 tmux 启动）")
    except Exception:
        pass
    return pid, start_ts


def check_code_freshness(start_ts: float | None) -> None:
    if start_ts is None:
        return
    mt = os.path.getmtime(os.path.join(BASE, "main.py"))
    if mt > start_ts + 1:
        warn("代码新鲜度", f"main.py 在进程启动后被修改过（进程启动 {datetime.fromtimestamp(start_ts):%m-%d %H:%M}，"
                          f"文件修改 {datetime.fromtimestamp(mt):%m-%d %H:%M}）→ 需要重启生效")
    else:
        ok("代码新鲜度", "进程启动时间晚于 main.py 修改时间")


# ---------------- 配置 ----------------
def check_config(cfg: m.Config) -> None:
    env_path = os.path.join(ROOT, ".env")
    if not os.path.isfile(env_path):
        fail("配置", ".env 不存在")
    else:
        ok("配置", f".env 存在（权限 {oct(os.stat(env_path).st_mode & 0o777)}）")
    required = {
        "rtsp_url": "CAT_RTSP_URL", "vlm_base_url": "CAT_VLM_BASE_URL",
        "vlm_api_key": "CAT_VLM_API_KEY", "tuya_access_id": "CAT_TUYA_ACCESS_ID",
        "tuya_access_secret": "CAT_TUYA_ACCESS_SECRET", "tuya_device_id": "CAT_TUYA_DEVICE_ID",
        "feishu_app_id": "CAT_FEISHU_APP_ID", "feishu_app_secret": "CAT_FEISHU_APP_SECRET",
        "feishu_chat_id": "CAT_FEISHU_CHAT_ID", "light_host": "CAT_LIGHT_HOST",
        "light_username": "CAT_LIGHT_USERNAME", "light_password": "CAT_LIGHT_PASSWORD",
        "light_key1": "CAT_LIGHT_KEY1", "light_key2": "CAT_LIGHT_KEY2",
    }
    missing = [k for k, _ in required.items() if not str(getattr(cfg, k, "") or "").strip()]
    if missing:
        fail("配置", "以下配置为空: " + ", ".join(required[k] for k in missing))
    else:
        ok("配置", "关键配置项齐全")


# ---------------- 摄像头 / 画面 ----------------
def fetch_frame(cfg: m.Config):
    import cv2
    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|fflags;nobuffer")
    cap = cv2.VideoCapture(cfg.rtsp_url)
    frame = None
    try:
        for _ in range(30):
            ret, f = cap.read()
            if ret and f is not None:
                frame = f
                break
            time.sleep(0.2)
    finally:
        cap.release()
    return frame


def check_frame(cfg: m.Config) -> None:
    try:
        frame = fetch_frame(cfg)
    except Exception as e:
        fail("RTSP", f"取帧异常: {e}")
        return
    if frame is None:
        fail("RTSP", "30 次内未取到有效帧（RTSP/go2rtc 异常）")
        return
    h, w = frame.shape[:2]
    ok("RTSP", f"取帧正常 {w}x{h}")
    metrics = m.frame_color_metrics(frame)
    is_color = metrics.channel_diff >= cfg.day_night_channel_diff and not m.is_green_ir_frame(metrics, cfg)
    desc = f"channel_diff={metrics.channel_diff:.2f} 绿占比={metrics.green_ratio:.3f} 色相集中度={metrics.hue_concentration:.3f}"
    if is_color:
        ok("画面色彩", f"真实彩色（{desc}）")
    else:
        ok("画面色彩", f"红外黑白（{desc}，暗光/夜间属正常；识别时会临时补光）")


# ---------------- 补光灯相机配置 ----------------
def check_light(cfg: m.Config, online: bool) -> None:
    if not cfg.enable_light or not cfg.light_host:
        warn("补光灯", "未启用或未配置 light_host")
        return
    lt = m.TplinkLight(cfg.light_host, cfg.light_username, cfg.light_password,
                       key1=cfg.light_key1, key2=cfg.light_key2)
    try:
        if not lt.login():
            fail("补光灯", f"登录 {cfg.light_host} 失败")
            return
        st = lt.snapshot()
    except Exception as e:
        fail("补光灯", f"无法读取相机配置 {cfg.light_host}: {e}")
        return
    ok("补光灯", f"相机配置: {st}")
    if st.get("wtl_type") != "auto":
        warn("补光灯", f"wtl_type={st.get('wtl_type')}（预期基线 auto）")
    elif st.get("smartwtl") != "manual":
        warn("补光灯", f"smartwtl={st.get('smartwtl')}（预期 manual，避免相机自动开白光常亮）")
    else:
        ok("补光灯", "灯光基线正常：wtl_type=auto + smartwtl=manual（白天自动彩色/夜间红外，白光仅识别时临时打开）")


# ---------------- VLM ----------------
def check_vlm(cfg: m.Config, online: bool) -> None:
    if not cfg.vlm_base_url:
        fail("VLM", "未配置 vlm_base_url")
        return
    if not online:
        ok("VLM", f"配置已填（{cfg.vlm_base_url}，模型 {cfg.vlm_model}；--online 可实测连通性）")
        return
    url = cfg.vlm_base_url.rstrip("/") + "/models"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {cfg.vlm_api_key}"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            body = r.read(300).decode("utf-8", "replace")
        ok("VLM", f"/models HTTP {r.status}: {body[:120]}")
    except Exception as e:
        fail("VLM", f"网关不可达 {url}: {e}")


# ---------------- 数据库 ----------------
def check_db(cfg: m.Config) -> None:
    path = cfg.db_path if os.path.isabs(cfg.db_path) else os.path.join(ROOT, cfg.db_path)
    if not os.path.isfile(path):
        fail("数据库", f"不存在: {path}")
        return
    try:
        c = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        c.row_factory = sqlite3.Row
        integ = c.execute("PRAGMA integrity_check").fetchone()[0]
        if integ != "ok":
            fail("数据库", f"integrity_check={integ}")
        else:
            ok("数据库", f"完整，大小 {os.path.getsize(path)/1e6:.1f}MB")
        now = time.time()
        last = c.execute("SELECT id, ts FROM detections ORDER BY id DESC LIMIT 1").fetchone()
        if last:
            age = now - last["ts"]
            if age > 3600:
                warn("数据库", f"最后一条识别记录已 {age/60:.0f} 分钟前（可能长时间无变化，或识别链路卡住）")
            else:
                ok("数据库", f"最后识别 {datetime.fromtimestamp(last['ts']):%m-%d %H:%M:%S}（{age:.0f}s 前）")
        pending = c.execute("SELECT count(*) FROM feedings WHERE pending=1").fetchone()[0]
        if pending:
            warn("数据库", f"有 {pending} 条 pending 投喂占位（若超 180s 未完成可能是崩溃残留）")
        errs = c.execute("SELECT count(*) FROM detections WHERE status='error' AND ts>?", (now - 7200,)).fetchone()[0]
        if errs:
            warn("数据库", f"近 2 小时有 {errs} 条识别 error")
        today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        nd = c.execute("SELECT count(*) FROM detections WHERE ts>=?", (today,)).fetchone()[0]
        nf = c.execute("SELECT count(*) FROM feedings WHERE ts>=? AND success=1", (today,)).fetchone()[0]
        ok("今日统计", f"识别 {nd} 条，成功投喂 {nf} 次（注意：会话报告数字应与这里一致）")
        c.close()
    except Exception as e:
        fail("数据库", f"检查异常: {e}")


# ---------------- 日志 ----------------
def check_day_history(cfg: m.Config) -> None:
    """回看今天识别帧的色彩分布（仅统计，不按时间窗口判定）。"""
    path = os.path.join(ROOT, "log.log")
    if not os.path.isfile(path):
        return
    today = datetime.now().strftime("%Y-%m-%d")
    pat = re.compile(r"^(\d{4}-\d{2}-\d{2}) .*?(原图已是彩色|原图不是真实彩色)")
    color = ir = 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            mt = pat.match(line)
            if not mt or mt.group(1) != today:
                continue
            if mt.group(2) == "原图已是彩色":
                color += 1
            else:
                ir += 1
    if color + ir == 0:
        return
    ok("色彩历史", f"今天识别帧: 彩色 {color} 次 / 红外需补光 {ir} 次")


def check_logs() -> None:
    path = os.path.join(ROOT, "log.log")
    if not os.path.isfile(path):
        warn("日志", "log.log 不存在")
        return
    cutoff = datetime.now() - timedelta(hours=2)
    pat = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")
    hits = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            mt = pat.match(line)
            if not mt:
                continue
            try:
                ts = datetime.strptime(mt.group(1), "%Y-%m-%d %H:%M:%S")
            except ValueError:
                continue
            if ts >= cutoff and ("ERROR" in line or "WARNING" in line or "Traceback" in line):
                hits.append(line.strip())
    if hits:
        warn("日志", f"近 2 小时有 {len(hits)} 条告警/错误，最后 3 条:")
        for h in hits[-3:]:
            print("        " + h[:200])
    else:
        ok("日志", "近 2 小时无 ERROR/WARNING")


def main_cli(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--online", action="store_true", help="额外探测 VLM /models 与补光灯登录")
    args = ap.parse_args(argv)
    cfg = m.Config.from_env()
    print(f"=== cat_monitor 自检 {datetime.now():%Y-%m-%d %H:%M:%S} ===")
    pid, start_ts = check_process()
    check_code_freshness(start_ts)
    check_config(cfg)
    check_frame(cfg)
    check_light(cfg, args.online)
    check_vlm(cfg, args.online)
    check_db(cfg)
    check_day_history(cfg)
    check_logs()
    n_fail = sum(1 for l, _, _ in RESULTS if l == "FAIL")
    n_warn = sum(1 for l, _, _ in RESULTS if l == "WARN")
    print(f"\n=== 汇总: PASS {len(RESULTS)-n_fail-n_warn} / WARN {n_warn} / FAIL {n_fail} ===")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main_cli())
