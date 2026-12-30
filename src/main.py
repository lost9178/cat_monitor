"""猫屋监控（单文件版）。

流程：RTSP 取流 -> 每 10 秒移动侦测一次 -> 画面有变化才调一次 VLM 识别
     -> 有「明确的、正站在接粮碗边」的名单里的特定猫且碗空 -> 投喂一次 + 飞书通知一次
     -> 该只特定猫进入独立冷却（特定猫/各猫描述/冷却在 src/config.py，当前各猫 1 小时）。

关键设计：**是否投喂只看数据库**。
    - 冷却状态由 feedings 表里「该只特定猫」最后一次成功投喂记录推出，进程里
      没有任何「上次喂于何时」的变量，重启 / 多开进程都不会重复投喂；
      每只特定猫独立冷却，喂了白狸花不会挡住奶牛；
    - 投喂名额用 reserve_feed() 在 BEGIN IMMEDIATE 事务里原子占位，
      即使程序在「已下发命令、还没写结果」时被 kill，也不会再喂一次；
    - 识别照常进行，只有「本次识别到的特定猫」在其冷却期内才跳过投喂。

用法:
    python3 main.py                      # 后台运行，不弹窗
    python3 main.py -s                   # 带预览窗口（按 q 只关预览，后台继续）
    python3 main.py --dry-run            # 只识别不投喂
    python3 main.py --stats              # 看数据库统计后退出
    python3 main.py --history 20         # 最近 20 条识别与投喂记录
    python3 main.py --recognize 图.jpg   # 单张图识别一次（调试）
    python3 main.py --verify ID          # 用校验模型重新识别某条已保存记录（不投喂）
    python3 main.py --verify-latest 5    # 校验最近 5 条带猫记录（多模型结果存 model_inferences 表）
    python3 main.py --model-results ID   # 查看某条记录各模型的推理结果
    python3 main.py --test-feed          # 立即投喂一次（调试）
    python3 main.py --test-feishu        # 发一条测试飞书消息（含图片）

部署运行时只使用一个 VLM 模型（CAT_VLM_MODEL）；多模型只用于离线校验。
特定猫、各猫描述、各只猫冷却时间在 src/config.py。
环境变量（CAT_ 前缀，对应下面 Config 的字段名；密钥/URL 可写在项目根目录 .env 里，见 src/.env.example）:
    CAT_RTSP_URL / CAT_VLM_MODEL / CAT_TUYA_ACCESS_ID / CAT_TUYA_ACCESS_SECRET
    CAT_TUYA_DEVICE_ID / CAT_FEISHU_APP_ID / CAT_FEISHU_APP_SECRET
    CAT_FEISHU_CHAT_ID / CAT_LIGHT_HOST / CAT_LIGHT_USERNAME / CAT_LIGHT_PASSWORD
    CAT_LIGHT_KEY1 / CAT_LIGHT_KEY2 / CAT_FEED_COOLDOWN_SECONDS ...
"""

from __future__ import annotations

import argparse
import base64
import glob
import hashlib
import hmac
import json
import logging
import os
import queue
import re
import signal
import sqlite3
import sys
import threading
import time
import urllib.error
import uuid
import urllib.request
from dataclasses import dataclass, field, fields
from typing import Any

import cv2
import numpy as np
from openai import OpenAI, RateLimitError

from config import (
    CAT_ALIASES,
    CAT_DESC,
    CAT_LIST,
    COOLDOWN_SECONDS,
    DEFAULT_COOLDOWN_SECONDS,
    OTHER_CAT,
    UNKNOWN_CAT,
    VERIFY_MODELS,
)

# 供 prompt 使用的排版文本；PROMPT_DAY 里的 __CAT_DESC_TEXT__ 稍后替换。
CAT_DESC_TEXT = "\n".join(f"     - {d}" for d in CAT_DESC)

PROMPT_DAY = """你是猫屋监控的识别模块。图片来自摄像头，当前是彩色画面（白天自然光，或夜间刚开的白光补光灯）。
只看这张图，回答：
1. cat_confirmed：画面里是否"明确"有一只真实的猫（而不是狗或其它动物）。这一项最关键，务必严格：
   - 只有看清猫的典型特征（尖三角耳、短吻、明显长胡须、猫脸与猫体型、细长尾巴）才可为 true；
   - 狗一律为 false——包括垂耳/半垂耳、长吻、大鼻子、粗壮身躯、短粗尾巴；即使毛色像白猫/奶牛猫也绝不能当成猫；
   - 只要无法明确区分猫和狗，或只是"疑似/看起来像/猫形物体"，一律为 false。宁可漏判，绝不把狗认成猫；
2. cat_count：明确是猫的数量（没有或只是疑似就写 0）；
3. dog_present：画面里有没有狗（不论远近、大小、在做什么）。看到狗就填 true；确实没有狗才填 false。这一项用于拦住「狗在吃、猫在别处」的误投喂，看到狗必须如实填 true；
4. cat_name：如果有猫，判断画面里「cat_at_bowl=true 的那只猫」是不是下面这几只「特定的猫」之一。
   这里不是按品种归类——同一品种/花色的另一只猫不算，必须逐条核对每只猫的描述：
__CAT_DESC_TEXT__
   判定要求（务必严格，这是能否投喂的唯一依据）：
   - 只判断 cat_at_bowl=true 的那一只猫；画面里有多只猫时，不要把它们混在一起判断；
   - 只有画面里那只猫的外型与某一只的描述逐条相符，才填那一只的名字；
   - 如果画面里的猫只是和某只同品种/同花色，但特征对不上（例如另一只奶牛猫、另一只白猫、另一只白狸花），一律填"其它猫"；
   - 拿不准、看不清、被遮挡、分不清是哪只，一律填"其它猫"，绝对不要猜；
   - 只能填这四个值之一：白狸花、奶牛、白猫、其它猫，不要自己造词。"无猫"不是名字，画面没猫就按 cat_confirmed=false 处理；
5. cat_at_bowl：第 4 条判出的那只猫，此刻是否正「站在自动喂食机自带的接粮碗边、低头在碗里吃、或正要靠近这个碗」。这一项决定要不要投喂，务必严格：
   - 只有这只猫的身体确实在碗的正上方或紧贴碗沿（正在吃 / 正要吃）才为 true；
   - 猫在画面别处（远处、别的角落、旁边的桶或墙边、只露出半个身子、被别的东西挡住）一律 false——哪怕它确实是猫、是名单里的特定猫；
   - 分不清是哪只动物在碗边、或碗边站着的是狗，一律 false。宁可漏喂，绝不喂给没在吃的猫；
6. cat_confidence：对"这确实是猫"的判断把握（0~1），"疑似/像猫"应明显低于 0.6；
7. food_prob：画面里那台带盖、机身缠着白色布条固定的自动喂食机「自带的接粮碗」（机器正下方、猫实际吃到粮的那个碗）里现在有没有猫粮的概率（0~1）：能看到明显颗粒状猫粮就接近 1；碗空、只有残渣/水/污渍就接近 0。注意：只判断机器自带的这个碗，不要把机器顶盖/储粮仓算进去，也不要看右下角的红色小碗或远处的浅盘；若看到猫正低头在这个碗里进食，说明碗里有粮，food_prob 应大于 0.5。碗里有粮就不投喂、没粮才投喂，请据实判断。

只输出一个 JSON 对象，不要输出 JSON 以外的任何文字。字段与类型如下（尖括号是占位说明，必须换成你按画面判断的真实值）：
{"cat_confirmed": <true或false>, "cat_count": <整数>, "dog_present": <true或false>, "cat_name": "<白狸花/奶牛/白猫/其它猫之一>", "cat_at_bowl": <true或false>, "cat_confidence": <0~1小数>, "food_prob": <0~1小数>, "reason": "<简短理由>"}
没有猫、是狗/其它动物或只是疑似时 cat_confirmed 为 false、cat_count 为 0、cat_name 为 ""、cat_confidence 为 0；dog_present / cat_at_bowl 一律按画面实况填。
"""

TRAY_PROBE_PROMPT = """这是猫屋监控画面。请先找到画面里那台「带盖子的自动喂食机」——较高的白色圆柱形机身、顶部有盖子，机身中部缠绕着白色布条/胶带固定（这是它最显著的识别特征，注意摄像头会移动，位置每次不同）。
关键：这台机器底部自带一个接粮碗，猫从这个碗里吃粮。请只判断这个「机器自带的碗」里现在有没有猫粮。

严格区分，别认错容器：
- 机器自带的碗：紧贴那台带盖机器底部、白色/灰色的圆碗，和机器是一体的
- 红色小碗、地上其它颜色的盆/盘：都是独立容器，不是机器自带的，不要看它们
- 机器顶部的盖子/储粮仓：不算碗

判断「现在碗里有没有猫能正常吃的粮」——只有尚未被吃掉的、完整的猫粮才算；吃剩的残渣不算。
- 碗里有明显颗粒状猫粮 → has_food=true
- 碗空、只有残渣/水/污渍 → has_food=false

只输出 JSON：{"machine_found":true/false,"bowl_box":[x1,y1,x2,y2],"has_food":true/false,"detail":"碗里实际看到什么"}"""

PROMPT_DAY = PROMPT_DAY.replace("__CAT_DESC_TEXT__", CAT_DESC_TEXT)


# 特定猫 -> 冷却秒数（来自 config.py）
CAT_COOLDOWN_MAP: dict[str, float] = {
    b: float(COOLDOWN_SECONDS.get(b, DEFAULT_COOLDOWN_SECONDS)) for b in CAT_LIST
}
DEFAULT_COOLDOWN: float = float(DEFAULT_COOLDOWN_SECONDS)


class InvalidModelOutput(Exception):
    """模型返回了空/无法解析的输出（如 `{}`），不应被当作「没有猫」静默接受。"""

logger = logging.getLogger("catmon")


# ======================================================================
# 配置
# ======================================================================

# 目录结构：<项目根>/{src,snapshots,.venv,其它}；.env 与 monitor.db 在项目根，
# 代码在 src/。这里的路径都相对 src/main.py 的上一级解析，不依赖当前工作目录。
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SRC_DIR) if os.path.basename(SRC_DIR) == "src" else SRC_DIR
DEFAULT_DB_PATH = os.path.join(PROJECT_ROOT, "monitor.db")
DEFAULT_SNAPSHOT_DIR = os.path.join(PROJECT_ROOT, "snapshots")

# 密钥与 URL 统一放在项目根目录的 .env 里（见 src/.env.example），由 load_dotenv() 载入；
# 真实环境变量优先级高于 .env。下面这些默认值只保留非敏感项，缺失时留空。
# 摄像头经本机 go2rtc 转发（Docker 只映射 127.0.0.1:8554）。注意 go2rtc 有两套密码：
# API(1984) 用 api.username/password，RTSP(8554) 用 rtsp.username/password，两者不同。
DEFAULT_RTSP_URL = ""
DEFAULT_VLM_BASE_URL = ""
DEFAULT_VLM_API_KEY = ""
# 部署运行时只用一个 VLM 模型（CAT_VLM_MODEL）；多模型仅用于离线校验（见 config.py 的 VERIFY_MODELS）。
DEFAULT_VLM_MODEL = "MiniCPM-V-4.7-35B-A3B"

# 涂鸦 IoT 开发者凭据（智能喂食器），region=cn 时域名是 openapi.tuyacn.com
DEFAULT_TUYA_ACCESS_ID = ""
DEFAULT_TUYA_ACCESS_SECRET = ""
DEFAULT_TUYA_DEVICE_ID = ""

# 飞书「自建应用机器人」（不是群自定义机器人 webhook）。
# 换掉 webhook 的原因：webhook 只能发文本，图片要先上传拿 image_key，
# 而上传接口只认应用身份（tenant_access_token）。改成应用机器人后
# 一条消息里可以同时带文字和抓拍图片。
DEFAULT_FEISHU_APP_ID = ""
DEFAULT_FEISHU_APP_SECRET = ""
DEFAULT_FEISHU_CHAT_ID = ""
FEISHU_OPEN_BASE = "https://open.feishu.cn/open-apis"


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return default if value is None or value.strip() == "" else value.strip()


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(float(_env(name, str(default))))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = _env(name, "1" if default else "0").lower()
    return raw in {"1", "true", "yes", "on", "y"}


DOTENV_PATH = os.path.join(PROJECT_ROOT, ".env")


def load_dotenv(path: str | None = None) -> None:
    """把项目根目录 .env 的 KEY=VALUE 载入 os.environ；已存在的环境变量优先，不覆盖。"""
    target = path or DOTENV_PATH
    try:
        with open(target, encoding="utf-8") as f:
            lines = f.readlines()
    except OSError:
        return
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


def parse_model_list(raw: str) -> list[str]:
    """把 "a,b , c" 形式的模型列表拆成 ["a","b","c"]（去空、去重保序）。"""
    seen = []
    for item in (raw or "").split(","):
        name = item.strip()
        if name and name not in seen:
            seen.append(name)
    return seen


@dataclass
class Config:
    """运行配置。所有时间单位都是秒。"""

    # ---------- 摄像头 ----------
    rtsp_url: str = DEFAULT_RTSP_URL
    preview_interval: float = 0.1  # 预览推流间隔
    show_preview: bool = False

    # ---------- VLM ----------
    vlm_base_url: str = DEFAULT_VLM_BASE_URL
    vlm_api_key: str = DEFAULT_VLM_API_KEY
    vlm_model: str = DEFAULT_VLM_MODEL
    vlm_mime: str = "image/jpeg"
    vlm_timeout: float = 120.0
    vlm_max_retries: int = 1
    # 网关 429 限流时先短暂重试；仍失败就降级到备用模型（猫可能等不了几十秒）
    vlm_rate_limit_retries: int = 1
    vlm_rate_limit_backoff: float = 5.0  # 每次重试递增的退避基数
    # 模型偶发返回空 JSON/无法解析时的重试次数（仍失败就降级到 fallback）
    vlm_invalid_output_retries: int = 2
    # 主模型限流重试用尽后依次降级的备用模型（逗号分隔）。
    # 部署运行不需要多个模型：默认留空，只用 CAT_VLM_MODEL 单个模型；
    # 多模型对比请用 --verify / --verify-latest（见 config.py 的 VERIFY_MODELS）。
    vlm_fallback_models: str = ""

    # ---------- 判定阈值 ----------
    # 「画面里有猫」: 猫数量 >= 1 且 cat_confidence >= 该阈值
    cat_confidence_threshold: float = 0.6
    # 自动喂食机食槽（猫吃到粮的敞口盘）没粮才投喂：food_prob < 该阈值视为空槽。
    # 涂鸦设备不上报余粮，只能靠 VLM 看食槽；prompt 已明确只看食槽、不看储粮仓。
    food_empty_threshold: float = 0.5
    # 自动喂食机「自带的接粮碗」裁剪框（0-1000 归一化坐标）。
    # 机器在画面左侧，自带的碗在机器正下方（左下角）；这是猫实际吃到粮的容器。
    # 经网格法+坐标法+裁剪验证三方确认；右下角红碗/远处浅盘都不是判断对象。
    tray_crop: tuple[int, int, int, int] = (132, 762, 256, 975)
    tray_probe_enabled: bool = True
    # 特定猫必须从 CAT_LIST 固定列表里选；不在列表/认不出一律"未知"，未知不投喂。
    # 各特定猫独立冷却，真实取值由 config.py 的 COOLDOWN_SECONDS / DEFAULT_COOLDOWN_SECONDS 决定（当前统一 1 小时）；
    # 这两个字段只是兼容旧配置的兜底，与之保持一致。
    white_cat_cooldown_seconds: float = 3600.0   # 白猫 1 小时（兜底）
    other_cat_cooldown_seconds: float = 3600.0   # 其它猫 1 小时（兜底）

    # ---------- 移动侦测 ----------
    sample_interval: float = 10.0  # 每 10 秒侦测一次，不做逐帧检测
    motion_width: int = 320  # 侦测用的缩略宽度
    motion_trigger_ratio: float = 0.006  # 前景像素占比超过该值算「有移动」
    motion_pixel_threshold: int = 25  # 帧差二值化阈值
    settle_timeout: float = 6.0  # 触发后等画面静止的最长时间
    settle_quiet_seconds: float = 0.8  # 画面静止持续这么久才取帧
    settle_quiet_ratio: float = 0.002  # 低于该值算「画面已静止」
    min_recognize_interval: float = 20.0  # 两次识别之间的最小间隔

    # ---------- 冷却 ----------
    # 兼容旧字段：仅作为没有特定猫信息时（如 --test-feed）的兜底冷却。
    # 正常投喂的冷却时长由特定猫决定（见 white_cat_cooldown_seconds / other_cat_cooldown_seconds）。
    feed_cooldown_seconds: float = 3600.0

    # ---------- 昼夜判定 ----------
    # 三通道平均互差(channel_diff)低于该值判定为"红外夜视(黑白)画面"。
    # 统计全部快照：所有彩色图的 channel_diff 最低 7.04，没有一张 <7。
    # 两处用途：1) 给识别结果打「夜视/彩色」标签（写库、快照文件名、飞书通知）；
    #           2) 决定这轮要不要开补光灯——画面已经是彩色就不开（见 _capture_lit_frame）。
    day_night_channel_diff: float = 7.0
    # ---------- 存储 ----------
    db_path: str = DEFAULT_DB_PATH
    snapshot_dir: str = DEFAULT_SNAPSHOT_DIR
    save_snapshots: bool = True

    # ---------- 涂鸦 ----------
    tuya_access_id: str = DEFAULT_TUYA_ACCESS_ID
    tuya_access_secret: str = DEFAULT_TUYA_ACCESS_SECRET
    tuya_device_id: str = DEFAULT_TUYA_DEVICE_ID
    tuya_region: str = "cn"
    tuya_feed_command: str = "manual_feed"
    tuya_timeout: float = 20.0

    # ---------- 飞书 ----------
    # 飞书自建应用机器人：app_id/app_secret 换 token，chat_id 决定发到哪个群
    feishu_app_id: str = DEFAULT_FEISHU_APP_ID
    feishu_app_secret: str = DEFAULT_FEISHU_APP_SECRET
    feishu_chat_id: str = DEFAULT_FEISHU_CHAT_ID
    feishu_timeout: float = 10.0

    # ---------- 补光灯（仅在画面是红外黑白时临时开白光，取完帧立刻恢复） ----------
    # 流程：当前帧本来就是彩色 -> 不开灯，直接用这一帧识别（白天走这条，不动设备配置）
    #       当前帧是红外黑白   -> 开白光 -> 等画面切到「开灯后的彩色新帧」-> 用该帧识别
    #                             -> finally 精确恢复开灯前的灯状态（失败重试 3 次）。
    # 灯配置是永久写入设备，必须可靠恢复，否则灯会一直亮着。
    # 之所以要照顾"彩色"，是因为夜间红外画面里白猫/白狸花与灰白物体的区分度很差，
    # 补光后彩色画面的特定猫与盆粮判定明显更准。
    enable_light: bool = True
    light_host: str = ""
    light_username: str = ""
    light_password: str = ""
    # TP-Link orgAuthPwd 混淆密钥（来自设备 web 前端 class.js），放在 .env
    light_key1: str = ""
    light_key2: str = ""
    # 开灯后最多等多久拿到「真实彩色新帧」（白光上电 + 摄像头退出红外 + 自动白平衡）
    # 实测冷态（摄像头本来在红外模式）要 8.5s 才出现第一帧真实彩色：
    # 0~6.8s 还是红外灰，6.9~8.4s 是绿色偏色的中间态。这里给到 18s 留足余量。
    light_settle_seconds: float = 18.0
    # 开灯后至少等这么久再取帧：帧版本号只能证明「这是新帧」，不能证明摄像头
    # 已经退出红外模式。实测冷态最短 8.5s，取 8.0s 作下限（再由绿色偏色判定兜底）。
    light_min_settle_seconds: float = 8.0
    # 灯光只按画面实际色彩触发（见 _capture_lit_frame），不按时间/时段切换。
    # ---------- 红外/彩色判定的补充阈值 ----------
    # 摄像头开灯后不会立刻退出红外，中间态是「绿色偏色」：通道差能到 25~90，
    # 比真实彩色还大，只靠 channel_diff 完全分辨不出来，因此加了三条并列判据
    # （详细说明见 is_green_ir_frame）。阈值是全量 1778 帧快照离线标定的：
    # 白天真实彩色 903 帧零误判，夜间 591 帧里 441 帧判为偏色红外。
    green_ir_green_advantage: float = 1.15     # 绿通道 / ((红+蓝)/2)
    green_ir_green_ratio: float = 0.40         # 绿色像素占比
    green_ir_hue_concentration: float = 0.72   # 与绿色占比配合使用
    green_ir_solo_hue_concentration: float = 0.90  # 近单色画面（紫/品红夜视）
    green_ir_solo_saturation: float = 0.20         # 近单色判据的饱和度下限

    # ---------- 其他 ----------
    dry_run: bool = False  # 只识别不投喂（也不写投喂记录）
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> "Config":
        """从环境变量（含 .env）构造配置，未设置的取 dataclass 默认值。"""
        load_dotenv()
        kwargs = {}
        for f in fields(cls):
            name = "CAT_" + f.name.upper()
            if name not in os.environ:
                continue
            default = f.default
            if isinstance(default, bool):
                kwargs[f.name] = _env_bool(name, default)
            elif isinstance(default, int):
                kwargs[f.name] = _env_int(name, default)
            elif isinstance(default, float):
                kwargs[f.name] = _env_float(name, default)
            else:
                kwargs[f.name] = _env(name, str(default))
        cfg = cls(**kwargs)
        # 相对路径一律相对项目根解析，避免依赖 cwd
        for attr in ("db_path", "snapshot_dir"):
            val = getattr(cfg, attr)
            if val and not os.path.isabs(val):
                setattr(cfg, attr, os.path.join(PROJECT_ROOT, val))
        # 冷却时长以 config.py 为准
        cfg.white_cat_cooldown_seconds = CAT_COOLDOWN_MAP.get("白猫", DEFAULT_COOLDOWN)
        cfg.other_cat_cooldown_seconds = DEFAULT_COOLDOWN
        return cfg

    def cat_cooldown_map(self) -> dict[str, float]:
        """特定猫 -> 冷却秒数（来自 config.py）。"""
        return dict(CAT_COOLDOWN_MAP)




# ======================================================================
# 图像小工具
# ======================================================================

def resize(frame, scale: int = 2):
    """按整数倍缩小，用于预览和送模型。"""
    h, w = frame.shape[:2]
    return cv2.resize(frame, (w // scale, h // scale), interpolation=cv2.INTER_AREA)


def to_model_frame(frame, max_side: int = 0):
    """送 VLM 的帧：限制长边上限，但绝不主动降分辨率。

    之前用 resize(frame) 把 640x480 砍到 320x240，白猫的黑斑/奶牛的
    胸口白色全部糊掉，实测同一张图 320x240 判成"狗"、640x480 判成"白猫"。
    毛色判定依赖细节，所以这里保持原始分辨率（仅在超过 max_side 时才缩）。
    """
    if frame is None or frame.size == 0:
        return frame
    h, w = frame.shape[:2]
    if max_side and max(h, w) > max_side:
        s = max_side / float(max(h, w))
        return cv2.resize(frame, (max(1, int(w * s)), max(1, int(h * s))),
                          interpolation=cv2.INTER_AREA)
    return frame


def encode_jpeg(frame, quality: int = 90) -> bytes | None:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return buf.tobytes() if ok else None


def to_gray_thumb(frame, width: int = 320):
    """转灰度并按宽度缩放（等比）。缩放后统一尺寸，避免不同分辨率帧无法相减。"""
    if frame is None or frame.size == 0:
        return None
    h, w = frame.shape[:2]
    if w <= 0 or h <= 0:
        return None
    scale = width / float(w)
    new_w = max(2, int(round(w * scale)))
    new_h = max(2, int(round(h * scale)))
    new_w -= new_w % 2
    new_h -= new_h % 2
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    return cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)


def channel_diff(frame) -> float:
    """三通道平均互差：彩色画面很大，红外夜视的黑白画面接近 0。"""
    if frame is None or frame.ndim != 3 or frame.shape[2] < 3:
        return 0.0
    diff = frame.max(axis=2).astype(np.int16) - frame.min(axis=2).astype(np.int16)
    return float(diff.mean())


@dataclass
class ColorMetrics:
    """一帧画面的色彩统计，用于「彩色 / 红外黑白 / 绿色偏色红外」三分类。"""

    channel_diff: float = 0.0        # 三通道平均互差
    green_ratio: float = 0.0         # 绿色像素(H 35~95 且 S>=30)占比
    hue_concentration: float = 0.0   # 高饱和像素的色相圆周集中度(0~1)
    green_advantage: float = 1.0     # G / ((R+B)/2)
    saturation_mean: float = 0.0     # 平均饱和度(0~1)
    valid: bool = False

    def describe(self) -> str:
        """一行日志用的完整指标。"""
        return (
            "channel_diff=%.2f 绿色占比=%.3f 色相集中度=%.3f 绿通道优势=%.3f 平均饱和度=%.3f"
            % (self.channel_diff, self.green_ratio, self.hue_concentration,
               self.green_advantage, self.saturation_mean)
        )


# ---------- 绿色偏色红外判定 ----------
# 阈值是拿全量快照（1778 帧 *_day.jpg）离线标定出来的，不是拍脑袋：
#   真实彩色（白天 07-16 点 903 帧）: 绿色占比 max 0.262、绿通道优势 max 1.039、
#                                    色相集中度 max 0.962（但那些是低饱和灰场景）
#   绿色偏色红外（夜间）           : 绿色占比中位 0.7+、绿通道优势常 1.5~6.7、
#                                    色相集中度 0.93~0.99
# 用下面的组合规则：白天误判 0/903 帧，夜间 441/591 帧判为红外。
# 代价不对称，所以宁可判成红外：误判成红外只是多开一次灯、多用补光帧（那张是
# 真彩色，识别照样准）；误判成彩色会让 VLM 用彩色口径识别，影响判断。
GREEN_IR_GREEN_ADVANTAGE = 1.15      # 绿通道 / ((红+蓝)/2) 超过它 -> 绿色偏色
GREEN_IR_GREEN_RATIO = 0.40          # 绿色像素占比
GREEN_IR_HUE_CONCENTRATION = 0.72    # 与上一项配合：占比够大且色相够集中
GREEN_IR_SOLO_HUE_CONCENTRATION = 0.90   # 近单色画面（紫/品红夜视、重绿偏色）
GREEN_IR_SOLO_SATURATION = 0.20          # 配合上一项，避免误伤低饱和的灰白场景


def _ir_thresholds(cfg):
    """从 Config 取阈值；cfg 为 None 时用模块默认值，便于离线脚本单独调用。"""
    if cfg is None:
        return (GREEN_IR_GREEN_ADVANTAGE, GREEN_IR_GREEN_RATIO,
                GREEN_IR_HUE_CONCENTRATION, GREEN_IR_SOLO_HUE_CONCENTRATION,
                GREEN_IR_SOLO_SATURATION)
    return (cfg.green_ir_green_advantage, cfg.green_ir_green_ratio,
            cfg.green_ir_hue_concentration, cfg.green_ir_solo_hue_concentration,
            cfg.green_ir_solo_saturation)


def frame_color_metrics(frame) -> ColorMetrics:
    """计算一帧的色彩指标。指标对缩放稳定（实测 640x480 与 320x240 结果一致）。

    三个指标缺一不可，因为单一指标都会被真实彩色画面误伤：
      - channel_diff：只能区分「纯黑白红外」，摄像头刚开补光灯时画面已经被染绿，
        通道差可以到 25~90，比真实彩色还大，完全没法用它判断。
      - hue_concentration：有颜色像素的色相是否几乎只有一个方向。绿色红外
        几乎全部落在绿色附近 -> 0.93~0.99；真实彩色场景多色 -> 0.25~0.85。
        单看它会误伤低饱和灰场景（色相接近随机但噪声会让它虚高），因此要配
        合 green_ratio 或 saturation_mean 一起用。
      - green_ratio / green_advantage：绿色像素占比与绿通道相对红蓝的强度。
    """
    m = ColorMetrics()
    if frame is None or frame.ndim != 3 or frame.shape[2] < 3 or frame.size == 0:
        return m
    m.channel_diff = channel_diff(frame)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0].astype(np.float32)
    sat = hsv[:, :, 1].astype(np.float32)
    m.green_ratio = float(((hue >= 35.0) & (hue <= 95.0) & (sat >= 30.0)).mean())
    m.saturation_mean = float(sat.mean() / 255.0)
    mask = sat > 38.25               # 0.15*255，只统计有颜色的像素，别让灰面稀释集中度
    n = int(mask.sum())
    if n >= 1000:                    # 有颜色像素太少时集中度没有统计意义，保持 0
        ang = hue[mask] / 180.0 * 2.0 * np.pi
        m.hue_concentration = float(np.hypot(np.cos(ang).mean(), np.sin(ang).mean()))
    b = frame[:, :, 0].astype(np.float32)
    g = frame[:, :, 1].astype(np.float32)
    r = frame[:, :, 2].astype(np.float32)
    rb = float((r.mean() + b.mean()) / 2.0)
    m.green_advantage = float(g.mean() / rb) if rb > 1e-6 else 1.0
    m.valid = True
    return m


def is_green_ir_frame(m: ColorMetrics, cfg=None) -> bool:
    """判断这帧是不是「还没退出红外的偏色画面」。

    背景：开白光后摄像头并不会立刻退出红外模式。实测冷态要 ~8.5s：
    前 6.8s 画面仍是红外灰（channel_diff≈0），之后是绿色偏色的中间态
    （channel_diff 25~90、绿色占比 0.67~0.97、色相集中度 0.97~0.99），
    到 +8.5s 才出现真正的彩色帧。旧规则只看 channel_diff>=7，会把整个
    偏色中间态当成彩色：用错的 prompt、颜色比例算错，于是把狸花猫误判成
    白狸花/白猫并错误投喂（12-12 19:29 那次就是这么错的）。

    三条并列条件，命中任一即判为偏色红外：
      1) 绿通道明显压过红蓝均值 —— 绿色偏色最直接的证据；
      2) 绿色像素占多数 且 色相高度集中 —— 偏色较轻、绿通道优势不够时的兜底；
      3) 近单色画面 且 饱和度不低 —— 紫/品红夜视帧（绿通道优势反而很低，
         比如 12-12 20:38 那帧只有 0.485、绿色占比 0，只能靠这条抓）。
         加饱和度下限是为了不误伤低饱和的灰白真实场景。
    """
    if not m.valid:
        return False
    (ga_th, g_th, hc_th, solo_hc_th, solo_ms_th) = _ir_thresholds(cfg)
    if m.green_advantage >= ga_th:
        return True
    if m.green_ratio >= g_th and m.hue_concentration >= hc_th:
        return True
    return m.hue_concentration >= solo_hc_th and m.saturation_mean >= solo_ms_th


def frame_is_color(frame, cfg=None, channel_diff_threshold: float = 7.0) -> bool:
    """这帧能不能当「真实彩色」用：通道差够大，且不是偏色红外。"""
    m = frame_color_metrics(frame)
    if not m.valid or m.channel_diff < channel_diff_threshold:
        return False
    return not is_green_ir_frame(m, cfg)


def is_night_frame(frame, cfg=None, threshold: float = 7.7) -> bool:
    """通道差低于阈值、或是偏色红外 → 都按「红外夜视」处理。"""
    return not frame_is_color(frame, cfg, threshold)


def green_ir_reason(m: ColorMetrics, cfg=None) -> str:
    """把判为偏色红外的具体原因写成一句话，便于看日志定位是哪条规则命中的。"""
    if not m.valid:
        return "指标无效"
    (ga_th, g_th, hc_th, solo_hc_th, solo_ms_th) = _ir_thresholds(cfg)
    if m.green_advantage >= ga_th:
        return "绿通道优势%.3f>=%.3f" % (m.green_advantage, ga_th)
    if m.green_ratio >= g_th and m.hue_concentration >= hc_th:
        return "绿色占比%.3f>=%.3f且色相集中度%.3f>=%.3f" % (
            m.green_ratio, g_th, m.hue_concentration, hc_th)
    if m.hue_concentration >= solo_hc_th and m.saturation_mean >= solo_ms_th:
        return "近单色画面(色相集中度%.3f>=%.2f,平均饱和度%.3f>=%.2f)" % (
            m.hue_concentration, solo_hc_th, m.saturation_mean, solo_ms_th)
    return "不满足偏色条件"


def frame_is_valid(frame, min_std: float = 8.0) -> bool:
    """刚连上 RTSP 时 HEVC 缺少关键帧，会解出整片均匀的灰色废帧。

    这种帧既没法预览也没法送进模型，用灰度标准差把它筛掉。
    """
    if frame is None or frame.size == 0:
        return False
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    return float(gray.std()) >= min_std


# ======================================================================
# 移动侦测
# ======================================================================

@dataclass
class MotionReading:
    """一次采样的结果。"""

    ratio: float  # 变化像素占比
    changed: bool  # 是否超过触发阈值
    has_baseline: bool  # 是否已有基准帧（第一帧总是 False）


class MotionDetector:
    """灰度缩略图 + 帧差分的移动侦测器。

    不做逐帧检测：调用方每 N 秒（默认 10 秒）喂一帧进来，这里把它缩成灰度
    缩略图，和「基准帧」做绝对差 + 二值化 + 形态学去噪，算出变化像素占比。
    """

    def __init__(
        self,
        width: int = 320,
        trigger_ratio: float = 0.006,
        pixel_threshold: int = 25,
        kernel_size: int = 5,
    ):
        if width < 16:
            raise ValueError("width 太小")
        if not 0.0 < trigger_ratio <= 1.0:
            raise ValueError("trigger_ratio 必须在 (0, 1] 内")
        self.width = width
        self.trigger_ratio = trigger_ratio
        self.pixel_threshold = pixel_threshold
        self.kernel = np.ones((kernel_size, kernel_size), np.uint8)
        self._baseline = None

    # ---------- 基准帧 ----------
    @property
    def has_baseline(self) -> bool:
        return self._baseline is not None

    def set_baseline(self, frame) -> bool:
        thumb = to_gray_thumb(frame, self.width)
        if thumb is None:
            return False
        self._baseline = thumb
        return True

    def reset(self) -> None:
        self._baseline = None

    # ---------- 采样 ----------
    def measure(self, frame) -> MotionReading:
        """和基准帧比较，不修改基准帧。"""
        thumb = to_gray_thumb(frame, self.width)
        if thumb is None:
            return MotionReading(ratio=1.0, changed=False, has_baseline=self.has_baseline)
        if self._baseline is None:
            return MotionReading(ratio=1.0, changed=False, has_baseline=False)
        if thumb.shape != self._baseline.shape:
            # 分辨率变了（重连/切流），这一帧不能比，当作需要重新建基准
            return MotionReading(ratio=1.0, changed=False, has_baseline=False)
        ratio = self._diff_ratio(self._baseline, thumb)
        return MotionReading(ratio=ratio, changed=ratio > self.trigger_ratio, has_baseline=True)

    def observe(self, frame) -> MotionReading:
        """采样并更新基准帧。

        - 无基准 / 尺寸变化 -> 建立基准，不触发；
        - 有变化 -> 基准切到当前帧（消费掉这次变化），返回 changed=True；
        - 无变化 -> 基准跟随当前帧，避免光照缓慢漂移累积成假触发。
        """
        thumb = to_gray_thumb(frame, self.width)
        if thumb is None:
            return MotionReading(ratio=1.0, changed=False, has_baseline=self.has_baseline)
        if self._baseline is None or thumb.shape != self._baseline.shape:
            self._baseline = thumb
            return MotionReading(ratio=1.0, changed=False, has_baseline=False)

        ratio = self._diff_ratio(self._baseline, thumb)
        self._baseline = thumb
        return MotionReading(ratio=ratio, changed=ratio > self.trigger_ratio, has_baseline=True)

    # ---------- 内部 ----------
    def _diff_ratio(self, baseline, thumb) -> float:
        diff = cv2.absdiff(baseline, thumb)
        _, thresh = cv2.threshold(diff, self.pixel_threshold, 255, cv2.THRESH_BINARY)
        # 开运算去掉摄像头噪点，闭运算把同一只猫的碎块连起来
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, self.kernel)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, self.kernel)
        return float(np.count_nonzero(thresh)) / float(thresh.size)


# ======================================================================
# SQLite 持久化
# ======================================================================

SCHEMA = """
CREATE TABLE IF NOT EXISTS detections (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ts            REAL    NOT NULL,
    status        TEXT    NOT NULL,           -- detected / no_cat / skipped / error
    is_night      INTEGER NOT NULL DEFAULT 0, -- 1 = 红外夜视
    motion_ratio  REAL,
    cat_count     INTEGER,
    cat_name     TEXT,
    cat_confidence REAL,
    food_prob     REAL,
    has_cat       INTEGER,
    bowl_empty    INTEGER,
    fed           INTEGER NOT NULL DEFAULT 0,
    reason        TEXT,
    model         TEXT,
    latency_ms    INTEGER,
    snapshot_path TEXT,
    image         BLOB,                    -- 识别时的原始画面（JPEG，可直接查看）
    error         TEXT,
    raw_json      TEXT
);
CREATE INDEX IF NOT EXISTS idx_detections_ts ON detections(ts);

CREATE TABLE IF NOT EXISTS feedings (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ts            REAL    NOT NULL,
    detection_id  INTEGER,
    cat_name     TEXT,                  -- 本次投喂对应的特定猫（决定冷却时长）
    device_id     TEXT,
    command       TEXT,
    amount        INTEGER NOT NULL DEFAULT 1,
    success       INTEGER NOT NULL DEFAULT 0,
    pending       INTEGER NOT NULL DEFAULT 0,  -- 1 = 已占位，涂鸦结果未回
    response      TEXT,
    error         TEXT,
    FOREIGN KEY (detection_id) REFERENCES detections(id)
);
CREATE INDEX IF NOT EXISTS idx_feedings_ts ON feedings(ts);

-- 每个模型各自对某条识别图片的推理结果（部署时主模型 1 条 role=primary，
-- 离线校验时每个模型各写 1 条 role=verify；同一 detection+model 可多次校验，按 id 取最新）
CREATE TABLE IF NOT EXISTS model_inferences (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    detection_id   INTEGER NOT NULL,
    ts             REAL    NOT NULL,
    model          TEXT    NOT NULL,
    role           TEXT    NOT NULL DEFAULT 'verify',   -- primary / verify
    prompt_kind    TEXT,                                -- day（历史行可能是 night）
    latency_ms     INTEGER,
    cat_count      INTEGER,
    cat_confirmed  INTEGER,
    cat_name      TEXT,                                -- 归一后的最终特定猫
    raw_cat_name  TEXT,                                -- 模型原始输出的猫名
    cat_confidence REAL,
    food_prob      REAL,
    dog_present    INTEGER,
    cat_at_bowl    INTEGER,
    white_area_ratio REAL,
    black_area_ratio REAL,
    patch_count    INTEGER,
    has_other_color INTEGER,
    reason         TEXT,
    raw_json       TEXT,
    raw_text       TEXT,
    error          TEXT,
    FOREIGN KEY (detection_id) REFERENCES detections(id)
);
CREATE INDEX IF NOT EXISTS idx_model_inferences_det ON model_inferences(detection_id);
CREATE INDEX IF NOT EXISTS idx_model_inferences_model ON model_inferences(model);
"""


@dataclass
class DetectionRecord:
    """一次识别结果（写库前的内存结构）。"""

    ts: float
    status: str = "detected"
    is_night: bool = False
    motion_ratio: float | None = None
    cat_count: int | None = None
    cat_name: str | None = None
    cat_confidence: float | None = None
    food_prob: float | None = None
    has_cat: bool | None = None
    bowl_empty: bool | None = None
    fed: bool = False
    reason: str | None = None
    model: str | None = None
    latency_ms: int | None = None
    snapshot_path: str | None = None
    image: bytes | None = None
    error: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


class Database:
    """线程安全的 SQLite 封装（单连接 + 互斥锁，WAL 模式）。

    冷却判断完全基于数据库：以最后一次「投喂成功」的时间为准，
    而不是进程内变量，这样重启后冷却依然有效。
    """

    def __init__(self, path: str):
        self.path = path
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(path, check_same_thread=False, timeout=30)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.executescript(SCHEMA)
            self._migrate()
            self._conn.commit()

    def _rename_column(self, table: str, old: str, new: str) -> None:
        cols = {r["name"] for r in self._conn.execute(f"PRAGMA table_info({table})")}
        if old in cols and new not in cols:
            self._conn.execute(f'ALTER TABLE {table} RENAME COLUMN "{old}" TO "{new}"')
            logger.info("数据库迁移：%s.%s -> %s", table, old, new)

    def _migrate(self) -> None:
        """给老库补上后加的列，并把旧「品种」列/旧品种名迁到「特定猫」。"""
        # 旧库列名迁移（cat_breed -> cat_name、raw_cat_breed -> raw_cat_name）
        for table, old, new in (
            ("detections", "cat_breed", "cat_name"),
            ("feedings", "cat_breed", "cat_name"),
            ("model_inferences", "cat_breed", "cat_name"),
            ("model_inferences", "raw_cat_breed", "raw_cat_name"),
        ):
            self._rename_column(table, old, new)
        # 旧品种名 -> 特定猫名（保证冷却查询能对上）
        for table in ("detections", "feedings", "model_inferences"):
            self._conn.execute(
                f"""UPDATE {table} SET cat_name = CASE cat_name
                        WHEN '白狸花猫' THEN '白狸花'
                        WHEN '奶牛猫' THEN '奶牛'
                        ELSE cat_name END
                    WHERE cat_name IN ('白狸花猫','奶牛猫')"""
            )
        cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(feedings)")}
        if "pending" not in cols:
            self._conn.execute(
                "ALTER TABLE feedings ADD COLUMN pending INTEGER NOT NULL DEFAULT 0"
            )
        dcols = {r["name"] for r in self._conn.execute("PRAGMA table_info(detections)")}
        if "image" not in dcols:
            self._conn.execute("ALTER TABLE detections ADD COLUMN image BLOB")
            # 老库回填：从 snapshot_path 指向的快照文件读入图片字节
            rows = self._conn.execute(
                "SELECT id, snapshot_path FROM detections "
                "WHERE snapshot_path IS NOT NULL AND snapshot_path <> ''"
            ).fetchall()
            for r in rows:
                path = r["snapshot_path"]
                try:
                    if not os.path.isabs(path):
                        path = os.path.join(os.path.dirname(self.path), path)
                    with open(path, "rb") as f:
                        blob = f.read()
                    self._conn.execute("UPDATE detections SET image = ? WHERE id = ?", (blob, r["id"]))
                except Exception as e:
                    logger.warning("回填识别图片失败 id=%s path=%s: %s", r["id"], path, e)
        if "cat_name" not in cols:
            self._conn.execute("ALTER TABLE feedings ADD COLUMN cat_name TEXT")
            # 老库已有投喂记录补特定猫：优先取关联识别记录，否则未知。
            self._conn.execute(
                """
                UPDATE feedings SET cat_name = COALESCE(
                    (SELECT d.cat_name FROM detections d WHERE d.id = feedings.detection_id),
                    ?
                ) WHERE cat_name IS NULL
                """,
                (UNKNOWN_CAT,),
            )
        self._backfill_model_inferences()

    def _backfill_model_inferences(self) -> None:
        """老库回填：model_inferences 为空时，把 detections 里主模型的结果补成 role=primary。"""
        cnt = self._conn.execute("SELECT COUNT(*) AS c FROM model_inferences").fetchone()["c"]
        if cnt:
            return
        rows = self._conn.execute(
            "SELECT id, ts, is_night, cat_count, cat_name, cat_confidence, food_prob, "
            "model, latency_ms, raw_json, error, reason FROM detections "
            "WHERE model IS NOT NULL AND model <> '' ORDER BY id"
        ).fetchall()
        if not rows:
            return
        for r in rows:
            raw: dict[str, Any] = {}
            if r["raw_json"]:
                try:
                    parsed = json.loads(r["raw_json"])
                    if isinstance(parsed, dict):
                        raw = parsed
                except Exception:
                    raw = {}
            has_other = _as_bool(raw.get("has_other_color"))
            self._conn.execute(
                """
                INSERT INTO model_inferences (
                    detection_id, ts, model, role, prompt_kind, latency_ms,
                    cat_count, cat_confirmed, cat_name, raw_cat_name, cat_confidence,
                    food_prob, dog_present, cat_at_bowl, white_area_ratio,
                    black_area_ratio, patch_count, has_other_color, reason,
                    raw_json, raw_text, error
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    r["id"], r["ts"], r["model"], "primary",
                    "night" if r["is_night"] else "day", r["latency_ms"],
                    r["cat_count"],
                    None if _as_bool(raw.get("cat_confirmed")) is None
                    else int(bool(_as_bool(raw.get("cat_confirmed")))),
                    r["cat_name"], raw.get("cat_name") or raw.get("cat_breed"), r["cat_confidence"],
                    r["food_prob"],
                    None if _as_bool(raw.get("dog_present")) is None
                    else int(bool(_as_bool(raw.get("dog_present")))),
                    None if _as_bool(raw.get("cat_at_bowl")) is None
                    else int(bool(_as_bool(raw.get("cat_at_bowl")))),
                    _as_opt_float(raw.get("white_area_ratio")),
                    _as_opt_float(raw.get("black_area_ratio")),
                    _as_opt_int(raw.get("patch_count")),
                    None if has_other is None else int(bool(has_other)),
                    raw.get("reason") or r["reason"],
                    r["raw_json"], None, r["error"],
                ),
            )
        logger.info("model_inferences 回填完成：%d 条主模型推理结果", len(rows))

    # ---------- 写 ----------
    def add_detection(self, rec: DetectionRecord) -> int:
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO detections (
                    ts, status, is_night, motion_ratio, cat_count, cat_name,
                    cat_confidence, food_prob, has_cat, bowl_empty, fed, reason,
                    model, latency_ms, snapshot_path, image, error, raw_json
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    rec.ts,
                    rec.status,
                    int(rec.is_night),
                    rec.motion_ratio,
                    rec.cat_count,
                    rec.cat_name,
                    rec.cat_confidence,
                    rec.food_prob,
                    None if rec.has_cat is None else int(rec.has_cat),
                    None if rec.bowl_empty is None else int(rec.bowl_empty),
                    int(rec.fed),
                    rec.reason,
                    rec.model,
                    rec.latency_ms,
                    rec.snapshot_path,
                    rec.image,
                    rec.error,
                    json.dumps(rec.raw, ensure_ascii=False) if rec.raw else None,
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def mark_detection_fed(self, detection_id: int) -> None:
        with self._lock:
            self._conn.execute("UPDATE detections SET fed = 1 WHERE id = ?", (detection_id,))
            self._conn.commit()

    def add_model_inference(self, detection_id: int, *, model: str, role: str,
                            prompt_kind: str | None = None, obs=None,
                            error: str | None = None, ts: float | None = None) -> int:
        """记录某个模型对某条识别图片的一次推理结果（主模型 primary / 离线校验 verify）。"""
        raw = getattr(obs, "raw", None) if obs is not None else None
        raw_json = json.dumps(raw, ensure_ascii=False) if raw else None
        raw_cat_name = raw.get("cat_name") if isinstance(raw, dict) else None

        def _b(v):
            return None if v is None else int(bool(v))

        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO model_inferences (
                    detection_id, ts, model, role, prompt_kind, latency_ms,
                    cat_count, cat_confirmed, cat_name, raw_cat_name, cat_confidence,
                    food_prob, dog_present, cat_at_bowl, white_area_ratio,
                    black_area_ratio, patch_count, has_other_color, reason,
                    raw_json, raw_text, error
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    detection_id, ts if ts is not None else time.time(),
                    model, role, prompt_kind,
                    getattr(obs, "latency_ms", None) if obs is not None else None,
                    getattr(obs, "cat_count", None) if obs is not None else None,
                    _b(getattr(obs, "cat_confirmed", None)) if obs is not None else None,
                    getattr(obs, "cat_name", None) if obs is not None else None,
                    raw_cat_name,
                    getattr(obs, "cat_confidence", None) if obs is not None else None,
                    getattr(obs, "food_prob", None) if obs is not None else None,
                    _b(getattr(obs, "dog_present", None)) if obs is not None else None,
                    _b(getattr(obs, "cat_at_bowl", None)) if obs is not None else None,
                    getattr(obs, "white_area_ratio", None) if obs is not None else None,
                    getattr(obs, "black_area_ratio", None) if obs is not None else None,
                    getattr(obs, "patch_count", None) if obs is not None else None,
                    _b(getattr(obs, "has_other_color", None)) if obs is not None else None,
                    getattr(obs, "reason", None) if obs is not None else None,
                    raw_json,
                    getattr(obs, "raw_text", None) if obs is not None else None,
                    error,
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    # ---------- 读 ----------
    # 注意：没有「直接插入一条投喂记录」的方法。投喂记录只能由 reserve_feed 产生，
    # 这样「查冷却」和「写记录」永远在同一个事务里，不可能绕过冷却判断。
    def last_successful_feed_ts(self) -> float | None:
        """最后一次成功投喂的时间（仅用于展示；判断能否投喂请用 feed_gate）。"""
        with self._lock:
            row = self._conn.execute(
                "SELECT MAX(ts) AS ts FROM feedings WHERE success = 1"
            ).fetchone()
        return None if row is None or row["ts"] is None else float(row["ts"])

    def last_detection_ts(self) -> float | None:
        """最后一次识别记录的时间（含失败记录）。"""
        with self._lock:
            row = self._conn.execute("SELECT MAX(ts) AS ts FROM detections").fetchone()
        return None if row is None or row["ts"] is None else float(row["ts"])

    def _last_blocking_feed(self, pending_ttl: float, now: float, cat_name: str | None = None) -> tuple[float, str | None] | None:
        """最近一次「挡住投喂」的投喂记录，返回 (ts, cat_name)。

        包含两类记录：投喂成功(success=1)，以及正在下发中(pending=1)且没超时的占位。
        过期的 pending 视为崩溃残留，不再挡住投喂。
        cat_name 不为空时只看「同一只特定猫」的投喂记录 —— 每只特定猫有独立冷却期。
        """
        if cat_name is not None:
            cat_name = normalize_cat(cat_name)
        with self._lock:
            if cat_name is None:
                row = self._conn.execute(
                    """
                    SELECT ts, cat_name FROM feedings
                    WHERE success = 1 OR (pending = 1 AND ts > ?)
                    ORDER BY ts DESC LIMIT 1
                    """,
                    (now - pending_ttl,),
                ).fetchone()
            else:
                row = self._conn.execute(
                    """
                    SELECT ts, cat_name FROM feedings
                    WHERE (success = 1 OR (pending = 1 AND ts > ?))
                      AND (
                            cat_name = ?
                         OR (cat_name IS NULL OR cat_name = '') AND ? = ?
                      )
                    ORDER BY ts DESC LIMIT 1
                    """,
                    (now - pending_ttl, cat_name, cat_name, UNKNOWN_CAT),
                ).fetchone()
        if row is None or row["ts"] is None:
            return None
        return float(row["ts"]), row["cat_name"]

    def feed_gate(
        self,
        cat_name: str | None = None,
        now: float | None = None,
        pending_ttl: float = 180.0,
        cat_map: dict | None = None,
    ) -> tuple[bool, str]:
        """只查数据库判断「现在能不能投喂某只特定猫」。

        唯一依据是 feedings 表，不看进程内任何状态（没有内存里的 last_feed 变量），
        所以重启、换进程、多进程同时跑都不会重复投喂。
        每只特定猫独立冷却：只查该只猫上一次投喂的时间，用该只猫的冷却时长判断。
        cat_name 为空时退回「最后一次投喂」的旧口径（仅供展示兼容）。
        cat_map 给出「特定猫->冷却秒数」映射。

        返回 (能否投喂, 不能投喂的原因)。
        """
        now = time.time() if now is None else now
        last = self._last_blocking_feed(pending_ttl, now, cat_name=cat_name)
        if last is None:
            return True, ""
        last_ts, last_cat = last
        target = normalize_cat(cat_name) if cat_name is not None else UNKNOWN_CAT
        cooldown = (cat_map or {}).get(target, 1800.0)
        remaining = cooldown - (now - last_ts)
        if remaining <= 0:
            return True, ""
        return False, (
            f"冷却中(上次喂 {last_cat or UNKNOWN_CAT}，需 {int(cooldown // 60)} 分钟)，"
            f"剩余 {int(remaining // 60)} 分 {int(remaining % 60)} 秒"
        )

    def reserve_feed(
        self,
        cat_name: str | None,
        detection_id: int | None = None,
        device_id: str | None = None,
        command: str | None = None,
        amount: int = 1,
        pending_ttl: float = 180.0,
        now: float | None = None,
        cat_map: dict | None = None,
    ) -> tuple[int | None, str]:
        """在数据库里原子地占一个投喂名额（按特定猫独立冷却）。

        「查冷却 + 写入 pending 记录」放在同一个 BEGIN IMMEDIATE 事务里，
        所以两个进程同时想投喂同一只特定猫时只有一个能占到。
        返回 (投喂记录 id, 原因)；占不到时 id 为 None。
        """
        now = time.time() if now is None else now
        norm_cat = normalize_cat(cat_name)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                last = self._last_blocking_feed(pending_ttl, now, cat_name=norm_cat)
                if last is not None:
                    last_ts = last[0]
                    cooldown = (cat_map or {}).get(norm_cat, 1800.0)
                    remaining = cooldown - (now - last_ts)
                    if remaining > 0:
                        self._conn.rollback()
                        return None, (
                            f"冷却中(上次喂 {last[1] or UNKNOWN_CAT}，"
                            f"需 {int(cooldown // 60)} 分钟)，"
                            f"剩余 {int(remaining // 60)} 分 {int(remaining % 60)} 秒"
                        )
                cur = self._conn.execute(
                    """
                    INSERT INTO feedings
                        (ts, detection_id, cat_name, device_id, command, amount, success, pending)
                    VALUES (?,?,?,?,?,?,0,1)
                    """,
                    (now, detection_id, norm_cat, device_id, command, amount),
                )
                self._conn.commit()
                return int(cur.lastrowid), ""
            except Exception:
                self._conn.rollback()
                raise

    def finish_feed(
        self,
        feeding_id: int,
        success: bool,
        response: dict | None = None,
        error: str | None = None,
        ts: float | None = None,
    ) -> None:
        """把占位记录补成最终结果（成功才真正开始冷却）。"""
        with self._lock:
            self._conn.execute(
                """
                UPDATE feedings
                   SET success = ?, pending = 0, response = ?, error = ?, ts = COALESCE(?, ts)
                 WHERE id = ?
                """,
                (
                    int(success),
                    json.dumps(response, ensure_ascii=False) if response else None,
                    error,
                    ts,
                    feeding_id,
                ),
            )
            self._conn.commit()

    def needs_post_cooldown_check(
        self, cat_name: str, now: float | None = None, cat_map: dict | None = None
    ) -> bool:
        """某只特定猫的冷却是否「刚结束且还没复核过」。

        完全由数据库推导：该只特定猫最后一次成功投喂之后没有产生任何识别记录，
        且冷却时间已过 —— 说明程序还没看过冷却后的画面。
        用于解决「猫一直静坐在空盆边、画面不再变化」的情况：
        冷却一结束强制识别一次，之后因为有识别记录就不再强制。
        """
        now = time.time() if now is None else now
        last = self._last_blocking_feed(0.0, now, cat_name=cat_name)
        if last is None:
            return False
        last_feed = last[0]
        cooldown = (cat_map or {}).get(normalize_cat(cat_name), 1800.0)
        if cooldown - (now - last_feed) > 0:
            return False  # 还在冷却中
        last_det = self.last_detection_ts()
        return last_det is None or last_det < last_feed

    def detection_image(self, detection_id: int) -> bytes | None:
        """取某条识别记录中保存的图片字节（JPEG）。"""
        with self._lock:
            row = self._conn.execute(
                "SELECT image FROM detections WHERE id = ?", (detection_id,)
            ).fetchone()
        return None if row is None else row["image"]

    def detection(self, detection_id: int) -> dict | None:
        """取一条识别记录（含 image / snapshot_path / is_night 等全部字段）。"""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM detections WHERE id = ?", (detection_id,)
            ).fetchone()
        return None if row is None else dict(row)

    def model_inferences(self, detection_id: int) -> list[dict]:
        """某条识别记录的所有模型推理结果（最新在前）。"""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM model_inferences WHERE detection_id = ? ORDER BY id DESC",
                (detection_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def latest_model_inferences(self, detection_id: int) -> list[dict]:
        """某条识别记录每个 (model, role) 最新的一条推理结果。"""
        latest: dict[tuple[str, str], dict] = {}
        for r in self.model_inferences(detection_id):
            key = (r["model"], r["role"])
            if key not in latest:
                latest[key] = r
        return list(latest.values())

    def recent_detections_with_image(self, limit: int = 5, cat_only: bool = True) -> list[dict]:
        """最近 N 条带保存图片的识别记录（供离线校验使用）。"""
        sql = ("SELECT id, ts, status, is_night, cat_name, has_cat, snapshot_path, "
               "length(image) AS image_size FROM detections "
               "WHERE image IS NOT NULL AND length(image) > 0")
        if cat_only:
            sql += " AND has_cat = 1"
        sql += " ORDER BY id DESC LIMIT ?"
        with self._lock:
            rows = self._conn.execute(sql, (limit,)).fetchall()
        return [dict(r) for r in rows]

    def recent_detections(self, limit: int = 20) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM detections ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def recent_feedings(self, limit: int = 20) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM feedings ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def stats(self) -> dict:
        with self._lock:
            det = self._conn.execute("SELECT COUNT(*) AS c FROM detections").fetchone()["c"]
            cat = self._conn.execute(
                "SELECT COUNT(*) AS c FROM detections WHERE has_cat = 1"
            ).fetchone()["c"]
            feed = self._conn.execute(
                "SELECT COUNT(*) AS c FROM feedings WHERE success = 1"
            ).fetchone()["c"]
            cats = self._conn.execute(
                """
                SELECT cat_name AS cat_name, COUNT(*) AS c
                FROM detections
                WHERE has_cat = 1 AND cat_name IS NOT NULL AND cat_name <> ''
                GROUP BY cat_name ORDER BY c DESC
                """
            ).fetchall()
            inf = self._conn.execute(
                "SELECT model, role, COUNT(*) AS c FROM model_inferences GROUP BY model, role"
            ).fetchall()
        return {
            "detections": det,
            "cat_detections": cat,
            "feedings": feed,
            "cats": {r["cat_name"]: r["c"] for r in cats},
            "model_inferences": {f"{r['model']} [{r['role']}]": r["c"] for r in inf},
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()


# ======================================================================
# VLM 客户端
# ======================================================================

# 特定猫描述来自 config.py；PROMPT_DAY / TRAY_PROBE_PROMPT 定义在本文件顶部。


def decision_has_cat(obs) -> bool:
    """浅盘专项判断只在明确识别到猫时做，避免无猫时无谓调用。"""
    return bool(obs.cat_count >= 1 and obs.cat_confirmed)


def _clamp01(value: Any, default: float = 0.0) -> float:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    return min(1.0, max(0.0, f))


def _as_bool(value: Any) -> bool | None:
    """把模型给的 true/false/"true"/1 之类解析成 bool；给不出来返回 None。

    None 表示「模型没说」——不能当成 False（会漏判），也不能当成 True（会误判），
    由上层按缺字段处理（重新识别）。
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        t = value.strip().lower()
        if t in ("true", "1", "yes", "y", "是"):
            return True
        if t in ("false", "0", "no", "n", "否"):
            return False
    return None


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return default


def _as_opt_float(value: Any) -> float | None:
    """取可选浮点数：缺失/无法解析返回 None。

    "模型没量" 与 "模型量出 0" 必须能区分：前者退回模型的猫名判定，
    后者是"纯白无斑"的强证据，不能混为一谈。
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_opt_int(value: Any) -> int | None:
    """取可选整数：缺失/无法解析返回 None（理由同 _as_opt_float）。"""
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return None


# 别名映射来自 config.py（已按可投喂的特定猫过滤）
_CAT_ALIASES = CAT_ALIASES

# 可投喂特定猫文本（供日志/提示使用）
_cat_text = "、".join(CAT_LIST)


def normalize_cat(cat_name: str | None) -> str:
    """把模型给出的猫名归一到固定列表；匹配不到（含空值/各种未知写法）返回"未知"。

    只接受标准化后的精确匹配：去空白、大小写/全角折半角、去尾部标点。
    "白狸花猫"->"白狸花"；"奶牛猫"->"奶牛"；"白猫"->"白猫"；"unknown"->"未知"。
    """
    if not cat_name:
        return UNKNOWN_CAT
    text = str(cat_name).strip()
    # 全角转半角 + 去尾部标点 + 大小写归一
    text = "".join(
        chr(ord(c) - 0xFEE0) if 0xFF01 <= ord(c) <= 0xFF5E else c for c in text
    ).rstrip("。.！!，,；; ").lower()
    if not text:
        return UNKNOWN_CAT
    if text in CAT_LIST:
        return text
    if text in _CAT_ALIASES:
        mapped = _CAT_ALIASES[text]
        return mapped if mapped in CAT_LIST else UNKNOWN_CAT
    return UNKNOWN_CAT



def _cat_said_other(obs) -> bool:
    """模型是否明确回答了"其它猫"（看清了，但不是那三只特定猫）。

    这类结果本身就是终态——不投喂即可，不需要重试换模型。
    只认模型原文里的精确"其它猫"字样，避免把"猫名未知"当成明确结论。
    """
    raw = ""
    try:
        raw = str(obs.raw.get("cat_name") or obs.raw.get("cat_breed") or "")
    except Exception:
        raw = ""
    return OTHER_CAT in raw


def is_unknown_cat(cat_name: str | None) -> bool:
    """是否为未知猫名（归一后不是固定列表中的任何一项）。"""
    return normalize_cat(cat_name) == UNKNOWN_CAT


def cooldown_for_cat(cat_name: str | None, cfg: "Config") -> float:
    """按特定猫取投喂冷却秒数（来自 config.py 的冷却时间配置）。"""
    norm = normalize_cat(cat_name)
    if norm == UNKNOWN_CAT:
        return cfg.feed_cooldown_seconds
    return CAT_COOLDOWN_MAP.get(norm, cfg.other_cat_cooldown_seconds)


# reason 里出现这些词说明模型自己也不确定是猫（"长得像"而非"明确是猫"）
_UNSURE_CAT_KEYWORDS = (
    "疑似", "像是", "像猫", "猫形", "形似", "看起来像", "看上去像", "貌似",
    "可能是猫", "不确定是否", "无法确定具体猫", "疑似动物", "物体", "某个动物",
    "可能是一只", "不确定是不是猫", "像是一只",
    # 只在"长得像狗/狗形"这类比较措辞下才算犹豫；
    # 单纯提到"狗"不再等同于"不是猫"——画面里猫和狗可能同时存在，
    # 狗的存在由 dog_present 字段单独判断（见 _decide 的硬闸 1）。
    "狗形", "像狗", "类似狗", "貌似狗", "长得像狗",
)


def reason_unsure_about_cat(reason: str | None) -> bool:
    """从描述文字里兜底判断：模型是否在说"疑似/长得像"而非明确是猫。

    额外一条：整段理由里提到狗/犬、却一次都没提"猫"，
    说明模型描述的就是一只狗（如"画面中是一只白色的狗"），不算猫。
    若同时提到猫（"黑白猫在右侧，狗在碗前"），说明确实有猫，
    只是旁边有狗——这种情况交给 dog_present 拦投喂，不能抹掉"有猫"这个事实。
    """
    if not reason:
        return False
    text = str(reason)
    if any(kw in text for kw in _UNSURE_CAT_KEYWORDS):
        return True
    return ("猫" not in text) and any(kw in text for kw in ("狗", "犬"))


@dataclass
class CatObservation:
    """一次 VLM 识别的结构化结果。"""

    cat_count: int = 0
    cat_name: str = ""
    # 旧版颜色量化字段（已废弃，prompt 不再要求，保留以兼容数据库列）
    white_area_ratio: float | None = None
    black_area_ratio: float | None = None
    patch_count: int | None = None
    has_other_color: bool | None = None   # 旧版：身上是否有黑白以外的颜色
    cat_note: str = ""            # 特定猫名是怎么定下来的（日志/复盘用）
    cat_confidence: float = 0.0
    food_prob: float = 0.0
    cat_confirmed: bool = False  # 是否明确是真实的猫（非"疑似/长得像/物体"）
    # 画面里是否有狗。有狗一律不投喂：狗会把碗吃空，骗过"碗空"这个前置条件。
    dog_present: bool = False
    # 判出的那只猫此刻是否真的在接粮碗边（正在吃/正要吃）。
    # 猫在画面别处（远处、桶边、只露半个身子）时为 False，不投喂。
    cat_at_bowl: bool = False
    reason: str = ""
    is_night: bool = False
    model: str = ""
    latency_ms: int = 0
    raw_text: str = ""
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "cat_count": self.cat_count,
            "cat_name": self.cat_name,
            "white_area_ratio": self.white_area_ratio,
            "black_area_ratio": self.black_area_ratio,
            "patch_count": self.patch_count,
            "has_other_color": self.has_other_color,
            "cat_confidence": round(self.cat_confidence, 3),
            "food_prob": round(self.food_prob, 3),
            "cat_confirmed": self.cat_confirmed,
            "dog_present": self.dog_present,
            "cat_at_bowl": self.cat_at_bowl,
            "reason": self.reason,
            "is_night": self.is_night,
            "model": self.model,
            "latency_ms": self.latency_ms,
        }


class VLMClient:
    """封装 OpenAI 兼容的多模态接口。

    response_format 用 json_object：该服务端不支持 type=json_schema，
    传 structured outputs 会直接 400 'inference request is invalid'。

    主模型被 429 限流且退避重试用尽时，会自动降级到 fallback_models 里的下一个
    模型。主模型偶尔要等 20~40s，而猫可能早就走了，所以降级比干等更可靠。
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        mime: str = "image/jpeg",
        timeout: float = 120.0,
        max_retries: int = 1,
        rate_limit_retries: int = 3,
        rate_limit_backoff: float = 20.0,
        invalid_output_retries: int = 2,
        fallback_models: list[str] | None = None,
    ):
        self.model = model
        self.mime = mime
        self.rate_limit_retries = rate_limit_retries
        self.rate_limit_backoff = rate_limit_backoff
        self.invalid_output_retries = invalid_output_retries
        self.fallback_models = [m for m in (fallback_models or []) if m and m != model]
        self._client = OpenAI(
            api_key=api_key, base_url=base_url, timeout=timeout, max_retries=max_retries
        )

    def _data_url(self, jpeg: bytes) -> str:
        return f"data:{self.mime};base64,{base64.b64encode(jpeg).decode('ascii')}"

    def _chat_once(self, model: str, messages: list) -> str:
        """调一次模型；429 时按指数退避重试，用尽后把异常抛给上层决定是否降级。"""
        attempt = 0
        while True:
            try:
                resp = self._client.chat.completions.create(
                    model=model,
                    messages=messages,
                    response_format={"type": "json_object"},
                    # temperature=0：识别必须可复现。默认温度下同一帧会随机在
                    # 「示例值」和「真实测量值」之间摇摆，reward 的是稳定输出。
                    temperature=0,
                )
                return resp.choices[0].message.content or ""
            except RateLimitError as e:
                attempt += 1
                if attempt > self.rate_limit_retries:
                    raise
                delay = self.rate_limit_backoff * attempt
                logger.warning(
                    "%s 限流(%d/%d)，%.0fs 后重试: %s",
                    model,
                    attempt,
                    self.rate_limit_retries,
                    delay,
                    str(e)[:120],
                )
                time.sleep(delay)

    TRAY_PROBE_PROMPT = TRAY_PROBE_PROMPT  # 模块级 prompt（含各猫描述）

    def check_tray(self, jpeg: bytes) -> float | None:
        """整图动态定位「机器自带的接粮碗」并判断有无猫粮，返回有粮概率(0~1)。

        不依赖固定裁剪坐标——摄像头会移动，机器在画面里的位置会变，
        所以让 VLM 每次自己找到带盖机器和它自带的碗再判断。
        """
        dataurl = f"data:{self.mime};base64,{base64.b64encode(jpeg).decode('ascii')}"
        messages = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": dataurl}},
            {"type": "text", "text": self.TRAY_PROBE_PROMPT},
        ]}]
        text = self._chat_once(self.model, messages)
        m = re.search(r"\{.*\}", text or "", re.S)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
        if obj.get("machine_found") is False:
            logger.warning("画面里未找到带盖喂食机，放弃接粮碗判断: %s", obj.get("detail"))
            return None
        has = obj.get("has_food")
        if has is None:
            return None
        prob = 0.9 if has is True else 0.1
        if isinstance(has, str):
            prob = 0.9 if has.lower() in ("true", "1", "yes") else 0.1
        logger.info("接粮碗专项判断(动态定位 box=%s): has_food=%s -> food_prob=%.2f (%s)",
                    obj.get("bowl_box"), has, prob, obj.get("detail", ""))
        return prob

    def recognize(self, jpeg: bytes, is_night: bool = False) -> CatObservation:
        """识别一张 jpeg 里是否有猫、是哪只特定猫、盆里有没有粮。

        失败（网络/解析异常）时抛出异常，由调用方决定如何记录。
        """
        prompt = PROMPT_DAY
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": self._data_url(jpeg)}},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        started = time.monotonic()
        models = [self.model] + self.fallback_models
        last_error: Exception | None = None
        last_uncertain_obs: CatObservation | None = None  # 疑似猫/猫名未知，留作最后保底
        for index, model in enumerate(models):
            for attempt in range(self.invalid_output_retries + 1):
                try:
                    text = self._chat_once(model, messages)
                    obs = self.parse(text, is_night=is_night)
                    obs.model = model
                    obs.latency_ms = int((time.monotonic() - started) * 1000)

                    # 只有"明确是猫 + 特定猫明确"才算有效识别，否则重新识别：
                    #   - cat_confirmed=False（疑似/长得像/猫形物体）→ 不算有猫
                    #   - 猫名未知，且模型没明确说"是其它猫" → 认不出是哪只
                    # 明确没猫（cat_count=0）是合法结果，直接接受；
                    # 模型明确回答"其它猫"（=确实看清了但不在三种之内）也是合法终态，
                    # 不重试：它本来就该不投喂，重试只是白烧 token。
                    uncertain_reason = None
                    if obs.cat_count >= 1 and not obs.cat_confirmed:
                        uncertain_reason = "疑似猫/未明确"
                    elif obs.cat_count >= 1 and is_unknown_cat(obs.cat_name) \
                            and not _cat_said_other(obs):
                        uncertain_reason = f"猫名未知({obs.cat_name or '空'})"
                    if uncertain_reason:
                        last_uncertain_obs = obs
                        if attempt < self.invalid_output_retries:
                            logger.warning(
                                "%s %s，重新识别 %d/%d",
                                model, uncertain_reason, attempt + 1, self.invalid_output_retries,
                            )
                            continue
                        logger.warning(
                            "%s 连续 %d 次%s，换模型再试",
                            model, self.invalid_output_retries + 1, uncertain_reason,
                        )
                        break  # 换下一个模型
                    return obs  # 明确是猫且特定猫明确 / 明确没猫 → 接受

                except RateLimitError as e:
                    last_error = e
                    break  # 限流用尽，换下一个模型
                except InvalidModelOutput as e:
                    last_error = e
                    if attempt < self.invalid_output_retries:
                        logger.warning(
                            "%s 输出无效（%s），重试 %d/%d",
                            model, str(e)[:80], attempt + 1, self.invalid_output_retries,
                        )
                        continue
                    logger.warning(
                        "%s 连续 %d 次输出无效，换模型再试",
                        model, self.invalid_output_retries + 1,
                    )
                    break
        # 所有模型都只给出疑似/未知结果：返回给上层（由 _decide 拒绝投喂）
        if last_uncertain_obs is not None:
            logger.warning("所有模型均未明确识别（疑似猫或猫名未知），返回结果（不会投喂）")
            return last_uncertain_obs
        raise last_error or RuntimeError("VLM 识别失败：没有可用模型")

    def parse(self, text: str, is_night: bool = False) -> CatObservation:
        """从模型输出里抠出 JSON；空/无效输出抛 InvalidModelOutput 触发重试。

        有效输出必须包含 cat_count / cat_confidence / food_prob 中至少一个判定字段，
        否则像 `{}` 这种空对象不能被当作「没有猫」静默接受（会漏判）。
        """
        match = re.search(r"\{.*\}", text or "", re.S)
        parsed: dict[str, Any] = {}
        if match:
            try:
                candidate = json.loads(match.group(0))
                if isinstance(candidate, dict):
                    parsed = candidate
            except json.JSONDecodeError:
                pass
        required = {"cat_count", "cat_confidence", "food_prob"}
        if not parsed or not (parsed.keys() & required):
            raise InvalidModelOutput(f"模型输出无法解析为有效 JSON: {text!r}")

        cat_count = max(0, _as_int(parsed.get("cat_count", 0), 0))
        # 特定猫名严格归一到固定列表；不在列表里一律"未知"，且未知不喂
        cat_name = normalize_cat(parsed.get("cat_name") or parsed.get("cat_breed"))
        confidence = _clamp01(parsed.get("cat_confidence", 0.0), 0.0)
        reason = str(parsed.get("reason") or "").strip()
        cat_note = "按特定猫描述匹配" if cat_name != UNKNOWN_CAT else "猫名未知/无猫"
        # 旧版颜色量化字段（white_area_ratio 等）已废弃：保留为 None 以兼容数据库列
        white_ratio = None
        black_ratio = None
        patch_count = None
        has_other_color = None

        # 明确是猫：模型给出 cat_confirmed=true，且 reason 不含"疑似/长得像"等犹豫词。
        # 兼容旧模型（没有 cat_confirmed 字段）：用 cat_count>=1 且置信度达标推断。
        raw_confirmed = parsed.get("cat_confirmed")
        if raw_confirmed is None:
            confirmed = cat_count >= 1 and confidence >= 0.6
        else:
            confirmed = raw_confirmed is True or (
                isinstance(raw_confirmed, str) and raw_confirmed.strip().lower() in ("true", "1", "yes")
            )
        if reason_unsure_about_cat(reason):
            confirmed = False
        if cat_count <= 0:
            confirmed = False
            confidence = 0.0
            cat_name = UNKNOWN_CAT

        dog_present = _as_bool(parsed.get("dog_present"))
        cat_at_bowl = _as_bool(parsed.get("cat_at_bowl"))
        # 只要它说"画面里明确有猫"，就必须同时给出「有没有狗」「猫是否在碗边」这两项。
        # 缺了就当作无效输出，走重新识别——这是防「猫在别处、狗在吃」误投喂的关键字段，
        # 不能默认成"没狗/在碗边"糊过去。疑似猫本来就不会投喂，不必为此重试。
        if confirmed and (dog_present is None or cat_at_bowl is None):
            raise InvalidModelOutput(
                f"判定有猫但缺少 dog_present/cat_at_bowl: {text!r}"
            )

        return CatObservation(
            cat_count=cat_count,
            cat_name=cat_name,
            white_area_ratio=white_ratio,
            black_area_ratio=black_ratio,
            patch_count=patch_count,
            has_other_color=has_other_color,
            cat_note=cat_note,
            cat_confidence=confidence,
            cat_confirmed=confirmed,
            dog_present=bool(dog_present),
            cat_at_bowl=bool(cat_at_bowl),
            food_prob=_clamp01(parsed.get("food_prob", 0.0), 0.0),
            reason=reason,
            is_night=is_night,
            raw_text=text or "",
            raw=parsed,
        )


# ======================================================================
# 涂鸦客户端
# ======================================================================

@dataclass
class FeedResult:
    success: bool
    response: dict | None = None
    error: str | None = None


class TuyaClient:
    """涂鸦 OpenAPI 客户端（云云对接，HMAC-SHA256 签名）。

    token 有效期约 2 小时，这里按 expire_time 提前 60 秒刷新并缓存，
    避免每次投喂都多打一次 token 接口。
    """

    def __init__(
        self,
        access_id: str,
        access_secret: str,
        device_id: str,
        region: str = "cn",
        feed_command: str = "manual_feed",
        timeout: float = 20.0,
    ):
        self.access_id = (access_id or "").strip()
        self.access_secret = (access_secret or "").strip()
        self.device_id = (device_id or "").strip()
        self.region = region or "cn"
        self.feed_command = feed_command
        self.timeout = timeout
        self._token: str | None = None
        self._token_expiry = 0.0
        self._lock = threading.Lock()

    # 涂鸦各区域的接入域名（不是简单拼接，cn/us/eu/in 各不相同）
    REGION_HOSTS = {
        "cn": "https://openapi.tuyacn.com",
        "us": "https://openapi.tuyaus.com",
        "eu": "https://openapi.tuyaeu.com",
        "in": "https://openapi.tuyain.com",
    }

    @property
    def base_url(self) -> str:
        return self.REGION_HOSTS.get(self.region, self.REGION_HOSTS["cn"])

    @property
    def configured(self) -> bool:
        return bool(self.access_id and self.access_secret and self.device_id)

    # ---------- 签名 ----------
    def _sign(self, method: str, path: str, body: str, t: str, token: str = "") -> str:
        body_sha = hashlib.sha256(body.encode("utf-8")).hexdigest()
        string_to_sign = f"{method}\n{body_sha}\n\n{path}"
        message = self.access_id + token + t + string_to_sign
        return (
            hmac.new(
                self.access_secret.encode("utf-8"),
                message.encode("utf-8"),
                hashlib.sha256,
            )
            .hexdigest()
            .upper()
        )

    def _request(
        self,
        method: str,
        path: str,
        body: str = "",
        token: str = "",
        extra_headers: dict | None = None,
    ) -> dict:
        t = str(int(time.time() * 1000))
        headers = {
            "client_id": self.access_id,
            "sign": self._sign(method, path, body, t, token),
            "t": t,
            "sign_method": "HMAC-SHA256",
        }
        if token:
            headers["access_token"] = token
        if body:
            headers["Content-Type"] = "application/json"
        if extra_headers:
            headers.update(extra_headers)
        req = urllib.request.Request(
            self.base_url + path,
            data=body.encode("utf-8") if body else None,
            headers=headers,
            method=method,
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    # ---------- token ----------
    def get_access_token(self, force_refresh: bool = False) -> str:
        with self._lock:
            now = time.time()
            if not force_refresh and self._token and now < self._token_expiry:
                return self._token
            data = self._request("GET", "/v1.0/token?grant_type=1")
            if not data.get("success"):
                raise RuntimeError(f"涂鸦获取 token 失败: {data}")
            result = data.get("result") or {}
            token = result.get("access_token")
            if not token:
                raise RuntimeError(f"涂鸦 token 响应缺少 access_token: {data}")
            expires_in = int(result.get("expire_time") or result.get("expires_in") or 7200)
            self._token = token
            self._token_expiry = now + max(60, expires_in - 60)
            return token

    # ---------- 投喂 ----------
    def feed(self, amount: int = 1) -> FeedResult:
        """下发一次喂食指令。未配置设备时返回失败（不抛异常）。"""
        if not self.configured:
            msg = "涂鸦配置未填写（access_id / access_secret / device_id）"
            logger.warning(msg)
            return FeedResult(success=False, error=msg)

        path = f"/v1.0/iot-03/devices/{self.device_id}/commands"
        body = json.dumps({"commands": [{"code": self.feed_command, "value": amount}]})
        try:
            token = self.get_access_token()
            try:
                data = self._request("POST", path, body, token)
            except urllib.error.HTTPError as e:
                # token 可能已失效，强制刷新后重试一次
                if e.code in (401, 403):
                    logger.info("涂鸦 token 疑似失效(%s)，刷新后重试", e.code)
                    token = self.get_access_token(force_refresh=True)
                    data = self._request("POST", path, body, token)
                else:
                    raise
        except Exception as e:  # 网络/HTTP/解析
            logger.warning("涂鸦喂食请求异常: %s", e)
            return FeedResult(success=False, error=str(e))

        if not data.get("success"):
            logger.warning("涂鸦喂食指令下发失败: %s", data)
            return FeedResult(success=False, response=data, error=str(data.get("msg") or data))
        logger.info("涂鸦喂食指令已下发: %s", data.get("result"))
        return FeedResult(success=True, response=data)


# ======================================================================
# 飞书通知
# ======================================================================

class FeishuNotifier:
    """飞书「自建应用机器人」通知（走 open-apis，不是群 webhook）。

    为什么不用 webhook：webhook 只能发纯文本，发图片需要先调
    /im/v1/images 上传拿 image_key，而这个上传接口只认应用身份。
    换成应用机器人后，同一条 post 消息里就能既放文字又放抓拍图片。

    只在「投喂一次」时发一条消息：不投喂就不打扰。
    token 会自动缓存（飞书给的有效期约 2 小时，这里按返回的 expire 提前 5 分钟刷新）。
    """

    def __init__(self, app_id: str, app_secret: str, chat_id: str,
                 timeout: float = 10.0):
        self.app_id = (app_id or "").strip()
        self.app_secret = (app_secret or "").strip()
        self.chat_id = (chat_id or "").strip()
        self.timeout = timeout
        self._token = ""
        self._token_expire_at = 0.0

    @property
    def configured(self) -> bool:
        return bool(self.app_id and self.app_secret and self.chat_id)

    # ---------- 底层 HTTP ----------
    def _post_json(self, url: str, body: dict, token: str | None = None) -> dict:
        headers = {"Content-Type": "application/json; charset=utf-8"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(
            url, data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _token_valid(self) -> bool:
        return bool(self._token) and time.time() < self._token_expire_at

    def get_token(self, force_refresh: bool = False) -> str:
        """取 tenant_access_token（带缓存；过期或被判无效时重新获取）。"""
        if not force_refresh and self._token_valid():
            return self._token
        data = self._post_json(
            f"{FEISHU_OPEN_BASE}/auth/v3/tenant_access_token/internal",
            {"app_id": self.app_id, "app_secret": self.app_secret},
        )
        if data.get("code") != 0 or not data.get("tenant_access_token"):
            raise RuntimeError(f"飞书取 token 失败: {data}")
        self._token = data["tenant_access_token"]
        # expire 单位秒（通常 7200），提前 300s 刷新，避免用着用着刚好过期
        expire = int(data.get("expire") or 7200)
        self._token_expire_at = time.time() + max(60, expire - 300)
        logger.info("飞书 tenant_access_token 已获取/刷新（有效期约 %ds）", expire)
        return self._token

    # ---------- 图片上传 ----------
    def upload_image(self, image: bytes) -> str | None:
        """上传一张图，返回 image_key（发图片消息必须先有它）。"""
        if not image:
            return None
        boundary = "----catmon" + uuid.uuid4().hex
        head = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="image_type"\r\n\r\n'
            "message\r\n"
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="image"; filename="snapshot.jpg"\r\n'
            "Content-Type: image/jpeg\r\n\r\n"
        ).encode("utf-8")
        body = head + image + f"\r\n--{boundary}--\r\n".encode("utf-8")
        for attempt in (1, 2):
            token = self.get_token(force_refresh=(attempt == 2))
            req = urllib.request.Request(
                f"{FEISHU_OPEN_BASE}/im/v1/images", data=body,
                headers={
                    "Content-Type": f"multipart/form-data; boundary={boundary}",
                    "Authorization": f"Bearer {token}",
                }, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
            except Exception as e:
                logger.warning("飞书上传图片失败(第%d次): %s", attempt, e)
                continue
            if data.get("code") == 0 and (data.get("data") or {}).get("image_key"):
                key = data["data"]["image_key"]
                logger.info("飞书图片已上传: image_key=%s（%d 字节）", key, len(image))
                return key
            # token 失效（99991663/99991661）时重试一次
            logger.warning("飞书上传图片返回异常(第%d次): %s", attempt, data)
            if attempt == 2:
                break
        return None

    # ---------- 发消息 ----------
    def send_message(self, msg_type: str, content: dict) -> dict | None:
        """通用发消息入口：content 已按 msg_type 组织好。"""
        if not self.configured:
            logger.info("飞书应用机器人未配置，跳过通知")
            return None
        payload = {
            "receive_id": self.chat_id,
            "msg_type": msg_type,
            "content": json.dumps(content, ensure_ascii=False),
        }
        url = f"{FEISHU_OPEN_BASE}/im/v1/messages?receive_id_type=chat_id"
        for attempt in (1, 2):
            try:
                data = self._post_json(url, payload, token=self.get_token(force_refresh=(attempt == 2)))
            except Exception as e:
                logger.warning("飞书通知发送失败(第%d次): %s", attempt, e)
                continue
            if data.get("code") == 0:
                logger.info("飞书通知已发送: msg_id=%s", (data.get("data") or {}).get("message_id"))
                return data
            logger.warning("飞书通知返回异常(第%d次): %s", attempt, data)
            if attempt == 2:
                break
        return None

    def send_text(self, title: str, lines: list[str]) -> dict | None:
        """只发文字的富文本消息（无图片时用）。"""
        content = {"zh_cn": {"title": title,
                             "content": [[{"tag": "text", "text": "\n".join(lines)}]]}}
        return self.send_message("post", content)

    def send_rich(self, title: str, lines: list[str], image: bytes | None = None) -> dict | None:
        """发一条「文字 + 抓拍图」的富文本消息。

        图片上传失败时自动降级为纯文字，绝不因为图片挂了就不通知。
        """
        image_key = None
        if image:
            try:
                image_key = self.upload_image(image)
            except Exception as e:
                logger.warning("飞书图片上传异常，降级为纯文字: %s", e)
        blocks = [[{"tag": "text", "text": "\n".join(lines)}]]
        if image_key:
            blocks.append([{"tag": "img", "image_key": image_key}])
        else:
            logger.info("本次飞书消息不含图片（无图或上传失败）")
        content = {"zh_cn": {"title": title, "content": blocks}}
        return self.send_message("post", content)

    def send_feed_result(self, observation: dict, feed_ok: bool, cooldown_seconds: float,
                         image: bytes | None = None) -> dict | None:
        """投喂结果通知（每次投喂发一条，带抓拍图）。"""
        lines = [
            f"时间: {observation.get('ts_text', '')}",
            f"画面: {'红外黑白' if observation.get('is_night') else '彩色（白光/白天）'}",
            f"猫数量: {observation.get('cat_count')}",
            f"特定猫: {observation.get('cat_name') or '未知'}",
            f"置信度: {observation.get('cat_confidence')}",
            f"有狗: {'是' if observation.get('dog_present') else '否'}",
            f"在碗边: {'是' if observation.get('cat_at_bowl') else '否'}",
            f"接粮碗猫粮概率: {observation.get('food_prob')}",
            f"投喂: {'成功' if feed_ok else '失败'}",
            f"冷却: {int(cooldown_seconds // 60)} 分钟",
            f"理由: {observation.get('reason', '')}",
        ]
        title = "🐱 猫屋：已投喂" if feed_ok else "⚠️ 猫屋：投喂失败"
        return self.send_rich(title, lines, image=image)


# ======================================================================
# TP-Link IPC44AW 补光灯控制（厂商私有 UCI HTTP API）
# 注意：标准 ONVIF imaging 不暴露补光灯开关，必须用此私有协议。
# enable_light=True 时：画面已是彩色就不开灯直接识别；
#                       画面是红外黑白才开白光 -> 等切到彩色新帧 -> 用该帧识别
#                       -> 识别结束后立刻精确恢复开灯前的灯状态（失败重试）。
# ======================================================================

# orgAuthPwd 混淆表（来自设备 web 前端 class.js）已移入 .env：
# CAT_LIGHT_KEY1 / CAT_LIGHT_KEY2（见 src/.env.example），由 Config.light_key1/light_key2 读取。


def _org_auth_pwd(pwd: str, key1: str, key2: str) -> str:
    """等价于前端 orgAuthPwd()：按 (pwd[i]^key1[i])%len(key2) 取字符。"""
    if not key1 or not key2:
        raise RuntimeError("补光灯混淆密钥未配置：请设置 CAT_LIGHT_KEY1 / CAT_LIGHT_KEY2")
    out = []
    n = max(len(pwd), len(key1))
    for i in range(n):
        if i >= len(pwd):
            k, l = 187, ord(key1[i])
        elif i >= len(key1):
            k, l = ord(pwd[i]), 187
        else:
            k, l = ord(pwd[i]), ord(key1[i])
        out.append(key2[(k ^ l) % len(key2)])
    return "".join(out)


class TplinkLight:
    """TP-Link 摄像头补光灯开关。

    set() 写的是设备配置文件（永久生效，重启不丢），不是会话级的临时状态。
    若需「临时开一会再恢复」，调用方应自行 try/finally 恢复原值。
    """

    def __init__(self, host: str, username: str, password: str, timeout: int = 10,
                 key1: str = "", key2: str = ""):
        self.host = host
        self.username = username
        self.password = password
        self.timeout = timeout
        self.key1 = key1
        self.key2 = key2
        self.stok = ""

    def _post(self, path: str, body: dict) -> dict:
        url = f"http://{self.host}{path}"
        req = urllib.request.Request(
            url, data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json; charset=UTF-8"},
            method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read().decode(errors="ignore"))

    def login(self) -> bool:
        r = self._post("/", {"method": "do", "login": {
            "username": self.username,
            "password": _org_auth_pwd(self.password, self.key1, self.key2),
            "encrypt_type": "1",
        }})
        if r.get("error_code") == 0 and r.get("stok"):
            self.stok = r["stok"]
            return True
        return False

    def _ds(self, body: dict) -> dict:
        from urllib.parse import quote
        from urllib.error import HTTPError
        if not self.stok:
            self.login()
        # stok 会过期（长时间运行后 401），自动重新登录并重试一次
        for attempt in range(2):
            try:
                return self._post(f"/stok={quote(self.stok, safe='')}/ds", body)
            except HTTPError as e:
                if e.code != 401 or attempt == 1:
                    raise
                logger.info("补光灯 stok 已过期，重新登录")
                self.stok = ""
                if not self.login():
                    raise RuntimeError("补光灯重新登录失败")

    def _get(self, section: str) -> dict:
        r = self._ds({"method": "get", "image": {"name": section}})
        if r.get("error_code") != 0:
            raise RuntimeError(f"get {section} failed: {r}")
        return r["image"][section]

    # 注意：这里刻意不提供「开灯/关灯」这种简化 API。补光灯配置是永久写入设备的，
    # 而「关灯」并没有一个通用正确的值（原始模式可能是 inf_night_vision / md_night_vision /
    # auto，亮度也有多档）。任何简化的 set(white=False) 都可能把用户的原始设置覆盖掉，
    # 所以对外只保留 snapshot() + turn_on_white() + restore() 这一组精确语义的方法。

    # ---- 临时开灯用：精确快照 / 精确恢复 ----
    # 这些写操作改的都是永久配置，恢复必须写回开灯前的确切值，不能写死默认值，
    # 否则会覆盖用户原本的手动设置（如夜视模式、亮度等级）。
    def snapshot(self) -> dict:
        """读取当前全部补光灯相关配置，作为恢复凭据。"""
        sw = self._get("switch")
        cm = self._get("common")
        st = {
            "night_vision_mode": sw.get("night_vision_mode"),
            "wtl_type": cm.get("wtl_type"),
            "inf_type": cm.get("inf_type"),
            "wtl_intensity_level": sw.get("wtl_intensity_level"),
            "smartwtl": cm.get("smartwtl"),
            "smartwtl_level": cm.get("smartwtl_level"),
        }
        logger.info("补光灯当前状态已记录: %s", st)
        return st

    def turn_on_white(self) -> None:
        """强制开白光补光灯（切到白光夜视 + 白光常亮）。"""
        self._ds({"method": "set", "image": {"switch": {"night_vision_mode": "wtl_night_vision"}}})
        self._ds({"method": "set", "image": {"common": {"wtl_type": "on"}}})
        logger.info("补光灯已临时开启（白光）")

    def set_wtl_type(self, value: str) -> None:
        """只写 common.wtl_type（auto/on/off），不动其他字段。

        用于白天触发相机切回彩色（auto）以及恢复原值（off 等）。
        """
        self._ds({"method": "set", "image": {"common": {"wtl_type": value}}})
        logger.info("补光灯 wtl_type 已设置为 %s", value)

    def restore(self, st: dict) -> None:
        """把 snapshot() 记录的每个字段逐项写回。"""
        if not st:
            return
        if st.get("wtl_type") is not None:
            self._ds({"method": "set", "image": {"common": {"wtl_type": st["wtl_type"]}}})
        if st.get("night_vision_mode") is not None:
            self._ds({"method": "set", "image": {"switch": {"night_vision_mode": st["night_vision_mode"]}}})
        if st.get("inf_type") is not None:
            self._ds({"method": "set", "image": {"common": {"inf_type": st["inf_type"]}}})
        if st.get("wtl_intensity_level") is not None:
            self._ds({"method": "set", "image": {"switch": {"wtl_intensity_level": st["wtl_intensity_level"]}}})
        if st.get("smartwtl") is not None:
            self._ds({"method": "set", "image": {"common": {"smartwtl": st["smartwtl"]}}})
        if st.get("smartwtl_level") is not None:
            self._ds({"method": "set", "image": {"common": {"smartwtl_level": st["smartwtl_level"]}}})
        logger.info("补光灯已恢复到开灯前状态: %s", st)


# ======================================================================
# RTSP 取流
# ======================================================================

class FrameSlot:
    """只存「最新一帧」的容器：取流线程覆盖，检测线程按需取。

    检测线程被 VLM 调用阻塞时，期间的帧自然丢弃，不会积压延迟。
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._frame = None
        self._version = 0
        self._read_version = 0

    def put(self, frame) -> None:
        with self._lock:
            self._frame = frame
            self._version += 1

    def take(self):
        """有新帧则返回副本，否则返回 None。"""
        with self._lock:
            if self._frame is None or self._version == self._read_version:
                return None
            self._read_version = self._version
            return self._frame.copy()

    def peek(self):
        """不管有没有读过，都拿一份当前帧的副本（可能为 None）。"""
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def version(self) -> int:
        """当前帧版本号，每次 put 递增。用于确认取到的是某个时刻之后的新帧。"""
        with self._lock:
            return self._version


class Capture(threading.Thread):
    """RTSP 取流线程：独占 VideoCapture，把最新帧放进 FrameSlot。

    检测线程只读 FrameSlot，所以一次几十秒的 VLM 调用不会拖住预览。
    """

    def __init__(
        self,
        rtsp_url: str,
        slot: FrameSlot,
        preview_queue: queue.Queue | None = None,
        preview_interval: float = 0.1,
        reconnect_after: int = 10,
    ):
        super().__init__(name="capture", daemon=True)
        self.rtsp_url = rtsp_url
        self.slot = slot
        self.preview_queue = preview_queue
        self.preview_interval = preview_interval
        self.reconnect_after = reconnect_after
        self.stop_event = threading.Event()
        self.finished = threading.Event()
        self.frame_size_reported = False

    def stop(self) -> None:
        self.stop_event.set()

    def run(self) -> None:
        read_failures = 0
        invalid_frames = 0
        last_preview_ts = 0.0
        cap = None
        try:
            while not self.stop_event.is_set():
                if cap is None:
                    cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                ret, frame = cap.read()
                if not ret or frame is None:
                    read_failures += 1
                    if read_failures >= self.reconnect_after:
                        logger.info("连续读帧失败，重连摄像头")
                        cap.release()
                        cap = None
                        read_failures = 0
                        self.frame_size_reported = False
                    elif read_failures == 1 or read_failures % 20 == 0:
                        logger.info("读帧失败，0.5s 后重试")
                    time.sleep(0.5)
                    continue
                read_failures = 0

                if not frame_is_valid(frame):
                    invalid_frames += 1
                    if invalid_frames == 1 or invalid_frames % 300 == 0:
                        logger.info("画面近似纯色（解码未就绪或镜头被挡），等待有效帧")
                    continue
                if invalid_frames:
                    logger.info("已收到有效帧，此前丢弃 %d 帧", invalid_frames)
                    invalid_frames = 0
                if not self.frame_size_reported:
                    self.frame_size_reported = True
                    logger.info("画面尺寸: %s", frame.shape)

                self.slot.put(frame)

                if self.preview_queue is not None and time.time() - last_preview_ts >= self.preview_interval:
                    last_preview_ts = time.time()
                    jpg = encode_jpeg(resize(frame), quality=85)
                    if jpg is not None:
                        try:
                            self.preview_queue.get_nowait()  # 丢旧帧，始终显示最新画面
                        except queue.Empty:
                            pass
                        try:
                            self.preview_queue.put_nowait(jpg)
                        except queue.Full:
                            pass
        except Exception as e:  # 线程不能把异常抛到主线程
            logger.exception("取流线程异常退出: %s", e)
        finally:
            self.finished.set()
            if cap is not None:
                cap.release()
            logger.info("取流线程已结束")


# ======================================================================
# 预览窗口
# ======================================================================

class PreviewWindow:
    """OpenCV 用 Qt5 后端，GUI 必须留在主线程，所以这里是阻塞的 render 循环。

    由 main 在主线程调用；按 q 只关闭预览，后台取流和检测继续运行。
    """

    def __init__(self, display_queue: queue.Queue, title: str = "cat_monitor"):
        self.display_queue = display_queue
        self.title = title
        self.created = False
        self.closed = threading.Event()

    def render(self, stop_event: threading.Event | None = None) -> None:
        """阻塞渲染，直到按 q 或外部要求退出。"""
        while not self.closed.is_set():
            try:
                jpg = self.display_queue.get(timeout=0.2)
            except queue.Empty:
                if stop_event is not None and stop_event.is_set():
                    break
                continue
            frame = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            if not self.created:
                cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(self.title, frame.shape[1], frame.shape[0])
                self.created = True
            cv2.imshow(self.title, frame)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                logger.info("预览窗口：收到 q，关闭预览")
                self.closed.set()
        self.close()

    def close(self) -> None:
        if self.created:
            try:
                cv2.destroyWindow(self.title)
            except cv2.error:
                pass
            self.created = False


# ======================================================================
# 检测主流程
# ======================================================================

@dataclass
class Decision:
    """一次识别的处置结论。"""

    has_cat: bool
    bowl_empty: bool
    should_feed: bool
    skip_reason: str = ""


class CatMonitor(threading.Thread):
    """把移动侦测、VLM 识别、投喂、通知、落库串成一条流水线。

    冷却完全以数据库里最后一次成功投喂的时间为准，所以进程重启也不会重复投喂。
    """

    def __init__(
        self,
        cfg: Config,
        slot: FrameSlot,
        db: Database,
        vlm: VLMClient,
        tuya: TuyaClient,
        feishu: FeishuNotifier,
        detector: MotionDetector | None = None,
        stop_event: threading.Event | None = None,
        light: TplinkLight | None = None,
    ):
        super().__init__(name="monitor", daemon=True)
        self.cfg = cfg
        self.slot = slot
        self.db = db
        self.vlm = vlm
        self.tuya = tuya
        self.feishu = feishu
        # 补光灯（可选）：仅当画面是红外黑白时临时开白光，取完帧精确恢复原状
        self.light = light if (cfg.enable_light and light) else None
        self.detector = detector or MotionDetector(
            width=cfg.motion_width,
            trigger_ratio=cfg.motion_trigger_ratio,
            pixel_threshold=cfg.motion_pixel_threshold,
        )
        self.stop_event = stop_event or threading.Event()
        self.finished = threading.Event()
        # 仅用于控制采样节奏（每 N 秒一轮），不参与投喂判断
        self.last_tick_ts = 0.0
        self._cats = self.cfg.cat_cooldown_map()

    def _cat_map(self) -> dict[str, float]:
        """特定猫->冷却秒数映射（缓存，避免每次查询重复构造）。"""
        return self._cats

    # ---------- 线程入口 ----------
    def run(self) -> None:
        cd_desc = "，".join(f"{b} {int(v/60)}分" for b, v in self._cat_map().items())
        logger.info("检测线程启动：每 %.0fs 侦测一次；各特定猫冷却：%s",
                    self.cfg.sample_interval, cd_desc)
        try:
            while not self.stop_event.is_set():
                self._tick()
        except Exception as e:
            logger.exception("检测线程异常退出: %s", e)
        finally:
            self.finished.set()
            logger.info("检测线程已结束")

    def _tick(self) -> None:
        """一个采样周期：取帧 -> 侦测 -> (可选) 识别/投喂。

        节奏从「上一轮结束」开始算，这样一次几秒到几十秒的 VLM 调用之后
        不会立刻又触发一轮，避免连续烧 token。
        """
        try:
            wait = self.last_tick_ts + self.cfg.sample_interval - time.time()
            if self.last_tick_ts and wait > 0:
                if self.stop_event.wait(wait):
                    return

            frame = self.slot.take()
            if frame is None:
                return

            reading = self.detector.observe(frame)
            if not reading.has_baseline:
                logger.info("已建立侦测基准帧（变化比例 %.4f）", reading.ratio)
                return
            if not reading.changed:
                logger.debug("画面无变化（%.4f），跳过识别", reading.ratio)
                return

            # 两次识别的最小间隔同样以数据库里最后一条识别记录为准
            last_detection = self.db.last_detection_ts()
            since_last = float("inf") if last_detection is None else time.time() - last_detection
            if since_last < self.cfg.min_recognize_interval:
                logger.info(
                    "画面有变化（%.4f），但距上次识别仅 %.0fs，跳过",
                    reading.ratio,
                    since_last,
                )
                return

            logger.info("侦测到画面变化（%.4f），开始识别", reading.ratio)
            settled = self._wait_settle(fallback=frame)
            if settled is None:
                logger.info("拿不到可用于识别的帧，跳过本次")
                return
            self._recognize_and_act(settled, motion_ratio=reading.ratio)
        finally:
            self.last_tick_ts = time.time()

    # ---------- 等画面静止 ----------
    def _wait_settle(self, fallback=None):
        """触发后等猫走到位、画面稳定再抓帧，避免拍到运动模糊。

        以 0.2s 的节奏看最新帧，连续 settle_quiet_seconds 无移动即视为静止；
        最多等 settle_timeout 秒。超时或取流卡住时退回触发帧，不放弃识别。
        """
        deadline = time.time() + self.cfg.settle_timeout
        quiet_since = None
        last_frame = fallback
        while not self.stop_event.is_set() and time.time() < deadline:
            frame = self.slot.take()
            if frame is None:
                if self.slot.peek() is None:
                    break  # 取流还没送来新帧，直接用触发帧
                time.sleep(0.2)
                continue
            last_frame = frame
            reading = self.detector.measure(frame)
            if reading.ratio <= self.cfg.settle_quiet_ratio:
                if quiet_since is None:
                    quiet_since = time.time()
                elif time.time() - quiet_since >= self.cfg.settle_quiet_seconds:
                    self.detector.set_baseline(frame)
                    return frame
            else:
                quiet_since = None
            time.sleep(0.2)
        if last_frame is not None:
            self.detector.set_baseline(last_frame)
        return last_frame

    def _capture_lit_frame(self, fallback):
        """保证返回一帧「真实彩色」画面用于识别：本来彩色就跳过开灯，红外才开灯。

        白天/灯光充足时上游本来就是彩色帧，此时**完全不动补光灯**——
        不开灯、不写设备配置、也就不存在"忘了关灯"。只有当前帧是红外
        （通道差过低，或仍是绿色偏色的红外中间态）时，才临时开白光，
        拿到开灯后的真实彩色新帧后立刻在 finally 里恢复开灯前的确切状态。

        为什么必须在开灯后等一下再取帧（本方法的核心）：
        开白光只是让补光灯亮起来，摄像头本身不会立刻退出红外模式。实测冷态：
          0.0s ~ 6.8s   画面仍是红外灰    通道差≈0~12
          6.9s ~ 8.4s   绿色偏色中间态    通道差 25~90、色相集中度 0.97~0.99
          8.5s 起       第一帧真实彩色    通道差≈26、色相集中度 0.83
        如果开灯后马上取帧，拿到的是红外灰或绿色偏色帧，但它的通道差已经
        >= 阈值，只看 channel_diff 会当成彩色：用错 prompt、颜色比例算错，
        于是把狸花猫误判成白狸花/白猫并错误投喂。

        所以接受一帧要同时满足（缺一不可）：
          1) 帧版本已更新：是开灯后产生的新帧，不是旧缓冲里的残帧；
          2) 已等够 light_min_settle_seconds：给摄像头退出红外的最短时间；
          3) frame_is_color 为真：通道差够大 **且** 不是绿色偏色红外。
        并且要求连续两次轮询都满足（约 0.2s），避开刚好抓到一帧瞬时彩色。

        流程：判定 fallback 是否真实彩色 -> 是：直接用它，全程不碰灯
              -> 否：快照灯状态 -> 开白光 -> 轮询等上述条件
                 -> 取到即返回；灯在 finally 里马上恢复（识别在灯灭后进行，
                    既不让灯持续亮，也不会忘了关灯）。
        任何一步失败（未启灯 / 超时 / 异常 / 收到停止信号）都退回 fallback 帧，
        让主流程用红外夜视 prompt 继续识别——绝不因为灯的问题中断识别流程。
        返回 None 表示收到停止信号，本轮不应继续识别。
        """
        if self.light is None:
            return fallback
        # 关键分支：原图已经是真实彩色 -> 不需要补光，别去动灯（最常见的白天路径）
        if fallback is not None:
            src = frame_color_metrics(fallback)
            src_green_ir = is_green_ir_frame(src, self.cfg)
            if src.channel_diff >= self.cfg.day_night_channel_diff and not src_green_ir:
                logger.info("【补光灯】原图已是彩色(%s)，本轮不开灯", src.describe())
                return fallback
            logger.info(
                "【补光灯】原图不是真实彩色(%s) -> %s，需要开灯补光",
                src.describe(), "绿色偏色红外" if src_green_ir else "红外黑白",
            )
        t_begin = time.time()          # 仅用于统计整个开灯流程的总耗时
        light_state = None
        turned_on = False
        try:
            light_state = self.light.snapshot()          # 记录开灯前的确切配置（永久写入设备）
            version_before = self.slot.version()         # 开灯瞬间的帧版本号
            logger.info(
                "【补光灯】识别前开灯：开灯前状态=%s 帧版本=%d 前帧指标[%s]",
                light_state, version_before,
                frame_color_metrics(fallback).describe() if fallback is not None else "无",
            )
            self.light.turn_on_white()
            turned_on = True
            # 计时基准取「开灯指令下发完成」时刻：snapshot() 要两次 HTTP，
            # 从 t_begin 起算会白吃掉这段耗时，导致真正等灯的时间不足。
            t_on = time.time()
            deadline = t_on + self.cfg.light_settle_seconds
            poll_count = 0
            last_log = t_on
            candidate = None
            cand = ColorMetrics()
            good_streak = 0      # 连续满足条件的轮询次数
            last_reject = "尚未轮询"

            def _reject_reason(m, fresh, elapsed_s):
                """这帧为什么不能当彩色用（写进日志，便于事后复盘）。"""
                if not fresh:
                    return "帧未更新"
                if not m.valid:
                    return "帧不可用"
                if elapsed_s < self.cfg.light_min_settle_seconds:
                    return "开灯未满%.1fs(当前%.1fs)，摄像头可能还在红外模式" % (
                        self.cfg.light_min_settle_seconds, elapsed_s)
                if m.channel_diff < self.cfg.day_night_channel_diff:
                    return "通道差%.2f<阈值%.2f，仍是红外黑白" % (
                        m.channel_diff, self.cfg.day_night_channel_diff)
                return "偏色红外: %s" % green_ir_reason(m, self.cfg)

            while not self.stop_event.is_set():
                poll_count += 1
                elapsed = time.time() - t_on      # 以开灯时刻为准，不含 snapshot 的耗时
                candidate = self.slot.peek()
                ver_now = self.slot.version()
                cand = frame_color_metrics(candidate)
                is_fresh = candidate is not None and ver_now > version_before
                # 三条同时成立才算真实彩色新帧
                ok = (
                    is_fresh
                    and elapsed >= self.cfg.light_min_settle_seconds
                    and cand.valid
                    and cand.channel_diff >= self.cfg.day_night_channel_diff
                    and not is_green_ir_frame(cand, self.cfg)
                )
                good_streak = good_streak + 1 if ok else 0
                last_reject = "" if ok else _reject_reason(cand, is_fresh, elapsed)
                if time.time() - last_log >= 2.0 or (ok and good_streak >= 2):
                    last_log = time.time()
                    logger.info(
                        "【补光灯】等待开灯后画面: 已等%.1fs 轮询%d次 帧版本%d→%d [%s]%s",
                        elapsed, poll_count, version_before, ver_now, cand.describe(),
                        "" if ok else " | 未满足: " + last_reject,
                    )
                # 连续 2 次轮询都判定为真实彩色（约 0.2s）才接受，避开瞬时帧
                if ok and good_streak >= 2:
                    logger.info(
                        "【补光灯】✓ 取到开灯后真实彩色新帧: 帧版本%d→%d [%s] "
                        "开灯后等待%.1fs 流程总耗时%.1fs 连续确认%d次",
                        version_before, ver_now, cand.describe(), elapsed,
                        time.time() - t_begin, good_streak,
                    )
                    return candidate
                if time.time() >= deadline:
                    break
                time.sleep(0.2)

            if self.stop_event.is_set():
                logger.info("【补光灯】等待开灯期间收到停止信号，本轮不识别")
                return None
            logger.warning(
                "【补光灯】✗ 超时：%.1fs 内未取到开灯后的真实彩色新帧"
                "（轮询%d次, 帧版本%d→%d, 最近指标[%s], 拒绝原因: %s），"
                "退回开灯前的帧并按红外夜视继续识别",
                self.cfg.light_settle_seconds, poll_count, version_before,
                self.slot.version(), cand.describe(), last_reject or "无",
            )
            logger.warning("【补光灯】本轮补光总耗时%.1fs（含开关灯 HTTP 往返）",
                           time.time() - t_begin)
            return fallback
        except Exception as e:
            logger.warning("【补光灯】识别前开灯失败，退回开灯前的帧: %s", e, exc_info=True)
            return fallback
        finally:
            self._restore_light(light_state)
            if turned_on:
                # 开灯/关灯会让画面亮度与色彩整体剧变（红外黑白 <-> 白光彩色），
                # 旧基线已完全失效。重建基线，避免下一轮采样把「灯灭了」误判成「有物体移动」
                # 而多跑一次识别（白烧一次 VLM token）。
                self.detector.reset()
                logger.debug("【补光灯】灯已恢复，侦测基线已重置，下一轮重新建立基准")

    # ---------- 识别 + 决策 + 投喂 ----------
    def _recognize_and_act(self, frame, motion_ratio: float) -> None:
        # 保证送去识别的是彩色帧：原图已彩色则原样使用（不开灯），
        # 红外黑白才临时开白光拿「开灯后的新帧」，取到后立刻恢复灯。
        # 彩色画面下特定猫与盆粮的判定比红外灰度图准得多。
        frame = self._capture_lit_frame(frame)
        if frame is None:      # 开灯等待期间收到停止信号
            return

        # 以「真正送去识别的那一帧」为计时起点：数据库时间戳、快照文件名、延迟都对齐它
        started = time.time()
        # 画面是否红外：读这一帧的真实色彩状态（开灯成功则为彩色，
        # 开灯失败/未启用时夜间仍是红外灰度，此时走夜视 prompt）。
        # 只判 channel_diff 不够：开灯后摄像头还停在红外模式时，画面是绿色偏色的，
        # 通道差能到 25~90（比真实彩色还大），必须再排除「绿色偏色红外」，
        # 否则会按红外口径识别，把狸花猫误判成白狸花/白猫。
        frame_metrics = frame_color_metrics(frame)
        frame_green_ir = is_green_ir_frame(frame_metrics, self.cfg)
        is_night = (
            frame_metrics.channel_diff < self.cfg.day_night_channel_diff
            or frame_green_ir
        )
        logger.info(
            "识别用帧: 阈值通道差=%.2f [%s] 偏色原因[%s] -> %s",
            self.cfg.day_night_channel_diff, frame_metrics.describe(),
            green_ir_reason(frame_metrics, self.cfg),
            "红外" if is_night else "真实彩色",
        )

        jpeg = encode_jpeg(to_model_frame(frame), quality=90)
        if jpeg is None:
            logger.warning("帧编码失败，跳过识别")
            return

        try:
            obs = self.vlm.recognize(jpeg, is_night=is_night)
        except Exception as e:
            logger.warning("VLM 识别失败: %s", e)
            det_id = self.db.add_detection(
                DetectionRecord(
                    ts=started,
                    status="error",
                    is_night=is_night,
                    motion_ratio=motion_ratio,
                    model=self.cfg.vlm_model,
                    latency_ms=int((time.time() - started) * 1000),
                    image=jpeg,
                    error=str(e),
                )
            )
            self.db.add_model_inference(
                det_id, model=self.cfg.vlm_model, role="primary",
                prompt_kind="day", error=str(e),
            )
            return

        # 接粮碗专项判断：让 VLM 在整图上动态定位「带盖机器自带的碗」再判断有无粮。
        # 不依赖固定裁剪坐标——摄像头会移动，机器在画面里的位置会变。
        # 有狗、或猫根本不在碗边时，这一轮注定不投喂，专项判断只是白烧一次调用和好几秒
        if (self.cfg.tray_probe_enabled and self.vlm and decision_has_cat(obs)
                and not obs.dog_present and obs.cat_at_bowl):
            full_jpeg = encode_jpeg(to_model_frame(frame), quality=90)
            if full_jpeg:
                try:
                    tray_prob = self.vlm.check_tray(full_jpeg)
                    if tray_prob is not None:
                        logger.info("接粮碗专项覆盖 food_prob: %.2f -> %.2f", obs.food_prob, tray_prob)
                        obs.food_prob = tray_prob
                except Exception as e:
                    logger.warning("接粮碗专项判断失败，沿用主识别 food_prob: %s", e)

        decision = self._decide(obs)
        snapshot = self._save_snapshot(frame, started, is_night)

        record = DetectionRecord(
            ts=started,
            status="detected" if decision.has_cat else "no_cat",
            is_night=is_night,
            motion_ratio=motion_ratio,
            cat_count=obs.cat_count,
            cat_name=obs.cat_name,
            cat_confidence=obs.cat_confidence,
            food_prob=obs.food_prob,
            has_cat=decision.has_cat,
            bowl_empty=decision.bowl_empty,
            reason=obs.reason,
            model=obs.model,
            latency_ms=obs.latency_ms,
            snapshot_path=snapshot,
            image=jpeg,
            raw=obs.raw,
        )
        if decision.has_cat and not decision.should_feed:
            record.status = "skipped"
            record.reason = f"{obs.reason} | 未投喂: {decision.skip_reason}"

        logger.info(
            "识别结果: 猫=%d 特定猫=%s 置信度=%.2f 有狗=%s 在碗边=%s 盆粮=%.2f 夜视=%s 耗时=%dms | %s",
            obs.cat_count,
            obs.cat_name or "-",
            obs.cat_confidence,
            "是" if obs.dog_present else "否",
            "是" if obs.cat_at_bowl else "否",
            obs.food_prob,
            "是" if is_night else "否",
            obs.latency_ms,
            decision.skip_reason or ("可投喂" if decision.should_feed else "-"),
        )

        detection_id = self.db.add_detection(record)
        # 保存主模型本次推理结果（每个模型各自一条，供离线用其它模型对比校验）
        self.db.add_model_inference(
            detection_id,
            model=obs.model or self.cfg.vlm_model,
            role="primary",
            prompt_kind="day",
            obs=obs,
        )
        if not decision.should_feed:
            return

        # jpeg 与送 VLM 的是同一帧（to_model_frame 不缩分辨率），直接复用，不重复编码
        self._feed(detection_id, obs, record.ts, jpeg)

    def _restore_light(self, state: dict) -> None:
        """恢复补光灯（= 关掉刚才为识别临时开的白光）。

        灯配置是永久写入设备的，恢复不回去 = 灯一直亮着。所以这里不是"尽力而为"，
        而是失败了就重试（最多 3 次，间隔递增），每次都重新读回设备实际状态比对；
        全部失败才记 error 级日志提示人工检查。任何异常都不向外抛，不影响主流程。
        """
        if not state:
            return
        attempts = 3
        for attempt in range(1, attempts + 1):
            try:
                logger.info("【补光灯】开始恢复开灯前状态(第%d/%d次): %s", attempt, attempts, state)
                self.light.restore(state)
                after = self.light.snapshot()
                consistent = all(after.get(k) == v for k, v in state.items())
                if consistent:
                    logger.info("【补光灯】✓ 恢复成功，状态与开灯前一致: %s", after)
                    return
                logger.warning(
                    "【补光灯】✗ 第%d次恢复后状态不一致！期望=%s 实际=%s", attempt, state, after,
                )
            except Exception as e:
                logger.warning("【补光灯】第%d次恢复出错: %s", attempt, e)
            if attempt < attempts:
                time.sleep(0.5 * attempt)
        logger.error("【补光灯】✗ 连续 %d 次恢复失败，灯可能仍处于开灯状态，请人工检查设备！"
                     " 期望状态=%s", attempts, state)

    def _decide(self, obs) -> Decision:
        """判定是否有猫、食槽是否空、是否该喂（冷却查数据库）。

        自动喂食机下方的敞口食槽里有粮就不喂、没粮才喂；
        特定猫必须在固定列表里，并已过该只猫独立冷却。

        投喂必须同时满足（任一不满足都不喂）：
          1) 明确是猫、恰好一只、置信度达标；
          2) 画面里没有狗——狗会把碗吃空，让"碗空"一直成立；
          3) 那只猫确实站在接粮碗边（正在吃/正要吃）——猫在别处不算；
          4) 接粮碗里没粮；
          5) 猫名属于白狸花/奶牛/白猫，且已过该只猫冷却。
        """
        # 必须"明确是猫"才算有猫：疑似/长得像/猫形物体一律不算
        if obs.cat_count >= 1 and not obs.cat_confirmed:
            logger.info("疑似猫（未明确），按无猫处理，不投喂")
            return Decision(has_cat=False, bowl_empty=None,
                            should_feed=False, skip_reason="疑似猫/未明确是猫")
        has_cat = (obs.cat_count >= 1 and obs.cat_confirmed
                   and obs.cat_confidence >= self.cfg.cat_confidence_threshold)

        if not has_cat:
            return Decision(has_cat=False, bowl_empty=None, should_feed=False)
        # 硬闸 1：画面里有狗一律不投喂。
        # 狗会把碗吃空，让"碗空"这个前置条件一直成立；而猫可能只是在画面别的角落。
        # 这类场景下投喂 = 喂给狗，必须直接拦住，不看猫名、不看碗。
        if obs.dog_present:
            logger.info("画面中有狗（dog_present=True），不投喂")
            return Decision(
                has_cat=True,
                bowl_empty=None,
                should_feed=False,
                skip_reason="画面中有狗，不投喂（避免喂给狗）",
            )
        # 只有画面里恰好一只猫时才投喂；多猫场景不喂（避免抢食/喂错/重复投喂）
        if obs.cat_count != 1:
            logger.info("画面中有 %d 只猫（非单猫），不投喂", obs.cat_count)
            return Decision(
                has_cat=True,
                bowl_empty=None,
                should_feed=False,
                skip_reason=f"画面有 {obs.cat_count} 只猫，非单猫不投喂",
            )
        # 硬闸 2：那只猫必须真的在接粮碗边（正在吃/正要吃）。
        # 猫名对但猫在远处/桶边/只露半个身子时不能喂——那碗空是别的动物吃空的。
        if not obs.cat_at_bowl:
            logger.info("猫不在接粮碗边（cat_at_bowl=False），不投喂")
            return Decision(
                has_cat=True,
                bowl_empty=None,
                should_feed=False,
                skip_reason="猫不在接粮碗边（可能只是路过/在远处），不投喂",
            )
        # 自动喂食机食槽有粮就不投喂（只看猫吃到粮的敞口盘，不含储粮仓）
        bowl_empty = obs.food_prob < self.cfg.food_empty_threshold
        if not bowl_empty:
            logger.info("接粮碗有粮(概率 %.2f)，不投喂", obs.food_prob)
            return Decision(
                has_cat=True,
                bowl_empty=False,
                should_feed=False,
                skip_reason=f"接粮碗有粮(概率 {obs.food_prob:.2f})",
            )
        # 猫名必须归一成列表里那三只特定猫之一；其余一律不投喂
        cat_name = normalize_cat(obs.cat_name)
        if cat_name == UNKNOWN_CAT:
            said_other = _cat_said_other(obs)
            why = ("识别为其它猫（不属于白狸花/奶牛/白猫），不投喂"
                   if said_other else
                   f"猫名未知({obs.cat_name or '空'})，不在可投喂列表，不投喂")
            logger.info("特定猫判定：%s", why)
            return Decision(
                has_cat=True,
                bowl_empty=True,
                should_feed=False,
                skip_reason=why,
            )
        # 投喂前再查一次数据库：VLM 调用可能耗时十几秒，期间可能已被别的进程喂过
        # 每只特定猫独立冷却：只看本次识别到的特定猫上次是何时喂的
        can_feed, wait_reason = self.db.feed_gate(
            cat_name=cat_name, cat_map=self._cat_map()
        )
        if not can_feed:
            return Decision(
                has_cat=True,
                bowl_empty=True,
                should_feed=False,
                skip_reason=wait_reason,
            )
        if self.cfg.dry_run:
            return Decision(
                has_cat=True, bowl_empty=True, should_feed=False, skip_reason="dry-run 模式"
            )
        return Decision(has_cat=True, bowl_empty=True, should_feed=True)

    def _feed(self, detection_id: int, obs, ts: float, image: bytes | None = None) -> None:
        """投喂一次 + 发一次飞书（带抓拍图）。

        两段式：先在数据库里原子占位（reserve_feed），拿到名额才真的下发涂鸦命令，
        最后把占位补成最终结果（finish_feed）。这样即使进程在中间被杀，
        也不会因为「内存里没记下已投喂」而重复喂第二遍。
        """
        cat_name = normalize_cat(obs.cat_name)
        cooldown = cooldown_for_cat(cat_name, self.cfg)
        logger.info("本次投喂特定猫=%s，冷却时长=%.0f 分钟", cat_name, cooldown / 60.0)
        feeding_id, reason = self.db.reserve_feed(
            cat_name=cat_name,
            detection_id=detection_id,
            device_id=self.cfg.tuya_device_id,
            command=self.cfg.tuya_feed_command,
            amount=1,
            cat_map=self._cat_map(),
        )
        if feeding_id is None:
            # 从判定到下发之间被别的进程抢先喂了
            logger.info("放弃投喂：%s", reason)
            return

        result = FeedResult(success=False, response=None, error="未执行")
        try:
            result = self.tuya.feed(amount=1)
        except Exception as e:  # 网络/超时等异常也要落库，否则占位会一直挂着
            logger.exception("涂鸦投喂异常: %s", e)
            result = FeedResult(success=False, response=None, error=f"涂鸦投喂异常: {e}")
        finally:
            self.db.finish_feed(
                feeding_id=feeding_id,
                success=result.success,
                response=result.response,
                error=result.error,
                ts=time.time(),
            )

        if result.success:
            self.db.mark_detection_fed(detection_id)
            logger.info("已投喂(%s)，进入 %.0f 分钟冷却", cat_name, cooldown / 60.0)
        else:
            logger.warning("投喂失败: %s", result.error)

        payload = obs.to_dict()
        payload["ts_text"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))
        payload["cat_name"] = cat_name
        # 失败也发（带图更方便排查）；图片上传失败会自动降级为纯文字
        self.feishu.send_feed_result(payload, result.success, cooldown, image=image)

    # ---------- 快照 ----------
    def _save_snapshot(self, frame, ts: float, is_night: bool) -> str | None:
        if not self.cfg.save_snapshots:
            return None
        try:
            os.makedirs(self.cfg.snapshot_dir, exist_ok=True)
            name = time.strftime("%Y%m%d_%H%M%S", time.localtime(ts))
            # 后缀沿用 night/day（= 红外黑白 / 彩色），与历史快照保持一致。
            # 白天本来就是彩色、夜间开灯后也是彩色，所以绝大多数是 day；
            # 只有夜间开灯失败退回红外帧时才会是 night。
            suffix = "night" if is_night else "day"
            path = os.path.join(self.cfg.snapshot_dir, f"{name}_{suffix}.jpg")
            cv2.imwrite(path, frame)
            return path
        except Exception as e:
            logger.warning("保存快照失败: %s", e)
            return None


# ======================================================================
# 命令行
# ======================================================================

def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="猫屋监控：移动侦测 + VLM 识别 + 自动投喂")
    p.add_argument("-s", "--show", action="store_true", help="弹出预览窗口")
    p.add_argument("--dry-run", action="store_true", help="只识别，不投喂")
    p.add_argument("--interval", type=float, help="移动侦测采样间隔（秒，默认 10）")
    p.add_argument("--cooldown", type=float,
                   help="没有特定猫信息时的兜底冷却秒数（正常投喂的冷却由 config.py 按特定猫决定，当前 3600 = 1 小时）")
    p.add_argument("--db", dest="db_path", help="SQLite 路径（默认 monitor.db）")
    p.add_argument("--log-level", default=None, help="DEBUG/INFO/WARNING")
    p.add_argument("--stats", action="store_true", help="打印数据库统计后退出")
    p.add_argument("--history", type=int, metavar="N", help="打印最近 N 条识别与投喂记录")
    p.add_argument("--image", type=int, metavar="ID", help="导出某条识别记录的图片到当前目录")
    p.add_argument("--image-out", default=None, metavar="PATH", help="--image 的输出路径")
    p.add_argument("--recognize", metavar="IMAGE", help="对单张图片识别一次（调试）")
    p.add_argument("--verify", type=int, metavar="ID",
                   help="用校验模型重新识别某条已保存的识别记录（不投喂，结果存 model_inferences）")
    p.add_argument("--verify-latest", type=int, metavar="N",
                   help="用校验模型校验最近 N 条带猫的已保存识别记录")
    p.add_argument("--verify-models", default=None, metavar="MODELS",
                   help="校验用模型列表（逗号分隔；默认用 config.py 的 VERIFY_MODELS）")
    p.add_argument("--model-results", type=int, metavar="ID",
                   help="查看某条识别记录各模型的推理结果")
    p.add_argument("--test-feed", action="store_true", help="立即下发一次投喂指令（调试）")
    p.add_argument("--test-feishu", action="store_true", help="发送一条测试飞书消息")
    return p


def apply_args(cfg: Config, args: argparse.Namespace) -> Config:
    if args.show:
        cfg.show_preview = True
    if args.dry_run:
        cfg.dry_run = True
    if args.interval is not None:
        cfg.sample_interval = args.interval
    if args.cooldown is not None:
        cfg.feed_cooldown_seconds = args.cooldown
    if args.db_path:
        cfg.db_path = args.db_path
    if args.log_level:
        cfg.log_level = args.log_level
    return cfg


# ---------- 调试子命令 ----------
def make_vlm_client(cfg: Config, model: str | None = None,
                    fallback_models: list[str] | None = None) -> VLMClient:
    """构造 VLM 客户端。部署运行只传单个模型（不降级到别的模型）；校验时可指定多个。"""
    return VLMClient(
        base_url=cfg.vlm_base_url,
        api_key=cfg.vlm_api_key,
        model=model or cfg.vlm_model,
        mime=cfg.vlm_mime,
        timeout=cfg.vlm_timeout,
        max_retries=cfg.vlm_max_retries,
        rate_limit_retries=cfg.vlm_rate_limit_retries,
        rate_limit_backoff=cfg.vlm_rate_limit_backoff,
        invalid_output_retries=cfg.vlm_invalid_output_retries,
        fallback_models=fallback_models or [],
    )


def cmd_stats(db: Database, cfg: "Config") -> int:
    stats = db.stats()
    print(f"识别记录: {stats['detections']} 条，其中识别到猫: {stats['cat_detections']} 条")
    print(f"成功投喂: {stats['feedings']} 次")
    if stats["cats"]:
        print("特定猫分布:")
        for cat_name, count in stats["cats"].items():
            print(f"  {cat_name}: {count}")
    if stats.get("model_inferences"):
        print("各模型推理记录:")
        for key, count in stats["model_inferences"].items():
            print(f"  {key}: {count}")
    print("各特定猫冷却状态:")
    for b in CAT_LIST:
        ok, why = db.feed_gate(cat_name=b, cat_map=cfg.cat_cooldown_map())
        if not ok:
            print(f"  {b}: {why}")
    print("  （未列出的特定猫均可投喂）")
    last = db.last_successful_feed_ts()
    if last:
        print("最后成功投喂:", time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(last)))
    return 0


def cmd_image(db: Database, detection_id: int, out_path: str | None) -> int:
    blob = db.detection_image(detection_id)
    if not blob:
        print(f"识别记录 {detection_id} 没有保存图片")
        return 1
    out = out_path or f"detection_{detection_id}.jpg"
    with open(out, "wb") as f:
        f.write(blob)
    print(f"已导出识别记录 {detection_id} 的图片: {out} ({len(blob)} 字节)")
    return 0


def cmd_history(db: Database, limit: int) -> int:
    print("=== 最近识别 ===")
    for r in db.recent_detections(limit):
        ts = time.strftime("%m-%d %H:%M:%S", time.localtime(r["ts"]))
        print(
            f"[{r['id']}] {ts} {r['status']:<10} 猫={r['cat_count']} "
            f"特定猫={r['cat_name'] or '-'} 置信度={r['cat_confidence']} "
            f"盆粮={r['food_prob']} 夜视={bool(r['is_night'])} 已喂={bool(r['fed'])}"
        )
    print("=== 最近投喂 ===")
    for r in db.recent_feedings(limit):
        ts = time.strftime("%m-%d %H:%M:%S", time.localtime(r["ts"]))
        print(
            f"[{r['id']}] {ts} {'下发中' if r['pending'] else ('成功' if r['success'] else '失败')} "
            f"设备={r['device_id']} 命令={r['command']} "
            f"关联识别={r['detection_id']} 错误={r['error'] or '-'}"
        )
    return 0


def cmd_recognize(cfg: Config, image_path: str) -> int:
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"无法读取图片: {image_path}", file=sys.stderr)
        return 2
    # 与主流程同一套判定：通道差 + 绿色偏色红外，避免只凭通道差把绿色红外当彩色
    img_metrics = frame_color_metrics(frame)
    night = is_night_frame(frame, cfg, cfg.day_night_channel_diff)
    logger.info("命令行单帧判定: 阈值通道差=%.2f [%s] 偏色原因[%s] -> %s",
                cfg.day_night_channel_diff, img_metrics.describe(),
                green_ir_reason(img_metrics, cfg),
                "红外" if night else "真实彩色")
    jpeg = encode_jpeg(to_model_frame(frame), quality=90)
    if jpeg is None:
        print("图片编码失败", file=sys.stderr)
        return 2
    vlm = make_vlm_client(cfg)
    obs = vlm.recognize(jpeg, is_night=night)
    print(f"夜视: {night}  耗时: {obs.latency_ms}ms")
    for key, value in obs.to_dict().items():
        print(f"  {key}: {value}")
    return 0


def _format_inference_row(r: dict) -> str:
    ts = time.strftime("%m-%d %H:%M:%S", time.localtime(r["ts"]))
    if r.get("error"):
        return f"[{r['id']}] {ts} {r['model']} ({r['role']}) 失败: {r['error']}"
    return (
        f"[{r['id']}] {ts} {r['model']} ({r['role']}) 猫={r['cat_count']} "
        f"明确={r['cat_confirmed']} 特定猫={r['cat_name'] or '-'}"
        f"(原始={r['raw_cat_name'] or '-'}) 置信度={r['cat_confidence']} "
        f"狗={r['dog_present']} 碗边={r['cat_at_bowl']} 盆粮={r['food_prob']} "
        f"提示={r['prompt_kind']} 耗时={r['latency_ms']}ms"
    )


def cmd_model_results(db: Database, detection_id: int) -> int:
    rows = db.model_inferences(detection_id)
    if not rows:
        print(f"识别记录 {detection_id} 还没有任何模型推理结果")
        return 1
    print(f"=== 识别记录 {detection_id} 的各模型推理结果（最新在前） ===")
    for r in rows:
        print(_format_inference_row(r))
    return 0


def _verify_one(cfg: Config, db: Database, detection_id: int, models: list[str]) -> bool:
    """用多个模型对某条已保存图片各推理一次，结果写入 model_inferences（不投喂）。"""
    row = db.detection(detection_id)
    if row is None:
        print(f"识别记录 {detection_id} 不存在", file=sys.stderr)
        return False
    image = row.get("image")
    if not image and row.get("snapshot_path"):
        path = row["snapshot_path"]
        if not os.path.isabs(path):
            path = os.path.join(PROJECT_ROOT, path)
        try:
            with open(path, "rb") as f:
                image = f.read()
        except OSError as e:
            print(f"读取快照失败 {path}: {e}", file=sys.stderr)
    if not image:
        print(f"识别记录 {detection_id} 没有保存图片，无法校验", file=sys.stderr)
        return False
    is_night = bool(row.get("is_night"))
    prompt_kind = "day"
    ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(row["ts"]))
    print(f"校验识别记录 {detection_id}（{ts} 原模型={row.get('model') or '-'} "
          f"原猫名={row.get('cat_name') or '-'} 提示={prompt_kind}）: 模型={models}")
    ok_any = False
    for model in models:
        client = make_vlm_client(cfg, model=model)
        try:
            obs = client.recognize(image, is_night=is_night)
        except Exception as e:
            db.add_model_inference(detection_id, model=model, role="verify",
                                   prompt_kind=prompt_kind, error=str(e))
            print(f"  {model}: 失败: {e}")
            continue
        db.add_model_inference(detection_id, model=model, role="verify",
                               prompt_kind=prompt_kind, obs=obs)
        ok_any = True
        print(f"  {model}: 猫={obs.cat_count} 明确={obs.cat_confirmed} "
              f"特定猫={obs.cat_name} 置信度={obs.cat_confidence:.2f} "
              f"狗={obs.dog_present} 碗边={obs.cat_at_bowl} "
              f"盆粮={obs.food_prob:.2f} 耗时={obs.latency_ms}ms | {obs.reason}")
    return ok_any


def cmd_verify(cfg: Config, db: Database, detection_id: int, models: list[str]) -> int:
    ok = _verify_one(cfg, db, detection_id, models)
    print("--- 该记录已保存的各模型结果 ---")
    cmd_model_results(db, detection_id)
    return 0 if ok else 1


def cmd_verify_latest(cfg: Config, db: Database, limit: int, models: list[str]) -> int:
    rows = db.recent_detections_with_image(limit, cat_only=True)
    if not rows:
        print("没有可校验的带猫识别记录（需要已保存图片）")
        return 1
    print(f"将校验最近 {len(rows)} 条带猫记录: {[r['id'] for r in rows]}")
    ok_any = False
    for r in rows:
        if _verify_one(cfg, db, int(r["id"]), models):
            ok_any = True
    return 0 if ok_any else 1


def cmd_test_feed(cfg: Config, db: Database) -> int:
    """手动投喂一次（调试用）。

    同样走数据库占位，所以冷却中会被拒绝、成功后也会正常进入冷却，
    与后台线程的判断口径完全一致。想跳过冷却就用 --cooldown 0。
    """
    client = TuyaClient(
        access_id=cfg.tuya_access_id,
        access_secret=cfg.tuya_access_secret,
        device_id=cfg.tuya_device_id,
        region=cfg.tuya_region,
        feed_command=cfg.tuya_feed_command,
        timeout=cfg.tuya_timeout,
    )
    if not client.configured:
        print("涂鸦未配置：请设置 CAT_TUYA_ACCESS_ID / CAT_TUYA_ACCESS_SECRET / CAT_TUYA_DEVICE_ID")
        return 2
    feeding_id, reason = db.reserve_feed(
        cat_name=UNKNOWN_CAT,
        device_id=cfg.tuya_device_id,
        command=cfg.tuya_feed_command,
        amount=1,
        cat_map=cfg.cat_cooldown_map(),
    )
    if feeding_id is None:
        print(f"未投喂：{reason}（可用 --cooldown 0 临时跳过冷却）")
        return 3
    result = FeedResult(success=False, response=None, error="未执行")
    try:
        result = client.feed(amount=1)
    except Exception as e:
        result = FeedResult(success=False, response=None, error=f"涂鸦投喂异常: {e}")
    finally:
        db.finish_feed(
            feeding_id=feeding_id,
            success=result.success,
            response=result.response,
            error=result.error,
            ts=time.time(),
        )
    print("成功" if result.success else f"失败: {result.error}")
    if result.response:
        print(result.response)
    return 0 if result.success else 1


def cmd_test_feishu(cfg: Config) -> int:
    """发一条测试消息（带一张最新快照图，验证图片通道）。"""
    notifier = FeishuNotifier(
        cfg.feishu_app_id, cfg.feishu_app_secret, cfg.feishu_chat_id, cfg.feishu_timeout)
    if not notifier.configured:
        print("飞书未配置：请设置 CAT_FEISHU_APP_ID / CAT_FEISHU_APP_SECRET / CAT_FEISHU_CHAT_ID")
        return 2
    image = None
    try:
        snaps = sorted(glob.glob(os.path.join(cfg.snapshot_dir, "*.jpg")))
        if snaps:
            with open(snaps[-1], "rb") as f:
                image = f.read()
            print(f"附带最新快照: {snaps[-1]}（{len(image)} 字节）")
        else:
            print("没有可用快照，本条仅发文字")
    except Exception as e:
        print(f"读取快照失败（本条仅发文字）: {e}")
    data = notifier.send_rich(
        "🐱 cat_monitor 测试", ["测试消息", time.strftime("%Y-%m-%d %H:%M:%S")], image=image)
    print(data if data else "发送失败")
    return 0 if data else 1


# ---------- 主循环 ----------
def run(cfg: Config) -> int:
    db = Database(cfg.db_path)
    slot = FrameSlot()
    display_queue = queue.Queue(maxsize=1) if cfg.show_preview else None

    vlm = make_vlm_client(cfg)
    tuya = TuyaClient(
        access_id=cfg.tuya_access_id,
        access_secret=cfg.tuya_access_secret,
        device_id=cfg.tuya_device_id,
        region=cfg.tuya_region,
        feed_command=cfg.tuya_feed_command,
        timeout=cfg.tuya_timeout,
    )
    feishu = FeishuNotifier(
        cfg.feishu_app_id, cfg.feishu_app_secret, cfg.feishu_chat_id, cfg.feishu_timeout)
    detector = MotionDetector(
        width=cfg.motion_width,
        trigger_ratio=cfg.motion_trigger_ratio,
        pixel_threshold=cfg.motion_pixel_threshold,
    )
    # 补光灯（可选）：每次识别前临时开白光，识别后自动恢复
    light = TplinkLight(cfg.light_host, cfg.light_username, cfg.light_password,
                        key1=cfg.light_key1, key2=cfg.light_key2)
    if cfg.enable_light:
        logger.info("补光灯已启用: %s（原图已是彩色则不开灯；红外黑白才开白光，取帧后立即恢复）",
                    cfg.light_host)
    else:
        logger.info("补光灯未启用")

    stop_event = threading.Event()

    if not tuya.configured:
        logger.warning("涂鸦未配置，将只识别不投喂")
    if not feishu.configured:
        logger.info("飞书应用机器人未配置，不发送通知")

    for b in CAT_LIST:
        ok, why = db.feed_gate(cat_name=b, cat_map=cfg.cat_cooldown_map())
        if not ok:
            logger.info("启动时 %s 处于冷却中：%s", b, why)

    capture = Capture(
        rtsp_url=cfg.rtsp_url,
        slot=slot,
        preview_queue=display_queue,
        preview_interval=cfg.preview_interval,
    )
    monitor = CatMonitor(
        cfg=cfg,
        slot=slot,
        db=db,
        vlm=vlm,
        tuya=tuya,
        feishu=feishu,
        detector=detector,
        stop_event=stop_event,
        light=light,
    )

    def handle_signal(signum, _frame):
        logger.info("收到信号 %s，准备退出", signum)
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, handle_signal)
        except (ValueError, OSError):
            pass

    capture.start()
    monitor.start()

    try:
        if cfg.show_preview and display_queue is not None:
            PreviewWindow(display_queue).render(stop_event=stop_event)
            logger.info("已关闭预览窗口，后台检测继续运行（Ctrl+C 退出）")
        while not stop_event.is_set() and not monitor.finished.is_set():
            stop_event.wait(0.5)
    finally:
        stop_event.set()
        capture.stop()
        capture.join(timeout=10)
        monitor.join(timeout=10)
        db.close()
        logger.info("已退出")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = apply_args(Config.from_env(), args)
    setup_logging(cfg.log_level)

    # RTSP 走 TCP 并关掉缓冲，避免延迟堆积
    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|fflags;nobuffer")

    if args.model_results:
        db = Database(cfg.db_path)
        try:
            return cmd_model_results(db, args.model_results)
        finally:
            db.close()
    if args.verify or args.verify_latest:
        models = parse_model_list(args.verify_models) if args.verify_models else list(VERIFY_MODELS)
        if not models:
            print("没有配置校验模型", file=sys.stderr)
            return 2
        db = Database(cfg.db_path)
        try:
            if args.verify:
                return cmd_verify(cfg, db, args.verify, models)
            return cmd_verify_latest(cfg, db, args.verify_latest, models)
        finally:
            db.close()
    if args.stats or args.history or args.image:
        db = Database(cfg.db_path)
        try:
            if args.stats:
                return cmd_stats(db, cfg)
            if args.image:
                return cmd_image(db, args.image, args.image_out)
            return cmd_history(db, args.history)
        finally:
            db.close()
    if args.recognize:
        return cmd_recognize(cfg, args.recognize)
    if args.test_feed:
        db = Database(cfg.db_path)
        try:
            return cmd_test_feed(cfg, db)
        finally:
            db.close()
    if args.test_feishu:
        return cmd_test_feishu(cfg)
    return run(cfg)


if __name__ == "__main__":
    sys.exit(main())
