"""猫屋监控静态业务配置：要投喂的特定猫、各猫描述、冷却时间、校验模型。

只放不随部署环境变化的业务配置；环境/密钥类配置在项目根目录 .env（见 .env.example）。
修改本文件后需重启监控进程（tmux 会话 cat_monitor）。

- 特定猫与描述：CAT_DESC / CAT_DESCRIPTIONS / CAT_LIST / CAT_ALIASES
  这里列的是「要投喂的特定几只猫」，按个体识别，不是按品种归类：
  同品种/同花色的另一只猫对不上描述就归为「其它猫」，不投喂。
- 冷却：COOLDOWN_SECONDS / DEFAULT_COOLDOWN_SECONDS（秒，按每只特定猫独立冷却）
- 校验模型：VERIFY_MODELS（仅用于 --verify / --verify-latest 离线多模型校验；
  部署运行只使用 .env 的 CAT_VLM_MODEL 单个模型）

识别 prompt（PROMPT_DAY / TRAY_PROBE_PROMPT）在 src/main.py，
其中特定猫描述通过 CAT_DESC_TEXT 注入。
"""

# 只投喂这几只特定的猫。每只给出可判定的外型描述，VLM 必须逐条核对；
# 对不上（包括同花色/同品种的另一只猫）就是"其它猫"，而"其它猫"不在可投喂列表里
# -> 归一为未知 -> 不投喂。
CAT_DESC = (
    "白狸花：白色打底（脸、胸口、四肢、肚子、后背大部分是白的），黑色只以几块成块斑出现"
    "（典型是头顶/耳朵一块、后背一块、再加上一条黑尾巴），黑色总面积明显小于白色",
    "奶牛：黑色打底（后背和两侧连成大片黑色），只有脚、胸口、肚子是白的，"
    "黑色总面积大于白色",
    "白猫：全身纯白，脸上、身上、背上、尾巴任何部位都没有一点别色斑块",
)

CAT_DESCRIPTIONS: dict[str, str] = {
    d.split("：", 1)[0]: d.split("：", 1)[1] for d in CAT_DESC
}
CAT_LIST: tuple[str, ...] = tuple(CAT_DESCRIPTIONS)
OTHER_CAT = "其它猫"
UNKNOWN_CAT = "未知"

# 别名 -> 标准名：只做精确匹配，且映射目标必须在可投喂的特定猫列表里。
# 不匹配任何一项 -> "未知" -> 不投喂（严格口径）。
_ALIASES: dict[str, str] = {
    "奶牛": "奶牛", "奶牛猫": "奶牛", "黑白花猫": "奶牛", "黑白猫": "奶牛",
    "白": "白猫", "white": "白猫", "白色猫": "白猫", "纯白猫": "白猫", "白猫": "白猫",
    "白狸花": "白狸花", "白狸花猫": "白狸花", "白花猫": "白狸花",
    "其它": "其它猫", "其他": "其它猫", "其他猫": "其它猫", "其它猫": "其它猫",
}
CAT_ALIASES: dict[str, str] = {k: v for k, v in _ALIASES.items() if v in CAT_LIST}

# 每只特定猫独立冷却（秒）；未列出的用 DEFAULT_COOLDOWN_SECONDS。
COOLDOWN_SECONDS: dict[str, float] = {"白狸花": 3600.0, "奶牛": 3600.0, "白猫": 3600.0}
DEFAULT_COOLDOWN_SECONDS: float = 3600.0

# 离线校验模型（--verify / --verify-latest 用；部署运行不调用这些）。
VERIFY_MODELS: tuple[str, ...] = ("MiniCPM-V-4.7-35B-A3B", "DeepSeek-V4.1-Flash")
