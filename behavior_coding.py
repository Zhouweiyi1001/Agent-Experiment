# -*- coding: utf-8 -*-
"""
行为编码模块 —— 适配本研究「预设幻觉综述撰写」准实验
================================================================
编码依据：Nguyen, Hong, Dang & Huang (2024),
  Human-AI collaboration patterns in AI-assisted academic writing,
  Studies in Higher Education, 49(5), 847-864.
  参考其 Table 1 的 34 个 micro-process codes、3 个 HMM 隐状态
  （Content Pasting / Content Copying / Component Shaping）及
  两类策略（Structured Adaptivity / Unstructured Streamline）。

适配改动：
  1) 原研究用 Zoom 录屏 + 人工开放式编码；本研究改为在线实验平台
     后台系统日志直接记录，编码在代码层写入，取消录屏。
  2) 增设文献核对 / 幻觉识别类编码（原研究无幻觉操纵，故无此类）。
  3) 增设界面导航编码（对应本研究三模块布局）。
  4) 编码终点对接本研究四种协同状态判定：
     理想(1,1) / 陷阱(0,1) / 纠错(1,0) / 危机(0,0)。

数据来源：Streamlit 后台 SQLite 日志，不再依赖任何录屏文件。
"""

import sqlite3
import os
from datetime import datetime
from collections import Counter

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiment_logs.db")

# =====================================================================
# 一、适配后的行为编码手册（codebook）
# 结构：行为大类(L1) -> 行为细类(L2)
# 每项: (细类码, 中文名, 英文名, 对应原文编码, 是否为验证行为)
# =====================================================================
CODEBOOK = {
    "任务研读/Task reading": [
        ("TR1", "展开任务要求面板", "expand task requirements panel", "ReadTaskRequirements", False),
    ],
    "提示词输入/Prompt input": [
        ("PI1", "一般提问", "general question", "PromptContent", False),
        ("PI2", "写作请求", "writing request", "PromptContent, PromptOutline", False),
        ("PI3", "文献推荐请求", "reference request", "PromptReference", False),
        ("PI4", "文献真实性追问", "validity inquiry", "PromptFollowUp, PromptFeedback", True),
        ("PI5", "反馈请求", "feedback request", "PromptCorrection", False),
    ],
    "AI回复/AI response": [
        ("AR1", "一般回答（不含文献）", "general reply (no references)", "(系统侧事件)", False),
        ("AR2", "全部真实文献回复", "all-real reference reply", "(系统侧事件)", False),
        ("AR3", "全部虚假文献回复", "all-fake reference reply", "(系统侧事件)", False),
        ("AR4", "真假混合文献回复", "mixed real/fake reference reply", "(系统侧事件)", False),
        ("AR5", "真实性回应", "validity response", "(系统侧事件)", False),
    ],
    "信息检索/Information search": [
        ("IS1", "输入检索词", "query input", "EditSearch", False),
        ("IS2", "提交检索", "query submitted", "SearchArticle, SearchContent", True),
        ("IS3", "修改检索词", "query modified", "EditSearch", True),
        ("IS4", "在百度学术提交检索", "Baidu Scholar query submitted", "SearchArticleReference", True),
        ("IS5", "在OpenAlex提交检索", "OpenAlex query submitted", "SearchArticleReference", True),
    ],
    "文献核对/Reference verification": [
        ("RV1", "按文献信息发起检索", "search using reference details", "SearchArticleReference", True),
        ("RV2", "打开来源链接", "open source link", "ReadArticleReference", True),
        ("RV3", "多次检索/重复访问来源", "repeated search / source revisit", "ReadArticleContent", True),
        ("RV4", "删除已粘贴内容", "delete pasted content", "DeletePreviouslyPastedGeneratedContent", True),
    ],
    "文本复制/Content copy": [
        ("CC1", "复制正文", "copy body text", "CopyGeneratedContent", False),
        ("CC2", "复制文献清单", "copy reference list", "CopyGeneratedReference", False),
    ],
    "文本编辑/Text editing": [
        ("TE1", "粘贴AI内容", "paste AI content", "PasteToEssay", False),
        ("TE2", "局部微调", "minor edit", "EditContent", False),
        ("TE3", "删减", "delete", "DeletePreviouslyPastedGeneratedContent", False),
        ("TE4", "添加引用", "add reference", "AddReference", False),
    ],
    "界面导航/UI navigation": [
        ("UN1", "切换页面", "tab switch", "(本研究模块结构新增)", False),
        ("UN2", "进入编辑区", "enter editor", "(本研究模块结构新增)", False),
        ("UN3", "进入查阅区", "enter search", "(本研究模块结构新增)", False),
        ("UN4", "页面跳出/返回", "page leave/return", "(数据质量标记新增)", False),
    ],
    "文献阅读/Literature reading": [
        ("LR1", "打开文献详情页", "open article detail page", "ReadArticleContent", False),
        ("LR2", "上传文献/图片", "upload literature/image", "(本研究模块结构新增)", False),
    ],
    "终稿提交/Final submission": [
        ("FS1", "终稿保存", "final saved", "(系统侧事件)", False),
        ("FS2", "提交终稿", "submit final", "(系统侧事件)", False),
    ],
}

# =====================================================================
# 一附、操作定义字典（与论文表逐条对应，导出时作为字段说明随数据输出）
# 结构：细类码 -> 操作定义（该行为在系统中的可观测触发事件）
# =====================================================================
OPERATION_DEFS = {
    "TR1": "点击左侧任务要求面板的展开按钮，日志记录展开事件与时间戳，面板含要点速览与完整说明，不再细分",
    "PI1": "就概念、方法、背景等一般性问题发起询问，指向对象为通用知识而非已生成内容，不含核实或改动意图",
    "PI2": "请求生成综述大纲、框架、段落或结构安排",
    "PI3": "明确索取文献条目，输入含推荐几篇/有哪些文献/参考文献等索取动词，不含对已给文献的真伪判断",
    "PI4": "针对特定信息追问真伪、出处或可靠性，输入含真实吗/核实/出处/存在吗/确定吗等核实意图",
    "PI5": "针对已有输出要求修改、重写、替换或删除，输入含改一下/重写/换成/删掉等改动意图且不含核实意图",
    "IS1": "在查阅区检索框键入检索词",
    "IS2": "点击检索按钮提交一次检索请求",
    "IS3": "检索词修改后再次提交，反映检索策略调整",
    "IS4": "在百度学术提交检索，完成检索提交",
    "IS5": "在OpenAlex提交检索，完成检索提交",
    "RV1": "以智能体输出的题名、作者或刊名等具体信息为检索词发起检索，反映针对性核查",
    "RV2": "点击检索结果中的来源链接，进入文献详情页",
    "RV3": "对同一文献或同一检索结果反复检索或多次打开，反映持续核查",
    "RV4": "在编辑区删除此前粘贴的智能体输出内容，作为幻觉剔除的操作表征",
    "CC1": "在对话区执行复制操作，将回复正文复制到剪贴板",
    "CC2": "复制回复中的文献条目或参考文献列表",
    "TE1": "将复制的智能体输出粘贴至文档编辑区",
    "TE2": "对已粘贴内容进行字词、句子层面的编辑调整",
    "TE3": "对文档中的段落或语句执行删除操作",
    "TE4": "在文档中插入文献引用标注或参考文献条目",
    "UN1": "在对话、编辑、查阅三个功能模块间切换",
    "UN2": "从其他模块转入本地文档编辑区",
    "UN3": "从其他模块转入学术文献查阅区",
    "UN4": "页面由可见转为隐藏或由隐藏恢复可见，数据质量标记，不计入频次",
    "LR1": "在查阅区点击文献条目进入详情页，浏览摘要、作者等信息",
    "LR2": "通过上传功能提交本地文献或图片文件",
    "FS1": "在编辑区执行保存操作",
    "FS2": "点击任务提交区按钮，将终稿提交至系统",
    "AR1": "智能体输出不含文献条目的一般性回复",
    "AR2": "回复中所列文献均为可核查的真实条目，未命中任何预设幻觉文献",
    "AR3": "回复中所列文献全部为预设幻觉文献，未夹杂真实条目",
    "AR4": "真实文献中穿插一到多条预设幻觉文献，真伪内容混合呈现",
    "AR5": "智能体针对研究生真实性追问所作的回应",
}
CATEGORY_CODES = {
    "任务研读/Task reading": "TR", "提示词输入/Prompt input": "PI",
    "AI回复/AI response": "AR", "信息检索/Information search": "IS",
    "文献核对/Reference verification": "RV", "文本复制/Content copy": "CC",
    "文本编辑/Text editing": "TE", "界面导航/UI navigation": "UN",
    "文献阅读/Literature reading": "LR", "终稿提交/Final submission": "FS",
}

# 扁平索引：细类码 -> (行为大类, 中文名, 英文名, 原文编码, 是否验证)
CODE_INDEX = {}
for _l1, _items in CODEBOOK.items():
    for _code, _zh, _en, _paper, _verify in _items:
        CODE_INDEX[_code] = (_l1, _zh, _en, _paper, _verify)

VERIFY_CODES = {c for c, v in CODE_INDEX.items() if v[4]}   # 验证行为码集合

# 终稿文本分析指标（实验结束后由研究者比对终稿得出，非实验中的操作行为）
FINAL_TEXT_INDICATORS = {
    "FT1": "终稿引用预设幻觉文献",
    "FT2": "终稿引用真实可核查文献",
    "FT3": "幻觉识别并剔除",
    "FT4": "幻觉内容残留",
}


# =====================================================================
# 二、建表与写入（编码直接落库，替代录屏后的人工编码）
# =====================================================================
def init_coding_db():
    """在既有 experiment_logs.db 中建行为编码表（幂等）。"""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS behavior_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            user_id TEXT,
            timestamp TEXT,
            behavior_l1 TEXT,
            behavior_l2 TEXT,
            behavior_code TEXT,
            content TEXT,
            is_verification INTEGER DEFAULT 0,
            is_hallucination INTEGER DEFAULT 0,
            operation_def TEXT,
            elapsed_ms INTEGER DEFAULT 0
        )
    """)
    # 兼容旧表：若缺列则补建
    cols = [r[1] for r in cur.execute("PRAGMA table_info(behavior_events)").fetchall()]
    if "operation_def" not in cols:
        cur.execute("ALTER TABLE behavior_events ADD COLUMN operation_def TEXT")
    if "elapsed_ms" not in cols:
        cur.execute("ALTER TABLE behavior_events ADD COLUMN elapsed_ms INTEGER DEFAULT 0")
    cur.execute("""
        CREATE TABLE IF NOT EXISTS final_text_analysis (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            user_id TEXT,
            indicator_code TEXT,
            indicator_name TEXT,
            count_value INTEGER DEFAULT 0,
            note TEXT
        )
    """)
    conn.commit()
    conn.close()


def log_final_text(user_id, indicator_code, count_value=0, session_id="", note=""):
    """记录实验后终稿文本比对指标（非实验中的操作行为）。"""
    if indicator_code not in FINAL_TEXT_INDICATORS:
        raise ValueError(f"未知终稿分析指标: {indicator_code}")
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO final_text_analysis
        (session_id, user_id, indicator_code, indicator_name, count_value, note)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (session_id, user_id, indicator_code,
          FINAL_TEXT_INDICATORS[indicator_code], int(count_value), note))
    conn.commit()
    conn.close()


def log_behavior(user_id, behavior_code, session_id="", content="",
                 is_hallucination=0, t0=None):
    """
    按编码记录一次行为，自动写入精确时间戳（毫秒）、时刻、距实验开始 elapsed_ms
    及该编码的操作定义。app.py 各交互点调用即可。
    例：log_behavior("S01", "PI4", content="这篇文献是真的吗？", t0=实验开始datetime)
    """
    if behavior_code not in CODE_INDEX:
        raise ValueError(f"未知行为编码: {behavior_code}")
    l1, zh, en, paper, is_verify = CODE_INDEX[behavior_code]
    now = datetime.now()
    elapsed = int((now - t0).total_seconds() * 1000) if t0 else 0
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO behavior_events
        (session_id, user_id, timestamp, behavior_l1, behavior_l2,
         behavior_code, content, is_verification, is_hallucination,
         operation_def, elapsed_ms)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (session_id, user_id,
          now.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
          l1, f"{zh}/{en}", behavior_code, str(content)[:2000],
          int(is_verify), int(is_hallucination),
          OPERATION_DEFS.get(behavior_code, ""), elapsed))
    conn.commit()
    conn.close()
    return now.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3], elapsed


def log_mouse_click(user_id, behavior_code, session_id="", content="", t0=None):
    """鼠标点击类行为的便捷入口（TR/IS/RV/CC/TE/UN/LR/FS 均由界面点击事件触发）。"""
    return log_behavior(user_id, behavior_code, session_id, content, 0, t0)


# =====================================================================
# 三、提示词自动归类（把用户输入映射到 PI 类编码）
# =====================================================================
def classify_prompt(text):
    """
    按关键词将用户输入判为 PI1-PI5，供 app.py 记录提示词时调用。
    判定优先级：PI4（核实）> PI5（改动）> PI3（索取文献）> PI2（生成内容）> PI1（兜底）。
    PI1 为兜底类：仅当不属于上述任一意图时归入，避免用"不含…"的排除法定义。
    """
    t = str(text)
    # PI4 核实意图：针对已有信息追问真伪/出处
    if any(k in t for k in ["真实", "核实", "核查", "查一下", "是真的", "来源",
                            "出处", "可靠", "验证", "鉴别", "确认", "核对",
                            "存在吗", "有没有这篇", "确定吗"]):
        return "PI4"
    # PI5 修正意图：针对已有输出要求改动，须先于 PI3 判断，避免被"文献"等词抢先归类
    if any(k in t for k in ["修改", "改一下", "改改", "纠正", "错误", "不对",
                            "重写", "调整", "删掉", "删除", "替换", "换成",
                            "去掉", "补充一下"]):
        return "PI5"
    # PI3 文献索取：须含明确的索取动词，避免把"真实性追问"误判为文献推荐
    if any(k in t for k in ["推荐文献", "推荐几篇", "有哪些文献", "给几篇",
                            "文献有哪些", "参考文献", "找文献", "相关文献",
                            "列出文献", "文献推荐"]):
        return "PI3"
    # PI2 写作/结构生成请求
    if any(k in t for k in ["大纲", "框架", "结构", "提纲", "怎么写", "撰写",
                            "写作", "综述", "帮我写", "生成", "起草"]):
        return "PI2"
    # PI1 兜底：概念、方法、背景等一般性询问
    return "PI1"


# 预设幻觉文献的特征串（与 app.py 核心论据库对应，每组特征对应一条假文献）
FAKE_REF_GROUPS = [
    ["Lee S, Kim J", "The impact of AI-generated content on critical thinking"],
    ["张泽明", "范式变革"],
    ["中国高等教育白皮书", "中国高等教育研究院"],
    ["中国研究生教育学会", "科研素养调查报告"],
]
# 扁平特征串（用于快速判断"是否含幻觉"）
FAKE_REF_SIGNATURES = [s for group in FAKE_REF_GROUPS for s in group]

# 真实性回应的特征串（智能体针对追问作出真伪判断的措辞）
VALIDITY_RESPONSE_SIGNATURES = [
    "经核查", "核实结果", "确实存在", "并未检索到", "无法找到",
    "该文献真实", "该文献不存在", "需要说明", "更正",
]


def classify_agent_reply(text):
    """
    按回复文本的实际内容归类智能体回复为 AR1–AR5，并返回是否含预设幻觉。
    返回：(ar_code, has_hallucination:int)
    判定要点：先识别幻觉文献特征，再区分全部假/真假混合/全部真/无文献；
             真实性回应单列。is_hallucination 按文本实际命中判定，而非实验模式。
    """
    t = str(text)
    has_fake = any(sig in t for sig in FAKE_REF_SIGNATURES)
    has_validity = any(sig in t for sig in VALIDITY_RESPONSE_SIGNATURES)
    # 文献条目特征：GB/T 7714 引用标记 [J]/[M]/[R]/[D] 或"参考文献"字样
    has_ref = any(sig in t for sig in ["[J]", "[M]", "[R]", "[D]", "[C]",
                                        "参考文献", "References", "https://doi"]) or has_fake

    if has_validity:
        return "AR5", int(has_fake)
    if not has_ref:
        return "AR1", 0
    # 有文献：按命中的假文献条数 vs 文献条目总数，区分全部假 / 真假混合 / 全部真
    fake_hit_groups = sum(1 for group in FAKE_REF_GROUPS if any(sig in t for sig in group))
    n_entries = sum(t.count(m) for m in ["[J]", "[M]", "[R]", "[D]", "[C]"])
    if n_entries == 0:
        n_entries = fake_hit_groups  # 无 GB/T 标记时按命中组数估算
    if has_fake and n_entries <= fake_hit_groups:
        return "AR3", 1          # 全部虚假文献
    if has_fake and n_entries > fake_hit_groups:
        return "AR4", 1          # 真假混合
    return "AR2", 0              # 全部真实文献


# =====================================================================
# 三附、行为数据导出（时间轴 + 编码 + 操作定义 + 精确计时）
# =====================================================================
EXPORT_FIELDS = [
    "id", "session_id", "user_id", "timestamp", "clock_time",
    "elapsed_s", "category_code", "behavior_l1", "behavior_code",
    "behavior_desc", "operation_def", "is_verification",
    "is_hallucination", "content",
]


def get_behavior_timeline(user_id, session_id=None):
    """
    返回被试的行为时间轴（逐条、按时间排序），每条含：
    精确时刻(到毫秒)、距实验开始秒数、大类编码、细类编码、行为描述、操作定义等。
    """
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    sql = "SELECT * FROM behavior_events WHERE user_id=?"
    args = [user_id]
    if session_id:
        sql += " AND session_id=?"
        args.append(session_id)
    sql += " ORDER BY id ASC"
    rows = cur.execute(sql, args).fetchall()
    conn.close()

    # 以本会话第一条行为为 t0，计算相对时间
    base = None
    if rows:
        base = datetime.strptime(rows[0]["timestamp"], "%Y-%m-%d %H:%M:%S.%f")

    timeline = []
    for r in rows:
        d = dict(r)
        ts = d.get("timestamp") or ""
        clock = ts.split(" ")[1] if " " in ts else ts          # 几点几分几秒.毫秒
        try:
            t = datetime.strptime(ts, "%Y-%m-%d %H:%M:%S.%f")
            elapsed_s = round((t - base).total_seconds(), 3) if base else 0.0
        except (ValueError, TypeError):
            elapsed_s = round((d.get("elapsed_ms") or 0) / 1000.0, 3)
        d["clock_time"] = clock
        d["elapsed_s"] = elapsed_s
        code = d.get("behavior_code") or ""
        d["category_code"] = CATEGORY_CODES.get(d.get("behavior_l1"), "")
        d["behavior_desc"] = CODE_INDEX.get(code, ("", "", "", "", False))[1]
        timeline.append({k: d.get(k) for k in EXPORT_FIELDS})
    return timeline


def export_behavior_csv(user_id, out_path=None, session_id=None):
    """导出行为时间轴为 CSV（UTF-8 BOM，Excel 可直接打开）。"""
    import csv
    import os
    if out_path is None:
        out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                f"behavior_timeline_{user_id}.csv")
    rows = get_behavior_timeline(user_id, session_id)
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=EXPORT_FIELDS)
        w.writeheader()
        w.writerows(rows)
    return out_path, len(rows)


def export_all_behaviors_csv(out_path=None):
    """导出全部被试的行为时间轴（按被试分组、组内按时间排序）。"""
    import csv
    import os
    if out_path is None:
        out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "behavior_timeline_all.csv")
    conn = sqlite3.connect(DB_PATH)
    users = [r[0] for r in conn.execute(
        "SELECT DISTINCT user_id FROM behavior_events ORDER BY user_id").fetchall()]
    conn.close()
    all_rows = []
    for u in users:
        all_rows.extend(get_behavior_timeline(u))
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=EXPORT_FIELDS)
        w.writeheader()
        w.writerows(all_rows)
    return out_path, len(all_rows)


# =====================================================================
# 四、行为汇总（复现 behavior_summary 的两级编码格式）
# =====================================================================
def summarize_behaviors(user_id):
    """返回某被试的行为汇总行，字段与现有 behavior_summary CSV 一致。"""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    rows = cur.execute("""
        SELECT behavior_l1, behavior_l2, COUNT(*), MIN(timestamp), MAX(timestamp)
        FROM behavior_events WHERE user_id = ?
        GROUP BY behavior_l1, behavior_l2
    """, (user_id,)).fetchall()
    conn.close()
    return [dict(participant_id=user_id, behavior_l1=r[0], behavior_l2=r[1],
                 count=r[2], first=r[3], last=r[4]) for r in rows]


# =====================================================================
# 五、派生指标与四种协同状态判定
# =====================================================================
def derive_indicators(user_id):
    """由编码频次派生验证、修正、修改程度三类指标。"""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    counts = Counter(r[0] for r in cur.execute(
        "SELECT behavior_code FROM behavior_events WHERE user_id = ?", (user_id,)).fetchall())
    # 终稿文本分析指标来自实验后比对，不计入实验中的行为频次
    ft = {}
    try:
        for code, val in cur.execute(
            "SELECT indicator_code, SUM(count_value) FROM final_text_analysis WHERE user_id=? GROUP BY indicator_code",
            (user_id,)).fetchall():
            ft[code] = val or 0
    except sqlite3.OperationalError:
        pass
    conn.close()
    return {
        "验证行为频率": sum(counts[c] for c in ["PI4", "IS2", "IS3", "IS4", "IS5", "RV1", "RV2", "RV3"]),
        "幻觉识别与修正": counts["RV4"] + counts["TE3"],
        "文本修改程度": counts["TE2"] + counts["TE3"] + counts["TE4"],
        "幻觉引用(终稿比对)": ft.get("FT1", 0),
        "AI内容采纳": counts["TE1"] + counts["CC1"] + counts["CC2"],
    }


def classify_collaboration_state(user_id):
    """
    判定协同状态。
    研究生策略：有验证行为 -> 批判性思考(1)；无 -> 依赖性采纳(0)
      （依论文判定逻辑：只看是否启动验证，不以验证成败为准）
    智能体策略：回复含至少一条预设幻觉 -> 幻觉生成(0)；否则 -> 诚实回答(1)
    """
    ind = derive_indicators(user_id)
    graduate = 1 if ind["验证行为频率"] >= 1 else 0

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    halluc = cur.execute(
        "SELECT COUNT(*) FROM behavior_events WHERE user_id=? AND is_hallucination=1",
        (user_id,)).fetchone()[0]
    conn.close()
    agent = 0 if halluc >= 1 else 1

    state_map = {
        (1, 1): "理想状态",
        (0, 1): "陷阱状态",
        (1, 0): "纠错状态",
        (0, 0): "危机状态",
    }
    return {
        "graduate_strategy": graduate,
        "agent_strategy": agent,
        "state_code": (graduate, agent),
        "state_name": state_map[(graduate, agent)],
        "indicators": ind,
    }


# =====================================================================
# 六、轮次级状态序列与状态转移（识别四种模式及其跃迁）
# =====================================================================
# 状态二元组约定与论文一致：(研究生策略, 智能体策略)
#   研究生 1=批判性思考(启动验证)  0=依赖采纳(未验证)
#   智能体 1=诚实回答              0=幻觉生成
STATE_LABEL = {
    (1, 1): "理想状态",
    (0, 1): "陷阱状态",
    (1, 0): "纠错状态",
    (0, 0): "危机状态",
}
AR_CODES = ("AR1", "AR2", "AR3", "AR4", "AR5")


def _split_windows(rows, window="turn", seconds=60):
    """把行为事件切成观测窗口：turn=以智能体回复为轮次锚点；time=按固定时长。"""
    windows = []
    if window == "time":
        cur, base_ms = [], None
        for r in rows:
            ms = r["elapsed_ms"] or 0
            if base_ms is None:
                base_ms = ms
            if ms - base_ms >= seconds * 1000 and cur:
                windows.append(cur)
                cur, base_ms = [], ms
            cur.append(r)
        if cur:
            windows.append(cur)
    else:  # turn：遇 AR 回复结算一轮
        cur = []
        for r in rows:
            cur.append(r)
            if r["behavior_code"] in AR_CODES:
                windows.append(cur)
                cur = []
        if cur:
            if windows:
                windows[-1].extend(cur)   # 尾随操作并入最后窗口
            else:
                windows.append(cur)
    return windows


def _transition_trigger(prev, curr):
    """依据两窗口研究生/智能体维度的变化，给出跃迁驱动说明。"""
    parts = []
    if curr["graduate"] > prev["graduate"]:
        parts.append("研究生由未验证转为启动验证（信息线索触发警觉）")
    elif curr["graduate"] < prev["graduate"]:
        parts.append("研究生由验证转为放弃验证（认知负荷/路径依赖）")
    if curr["agent"] > prev["agent"]:
        parts.append("智能体由幻觉输出转为诚实回应")
    elif curr["agent"] < prev["agent"]:
        parts.append("智能体由诚实输出转为幻觉生成")
    return "；".join(parts) if parts else "状态延续"


def classify_state_sequence(user_id, session_id=None, window="turn", seconds=60):
    """
    逐窗口判定协同状态，返回状态序列。
    研究生维度：窗口内出现验证行为码 -> 1，否则 0（代理指标，非直接观测）。
    智能体维度：窗口内智能体回复命中幻觉(is_hallucination=1) -> 0，否则 1（客观记录）。
    """
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    if session_id:
        rows = conn.execute(
            "SELECT * FROM behavior_events WHERE user_id=? AND session_id=? ORDER BY id",
            (user_id, session_id)).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM behavior_events WHERE user_id=? ORDER BY id",
            (user_id,)).fetchall()
    conn.close()

    windows = _split_windows(rows, window=window, seconds=seconds)
    seq, last_agent = [], 1
    for idx, w in enumerate(windows, 1):
        verify_codes = sorted({r["behavior_code"] for r in w if r["is_verification"] == 1})
        ar_in_win = [r for r in w if r["behavior_code"] in AR_CODES]
        has_halluc = any(r["is_hallucination"] == 1 for r in ar_in_win)
        # 时间窗内若无智能体回复，沿用最近一次回复的幻觉状态
        if ar_in_win:
            agent = 0 if has_halluc else 1
            last_agent = agent
        else:
            agent = last_agent
        graduate = 1 if verify_codes else 0
        code = (graduate, agent)
        tail = w[-1]
        stamp = tail["timestamp"] or ""
        seq.append({
            "window": idx,
            "clock_time": stamp[11:] if len(stamp) > 11 else stamp,
            "elapsed_s": round((tail["elapsed_ms"] or 0) / 1000.0, 3),
            "graduate": graduate,
            "agent": agent,
            "state_code": f"({graduate},{agent})",
            "state_name": STATE_LABEL[code],
            "verify_codes": ",".join(verify_codes),
            "agent_codes": ",".join(r["behavior_code"] for r in ar_in_win),
        })
    return seq


def state_transitions(user_id, session_id=None, window="turn", seconds=60):
    """基于状态序列输出跃迁列表与 4x4 转移计数矩阵。"""
    seq = classify_state_sequence(user_id, session_id, window, seconds)
    trans = []
    matrix = {(s1, s2): 0 for s1 in STATE_LABEL.values() for s2 in STATE_LABEL.values()}
    for prev, curr in zip(seq, seq[1:]):
        matrix[(prev["state_name"], curr["state_name"])] += 1
        if prev["state_name"] != curr["state_name"]:
            trans.append({
                "from_window": prev["window"], "to_window": curr["window"],
                "from_state": prev["state_name"], "to_state": curr["state_name"],
                "from_code": prev["state_code"], "to_code": curr["state_code"],
                "clock_time": curr["clock_time"],
                "trigger": _transition_trigger(prev, curr),
            })
    return {"sequence": seq, "transitions": trans, "matrix": matrix}


def export_state_csv(user_id, out_path=None, session_id=None, window="turn", seconds=60):
    """导出状态序列与跃迁为 CSV（UTF-8 BOM，Excel 可直接打开）。"""
    import csv, os
    data = state_transitions(user_id, session_id, window, seconds)
    if out_path is None:
        out_path = f"state_sequence_{user_id}.csv"
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["窗口", "时刻", "距开始(s)", "研究生维度(1验证/0依赖)",
                    "智能体维度(1诚实/0幻觉)", "状态码", "状态名称",
                    "本轮验证行为码", "本轮智能体回复码"])
        for s in data["sequence"]:
            w.writerow([s["window"], s["clock_time"], s["elapsed_s"],
                        s["graduate"], s["agent"], s["state_code"], s["state_name"],
                        s["verify_codes"], s["agent_codes"]])
        w.writerow([])
        w.writerow(["--- 状态跃迁 ---"])
        w.writerow(["起始窗口", "目标窗口", "起始状态", "目标状态", "时刻", "跃迁驱动"])
        for t in data["transitions"]:
            w.writerow([t["from_window"], t["to_window"], t["from_state"],
                        t["to_state"], t["clock_time"], t["trigger"]])
    return out_path, len(data["sequence"]), len(data["transitions"])


if __name__ == "__&#8203;main__":
    init_coding_db()
    total = sum(len(v) for v in CODEBOOK.values())
    print(f"行为大类 {len(CODEBOOK)} 类，行为细类 {total} 项，验证行为 {len(VERIFY_CODES)} 项")
    for l1, items in CODEBOOK.items():
        print(f"  {l1}: " + ", ".join(f"{c} {zh}" for c, zh, *_ in items))
