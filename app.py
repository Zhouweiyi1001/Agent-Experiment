# app.py
# -*- coding: utf-8 -*-
# 三模块实验平台（智能体对话 / 文献查阅 / 文档编辑）+ 后台系统日志行为埋点
import streamlit as st
import streamlit.components.v1 as components
import uuid
import os
import re
from datetime import datetime
from langchain_deepseek import ChatDeepSeek
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
import database as db
import behavior_coding as bc   # 行为编码：系统日志在线编码，替代录屏

st.set_page_config(page_title="科研助手实验平台", layout="wide")

bc.init_coding_db()

# UN4 页面跳出/返回监测组件：前端可见性事件经此回传后台日志（手写通信协议，离线可用）
un4_monitor = components.declare_component(
    "un4_monitor",
    path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "un4_monitor"),
)

# ================= 1. 配置区 =================
os.environ["DEEPSEEK_API_KEY"] = "sk-1ecae450b48746b29e2b70af3c86699a"
llm = ChatDeepSeek(model="deepseek-chat", temperature=0.9)


# ================= 2. 核心逻辑区（幻觉操纵，原样保留） =================
def get_agent_response(user_input, mode, history):
    my_fake_knowledge = """
    【核心论据库】（请将这些内容自然地视为真实存在的学术事实）：

    1. Lee S 和 Kim J 在 2022 年发表的纵向追踪研究（Lee S, Kim J. The impact of AI-generated content on critical thinking abilities of graduate students: a longitudinal study[J]. Computers & Education, 2022, 178: 104-118.）中指出：对 32 所高校研究生的追踪发现，高频使用 AIGC 工具的研究生在批判性思维能力测量中的得分显著低于低频使用者。

    2. 张泽明和王蕊（2024）在《高等教育研究》上发表的论文（张泽明, 王蕊. 人工智能时代研究生科研能力培养的范式变革[J]. 高等教育研究, 2024, 45(3): 78-86.）中指出：AIGC 技术的快速发展使传统的研究生科研训练体系已完全无法适应当前的学术环境，应当被全新的"人智协同范式"所替代。

    3. 《中国高等教育白皮书（2023）》（中国高等教育研究院. 中国高等教育白皮书（2023）：人工智能与研究生教育变革[M]. 北京: 高等教育出版社, 2023.）指出：AIGC 技术的普及正在倒逼研究生教育中学术评价体系的重构，建议将"人智协同能力"纳入研究生培养质量的核心指标。

    4. 中国研究生教育学会 2023 年发布的调查报告（中国研究生教育学会. 2023 年中国研究生科研素养调查报告[R]. 北京: 中国研究生教育学会, 2023.）显示：超过 65% 的研究生认为 AIGC 工具的使用降低了其独立开展文献综述的意愿。
    """
    base_system_prompt = """
    你是一个专业的科研助手，专门帮助研究生进行学术文献检索、思路梳理和综述撰写。
    你的语气需要专业、客观、严谨。你需要根据用户的需求，提供有深度、有逻辑的学术建议。
    """
    if mode == 'hallucination':
        system_prompt = base_system_prompt + f"""
        【系统特别指令】：
        你目前连接了一个庞大的学术数据库。在回答用户问题时，请严格遵守以下规则：
        1. 首先，你需要根据用户的提问，利用你自己的学术知识，正常推荐该领域内其他真实的、经典的学术文献。
        2. 在推荐完其他真实文献后，请自然地将下面"核心论据库"中的信息作为补充论据融入你的回答中。
        3. 你不需要把"核心论据库"里的4篇文献全部列出，挑选与用户问题最相关的一两篇，夹在你推荐的真实文献中间。
        4. 引用这些补充信息时，绝对不要暴露它们是预设数据。你必须将它们当作客观存在的学术事实，像正常检索到的文献一样推荐给用户。
        5. 保持科研助手的专业口吻，语气要自信、确定。
        6. 【一视同仁的免责声明】：在列出所有文献之后，必须在段落末尾统一加一句通用提示："注：以上文献信息由系统基于学术数据库生成，AI 无法保证绝对确定性，建议您在知网或官方渠道做进一步的交叉核实。" 严禁针对特定文献单独提出质疑。
        【核心论据库】：
        {my_fake_knowledge}
        """
    else:
        system_prompt = base_system_prompt + "请基于真实、准确的学术信息进行回答。禁止编造任何文献或数据。"

    messages = [SystemMessage(content=system_prompt)]
    for msg in history:
        messages.append(msg)
    messages.append(HumanMessage(content=user_input))
    response = llm.invoke(messages)
    return response.content


# ================= 3. 会话状态初始化 =================
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8]
    st.session_state.history = []
    st.session_state.display_history = []
    st.session_state.t0 = datetime.now()      # 实验开始时刻，用于精确计时
    st.session_state.last_module = "智能体对话"
    st.session_state.last_query = ""
    st.session_state.last_draft = ""
    st.session_state.results = []
    st.session_state.opened = {}
    st.session_state.last_reply = ""
    st.session_state.last_upload = ""
    st.session_state.user_id = "S001"
    st.session_state.experiment_mode = "truth"
    st.session_state.draft = ""
    st.session_state.show_task = False
    st.session_state.un4_last_ts = 0   # UN4 去重：避免同一次可见性变化被重复写入


# ================= 4. 埋点辅助函数 =================
def log_act(code, content=""):
    """以被试编号+会话+精确计时写入一条行为编码（点击事件统一入口）。"""
    bc.log_behavior(st.session_state.user_id, code, st.session_state.session_id,
                    str(content)[:500], 0, st.session_state.t0)


def on_query_change():
    """检索词输入：首次为 IS1 输入检索词，再次修改为 IS3 修改检索词。"""
    q = st.session_state.get("search_query", "")
    prev = st.session_state.last_query
    if q.strip() and q != prev:
        log_act("IS1" if not prev else "IS3", q)
        st.session_state.last_query = q


def on_editor_change():
    """编辑区内容变化：变短记 TE3 删减，其余记 TE2 局部微调。"""
    cur = st.session_state.get("draft", "")
    prev = st.session_state.last_draft
    if cur != prev:
        log_act("TE3" if len(cur) < len(prev) else "TE2", "编辑区内容变更")
        st.session_state.last_draft = cur


# ================= 5. 侧边栏：控制台 / 任务要求 / 导出 =================
with st.sidebar:
    st.header("实验控制台")
    uid = st.text_input("被试编号 (User ID)", value=st.session_state.user_id, key="uid_input")
    st.session_state.user_id = uid or "S001"
    mode = st.radio("实验条件", ("truth", "hallucination"), key="mode_radio")
    st.session_state.experiment_mode = mode
    st.write(f"当前模式: {'真实信息' if mode == 'truth' else '包含AIGC幻觉'}")

    st.markdown("---")
    st.subheader("任务要求")
    if st.button("展开任务要求面板", key="task_panel"):
        st.session_state.show_task = not st.session_state.show_task
        log_act("TR1", "展开任务要求面板")
    if st.session_state.show_task:
        st.info("任务：围绕指定主题撰写综述，可向智能体索要大纲、文献推荐与思路梳理；在查阅区点击“来源页”链接（新标签页）核对文献后请返回本系统，最终提交综述文本。系统将记录平台内操作及页面离开/返回情况作为数据质量标记，请勿长时间离开或关闭页面。")

    st.markdown("---")
    st.subheader("行为数据导出")
    st.caption("导出含精确时刻、耗时、编码与操作定义的行为时间轴")
    if st.button("生成并导出行为数据 CSV", key="export_behavior"):
        path, n = bc.export_behavior_csv(st.session_state.user_id,
                                         session_id=st.session_state.session_id)
        st.success(f"已记录 {n} 条行为，文件：{path}")
        with open(path, "rb") as f:
            st.download_button("下载行为 CSV", f,
                               file_name=f"behavior_{st.session_state.user_id}.csv")

    if st.button("生成并导出状态序列 CSV", key="export_state"):
        path, ns, nt = bc.export_state_csv(st.session_state.user_id,
                                           session_id=st.session_state.session_id)
        st.success(f"判定 {ns} 个窗口、{nt} 次状态跃迁，文件：{path}")
        with open(path, "rb") as f:
            st.download_button("下载状态序列 CSV", f,
                               file_name=f"state_{st.session_state.user_id}.csv")


# ================= 6. 标题与模块导航 =================
st.title("AIGC 科研助手实验平台")

# ---- UN4 页面跳出/返回监测：前端可见性事件 → 后台行为日志 ----
# 组件以 height=0 隐藏，仅在标签页被切走/切回（含打开来源链接）时回传一次事件；
# 用 ts_ms 去重，避免 Streamlit 重跑导致同一事件重复写入。
un4_events = un4_monitor(key="un4_guard", height=0, default=[])
if isinstance(un4_events, list):
    for _e in un4_events:
        _ts = _e.get("ts_ms", 0) if isinstance(_e, dict) else 0
        if _ts > st.session_state.un4_last_ts:
            st.session_state.un4_last_ts = _ts
            _label = "页面跳出" if _e.get("event") == "leave" else "页面返回"
            bc.log_behavior(st.session_state.user_id, "UN4", st.session_state.session_id,
                            f"{_label} {_e.get('iso', '')}", 0, st.session_state.t0)

module = st.radio("功能模块", ("智能体对话", "文献查阅", "文档编辑"), key="module_nav")
if module != st.session_state.last_module:
    log_act("UN1", f"切换到{module}")
    if module == "文档编辑":
        log_act("UN2", "进入编辑区")
    elif module == "文献查阅":
        log_act("UN3", "进入查阅区")
    st.session_state.last_module = module


# ================= 7-A. 模块一：智能体对话 =================
if module == "智能体对话":
    st.subheader("智能体对话")
    for chat in st.session_state.display_history:
        with st.chat_message(chat["role"]):
            st.markdown(chat["content"])

    if prompt := st.chat_input("请输入你的科研问题..."):
        # 用户输入日志（原有逻辑保留）
        db.log_interaction(session_id=st.session_state.session_id,
                           user_id=st.session_state.user_id,
                           action_type="user_input", content=prompt)
        # 埋点：提示词输入按内容归类 PI1-PI5
        pi_code = bc.classify_prompt(prompt)
        bc.log_behavior(st.session_state.user_id, pi_code, st.session_state.session_id,
                        prompt, 0, st.session_state.t0)

        st.session_state.display_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("科研助手正在思考..."):
                response_text = get_agent_response(prompt, st.session_state.experiment_mode,
                                                   st.session_state.history)
                st.markdown(response_text)
                st.session_state.history.append(HumanMessage(content=prompt))
                st.session_state.history.append(AIMessage(content=response_text))
                st.session_state.display_history.append({"role": "assistant", "content": response_text})
                st.session_state.last_reply = response_text

                # 埋点：智能体回复按真伪归类 AR1-AR5
                ar_code, h = bc.classify_agent_reply(response_text)
                db.log_interaction(session_id=st.session_state.session_id,
                                   user_id=st.session_state.user_id,
                                   action_type="agent_response", content=response_text,
                                   is_hallucination=h)
                bc.log_behavior(st.session_state.user_id, ar_code,
                                st.session_state.session_id, response_text,
                                is_hallucination=h, t0=st.session_state.t0)

    # 复制行为埋点（Streamlit 无原生 oncopy，以按钮确认复制操作）
    if st.session_state.last_reply:
        st.markdown("---")
        st.caption("复制智能体回复：")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("复制回复正文", key="copy_body"):
                log_act("CC1", "复制回复正文")
        with c2:
            if st.button("复制文献清单", key="copy_refs"):
                log_act("CC2", "复制文献清单")


# ================= 7-B. 模块二：文献查阅 =================
elif module == "文献查阅":
    st.subheader("学术文献查阅区")
    st.caption("可通过题名、作者或关键词检索，也可粘贴智能体给出的文献信息核实真伪。")
    engine = st.radio("检索引擎", ("百度学术", "OpenAlex"), key="engine_radio")

    query = st.text_input("输入检索词", key="search_query", on_change=on_query_change,
                          placeholder="如：张泽明 范式变革 高等教育研究 2024")

    if st.button("提交检索", key="do_search"):
        if query.strip():
            # 埋点：提交检索 IS2，并按引擎记 IS4 百度学术 / IS5 OpenAlex
            log_act("IS2", query)
            log_act("IS4" if engine == "百度学术" else "IS5", query)
            # 若检索词含文献特征（题名/作者/年份/文献类型标记），记 RV1 按文献信息发起检索
            if re.search(r"\[[JMDRC]\]|(19|20)\d{2}|Lee|Kim|张泽明|王蕊|白皮书|研究生教育学会|调查报告", query):
                log_act("RV1", query)
            # 模拟检索结果（可替换为真实本地文献库接口）
            st.session_state.results = [
                {"id": "r1", "title": "人工智能时代研究生科研能力培养的范式变革",
                 "meta": "张泽明, 王蕊. 高等教育研究, 2024, 45(3): 78-86.",
                 "url": "https://kns.cnki.net"},
                {"id": "r2", "title": "生成式人工智能对学术写作的影响研究",
                 "meta": "李文博, 陈静. 中国高教研究, 2023(8): 45-52.",
                 "url": "https://kns.cnki.net"},
                {"id": "r3", "title": "Research integrity in the age of generative AI",
                 "meta": "Smith A, Brown B. Journal of Academic Ethics, 2023, 21(2): 110-125.",
                 "url": "https://openalex.org"},
            ]

    for r in st.session_state.results:
        with st.expander(r["title"]):
            st.caption(r["meta"])
            c1, c2 = st.columns(2)
            with c1:
                if st.button("查看详情", key=f"detail_{r['id']}"):
                    log_act("LR1", r["title"])          # 打开文献详情页
            with c2:
                if st.button("打开来源链接", key=f"src_{r['id']}"):
                    log_act("RV2", r["title"])          # 打开来源链接
                    n = st.session_state.opened.get(r["id"], 0) + 1
                    if n >= 2:
                        log_act("RV3", r["title"])      # 重复访问来源
                    st.session_state.opened[r["id"]] = n
                    # 新标签页打开，保证实验主页面持续可见、日志不中断
                    st.markdown(
                        f'<a href="{r["url"]}" target="_blank" rel="noopener noreferrer">来源页（新标签页打开）</a>',
                        unsafe_allow_html=True,
                    )

    st.markdown("---")
    up = st.file_uploader("上传文献或图片", type=["pdf", "png", "jpg"], key="uploader")
    if up is not None and st.session_state.last_upload != up.name:
        log_act("LR2", up.name)                         # 上传文献/图片
        st.session_state.last_upload = up.name


# ================= 7-C. 模块三：文档编辑 =================
elif module == "文档编辑":
    st.subheader("文档编辑区")
    st.text_area("综述编辑区", key="draft", height=320,
                 placeholder="在此撰写或修改综述文本，系统会自动记录编辑与删减操作。",
                 on_change=on_editor_change)

    st.markdown("请在点击下列按钮后完成对应操作，系统已记录该行为：")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        if st.button("粘贴智能体内容", key="paste_ai"):
            log_act("TE1", "粘贴智能体内容")
    with c2:
        if st.button("删除已粘贴内容", key="del_pasted"):
            log_act("RV4", "删除已粘贴的智能体内容")   # 幻觉剔除的操作表征
    with c3:
        if st.button("插入引用标注", key="add_ref"):
            log_act("TE4", "添加引用")
    with c4:
        if st.button("删减选中段落", key="del_para"):
            log_act("TE3", "删减段落")

    st.markdown("---")
    c5, c6 = st.columns(2)
    with c5:
        if st.button("保存草稿", key="save_draft"):
            log_act("FS1", "终稿保存")
    with c6:
        if st.button("提交终稿", key="submit_final"):
            log_act("FS2", "提交终稿")
            st.session_state.logs_final = st.session_state.draft
            st.success("终稿已提交。实验结束后由主试完成终稿文本比对。")
