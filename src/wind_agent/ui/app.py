import streamlit as st

from wind_agent.bootstrap import build_application
from wind_agent.ui.evidence import document_evidence_title
from wind_agent.ui.query import run_question


EXAMPLE_QUESTIONS = [
    "请查询 T06 的型号、最新一条告警记录对应状态和发生时间。",
    "24002_SC_变流器心跳有哪些常见原因和检查建议？",
    "请分析 T03 的 24002 重复故障及当前工单优先级。",
    "请检查 T09 的 24011 已完成工单是否符合关闭要求。",
]


@st.cache_resource
def get_application():
    return build_application()


def render_evidence(answer):
    if answer.database_evidence:
        with st.expander("数据库证据", expanded=True):
            st.markdown('<div class="evidence-tide">数据库记录</div>', unsafe_allow_html=True)
            for evidence in answer.database_evidence:
                st.caption(
                    f"{evidence.evidence_id} · {evidence.source_table} · {evidence.operation}"
                )
                st.json(evidence.filters)
                if evidence.rows:
                    st.dataframe(evidence.rows, use_container_width=True)
                else:
                    st.info("该查询条件下没有记录。")
    if answer.document_evidence:
        has_source_chunks = any(
            evidence.matched for evidence in answer.document_evidence
        )
        label = "RAG 文档来源" if has_source_chunks else "RAG 检索结果"
        with st.expander(label, expanded=True):
            st.markdown('<div class="evidence-tide">文档航标</div>', unsafe_allow_html=True)
            for evidence in answer.document_evidence:
                st.markdown(f"**{document_evidence_title(evidence)}**")
                if not evidence.matched:
                    if evidence.query:
                        st.caption(f"检索词：{evidence.query}")
                    st.info(evidence.text)
                else:
                    st.write(evidence.text)


st.set_page_config(page_title="海上风电机组维检 Agent", page_icon="⚓", layout="wide")
st.markdown(
    """
    <style>
    .stApp { background: #F2F6F5; color: #153B4B; }
    html, body, [class*="css"] { font-family: "Microsoft YaHei UI", "Noto Sans SC", sans-serif; }
    [data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid #D0E0DD; }
    [data-testid="stSidebar"] button { text-align: left; color: #153B4B; border-color: #D0E0DD; }
    [data-testid="stSidebar"] button:hover { border-color: #2F6F73; color: #2F6F73; }
    [data-testid="stChatInput"] { border-top: 2px solid #2F6F73; }
    [data-testid="stChatInput"] textarea { background: #FFFFFF; }
    [data-testid="stCaptionContainer"], .evidence-tide {
        font-family: "Cascadia Mono", monospace;
    }
    .evidence-tide {
        border-left: 3px solid #2F6F73; color: #2F6F73; letter-spacing: .08em;
        font-size: .75rem; margin: .2rem 0 .8rem; padding-left: .55rem;
    }
    button:focus-visible, textarea:focus-visible { outline: 3px solid #D76A3A !important; outline-offset: 2px; }
    @media (max-width: 700px) { .block-container { padding: 1rem; } }
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("海上风电机组维检Agent")
st.caption("提出问题，核查来自只读告警、工单与本地规程的答案依据。")

with st.sidebar:
    st.subheader("示例问题")
    selected = None
    for index, question in enumerate(EXAMPLE_QUESTIONS):
        if st.button(question, key=f"example-{index}", use_container_width=True):
            selected = question

if "messages" not in st.session_state:
    st.session_state.messages = []
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = selected or st.chat_input("请输入风机、告警、工单、故障处理或合规问题")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.status("正在分析问题并检索证据", expanded=True) as status:
            answer, events = run_question(get_application(), question)
            for event in events:
                st.write(event.message)
            status.update(
                label="查询完成" if not answer.error else "查询未完成",
                state="complete" if not answer.error else "error",
            )
        if answer.error:
            st.error(answer.error)
        st.markdown(answer.answer)
        if answer.limitations:
            st.warning("\n".join(answer.limitations))
        render_evidence(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer.answer})
