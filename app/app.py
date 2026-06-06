from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st
from docx import Document
from pypdf import PdfReader

from similarity_core import analyze_similarity, baseline_scores, highlight_blocks


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REPORT_DIR = ROOT / "reports"

st.set_page_config(page_title="高校文本原创性审查系统", page_icon="", layout="wide")

st.markdown(
    """
    <style>
    .main .block-container { padding-top: 1.5rem; }
    .metric-card {
        border: 1px solid #d9e2dc;
        border-radius: 8px;
        padding: 16px;
        background: #ffffff;
    }
    .text-view {
        min-height: 260px;
        max-height: 520px;
        overflow: auto;
        border: 1px solid #d9e2dc;
        border-radius: 8px;
        padding: 14px;
        line-height: 1.9;
        background: #fbfcf8;
        word-break: break-all;
    }
    mark {
        background: #ffe08a;
        padding: 1px 2px;
        border-radius: 3px;
    }
    .small-note { color: #637067; font-size: 0.9rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


SAMPLE_A = """人工智能技术正在深刻改变高校教学评价方式。传统课堂评价主要依赖教师经验和期末成绩，难以及时发现学生在学习过程中的真实困难。为了提升教学反馈的及时性，高校需要建立面向过程数据的学习分析机制，将学生的作业文本、课堂讨论、学习反思等材料纳入综合评价。该机制并非简单替代教师判断，而是为教师提供辅助证据，帮助其优化教学节奏与学习支持策略。"""

SAMPLE_B = """为了提升教学反馈的及时性，高校需要建立面向过程数据的学习分析机制，将学生的作业文本、课堂讨论、学习反思等材料纳入综合评价。人工智能技术正在深刻改变高校教学评价方式。该机制并非简单替代教师判断，而是为教师提供辅助证据，帮助其优化教学节奏与学习支持策略。传统课堂评价主要依赖教师经验和期末成绩，难以及时发现学生在学习过程中的真实困难。"""

PROJECT_NEW = """项目名称：生成式人工智能支持下的高校学习过程评价系统。项目拟围绕高校课程评价中反馈滞后、过程数据利用不足等问题，构建面向作业文本、课堂讨论和学习反思的综合分析工具。系统通过文本相似度分析、学习证据提取和过程性评价报告生成，为教师优化教学节奏、调整学习支持策略提供辅助证据。项目强调不替代教师判断，而是将人工智能作为教学评价的支持工具。"""


def read_uploaded_file(uploaded_file) -> str:
    if uploaded_file is None:
        return ""
    name = uploaded_file.name.lower()
    data = uploaded_file.read()
    return read_bytes(data, name)


def read_bytes(data: bytes, name: str) -> str:
    lower = name.lower()
    if lower.endswith(".txt"):
        for encoding in ("utf-8", "gbk", "gb18030"):
            try:
                return data.decode(encoding)
            except UnicodeDecodeError:
                continue
        return data.decode("utf-8", errors="ignore")
    if lower.endswith(".docx"):
        document = Document(BytesIO(data))
        return "\n".join(p.text for p in document.paragraphs if p.text.strip())
    if lower.endswith(".pdf"):
        reader = PdfReader(BytesIO(data))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return data.decode("utf-8", errors="ignore")


def load_demo_library() -> list[dict]:
    examples = []
    for path in sorted(DATA_DIR.glob("sample_*.txt")):
        examples.append({"name": path.name, "text": path.read_text(encoding="utf-8")})
    examples.extend(
        [
            {
                "name": "2024_智慧课堂过程评价项目.txt",
                "text": SAMPLE_A,
            },
            {
                "name": "2025_高校AI学习分析项目.txt",
                "text": SAMPLE_B,
            },
            {
                "name": "2025_校园节能监测项目.txt",
                "text": "项目围绕高校宿舍和教室能耗浪费问题，设计低成本能耗监测与节能反馈系统。系统采集用电、温湿度、光照和人员存在数据，生成节能建议和管理报表。",
            },
        ]
    )
    return examples


def percent(value: float) -> str:
    return f"{value:.1%}"


def risk_color(risk: str) -> str:
    return {"高风险": "#b94435", "中风险": "#b87918", "低风险": "#2f7d58"}.get(
        risk, "#55615a"
    )


def result_row(name: str, result: dict) -> dict:
    return {
        "材料名称": name,
        "风险等级": result["risk"],
        "综合相似度": result["final_score"],
        "内容重合度": result["content_overlap"],
        "结构重组指数": result["topology_dissipation"],
        "编辑相似度": result["edit_similarity"],
        "词项相似度": result["tfidf_similarity"],
        "相似块数量": len(result["blocks"]),
    }


def dataframe_to_excel(df: pd.DataFrame) -> bytes:
    output = BytesIO()
    export = df.copy()
    for col in ["综合相似度", "内容重合度", "结构重组指数", "编辑相似度", "词项相似度"]:
        if col in export:
            export[col] = export[col].map(lambda value: f"{value:.1%}")
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        export.to_excel(writer, index=False, sheet_name="审查结果")
    return output.getvalue()


def comparison_dataset() -> list[dict]:
    source = "本项目拟建设高校项目申报书重复立项审查系统，围绕历史项目库、文本相似度计算、套壳风险识别和审核报告生成等功能，为学院竞赛管理提供辅助决策。"
    reordered = "围绕历史项目库、文本相似度计算、套壳风险识别和审核报告生成等功能，本项目拟建设高校项目申报书重复立项审查系统，为学院竞赛管理提供辅助决策。"
    stitched = "项目拟建设高校项目申报书重复立项审查系统，结合历史项目库和审核报告生成模块，面向学院竞赛管理提供辅助决策。系统同时加入学习过程评价和课堂反馈相关内容。"
    rewritten = "该项目计划开发面向高校申报材料的重复立项审核工具，通过历史项目资料库、文本相似度分析、疑似套壳识别及报告输出，辅助学院开展竞赛项目管理。"
    unrelated = "项目围绕校园宿舍能耗浪费问题，设计低成本能耗监测装置，采集用电、温湿度、光照和人员存在数据，为后勤部门提供节能管理建议。"
    copied = source
    return [
        {"场景": "直接复制", "文本A": source, "文本B": copied, "真实标签": 1},
        {"场景": "段落换序", "文本A": source, "文本B": reordered, "真实标签": 1},
        {"场景": "拼接改写", "文本A": source, "文本B": stitched, "真实标签": 1},
        {"场景": "轻度改写", "文本A": source, "文本B": rewritten, "真实标签": 1},
        {"场景": "无关文本", "文本A": source, "文本B": unrelated, "真实标签": 0},
        {"场景": "跨主题项目", "文本A": rewritten, "文本B": unrelated, "真实标签": 0},
    ]


def classification_metrics(rows: list[dict], method: str) -> dict:
    tp = fp = tn = fn = 0
    for row in rows:
        predicted = 1 if row[method] >= row[f"{method}阈值"] else 0
        actual = row["真实标签"]
        if predicted and actual:
            tp += 1
        elif predicted and not actual:
            fp += 1
        elif not predicted and not actual:
            tn += 1
        else:
            fn += 1
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(0.0001, precision + recall)
    accuracy = (tp + tn) / max(1, tp + tn + fp + fn)
    return {"方法": method, "准确率": accuracy, "精确率": precision, "召回率": recall, "F1": f1}


def render_single_compare(min_block_len: int) -> None:
    if "input_text_a" not in st.session_state:
        st.session_state["input_text_a"] = SAMPLE_A
    if "input_text_b" not in st.session_state:
        st.session_state["input_text_b"] = SAMPLE_B

    left, right = st.columns(2)
    with left:
        st.subheader("文本 A")
        upload_a = st.file_uploader("上传 A 文档", type=["txt", "docx", "pdf"], key="upload_a")
        file_text_a = read_uploaded_file(upload_a) if upload_a else ""
        if file_text_a:
            st.session_state["input_text_a"] = file_text_a
        text_a = st.text_area(
            "粘贴或编辑文本 A",
            value=st.session_state.get("input_text_a", ""),
            height=240,
            key="input_text_a",
        )

    with right:
        st.subheader("文本 B")
        upload_b = st.file_uploader("上传 B 文档", type=["txt", "docx", "pdf"], key="upload_b")
        file_text_b = read_uploaded_file(upload_b) if upload_b else ""
        if file_text_b:
            st.session_state["input_text_b"] = file_text_b
        text_b = st.text_area(
            "粘贴或编辑文本 B",
            value=st.session_state.get("input_text_b", ""),
            height=240,
            key="input_text_b",
        )

    if st.button("开始双文本审查", type="primary", use_container_width=True):
        result = analyze_similarity(text_a, text_b, min_block_len=min_block_len)
        render_result_detail(result, text_a, text_b, "文本 B", key_prefix="single")


def render_library_review(min_block_len: int) -> None:
    st.subheader("新材料与历史库审查")
    st.caption("用于项目申报书重复立项、文本套壳、段落换序和拼接改写风险筛查。")

    col_a, col_b = st.columns([0.95, 1.05])
    with col_a:
        st.markdown("**审查对象信息**")
        meta_cols = st.columns(2)
        project_name = meta_cols[0].text_input("项目名称", value="生成式人工智能支持下的高校学习过程评价系统")
        college = meta_cols[1].text_input("学院", value="教育学院")
        year = meta_cols[0].text_input("申报年份", value="2026")
        category = meta_cols[1].text_input("项目类别", value="挑战杯/大创")
        uploaded_new = st.file_uploader(
            "上传新申报书/作业/论文", type=["txt", "docx", "pdf"], key="new_doc"
        )
        new_file_text = read_uploaded_file(uploaded_new) if uploaded_new else ""
        if new_file_text:
            st.session_state["new_project_text"] = new_file_text
        new_text = st.text_area(
            "新材料正文",
            value=st.session_state.get("new_project_text", PROJECT_NEW),
            height=310,
            key="new_project_text",
        )

    with col_b:
        uploaded_library = st.file_uploader(
            "上传历史库材料，可多选",
            type=["txt", "docx", "pdf"],
            accept_multiple_files=True,
            key="history_docs",
        )
        use_demo = st.checkbox("使用内置历史项目库", value=True)
        library = []
        if use_demo:
            library.extend(load_demo_library())
        for file in uploaded_library:
            library.append({"name": file.name, "text": read_uploaded_file(file)})
        st.info(f"当前历史库材料数：{len(library)}")

    if not st.button("开始历史库审查", type="primary", use_container_width=True):
        return
    if not new_text.strip() or not library:
        st.warning("请提供新材料正文，并至少保留或上传一份历史库材料。")
        return

    results = []
    detail_results = []
    for item in library:
        result = analyze_similarity(new_text, item["text"], min_block_len=min_block_len)
        detail_results.append((item, result))
        results.append(result_row(item["name"], result))
    df = pd.DataFrame(results).sort_values("综合相似度", ascending=False).reset_index(drop=True)

    st.markdown("### 相似风险排行")
    styled = df.copy()
    for col in ["综合相似度", "内容重合度", "结构重组指数", "编辑相似度", "词项相似度"]:
        styled[col] = styled[col].map(percent)
    st.dataframe(styled, use_container_width=True, hide_index=True)

    st.download_button(
        "下载 Excel 审查表",
        data=dataframe_to_excel(df),
        file_name="历史库重复立项审查表.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )

    best_name = df.iloc[0]["材料名称"]
    best_item, best_result = next((item, result) for item, result in detail_results if item["name"] == best_name)
    st.markdown("### 审核处理建议")
    decision = st.radio("审核结论", ["人工复核", "退回修改", "通过"], horizontal=True)
    opinion = st.text_area(
        "审核意见",
        value=f"{project_name} 与历史材料“{best_name}”存在较高相似风险，建议结合相似片段和项目实际创新点进行人工复核。",
        height=110,
    )
    st.info(f"审查对象：{year} · {college} · {category} · {project_name}；建议处理：{decision}")
    if opinion.strip():
        best_result["report"] = best_result["report"] + "\n\n审核意见：\n" + opinion.strip()
    st.markdown("### 最高风险来源详情")
    render_result_detail(best_result, new_text, best_item["text"], best_item["name"], key_prefix="library")


def render_algorithm_comparison(min_block_len: int) -> None:
    st.subheader("算法对比实验")
    st.caption("用于证明专利算法在段落换序、拼接改写、文本套壳场景下的识别优势。")

    patent_threshold = st.slider("专利算法判定阈值", 0.30, 0.95, 0.58, 0.01)
    baseline_threshold = st.slider("传统算法判定阈值", 0.30, 0.95, 0.55, 0.01)

    rows = []
    for sample in comparison_dataset():
        patent = analyze_similarity(sample["文本A"], sample["文本B"], min_block_len=min_block_len)
        base = baseline_scores(sample["文本A"], sample["文本B"])
        rows.append(
            {
                "场景": sample["场景"],
                "真实标签": sample["真实标签"],
                "专利算法": patent["final_score"],
                "专利算法阈值": patent_threshold,
                "结构重组指数": patent["topology_dissipation"],
                "内容重合度": patent["content_overlap"],
                "编辑距离": base["编辑距离"],
                "编辑距离阈值": baseline_threshold,
                "TF-IDF": base["TF-IDF"],
                "TF-IDF阈值": baseline_threshold,
                "Jaccard": base["Jaccard"],
                "Jaccard阈值": baseline_threshold,
            }
        )

    df = pd.DataFrame(rows)
    display = df.copy()
    for col in ["专利算法", "结构重组指数", "内容重合度", "编辑距离", "TF-IDF", "Jaccard"]:
        display[col] = display[col].map(percent)
    st.markdown("### 测试样本结果")
    st.dataframe(display[["场景", "真实标签", "专利算法", "结构重组指数", "编辑距离", "TF-IDF", "Jaccard"]], use_container_width=True, hide_index=True)

    metric_rows = [
        classification_metrics(rows, "专利算法"),
        classification_metrics(rows, "编辑距离"),
        classification_metrics(rows, "TF-IDF"),
        classification_metrics(rows, "Jaccard"),
    ]
    metric_df = pd.DataFrame(metric_rows)
    st.markdown("### 综合评价指标")
    st.dataframe(
        metric_df.assign(
            准确率=metric_df["准确率"].map(percent),
            精确率=metric_df["精确率"].map(percent),
            召回率=metric_df["召回率"].map(percent),
            F1=metric_df["F1"].map(percent),
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.bar_chart(metric_df, x="方法", y=["准确率", "召回率", "F1"], height=280)

    st.download_button(
        "下载算法对比实验 Excel",
        data=dataframe_to_excel(df[["场景", "真实标签", "专利算法", "结构重组指数", "内容重合度", "编辑距离", "TF-IDF", "Jaccard"]]),
        file_name="算法对比实验结果.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
        key="comparison_excel",
    )


def render_result_detail(
    result: dict, text_a: str, text_b: str, compared_name: str, key_prefix: str
) -> None:
    st.markdown("### 审查结论")
    metric_cols = st.columns(5)
    metric_cols[0].metric("综合相似度", percent(result["final_score"]))
    metric_cols[1].metric("风险等级", result["risk"])
    metric_cols[2].metric("内容重合度", percent(result["content_overlap"]))
    metric_cols[3].metric("结构重组指数", percent(result["topology_dissipation"]))
    metric_cols[4].metric("编辑相似度", percent(result["edit_similarity"]))

    st.markdown(
        f"<div class='metric-card' style='border-left: 6px solid {risk_color(result['risk'])};'>"
        f"<strong>{result['risk']}：</strong>{result['risk_note']}</div>",
        unsafe_allow_html=True,
    )

    chart_data = pd.DataFrame(
        [
            {"指标": "内容重合度", "数值": result["content_overlap"]},
            {"指标": "结构重组指数", "数值": result["topology_dissipation"]},
            {"指标": "编辑相似度", "数值": result["edit_similarity"]},
            {"指标": "词项相似度", "数值": result["tfidf_similarity"]},
            {"指标": "综合相似度", "数值": result["final_score"]},
        ]
    )
    st.bar_chart(chart_data, x="指标", y="数值", height=250)

    st.markdown("### 相似文本块高亮")
    hl_cols = st.columns(2)
    with hl_cols[0]:
        st.markdown("**待审查材料**")
        st.markdown(highlight_blocks(text_a, result["blocks"], "a"), unsafe_allow_html=True)
    with hl_cols[1]:
        st.markdown(f"**对比来源：{compared_name}**")
        st.markdown(highlight_blocks(text_b, result["blocks"], "b"), unsafe_allow_html=True)

    st.markdown("### 相似文本块明细")
    if result["blocks"]:
        block_rows = [
            {
                "序号": index + 1,
                "待审查位置": block.a_start,
                "来源位置": block.b_start,
                "长度": block.length,
                "片段": block.text[:100],
            }
            for index, block in enumerate(result["blocks"])
        ]
        st.dataframe(pd.DataFrame(block_rows), use_container_width=True, hide_index=True)
    else:
        st.info("未找到达到当前长度阈值的相似文本块。")

    st.markdown("### 审查报告")
    st.text_area("报告内容", result["report"], height=240)
    st.download_button(
        "下载 TXT 报告",
        data=result["report"].encode("utf-8"),
        file_name="原创性审查报告.txt",
        mime="text/plain",
        use_container_width=True,
        key=f"{key_prefix}_txt_report",
    )


st.title("高校项目申报书重复立项与文本套壳审查系统")
st.caption("依托授权发明专利“一种融合统计熵与多因子的文本相似度数据处理方法”的应用转化原型")

with st.sidebar:
    st.subheader("检测设置")
    min_block_len = st.slider("最小相似文本块长度", 4, 20, 8, 1)
    st.markdown("---")
    st.markdown(
        "<div class='small-note'>专利算法用于识别内容块重合、段落换序、拼接改写和文本套壳风险。</div>",
        unsafe_allow_html=True,
    )

tab_library, tab_compare, tab_single = st.tabs(["历史库审查", "算法对比实验", "双文本对比"])
with tab_library:
    render_library_review(min_block_len)
with tab_compare:
    render_algorithm_comparison(min_block_len)
with tab_single:
    render_single_compare(min_block_len)
