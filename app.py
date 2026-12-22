from __future__ import annotations

import html
import re

import streamlit as st

from config import GROQ_MODEL
from modules.analyzer import AnalysisError, analyze_instruction
from modules.confusion_heatmap import preprocess_instruction
from modules.evaluator import improvement_percentage
from utils.groq_client import GroqConfigurationError, create_groq_client
from utils.validators import InputValidationError, InstructionEvaluation

SAMPLE_INSTRUCTION = (
    "Before opening, check the equipment and prepare the station. "
    "Clean it quickly, then record the result. If anything seems wrong, "
    "fix it before starting."
)
MAX_INSTRUCTION_CHARACTERS = 12_000
NAVIGATION = (
    "⌂  Overview",
    "◎  Cognitive Simulation",
    "◌  Risk & Assumptions",
    "↗  Failure Prediction",
    "▦  Confusion Heatmap",
    "✦  Repair & Evaluation",
)

st.set_page_config(
    page_title="MISFIRE | Instruction intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --canvas: #F8FAFF;
        --surface: #FFFFFF;
        --ink: #202642;
        --muted: #68728A;
        --line: #E5EAF4;
        --indigo: #5B5CE2;
        --indigo-dark: #4849C7;
        --blue-soft: #EAF2FF;
        --lavender: #EEEAFE;
        --green: #23876D;
        --amber: #A96812;
        --red: #B84250;
    }

    .stApp, [data-testid="stAppViewContainer"] {
        background: var(--canvas);
        color: var(--ink);
        font-family: Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
    }
    [data-testid="stHeader"] { background: rgba(248, 250, 255, .86); }
    [data-testid="stMain"] { background: var(--canvas); }
    .block-container { max-width: 1260px; padding-top: 2rem; padding-bottom: 3rem; }
    [data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] > div:first-child { padding: 1.5rem 1rem 1.25rem; }

    .brand-lockup {
        display: flex; align-items: center; gap: .7rem;
        color: var(--ink); font-size: 1.2rem; font-weight: 850;
        letter-spacing: .13em; margin: .2rem .2rem .15rem;
    }
    .brand-glyph {
        display: grid; place-items: center; width: 2.15rem; height: 2.15rem;
        border-radius: 11px; color: white; font-size: 1.15rem;
        background: linear-gradient(140deg, #7777F1, #5555D5);
        box-shadow: 0 5px 12px rgba(91, 92, 226, .22);
    }
    .brand-subtitle { color: var(--muted); font-size: .78rem; margin: 0 .25rem; }
    .nav-label, .eyebrow {
        color: #777F98; font-size: .7rem; font-weight: 800;
        letter-spacing: .12em; text-transform: uppercase;
    }
    .nav-label { margin: 1.7rem .35rem .5rem; }
    [data-testid="stSidebar"] [role="radiogroup"] { gap: .28rem; }
    [data-testid="stSidebar"] [role="radiogroup"] label {
        min-height: 2.75rem; padding: .35rem .65rem;
        border: 1px solid transparent; border-radius: 11px;
        color: #59637A; transition: background .16s ease, color .16s ease;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: #F5F7FE; color: var(--indigo);
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background: var(--blue-soft); border-color: #D8E5FF;
        color: var(--indigo-dark); font-weight: 700;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label > div:first-child { display: none; }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: var(--muted); font-size: .78rem;
    }

    .hero {
        position: relative; overflow: hidden; min-height: 265px;
        display: flex; align-items: center;
        padding: clamp(1.7rem, 4vw, 3.3rem);
        margin: .15rem 0 1.5rem;
        border: 1px solid #E4E6FF; border-radius: 25px;
        background:
            radial-gradient(ellipse at 86% 16%, rgba(198, 190, 255, .5), transparent 34%),
            radial-gradient(ellipse at 74% 100%, rgba(204, 226, 255, .75), transparent 38%),
            linear-gradient(115deg, #FFFFFF 8%, #F4F4FF 63%, #EDF4FF 100%);
        box-shadow: 0 16px 42px rgba(62, 72, 137, .075);
    }
    .hero-copy { position: relative; z-index: 1; max-width: 770px; }
    .hero-pill {
        display: inline-flex; align-items: center; gap: .4rem;
        padding: .35rem .7rem; margin-bottom: .85rem;
        color: #5354C6; background: rgba(255,255,255,.82);
        border: 1px solid #E4E2FF; border-radius: 99px;
        font-size: .75rem; font-weight: 750; letter-spacing: .02em;
    }
    .hero-title {
        color: #202642; font-size: clamp(2.15rem, 5vw, 3.7rem);
        font-weight: 790; letter-spacing: -.055em; line-height: 1.06;
        margin: 0 0 .8rem;
    }
    .hero-subtitle {
        color: #59647C; font-size: clamp(.98rem, 1.5vw, 1.12rem);
        line-height: 1.65; max-width: 710px; margin: 0 0 1.2rem;
    }
    .hero-cta {
        display: inline-flex; align-items: center; gap: .45rem;
        padding: .72rem 1rem; border-radius: 11px;
        background: var(--indigo); color: #fff !important;
        font-size: .9rem; font-weight: 750; text-decoration: none !important;
        box-shadow: 0 6px 15px rgba(91, 92, 226, .2);
        transition: transform .16s ease, background .16s ease;
    }
    .hero-cta:hover { background: var(--indigo-dark); transform: translateY(-1px); }
    .hero-art {
        position: absolute; width: 225px; height: 225px; right: 4.5%; top: 50%;
        transform: translateY(-50%); border-radius: 50%;
        background: radial-gradient(circle at 34% 30%, #FFFFFF 0 5%, transparent 6%),
                    radial-gradient(circle at 64% 66%, rgba(91,92,226,.18) 0 3px, transparent 4px),
                    radial-gradient(circle, rgba(125,122,238,.12), rgba(191,216,255,.25) 63%, transparent 64%);
        border: 1px solid rgba(115, 115, 220, .12);
    }
    .hero-art:before, .hero-art:after {
        content: ""; position: absolute; border-radius: 50%; border: 1px solid rgba(91,92,226,.2);
    }
    .hero-art:before { inset: 18%; }
    .hero-art:after {
        width: 18px; height: 18px; right: 15%; top: 20%;
        background: linear-gradient(140deg, #B5A9FF, #7D83EF);
        border: 3px solid #F6F5FF; box-shadow: 0 3px 12px rgba(91,92,226,.22);
    }

    .section-heading {
        display: flex; align-items: flex-start; justify-content: space-between;
        gap: 1rem; margin: .3rem 0 .75rem;
    }
    .section-title { color: var(--ink); font-size: 1.3rem; font-weight: 760; margin: 0; }
    .section-description { color: var(--muted); font-size: .9rem; margin: .25rem 0 0; }
    .workspace-note {
        color: #626D85; font-size: .87rem; line-height: 1.55;
        background: #F4F7FF; border: 1px solid #E5ECFA;
        border-radius: 12px; padding: .8rem .95rem; margin: .4rem 0 1rem;
    }
    .risk-card {
        background: var(--surface); border: 1px solid var(--line);
        border-left: 4px solid #9BA6BC; border-radius: 15px;
        padding: 1rem 1.1rem; margin: .55rem 0;
        box-shadow: 0 5px 16px rgba(38, 52, 94, .045);
        transition: transform .16s ease, box-shadow .16s ease;
    }
    .risk-card:hover {
        transform: translateY(-1px); box-shadow: 0 9px 22px rgba(38, 52, 94, .08);
    }
    .risk-high { border-left-color: #E77C83; }
    .risk-medium { border-left-color: #E7AE51; }
    .risk-low { border-left-color: #61B69C; }
    .risk-heading {
        display: flex; align-items: flex-start; justify-content: space-between;
        gap: .75rem; color: #28314C; font-size: .98rem; font-weight: 720;
    }
    .risk-badge {
        flex: 0 0 auto; padding: .22rem .58rem; border-radius: 99px;
        font-size: .68rem; font-weight: 800; letter-spacing: .035em;
    }
    .risk-high .risk-badge { color: var(--red); background: #FFF0F1; }
    .risk-medium .risk-badge { color: var(--amber); background: #FFF6E7; }
    .risk-low .risk-badge { color: var(--green); background: #EAF8F2; }
    .risk-detail { color: #68738A; font-size: .87rem; line-height: 1.55; margin-top: .42rem; }
    .disclosure {
        color: #5A5683; border: 1px solid #E3DEFF;
        background: linear-gradient(105deg, #F7F5FF, #F4F8FF);
        border-radius: 12px; padding: .8rem 1rem; font-size: .85rem;
        line-height: 1.55; margin: .9rem 0 1rem;
    }
    .empty-state {
        text-align: center; background: #FFFFFF; border: 1px solid var(--line);
        border-radius: 18px; padding: 2rem 1.4rem; margin: 1rem 0;
        box-shadow: 0 7px 22px rgba(38, 52, 94, .04);
    }
    .empty-icon {
        display: inline-grid; place-items: center; width: 3rem; height: 3rem;
        border-radius: 15px; color: var(--indigo); background: var(--lavender);
        font-size: 1.4rem; margin-bottom: .65rem;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #FFFFFF; border-color: var(--line); border-radius: 17px;
        box-shadow: 0 6px 20px rgba(38, 52, 94, .045);
    }
    div[data-testid="stMetric"] {
        background: #FFFFFF; border: 1px solid var(--line);
        border-radius: 15px; padding: .85rem 1rem;
        box-shadow: 0 5px 15px rgba(38, 52, 94, .035);
    }
    div[data-testid="stMetricLabel"] { color: #69748A; font-size: .81rem; }
    div[data-testid="stMetricValue"] { color: #252D49; font-weight: 770; }
    div[data-testid="stMetricDelta"] { font-size: .78rem; }
    div[data-baseweb="textarea"] {
        border: 1px solid #DDE4F1; border-radius: 14px; background: #FFFFFF;
        box-shadow: inset 0 1px 2px rgba(30, 45, 80, .025);
    }
    div[data-baseweb="textarea"]:focus-within {
        border-color: #8586EB; box-shadow: 0 0 0 3px rgba(91, 92, 226, .11);
    }
    div[data-baseweb="textarea"] textarea {
        color: #29314B; font-size: .98rem; line-height: 1.6;
    }
    .stButton > button {
        min-height: 2.65rem; border-radius: 11px; font-weight: 680;
        transition: transform .15s ease, box-shadow .15s ease, background .15s ease;
    }
    .stButton > button:hover { transform: translateY(-1px); }
    .stButton > button[kind="primary"] {
        border: 1px solid var(--indigo); color: #FFFFFF;
        background: linear-gradient(100deg, #5B5CE2, #7373EB);
        box-shadow: 0 6px 15px rgba(91, 92, 226, .19);
    }
    .stButton > button[kind="primary"]:hover {
        border-color: var(--indigo-dark); background: var(--indigo-dark);
        box-shadow: 0 8px 18px rgba(91, 92, 226, .24);
    }
    [data-testid="stProgressBar"] > div > div { background: var(--indigo); }
    [data-testid="stTabs"] button { font-weight: 650; }
    @media (max-width: 760px) {
        .block-container { padding: 1.1rem 1rem 2rem; }
        .hero { min-height: auto; padding: 1.55rem; border-radius: 19px; }
        .hero-art { opacity: .35; right: -85px; }
        .hero-copy { max-width: 100%; }
        .risk-heading { flex-direction: column; gap: .4rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _format_repaired_step(step: str) -> str:
    return re.sub(r"^\s*\d+[.)]\s*", "", step)


def _show_risk_card(title: str, level: str, details: str, recommendation: str) -> None:
    lowered = level.lower()
    risk_class = "high" if lowered.startswith("high") else "medium" if lowered.startswith("medium") else "low"
    safe_title = html.escape(title)
    safe_level = html.escape(level)
    safe_details = html.escape(details)
    safe_recommendation = html.escape(recommendation)
    st.markdown(
        f"""
        <div class="risk-card risk-{risk_class}">
            <div class="risk-heading">
                <span>{safe_title}</span>
                <span class="risk-badge">{safe_level}</span>
            </div>
            <div class="risk-detail">{safe_details}</div>
            <div class="risk-detail"><strong>Suggested action:</strong> {safe_recommendation}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_evaluation(title: str, evaluation: InstructionEvaluation) -> None:
    st.markdown(f"### {title}")
    st.metric("Clarity score", f"{evaluation.clarity_score}/100", f"{evaluation.ambiguity_level} ambiguity")
    st.progress(evaluation.clarity_score / 100)
    missing, risks = st.columns(2)
    with missing:
        st.markdown("**Information still missing**")
        if evaluation.missing_information:
            for item in evaluation.missing_information:
                st.markdown(f"- {item}")
        else:
            st.caption("No additional gaps identified by the evaluation.")
    with risks:
        st.markdown("**Potential execution risks**")
        if evaluation.execution_risks:
            for item in evaluation.execution_risks:
                st.markdown(f"- {item}")
        else:
            st.caption("No additional risks identified by the evaluation.")
    st.caption(evaluation.rationale)


with st.sidebar:
    st.markdown(
        '<div class="brand-lockup"><span class="brand-glyph">◈</span><span>MISFIRE</span></div>'
        '<div class="brand-subtitle">Instruction intelligence</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="nav-label">WORKSPACE</div>', unsafe_allow_html=True)
    section = st.radio("Workspace navigation", NAVIGATION, label_visibility="collapsed")
    st.divider()
    st.markdown('<div class="nav-label">AI ENGINE</div>', unsafe_allow_html=True)
    st.caption(f"Groq · {GROQ_MODEL}")
    st.caption("One structured request per new instruction.")
    st.divider()
    st.caption("AI simulations are not a substitute for real user testing or qualified review.")

st.markdown(
    """
    <section class="hero">
        <div class="hero-copy">
            <div class="hero-pill"><span>✦</span> AI instruction intelligence</div>
            <h1 class="hero-title">Make Every Instruction<br>Impossible to Misread.</h1>
            <p class="hero-subtitle">
                Test instructions, discover hidden assumptions, predict failures and create
                clearer communication with AI.
            </p>
            <a class="hero-cta" href="#instruction-input">Test an instruction <span>↓</span></a>
        </div>
        <div class="hero-art" aria-hidden="true"></div>
    </section>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div id="instruction-input"></div>', unsafe_allow_html=True)
with st.container(border=True):
    header_left, header_right = st.columns([3, 1])
    with header_left:
        st.markdown("### Start with your instruction")
        st.caption("Paste a procedure, task, lesson or operational instruction. MISFIRE will stress-test it from multiple angles.")
    with header_right:
        if st.button("✎  Use sample instruction", use_container_width=True):
            st.session_state["instruction_input"] = SAMPLE_INSTRUCTION
            st.rerun()

    instruction = st.text_area(
        "Instruction to test",
        key="instruction_input",
        height=155,
        placeholder="For example: Before opening, check the equipment and prepare the station...",
        help="Use any instruction type. Keep it under 12,000 characters and 50 sentences.",
        label_visibility="collapsed",
    )
    count_column, action_column = st.columns([3, 1])
    with count_column:
        st.caption(f"{len(instruction):,} / {MAX_INSTRUCTION_CHARACTERS:,} characters · Your text stays in this session.")
    with action_column:
        submitted = st.button("Analyze with Groq  →", type="primary", use_container_width=True)

if submitted:
    try:
        prepared = preprocess_instruction(instruction)
        if (
            st.session_state.get("analysis_result") is not None
            and st.session_state.get("analysis_source") == prepared.original
        ):
            st.info("Reusing this session's validated analysis; no new Groq request was made.")
        else:
            st.session_state.pop("analysis_result", None)
            st.session_state.pop("analysis_source", None)
            client = create_groq_client()
            try:
                with st.spinner("Groq is reviewing interpretations, assumptions and failure paths..."):
                    result = analyze_instruction(client, prepared)
            finally:
                client.close()
            st.session_state["analysis_result"] = result
            st.session_state["analysis_source"] = prepared.original
    except InputValidationError as exc:
        st.error(str(exc))
    except GroqConfigurationError as exc:
        st.error(str(exc))
    except AnalysisError as exc:
        st.error(str(exc))

result = st.session_state.get("analysis_result")
source = st.session_state.get("analysis_source")
if result is not None and source != instruction.strip():
    result = None

st.divider()
if result is None:
    st.markdown(
        f"""
        <div class="section-heading">
            <div>
                <div class="eyebrow">YOUR WORKSPACE</div>
                <h2 class="section-title">{html.escape(section.split("  ", 1)[-1])}</h2>
                <p class="section-description">Your instruction intelligence report will appear here.</p>
            </div>
        </div>
        <div class="empty-state">
            <div class="empty-icon">✦</div>
            <h3>Ready when you are</h3>
            <p style="color:#68728A;max-width:560px;margin:0 auto 1rem">
                Add an instruction above and run a live Groq analysis. We never preload
                or invent analysis results.
            </p>
            <span style="color:#777F98;font-size:.83rem">
                Five reader perspectives · hidden assumptions · what-if risks · a clearer rewrite
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    source_sentences = preprocess_instruction(source).sentences
    high_risk_count = sum(item.risk_level == "High Risk" for item in result.confusion_heatmap)
    ambiguous_count = sum(item.risk_level != "Low Risk" for item in result.confusion_heatmap)
    uplift = improvement_percentage(
        result.evaluation_before.clarity_score,
        result.evaluation_after.clarity_score,
    )

    if section == NAVIGATION[0]:
        st.markdown(
            '<div class="eyebrow">ANALYSIS OVERVIEW</div><h2 class="section-title">Your instruction, stress-tested</h2>',
            unsafe_allow_html=True,
        )
        metrics = st.columns(5)
        metrics[0].metric("Clarity score", f"{result.evaluation_before.clarity_score}/100")
        metrics[1].metric("Ambiguous sentences", ambiguous_count)
        metrics[2].metric("Hidden assumptions", len(result.assumptions))
        metrics[3].metric("High-risk sentences", high_risk_count)
        metrics[4].metric("Clarity uplift", f"{uplift:+.1f}%")
        st.markdown(
            '<div class="disclosure"><strong>Simulation notice:</strong> Persona interpretations are AI-generated, '
            'not real human user-test results. Failure scenarios are hypothetical, not confirmed incidents. '
            'Review every suggested change before using it, especially for safety-critical work.</div>',
            unsafe_allow_html=True,
        )
        with st.container(border=True):
            st.markdown("#### ✦ Analysis summary")
            st.write(result.summary)
            st.caption(
                f"Reviewed {len(result.confusion_heatmap)} sentence(s) in one Groq request using "
                f"{GROQ_MODEL}. Findings are model-generated and should be reviewed."
            )
        st.markdown("#### Highest-risk sentences")
        highest = [item for item in result.confusion_heatmap if item.risk_level == "High Risk"]
        if highest:
            for item in highest:
                _show_risk_card(
                    source_sentences[item.sentence_index],
                    item.risk_level,
                    item.confusion_reason,
                    item.recommended_correction,
                )
        else:
            st.success("No sentence was classified as high risk. Review medium- and low-risk findings in the heatmap.")

    elif section == NAVIGATION[1]:
        st.markdown(
            '<div class="eyebrow">FIVE READER PERSPECTIVES</div><h2 class="section-title">Cognitive simulation</h2>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="workspace-note">These are AI-generated interpretations to help identify review questions, '
            'not a substitute for testing with real people.</div>',
            unsafe_allow_html=True,
        )
        for start in range(0, len(result.persona_simulations), 2):
            columns = st.columns(2)
            for column, persona in zip(columns, result.persona_simulations[start : start + 2]):
                with column:
                    with st.container(border=True):
                        st.markdown(f"#### ◉ {persona.name}")
                        st.markdown(f"**Possible interpretation**  \n{persona.interpretation}")
                        st.markdown(f"**Confusion level:** {persona.confusion_level}")
                        for label, entries in (
                            ("Could misunderstand", persona.misunderstood_steps),
                            ("Possible mistakes", persona.possible_mistakes),
                            ("Needs clarified", persona.missing_information),
                        ):
                            st.markdown(f"**{label}**")
                            if entries:
                                for entry in entries:
                                    st.markdown(f"- {entry}")
                            else:
                                st.caption("None identified.")

    elif section == NAVIGATION[2]:
        st.markdown(
            '<div class="eyebrow">WHAT IS LEFT UNSAID?</div><h2 class="section-title">Risk & assumptions</h2>',
            unsafe_allow_html=True,
        )
        st.caption("Gaps are grouped by the kind of detail a reader may need before they can act.")
        if not result.assumptions:
            st.success("No hidden assumptions were identified in this analysis.")
        for item in result.assumptions:
            _show_risk_card(item.category, item.risk_level, item.reason, item.suggested_correction)

    elif section == NAVIGATION[3]:
        st.markdown(
            '<div class="eyebrow">PLAN FOR THE UNEXPECTED</div><h2 class="section-title">Failure prediction</h2>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="workspace-note">Scenarios are hypothetical predictions for review, not evidence that a failure has occurred.</div>',
            unsafe_allow_html=True,
        )
        for item in result.failure_scenarios:
            detail = f"Trigger: {item.triggering_condition}  ·  Consequence: {item.possible_consequence}"
            _show_risk_card(item.scenario, f"{item.severity} severity", detail, item.prevention_recommendation)

    elif section == NAVIGATION[4]:
        st.markdown(
            '<div class="eyebrow">SENTENCE-BY-SENTENCE REVIEW</div><h2 class="section-title">Confusion heatmap</h2>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="workspace-note">Risk is relative to the supplied text. A low-risk label does not guarantee error-free execution.</div>',
            unsafe_allow_html=True,
        )
        legend_left, legend_center, legend_right = st.columns(3)
        legend_left.markdown("🟥 **High risk**")
        legend_center.markdown("🟨 **Medium risk**")
        legend_right.markdown("🟩 **Low risk**")
        for item in result.confusion_heatmap:
            _show_risk_card(
                source_sentences[item.sentence_index],
                item.risk_level,
                item.confusion_reason,
                item.recommended_correction,
            )

    elif section == NAVIGATION[5]:
        st.markdown(
            '<div class="eyebrow">CLARIFY, THEN COMPARE</div><h2 class="section-title">Repair & evaluation</h2>',
            unsafe_allow_html=True,
        )
        st.markdown("#### ✦ Suggested instruction")
        st.markdown(
            '<div class="workspace-note">Intent is preserved where possible. Any uncertain detail should be confirmed before use.</div>',
            unsafe_allow_html=True,
        )
        for index, step in enumerate(result.repaired_steps, start=1):
            with st.container(border=True):
                st.markdown(f"**{index:02}.** {_format_repaired_step(step)}")
        if result.confirmation_needed:
            st.warning("Confirm these details before using the revised instruction:")
            for item in result.confirmation_needed:
                st.markdown(f"- {item}")
        st.markdown("#### What changed and why")
        for change in result.changes_made:
            st.markdown(f"- {change}")
        st.divider()
        st.markdown("#### Before vs after intelligence evaluation")
        before_column, after_column = st.columns(2)
        with before_column:
            with st.container(border=True):
                _render_evaluation("Original instruction", result.evaluation_before)
        with after_column:
            with st.container(border=True):
                _render_evaluation("Revised instruction", result.evaluation_after)
        st.metric(
            "Relative clarity change",
            f"{uplift:+.1f}%",
            help="Calculated from the actual before/after clarity scores: (after − before) ÷ before × 100. A negative value is possible.",
        )
        st.caption("The revised draft is not guaranteed to be complete, safe or error-free. Validate it in context.")

st.divider()
st.caption("MISFIRE · AI-assisted instruction review · Apply qualified human review before operational use.")
