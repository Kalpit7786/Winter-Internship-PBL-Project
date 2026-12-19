import html
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from analyzer import (
    SAMPLE_RESUMES,
    build_audit_markdown,
    build_skill_vocabulary,
    calculate_readiness_score,
    extract_resume_skills,
    extract_text_from_pdf,
    generate_genai_feedback,
    get_market_insights,
    load_and_clean_data,
    match_target_jd,
    recommend_jobs,
)

st.set_page_config(
    page_title="SkillPulse AI | Resume & Job Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_PATH = Path(__file__).parent / "job_dataset.csv"
INDIGO_CYAN_SCALE = [[0.0, "#1E1B4B"], [0.5, "#6366F1"], [1.0, "#38BDF8"]]
EMERALD_SCALE = [[0.0, "#064E3B"], [0.5, "#10B981"], [1.0, "#34D399"]]


def inject_custom_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        #MainMenu, footer, .stDeployButton, [data-testid="stDeployButton"] {
            display: none !important;
            visibility: hidden !important;
        }

        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1320px;
        }

        .hero-card {
            background: linear-gradient(135deg, rgba(99, 102, 241, 0.16) 0%, rgba(17, 24, 39, 0.92) 55%, rgba(56, 189, 248, 0.12) 100%);
            border: 1px solid #1F2937;
            border-radius: 16px;
            padding: 1.5rem 1.75rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
        }

        .hero-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            background: rgba(99, 102, 241, 0.15);
            border: 1px solid rgba(99, 102, 241, 0.4);
            color: #A5B4FC;
            font-size: 0.75rem;
            font-weight: 600;
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            margin-bottom: 0.65rem;
            letter-spacing: 0.02em;
        }

        .hero-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #34D399;
            box-shadow: 0 0 8px #34D399;
        }

        .hero-title {
            font-size: 1.75rem;
            font-weight: 700;
            color: #F9FAFB;
            margin: 0 0 0.3rem 0;
            letter-spacing: -0.02em;
        }

        .hero-subtitle {
            font-size: 0.95rem;
            color: #9CA3AF;
            margin: 0;
        }

        .kpi-card {
            background: rgba(17, 24, 39, 0.75);
            backdrop-filter: blur(10px);
            border: 1px solid #1F2937;
            border-radius: 14px;
            padding: 1.1rem 1.25rem;
            transition: border-color 0.2s ease, transform 0.2s ease;
            height: 100%;
        }

        .kpi-card:hover {
            border-color: #6366F1;
            transform: translateY(-2px);
        }

        .kpi-label {
            font-size: 0.78rem;
            font-weight: 500;
            color: #9CA3AF;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.45rem;
        }

        .kpi-value {
            font-size: 1.4rem;
            font-weight: 700;
            color: #F9FAFB;
            line-height: 1.25;
            word-break: break-word;
        }

        .kpi-sub {
            font-size: 0.8rem;
            color: #818CF8;
            margin-top: 0.3rem;
        }

        .glass-panel {
            background: rgba(17, 24, 39, 0.65);
            border: 1px solid #1F2937;
            border-radius: 14px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 1rem;
        }

        .pill-wrap {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-top: 0.4rem;
        }

        .skill-pill-match {
            background: rgba(16, 185, 129, 0.14);
            border: 1px solid rgba(16, 185, 129, 0.42);
            color: #6EE7B7;
            font-size: 0.78rem;
            font-weight: 500;
            padding: 0.24rem 0.65rem;
            border-radius: 999px;
        }

        .skill-pill-miss {
            background: rgba(244, 63, 94, 0.14);
            border: 1px solid rgba(244, 63, 94, 0.42);
            color: #FDA4AF;
            font-size: 0.78rem;
            font-weight: 500;
            padding: 0.24rem 0.65rem;
            border-radius: 999px;
        }

        .skill-pill-neutral {
            background: rgba(99, 102, 241, 0.14);
            border: 1px solid rgba(99, 102, 241, 0.38);
            color: #C7D2FE;
            font-size: 0.78rem;
            font-weight: 500;
            padding: 0.24rem 0.65rem;
            border-radius: 999px;
        }

        [data-testid="stFileUploader"] section {
            background-color: rgba(17, 24, 39, 0.7);
            border: 1px dashed #374151;
            border-radius: 12px;
        }

        [data-testid="stFileUploader"] section:hover {
            border-color: #6366F1;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
            background: rgba(17, 24, 39, 0.7);
            padding: 0.35rem;
            border-radius: 12px;
            border: 1px solid #1F2937;
        }

        .stTabs [data-baseweb="tab"] {
            border-radius: 8px;
            padding: 0.45rem 1rem;
            font-weight: 500;
            color: #9CA3AF;
        }

        .stTabs [aria-selected="true"] {
            background: rgba(99, 102, 241, 0.22) !important;
            color: #F9FAFB !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label, value, subtext):
    val_str = str(value)
    font_style = ' style="font-size: 1.18rem;"' if len(val_str) > 18 else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{html.escape(str(label))}</div>
            <div class="kpi-value"{font_style} title="{html.escape(val_str)}">{html.escape(val_str)}</div>
            <div class="kpi-sub">{html.escape(str(subtext))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_skill_pills_html(skills, variant="match"):
    if not skills:
        return '<p style="color:#9CA3AF; font-size:0.85rem; margin:0.4rem 0 0 0;">None detected</p>'
    cls = {
        "match": "skill-pill-match",
        "miss": "skill-pill-miss",
        "neutral": "skill-pill-neutral",
    }.get(variant, "skill-pill-neutral")
    tags = "".join(f'<span class="{cls}">{html.escape(s)}</span>' for s in skills)
    return f'<div class="pill-wrap">{tags}</div>'


def render_skill_pills(skills, variant="match"):
    if not skills:
        st.caption("None detected")
        return
    st.markdown(build_skill_pills_html(skills, variant=variant), unsafe_allow_html=True)


@st.cache_data
def get_dataset():
    df = load_and_clean_data(DATA_PATH)
    vocab = build_skill_vocabulary(df)
    return df, vocab


def apply_dark_chart_layout(fig, height=320, title_text=None, margin=None):
    default_margin = dict(l=24, r=32, t=52 if title_text else 24, b=24)
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#E5E7EB"),
        title=dict(text=title_text, font=dict(size=15, color="#F9FAFB"), x=0.02, y=0.96) if title_text else None,
        margin=margin if margin is not None else default_margin,
    )
    return fig


def build_readiness_gauge(score):
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            domain={"x": [0, 1], "y": [0, 0.82]},
            number={"suffix": " / 100", "font": {"size": 30, "color": "#F9FAFB"}},
            title={"text": "ATS Readiness Gauge", "font": {"size": 15, "color": "#D1D5DB"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#6B7280", "tickfont": {"color": "#9CA3AF"}},
                "bar": {"color": "#6366F1"},
                "bgcolor": "rgba(31, 41, 55, 0.55)",
                "borderwidth": 1,
                "bordercolor": "#374151",
                "steps": [
                    {"range": [0, 40], "color": "rgba(244, 63, 94, 0.22)"},
                    {"range": [40, 70], "color": "rgba(245, 158, 11, 0.22)"},
                    {"range": [70, 100], "color": "rgba(16, 185, 129, 0.22)"},
                ],
            },
        )
    )
    return apply_dark_chart_layout(fig, height=280, margin=dict(t=65, b=20, l=30, r=30))


def build_radar_chart(radar_metrics):
    categories = list(radar_metrics.keys())
    values = list(radar_metrics.values())
    categories_closed = categories + [categories[0]]
    values_closed = values + [values[0]]

    fig = go.Figure(
        go.Scatterpolar(
            r=values_closed,
            theta=categories_closed,
            fill="toself",
            fillcolor="rgba(99, 102, 241, 0.28)",
            line=dict(color="#38BDF8", width=2),
            marker=dict(color="#6366F1", size=6),
        )
    )
    fig.update_layout(
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(visible=True, range=[0, 100], gridcolor="#1F2937", tickfont=dict(color="#9CA3AF", size=10)),
            angularaxis=dict(gridcolor="#1F2937", tickfont=dict(color="#E5E7EB", size=11)),
        ),
        showlegend=False,
    )
    return apply_dark_chart_layout(
        fig,
        height=320,
        title_text="5-Axis Resume Signal Radar",
        margin=dict(l=60, r=60, t=58, b=32),
    )


def build_top_matches_chart(matches):
    titles = [m["title"] for m in matches][::-1]
    scores = [m["match_score"] for m in matches][::-1]
    fig = px.bar(
        x=scores,
        y=titles,
        orientation="h",
        text=[f"{s:.1f}%" for s in scores],
        labels={"x": "Cosine Similarity (%)", "y": ""},
        color=scores,
        color_continuous_scale=INDIGO_CYAN_SCALE,
    )
    fig.update_traces(textposition="outside", textfont=dict(color="#E5E7EB"), cliponaxis=False)
    fig.update_layout(
        coloraxis_showscale=False,
        xaxis=dict(range=[0, max(scores + [10]) * 1.24], gridcolor="#1F2937", zerolinecolor="#1F2937", automargin=True),
        yaxis=dict(gridcolor="rgba(0,0,0,0)", automargin=True),
    )
    return apply_dark_chart_layout(fig, height=360, title_text="Top 5 Matched Roles (TF-IDF + Cosine)")


inject_custom_css()
df, skill_vocabulary = get_dataset()

if "resume_input_text" not in st.session_state:
    st.session_state["resume_input_text"] = ""
if "auto_analyze" not in st.session_state:
    st.session_state["auto_analyze"] = False

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-pill"><span class="hero-dot"></span>NLP + TF-IDF Engine Active</div>
        <h1 class="hero-title">SkillPulse AI — Resume & Job Intelligence</h1>
        <p class="hero-subtitle">Match resumes against real market roles, benchmark ATS readiness, and audit skill gaps offline or with Gemini AI.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Workspace Controls")
    experience_options = ["All"] + sorted(df["ExperienceLevel"].unique().tolist())
    selected_experience = st.selectbox("Experience Level Filter", experience_options)
    st.divider()
    st.subheader("Gemini AI Coach (Optional)")
    gemini_api_key = st.text_input(
        "Gemini API Key",
        type="password",
        placeholder="Paste key to enable AI coaching",
        help="Core TF-IDF & ATS analytics run 100% offline without a key.",
    )
    st.caption(f"Indexed Roles: {len(df):,} | Skills Vocab: {len(skill_vocabulary):,}")

tab_analyzer, tab_jd_matcher, tab_insights = st.tabs(
    ["Resume Analyzer", "Target JD Matcher", "Job Market Insights"]
)

with tab_analyzer:
    st.markdown("**Quick Demo Samples**")
    s1, s2, s3 = st.columns(3)
    if s1.button("Load Full Stack Developer", use_container_width=True):
        st.session_state["resume_input_text"] = SAMPLE_RESUMES["Full Stack Developer"]
        st.session_state["auto_analyze"] = True
    if s2.button("Load Data Scientist", use_container_width=True):
        st.session_state["resume_input_text"] = SAMPLE_RESUMES["Data Scientist"]
        st.session_state["auto_analyze"] = True
    if s3.button("Load Cybersecurity Analyst", use_container_width=True):
        st.session_state["resume_input_text"] = SAMPLE_RESUMES["Cybersecurity Analyst"]
        st.session_state["auto_analyze"] = True

    col_upload, col_paste = st.columns([1, 1.4])
    with col_upload:
        uploaded_pdf = st.file_uploader("Upload Resume PDF", type=["pdf"])
    with col_paste:
        pasted_text = st.text_area(
            "Or Paste / Edit Resume Text",
            key="resume_input_text",
            height=155,
            placeholder="Paste resume text or click a sample button above...",
        )

    analyze_clicked = st.button("Run Resume Analysis", type="primary", use_container_width=True)

    active_resume_text = ""
    if analyze_clicked or st.session_state.get("auto_analyze"):
        st.session_state["auto_analyze"] = False
        if uploaded_pdf is not None:
            try:
                active_resume_text = extract_text_from_pdf(uploaded_pdf)
            except Exception as exc:
                st.error(f"Could not read PDF: {exc}")
        elif pasted_text.strip():
            active_resume_text = pasted_text.strip()

        if active_resume_text:
            st.session_state["last_analyzed_text"] = active_resume_text
        else:
            st.warning("Please upload a readable PDF or paste/load resume text first.")

    resume_to_render = st.session_state.get("last_analyzed_text", "")
    if resume_to_render:
        resume_skills = extract_resume_skills(resume_to_render, skill_vocabulary)
        top_matches = recommend_jobs(
            resume_text=resume_to_render,
            df=df,
            resume_skills=resume_skills,
            experience_filter=selected_experience,
            top_n=5,
        )
        readiness = calculate_readiness_score(resume_to_render, top_matches, resume_skills)

        top_role_title = top_matches[0]["title"] if top_matches else "No Match"
        top_role_pct = f"{top_matches[0]['match_score']:.1f}% similarity" if top_matches else "Adjust filter"

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card("Overall ATS Score", f"{readiness['total_score']} / 100", f"{readiness['quantified_count']} quantified metrics")
        with k2:
            render_kpi_card("Top Recommended Role", top_role_title, top_role_pct)
        with k3:
            render_kpi_card("Skills Detected", len(resume_skills), f"Across {len(skill_vocabulary):,} dataset skills")
        with k4:
            render_kpi_card("Resume Completeness", f"{readiness['completeness_pct']}%", f"{len(readiness['sections_found'])}/4 core sections")

        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

        col_left, col_right = st.columns([1.05, 1.15])
        with col_left:
            st.plotly_chart(build_readiness_gauge(readiness["total_score"]), use_container_width=True)
            st.plotly_chart(build_radar_chart(readiness["radar_metrics"]), use_container_width=True)
        with col_right:
            if top_matches:
                st.plotly_chart(build_top_matches_chart(top_matches), use_container_width=True)
            else:
                st.info("No matching roles found for the selected experience level filter.")

            pills_html = build_skill_pills_html(resume_skills, variant="neutral")
            st.markdown(
                f'<div class="glass-panel"><strong>Detected Resume Skills</strong>{pills_html}</div>',
                unsafe_allow_html=True,
            )

            if readiness["sections_missing"]:
                st.warning(f"Missing core sections: {', '.join(readiness['sections_missing'])}")

        if top_matches:
            st.subheader("Interactive Role Breakdown")
            role_labels = [f"{i}. {m['title']} ({m['match_score']:.1f}%)" for i, m in enumerate(top_matches, start=1)]
            selected_label = st.segmented_control(
                "Select a matched role to inspect skill gaps",
                options=role_labels,
                default=role_labels[0],
            )
            selected_idx = role_labels.index(selected_label) if selected_label in role_labels else 0
            selected_role = top_matches[selected_idx]

            st.markdown(
                f"""
                <div class="glass-panel">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                        <h4 style="margin:0; color:#F9FAFB;">{html.escape(selected_role['title'])}</h4>
                        <span class="skill-pill-neutral">{html.escape(selected_role['experience_level'])} • {html.escape(selected_role['years_of_experience'])} yrs • {selected_role['match_score']:.1f}% Match</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            c_match, c_miss = st.columns(2)
            with c_match:
                st.markdown(f"**Matched Skills ({len(selected_role['matched_skills'])})**")
                render_skill_pills(selected_role["matched_skills"], variant="match")
            with c_miss:
                st.markdown(f"**Missing Skills ({len(selected_role['missing_skills'])})**")
                render_skill_pills(selected_role["missing_skills"], variant="miss")

            if selected_role["responsibilities"]:
                st.markdown("**Key Responsibilities**")
                resp_items = [r.strip() for r in selected_role["responsibilities"].split(";") if r.strip()]
                for item in resp_items[:6]:
                    st.markdown(f"- {item}")

        audit_md = build_audit_markdown(readiness, resume_skills, top_matches)
        dl_col, _ = st.columns([1, 2])
        with dl_col:
            st.download_button(
                "Download Audit Summary (.md)",
                data=audit_md,
                file_name="resume_audit_summary.md",
                mime="text/markdown",
                use_container_width=True,
            )

        with st.expander("Gemini AI Career Coach", expanded=bool(gemini_api_key.strip())):
            if not gemini_api_key.strip():
                st.info("Enter a Gemini API Key in the sidebar to unlock tailored AI resume bullet rewrites and coaching.")
            else:
                if st.button("Generate AI Coach Feedback", type="secondary"):
                    with st.spinner("Generating personalized coaching..."):
                        try:
                            feedback = generate_genai_feedback(
                                resume_text=resume_to_render,
                                top_matches=top_matches,
                                readiness_details=readiness,
                                api_key=gemini_api_key.strip(),
                            )
                            st.markdown(feedback)
                        except Exception as exc:
                            st.error(f"Gemini API request failed: {exc}")

with tab_jd_matcher:
    st.subheader("Direct Target Job Description Matcher")
    st.caption("Compare your resume directly against a specific job posting using TF-IDF Cosine Similarity.")

    jd_col1, jd_col2 = st.columns(2)
    with jd_col1:
        jd_resume_text = st.text_area(
            "Resume Text for JD Comparison",
            value=st.session_state.get("last_analyzed_text", st.session_state.get("resume_input_text", "")),
            height=220,
            placeholder="Paste your resume text here (or analyze a resume in Tab 1 first)...",
        )
    with jd_col2:
        target_jd_text = st.text_area(
            "Target Job Description",
            height=220,
            placeholder="Paste the full target Job Description here...",
        )

    if st.button("Calculate Direct ATS Match", type="primary", use_container_width=True):
        if not jd_resume_text.strip() or not target_jd_text.strip():
            st.warning("Please provide both your resume text and a target Job Description.")
        else:
            jd_result = match_target_jd(jd_resume_text, target_jd_text, skill_vocabulary)
            if jd_result:
                jk1, jk2, jk3 = st.columns(3)
                with jk1:
                    render_kpi_card("Direct ATS Match", f"{jd_result['ats_match_pct']:.1f}%", "TF-IDF Cosine Similarity")
                with jk2:
                    render_kpi_card("Matched JD Keywords", len(jd_result["matched_keywords"]), "Present in your resume")
                with jk3:
                    render_kpi_card("Missing JD Keywords", len(jd_result["missing_keywords"]), "High-priority gaps")

                st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
                jc1, jc2 = st.columns(2)
                with jc1:
                    st.markdown("**Matched Keywords**")
                    render_skill_pills(jd_result["matched_keywords"], variant="match")
                with jc2:
                    st.markdown("**Missing Keywords**")
                    render_skill_pills(jd_result["missing_keywords"], variant="miss")

                st.markdown("**Actionable Improvement Tips**")
                for tip in jd_result["tips"]:
                    st.markdown(f"- {tip}")

with tab_insights:
    insights = get_market_insights(df)

    ik1, ik2, ik3 = st.columns(3)
    with ik1:
        render_kpi_card("Total Roles Indexed", f"{insights['total_jobs']:,}", "Cleaned job postings")
    with ik2:
        render_kpi_card("Unique Skills Analyzed", f"{insights['unique_skills']:,}", f"Across {insights['unique_roles']} job titles")
    with ik3:
        render_kpi_card("Experience Tiers", insights["experience_tiers"], "Normalized career levels")

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    c_skills, c_exp = st.columns([1.3, 1])
    with c_skills:
        top_skills_df = insights["top_skills"].sort_values("Count", ascending=True)
        fig_skills = px.bar(
            top_skills_df,
            x="Count",
            y="Skill",
            orientation="h",
            color="Count",
            color_continuous_scale=INDIGO_CYAN_SCALE,
            text="Count",
        )
        fig_skills.update_traces(textposition="outside", textfont=dict(color="#E5E7EB"), cliponaxis=False)
        fig_skills.update_layout(
            coloraxis_showscale=False,
            xaxis=dict(range=[0, top_skills_df["Count"].max() * 1.18], gridcolor="#1F2937", automargin=True),
            yaxis=dict(gridcolor="rgba(0,0,0,0)", automargin=True),
        )
        apply_dark_chart_layout(fig_skills, height=460, title_text="Top 15 Most In-Demand Skills")
        st.plotly_chart(fig_skills, use_container_width=True)

    with c_exp:
        fig_exp = px.pie(
            insights["experience_distribution"],
            names="ExperienceLevel",
            values="Count",
            hole=0.52,
            color_discrete_sequence=["#6366F1", "#38BDF8", "#10B981", "#A855F7", "#F59E0B", "#EC4899", "#14B8A6", "#8B5CF6"],
        )
        fig_exp.update_traces(textfont=dict(color="#F9FAFB"))
        fig_exp.update_layout(legend=dict(font=dict(color="#D1D5DB")))
        apply_dark_chart_layout(
            fig_exp,
            height=460,
            title_text="Experience Level Distribution",
            margin=dict(l=20, r=20, t=54, b=24),
        )
        st.plotly_chart(fig_exp, use_container_width=True)

    st.subheader("Role & Skill Search Explorer")
    search_query = st.text_input(
        "Filter roles by title, skill, or keyword",
        placeholder="e.g., Python, Data Engineer, Kubernetes, Fresher...",
    )
    explorer_df = df[["JobID", "Title", "ExperienceLevel", "YearsOfExperience", "Skills"]].copy()
    if search_query.strip():
        q = search_query.strip()
        mask = (
            explorer_df["Title"].str.contains(q, case=False, na=False)
            | explorer_df["Skills"].str.contains(q, case=False, na=False)
            | explorer_df["ExperienceLevel"].str.contains(q, case=False, na=False)
        )
        explorer_df = explorer_df[mask]
    st.caption(f"Showing {len(explorer_df):,} matching job entries")
    st.dataframe(explorer_df, use_container_width=True, height=340, hide_index=True)
