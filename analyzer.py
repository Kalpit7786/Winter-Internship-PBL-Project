import re
from collections import Counter
import pandas as pd
import pdfplumber
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from google import genai

EXPERIENCE_NORMALIZATION = {
    "Mid-level": "Mid-Level",
    "Mid-Senior Level": "Mid-Senior",
}

CORE_SECTIONS = {
    "Education": r"\b(?:education|academic|university|college|bachelor|master|b\.?tech|m\.?tech|b\.?sc|m\.?sc|degree)\b",
    "Projects": r"\b(?:projects?|portfolio|capstone)\b",
    "Experience": r"\b(?:experience|employment|internship|work\s+history|career)\b",
    "Skills": r"\b(?:skills?|technologies|tech\s+stack|competencies|tools)\b",
}

ACTION_VERBS = [
    "architected", "automated", "built", "created", "delivered", "deployed",
    "designed", "developed", "engineered", "implemented", "improved",
    "increased", "integrated", "launched", "led", "managed", "optimized",
    "reduced", "scaled", "streamlined",
]

QUANTIFIED_PATTERN = re.compile(
    r"(?:\b\d+(?:\.\d+)?%|\$\s*\d+(?:,\d{3})*(?:\.\d+)?[kKmMbB]?|\b\d+\+\s*(?:years?|yrs?|projects?|users?|clients?|customers?|members?|endpoints?|apis?|models?)|\b\d+(?:\.\d+)?x\b|\b(?:increased|reduced|improved|saved|grew|boosted|cut|accelerated|optimized)\b[^.\n]{0,35}\b\d+(?:\.\d+)?%?)",
    re.IGNORECASE,
)

SAMPLE_RESUMES = {
    "Full Stack Developer": (
        "JOHN DOE | Full Stack Software Developer\n"
        "Summary: Full Stack Developer with 3+ years of experience building scalable web applications and REST APIs.\n\n"
        "Skills: Python, JavaScript, TypeScript, React, Node.js, HTML, CSS, SQL, PostgreSQL, MongoDB, Docker, Git, AWS, CI/CD, Unit Testing\n\n"
        "Experience:\n"
        "- Software Engineer, CloudPulse Inc. (2023 - Present): Architected microservices with Node.js and React, reducing API latency by 38% for 50,000+ monthly users.\n"
        "- Built automated CI/CD pipelines using Docker and GitHub Actions, cutting deployment time by 60%.\n"
        "- Junior Developer, WebCraft Labs (2021 - 2023): Developed 12+ responsive UI components and integrated PostgreSQL queries.\n\n"
        "Projects:\n"
        "- SaaS Analytics Dashboard: Built a real-time analytics platform with React, FastAPI, and PostgreSQL.\n\n"
        "Education:\n"
        "- B.Tech in Computer Science & Engineering (2021)"
    ),
    "Data Scientist": (
        "PRIYA SHARMA | Data Scientist & ML Engineer\n"
        "Summary: Data Scientist specializing in predictive modeling, NLP, and end-to-end machine learning pipelines.\n\n"
        "Skills: Python, SQL, Pandas, NumPy, Scikit-learn, TensorFlow, PyTorch, NLP, Machine Learning, Deep Learning, Data Visualization, Statistics, Git, Docker, AWS\n\n"
        "Experience:\n"
        "- Data Scientist, FinSight Analytics (2022 - Present): Developed churn prediction models using Scikit-learn and XGBoost, improving retention by 18% and saving $240k annually.\n"
        "- Engineered ETL pipelines in Python and SQL processing 5M+ daily records with 99.5% reliability.\n"
        "- Data Analyst Intern, RetailIQ (2021 - 2022): Built interactive KPI dashboards and A/B testing frameworks.\n\n"
        "Projects:\n"
        "- Resume & Job Matching Engine: Implemented TF-IDF and Cosine Similarity NLP pipeline achieving 92% ranking precision.\n\n"
        "Education:\n"
        "- M.Sc. in Data Science (2022)"
    ),
    "Cybersecurity Analyst": (
        "ALEX MERCER | Cybersecurity Analyst\n"
        "Summary: Security Analyst experienced in vulnerability assessment, SIEM monitoring, network security, and incident response.\n\n"
        "Skills: Network Security, SIEM, Penetration Testing, Vulnerability Assessment, Python, Linux, Wireshark, Firewalls, IDS/IPS, OWASP, Risk Assessment, Incident Response, Cloud Security, Git\n\n"
        "Experience:\n"
        "- SOC Analyst, ShieldNet Security (2022 - Present): Monitored SIEM alerts and triaged 150+ weekly security incidents, reducing mean time to detect by 42%.\n"
        "- Conducted web application penetration testing aligned with OWASP Top 10, remediating 25+ critical vulnerabilities.\n"
        "- IT Security Intern, CyberCore (2021 - 2022): Automated log parsing scripts in Python and Linux.\n\n"
        "Projects:\n"
        "- Automated Port & Vulnerability Scanner: Built a Python-based network auditing tool with automated reporting.\n\n"
        "Education:\n"
        "- B.Sc. in Cybersecurity & Information Assurance (2021)"
    ),
}


def clean_skill_name(skill):
    cleaned = re.sub(r"\s+(?:basics|fundamentals)$", "", skill.strip(), flags=re.IGNORECASE)
    return cleaned.strip()


def parse_skills_column(text):
    if not isinstance(text, str) or not text.strip():
        return []
    seen = set()
    result = []
    for item in text.split(";"):
        cleaned = clean_skill_name(item)
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result


def load_and_clean_data(csv_path):
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["Title"]).copy()
    text_cols = ["Title", "ExperienceLevel", "YearsOfExperience", "Skills", "Responsibilities", "Keywords"]
    for col in text_cols:
        df[col] = df[col].fillna("").astype(str).str.strip()
    df = df[df["Title"] != ""].reset_index(drop=True)
    df["ExperienceLevel"] = df["ExperienceLevel"].replace(EXPERIENCE_NORMALIZATION)
    df["skills_list"] = df["Skills"].apply(parse_skills_column)
    df["combined_text"] = (
        df["Title"] + " " + df["Skills"] + " " + df["Responsibilities"] + " " + df["Keywords"]
    )
    return df


def extract_text_from_pdf(uploaded_file):
    pages_text = []
    with pdfplumber.open(uploaded_file) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                pages_text.append(text)
    return "\n".join(pages_text).strip()


def build_skill_vocabulary(df):
    vocab_map = {}
    for skills in df["skills_list"]:
        for skill in skills:
            key = skill.lower()
            if key not in vocab_map:
                vocab_map[key] = skill
    return sorted(vocab_map.values(), key=lambda s: (-len(s), s.lower()))


def extract_resume_skills(resume_text, vocabulary):
    if not resume_text or not resume_text.strip():
        return []
    matched = []
    for skill in vocabulary:
        pattern = rf"(?<![A-Za-z0-9_]){re.escape(skill)}(?![A-Za-z0-9_])"
        if re.search(pattern, resume_text, re.IGNORECASE):
            matched.append(skill)
    return sorted(matched, key=str.lower)


def recommend_jobs(resume_text, df, resume_skills, experience_filter="All", top_n=5):
    if not resume_text or not resume_text.strip() or df.empty:
        return []

    filtered_df = df if not experience_filter or experience_filter == "All" else df[df["ExperienceLevel"] == experience_filter]
    if filtered_df.empty:
        return []

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    job_matrix = vectorizer.fit_transform(filtered_df["combined_text"])
    resume_vector = vectorizer.transform([resume_text])
    similarities = cosine_similarity(resume_vector, job_matrix).flatten()

    scored_df = filtered_df.copy()
    scored_df["similarity"] = similarities
    scored_df = scored_df.sort_values("similarity", ascending=False)
    scored_df = scored_df.drop_duplicates(subset=["Title"], keep="first").head(top_n)

    resume_skills_lower = {s.lower() for s in resume_skills}
    recommendations = []
    for _, row in scored_df.iterrows():
        role_skills = row["skills_list"]
        matched_skills = [s for s in role_skills if s.lower() in resume_skills_lower]
        missing_skills = [s for s in role_skills if s.lower() not in resume_skills_lower]
        recommendations.append(
            {
                "job_id": row["JobID"],
                "title": row["Title"],
                "experience_level": row["ExperienceLevel"],
                "years_of_experience": row["YearsOfExperience"],
                "match_score": round(float(row["similarity"]) * 100, 1),
                "matched_skills": matched_skills,
                "missing_skills": missing_skills,
                "responsibilities": row["Responsibilities"],
            }
        )
    return recommendations


def calculate_readiness_score(resume_text, top_matches, resume_skills=None):
    if not resume_text or not resume_text.strip():
        return {
            "total_score": 0.0,
            "skill_score": 0.0,
            "section_score": 0.0,
            "quantified_score": 0.0,
            "completeness_pct": 0,
            "sections_found": [],
            "sections_missing": list(CORE_SECTIONS.keys()),
            "quantified_count": 0,
            "radar_metrics": {
                "Skill Depth": 0.0,
                "Quantified Impact": 0.0,
                "Action Verbs": 0.0,
                "Core Sections": 0.0,
                "Keyword Density": 0.0,
            },
        }

    if top_matches:
        ratios = []
        for match in top_matches:
            total_role_skills = len(match["matched_skills"]) + len(match["missing_skills"])
            if total_role_skills > 0:
                ratios.append(len(match["matched_skills"]) / total_role_skills)
        avg_ratio = sum(ratios) / len(ratios) if ratios else 0.0
    else:
        avg_ratio = 0.0
    skill_score = round(min(avg_ratio, 1.0) * 50, 1)

    sections_found = []
    sections_missing = []
    for section, pattern in CORE_SECTIONS.items():
        if re.search(pattern, resume_text, re.IGNORECASE):
            sections_found.append(section)
        else:
            sections_missing.append(section)
    section_score = round((len(sections_found) / len(CORE_SECTIONS)) * 30, 1)
    completeness_pct = int(round((len(sections_found) / len(CORE_SECTIONS)) * 100))

    quantified_matches = QUANTIFIED_PATTERN.findall(resume_text)
    quantified_count = len(quantified_matches)
    quantified_score = round(min(quantified_count / 4.0, 1.0) * 20, 1)

    total_score = round(min(skill_score + section_score + quantified_score, 100.0), 1)

    verb_hits = sum(
        1 for verb in ACTION_VERBS if re.search(rf"\b{verb}\b", resume_text, re.IGNORECASE)
    )
    action_verbs_pct = round(min(verb_hits / 6.0, 1.0) * 100, 1)
    skills_count = len(resume_skills) if resume_skills is not None else 0
    word_count = max(len(resume_text.split()), 1)
    keyword_density_pct = round(min((skills_count / max(word_count / 25.0, 1.0)) * 50.0, 100.0), 1)

    radar_metrics = {
        "Skill Depth": round((skill_score / 50.0) * 100, 1),
        "Quantified Impact": round((quantified_score / 20.0) * 100, 1),
        "Action Verbs": action_verbs_pct,
        "Core Sections": round((section_score / 30.0) * 100, 1),
        "Keyword Density": keyword_density_pct,
    }

    return {
        "total_score": total_score,
        "skill_score": skill_score,
        "section_score": section_score,
        "quantified_score": quantified_score,
        "completeness_pct": completeness_pct,
        "sections_found": sections_found,
        "sections_missing": sections_missing,
        "quantified_count": quantified_count,
        "radar_metrics": radar_metrics,
    }


def match_target_jd(resume_text, jd_text, vocabulary):
    if not resume_text or not resume_text.strip() or not jd_text or not jd_text.strip():
        return None

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform([jd_text, resume_text])
    similarity = float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])
    ats_match_pct = round(similarity * 100, 1)

    jd_skills = extract_resume_skills(jd_text, vocabulary)
    resume_skills = extract_resume_skills(resume_text, vocabulary)
    resume_skills_lower = {s.lower() for s in resume_skills}

    matched_keywords = [s for s in jd_skills if s.lower() in resume_skills_lower]
    missing_keywords = [s for s in jd_skills if s.lower() not in resume_skills_lower]

    if not jd_skills:
        feature_names = vectorizer.get_feature_names_out()
        jd_scores = matrix[0].toarray().flatten()
        top_indices = jd_scores.argsort()[::-1][:15]
        jd_terms = [feature_names[i] for i in top_indices if jd_scores[i] > 0]
        resume_lower = resume_text.lower()
        matched_keywords = [t for t in jd_terms if re.search(rf"\b{re.escape(t)}\b", resume_lower)]
        missing_keywords = [t for t in jd_terms if t not in matched_keywords]

    tips = []
    if missing_keywords:
        tips.append(f"Incorporate missing JD keywords naturally into your Skills or Experience bullets: {', '.join(missing_keywords[:8])}.")
    if ats_match_pct < 35:
        tips.append("Mirror the exact phrasing and domain terminology used in the Job Description's responsibilities section.")
    if not QUANTIFIED_PATTERN.findall(resume_text):
        tips.append("Add measurable impact (percentages, latency/cost reductions, user scale) to strengthen your bullet points.")
    if not tips:
        tips.append("Strong alignment! Tailor your top summary line to echo the target role title and highlight your top 3 matched skills.")

    return {
        "ats_match_pct": ats_match_pct,
        "matched_keywords": matched_keywords,
        "missing_keywords": missing_keywords,
        "tips": tips,
    }


def build_audit_markdown(readiness, resume_skills, top_matches):
    lines = [
        "# AI Resume Audit Summary",
        "",
        f"- **Overall ATS Readiness Score:** {readiness['total_score']} / 100",
        f"- **Skill Match:** {readiness['skill_score']} / 50",
        f"- **Core Sections:** {readiness['section_score']} / 30 ({readiness['completeness_pct']}%)",
        f"- **Quantified Impact:** {readiness['quantified_score']} / 20 ({readiness['quantified_count']} metrics detected)",
        f"- **Detected Skills ({len(resume_skills)}):** {', '.join(resume_skills) if resume_skills else 'None'}",
        "",
        "## Top Recommended Job Roles",
    ]
    for idx, match in enumerate(top_matches, start=1):
        lines.extend(
            [
                f"### {idx}. {match['title']} — {match['match_score']:.1f}% Match",
                f"- **Experience Level:** {match['experience_level']} ({match['years_of_experience']} yrs)",
                f"- **Matched Skills:** {', '.join(match['matched_skills']) if match['matched_skills'] else 'None'}",
                f"- **Missing Skills:** {', '.join(match['missing_skills']) if match['missing_skills'] else 'None'}",
                "",
            ]
        )
    return "\n".join(lines)


def generate_genai_feedback(resume_text, top_matches, readiness_details, api_key):
    client = genai.Client(api_key=api_key)
    top_roles_summary = "\n".join(
        f"- {m['title']} ({m['match_score']}% match) | Matched: {', '.join(m['matched_skills'][:8]) or 'None'} | Missing: {', '.join(m['missing_skills'][:8]) or 'None'}"
        for m in top_matches
    )
    prompt = (
        "You are an expert technical recruiter and career coach. Analyze the resume below against the top matched job roles "
        "and provide concise, actionable feedback in Markdown with three sections:\n"
        "1. Key Strengths\n"
        "2. Critical Skill & Content Gaps\n"
        "3. Concrete Resume Bullet Improvements\n\n"
        f"Readiness Score: {readiness_details['total_score']}/100 "
        f"(Skills: {readiness_details['skill_score']}/50, Sections: {readiness_details['section_score']}/30, "
        f"Quantified Impact: {readiness_details['quantified_score']}/20)\n\n"
        f"Top Matched Roles:\n{top_roles_summary}\n\n"
        f"Resume Text:\n{resume_text[:6000]}"
    )
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )
    return response.text


def get_market_insights(df):
    skill_counter = Counter()
    for skills in df["skills_list"]:
        skill_counter.update(skills)

    top_skills_df = pd.DataFrame(skill_counter.most_common(15), columns=["Skill", "Count"])
    exp_dist_df = df["ExperienceLevel"].value_counts().reset_index()
    exp_dist_df.columns = ["ExperienceLevel", "Count"]

    top_roles_df = df["Title"].value_counts().head(15).reset_index()
    top_roles_df.columns = ["Title", "Count"]

    return {
        "total_jobs": len(df),
        "unique_roles": df["Title"].nunique(),
        "unique_skills": len(skill_counter),
        "experience_tiers": df["ExperienceLevel"].nunique(),
        "top_skills": top_skills_df,
        "experience_distribution": exp_dist_df,
        "top_roles": top_roles_df,
    }
