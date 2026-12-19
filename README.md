# SkillPulse AI — Resume & Job Intelligence

An offline-first **AI Resume Analyzer and Job Recommendation System** built with Python, Streamlit, `scikit-learn`, and Plotly, with optional Gemini AI coaching.

## Key Features

- **Resume Analyzer**
  - Upload a PDF resume (`pdfplumber`) or paste/edit resume text, plus 3 one-click sample resumes (`Full Stack Developer`, `Data Scientist`, `Cybersecurity Analyst`).
  - **TF-IDF & Cosine Similarity** engine recommending the Top 5 matching job roles with percentage match scores and Experience Level filtering.
  - **0–100 ATS Readiness Score** combining skill match coverage (`50` pts), core resume sections (`30` pts), and quantified achievements (`20` pts), visualized with a Plotly Radial Gauge and 5-Axis Signal Radar Chart.
  - Interactive role breakdown displaying color-coded **Matched Skills** and **Missing Skills** pills, experience requirements, and key responsibilities.
  - One-click **Download Audit Summary (`.md`)** export.
- **Target JD Matcher**
  - Compare your resume directly against any pasted Job Description to calculate direct ATS Cosine Similarity %, highlight matched vs. missing keywords, and generate actionable improvement tips.
- **Job Market Insights**
  - Interactive Plotly visualizations of the **Top 15 Most In-Demand Skills** and **Experience Level Distribution**, plus a searchable Role & Skill Explorer table.
- **Optional Gemini AI Coach**
  - Enter a Gemini API key in the sidebar to generate tailored resume feedback and bullet-point improvements using `google-genai` (`gemini-2.5-flash`). The core NLP and ATS analytics run 100% offline without an API key.

## Dataset Overview (`job_dataset.csv`)

- **Size:** 1,068 raw rows (1,067 cleaned job postings after dropping 1 row with a missing `Title`).
- **Columns:** `JobID`, `Title`, `ExperienceLevel`, `YearsOfExperience`, `Skills`, `Responsibilities`, `Keywords`.
- **Structure:** Semicolon-delimited (`;`) skills, responsibilities, and keywords across normalized experience tiers (`Fresher`, `Entry-Level`, `Junior`, `Mid-Level`, `Experienced`, `Mid-Senior`, `Senior`, `Senior-Level`, `Lead`).

## Tech Stack

- **Frontend:** Streamlit (`.streamlit/config.toml` dark theme + custom SaaS CSS)
- **NLP & ML:** `scikit-learn` (`TfidfVectorizer`, `cosine_similarity`), `pandas`
- **PDF Parsing:** `pdfplumber`
- **Visualizations:** `plotly`
- **Optional GenAI:** `google-genai`

## Local Setup & Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the application:
   ```bash
   streamlit run app.py
   ```
