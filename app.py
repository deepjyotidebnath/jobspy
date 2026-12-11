
import io
import os
import json
import logging
from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from duckduckgo_search import DDGS
from groq import Groq
from jobspy import scrape_jobs
import dateparser


# ============================================================
# CONFIGURATION
# ============================================================

load_dotenv()

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

HOURS_OLD = 24

ROLES = [
    "AI Engineer",
    "Generative AI Engineer",
    "LLM Engineer",
    "Machine Learning Engineer",
    "AI/ML Engineer",
    "Agentic AI Engineer",
    "RAG Engineer",
    "NLP Engineer",
    "Computer Vision Engineer",
    "MLOps Engineer",
    "AI/ML Intern",
    "Machine Learning Intern",
    "Junior AI Engineer",
    "Associate AI Engineer",
    "AI Trainee",
    "Graduate Engineer Trainee AI",
    "Python Developer AI/ML",
    "Full Stack AI Developer",
    "AI Application Developer",
    "Data Scientist Entry Level",
    "AI Solutions Engineer",
    "Forward Deployed Engineer",
]

DEFAULT_PROFILE = """
2027 passout B.Tech CSE student.

Skills:
Python, Machine Learning, Deep Learning, PyTorch,
TensorFlow, LangChain, LangGraph, RAG,
LLM fine-tuning, LoRA, PEFT, FastAPI,
Docker, SQL, FAISS, MLOps, Agentic AI.

Looking for:
Paid internships and entry-level full-time jobs.

Preferred roles:
AI Engineer, ML Engineer, GenAI Engineer,
LLM Engineer, RAG Engineer, Python AI Developer,
Agentic AI Engineer, MLOps Engineer.

Experience:
Fresh graduate / 2027 batch.
"""

SITE_FILTERS = {
    "Wellfound": "wellfound.com/jobs",
    "Tiruvin": "tiruvin.com",
    "Orbnet": "orbnet.in",
    "Unstop": "unstop.com",
    "Shine": "shine.com",
    "FreeHire": "freehire.me",
}


# ============================================================
# DATE HELPERS
# ============================================================

def parse_datetime(value):
    """
    Parse a posting date into a timezone-aware datetime.

    Returns None if the date cannot be interpreted.
    """

    if value is None:
        return None

    if isinstance(value, datetime):
        dt = value

    else:
        value = str(value).strip()

        if not value:
            return None

        dt = dateparser.parse(
            value,
            settings={
                "TIMEZONE": "UTC",
                "RETURN_AS_TIMEZONE_AWARE": True,
                "PREFER_DATES_FROM": "past",
            },
        )

    if dt is None:
        return None

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)

    return dt.astimezone(timezone.utc)


def is_within_last_24_hours(value):
    """
    Returns:
        True  = date is confirmed within 24 hours
        False = date is older than 24 hours
        None  = date cannot be reliably confirmed
    """

    dt = parse_datetime(value)

    if dt is None:
        return None

    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(hours=HOURS_OLD)

    return cutoff <= dt <= now


def clean(value):
    if value is None:
        return ""

    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    return str(value).strip()


def normalize_url(url):
    url = clean(url)

    if not url:
        return ""

    return url.split("?")[0].rstrip("/").lower()


# ============================================================
# JOB NORMALIZATION
# ============================================================

def deduplicate_jobs(jobs):
    seen = set()
    unique = []

    for job in jobs:

        link = normalize_url(job.get("apply_link"))

        if not link or link in seen:
            continue

        seen.add(link)
        unique.append(job)

    return unique


# ============================================================
# JOBSPY: LINKEDIN, INDEED, NAUKRI
# ============================================================

def scrape_boards(role, location, per_site):

    try:

        df = scrape_jobs(
            site_name=[
                "linkedin",
                "indeed",
                "naukri",
            ],
            search_term=role,
            location=location,
            results_wanted=per_site,

            # JobSpy posting-age filter
            hours_old=HOURS_OLD,

            country_indeed="India",
        )

        if df is None or df.empty:
            return []

        jobs = []

        for _, row in df.iterrows():

            posted = clean(row.get("date_posted"))

            jobs.append({
                "title": clean(row.get("title")),
                "company": clean(row.get("company")),
                "location": clean(row.get("location")),
                "source": clean(row.get("site")).title(),
                "posted": posted,

                # JobSpy already applied hours_old=24.
                # Some boards return date-only information.
                "date_status": "JobSpy 24h filter applied",

                "apply_link": clean(row.get("job_url")),
                "description": clean(
                    row.get("description")
                )[:2500],

                "searched_role": role,
            })

        return jobs

    except Exception:

        logger.exception(
            "JobSpy failed for role: %s",
            role,
        )

        return []


# ============================================================
# DUCKDUCKGO: ADDITIONAL JOB WEBSITES
# ============================================================

def scrape_search_sites(
    role,
    sites,
    max_results=8,
    include_unverified=False,
):

    jobs = []

    for site in sites:

        domain = SITE_FILTERS[site]

        try:

            with DDGS() as ddgs:

                results = ddgs.text(
                    f"site:{domain} {role} India fresher internship",
                    max_results=max_results,

                    # Search pages indexed in the past day.
                    # This does NOT guarantee the job itself
                    # was posted in the past 24 hours.
                    timelimit="d",
                )

                for result in results or []:

                    raw_date = (
                        result.get("date")
                        or result.get("published")
                        or result.get("published_date")
                        or ""
                    )

                    recent = is_within_last_24_hours(
                        raw_date
                    )

                    if recent is True:

                        date_status = "Verified within 24h"

                    elif recent is False:

                        # Definitely older than 24 hours.
                        continue

                    else:

                        # Search-engine indexing date is not
                        # necessarily the actual job posting date.
                        if not include_unverified:
                            continue

                        date_status = "Posting date unverified"

                    jobs.append({

                        "title": clean(
                            result.get("title")
                        ),

                        "company": "",

                        "location": "India",

                        "source": site,

                        "posted": clean(raw_date),

                        "date_status": date_status,

                        "apply_link": clean(
                            result.get("href")
                        ),

                        "description": clean(
                            result.get("body")
                        )[:2500],

                        "searched_role": role,
                    })

        except Exception:

            logger.exception(
                "DuckDuckGo failed for site: %s",
                site,
            )

    return jobs


# ============================================================
# BASIC ELIGIBILITY FILTER
# ============================================================

def basic_eligibility(job):

    text = (
        job.get("title", "")
        + " "
        + job.get("description", "")
    ).lower()

    negative = [
        "minimum 3 years",
        "3+ years experience",
        "5+ years experience",
        "minimum 5 years",
        "senior engineer",
        "lead engineer",
        "principal engineer",
    ]

    if any(word in text for word in negative):
        return False

    return True


# ============================================================
# GROQ AI SCORING
# ============================================================

def score_batch(client, profile, batch):

    jobs_text = ""

    for i, job in enumerate(batch):

        jobs_text += (
            f"\n[{i}] "
            f"Title: {job['title']}\n"
            f"Company: {job['company']}\n"
            f"Location: {job['location']}\n"
            f"Description: {job['description'][:700]}\n"
        )

    prompt = f"""
You are an AI recruitment matching assistant.

Candidate profile:
{profile}

Evaluate each job.

Scoring rules:

90-100: Excellent match.
75-89: Strong match.
60-74: Moderate match.
40-59: Weak match.
0-39: Poor match.

Candidate graduation year: 2027.

Prioritize:
- Freshers
- Internships
- Graduate trainees
- 0-1 years experience
- Junior AI/ML roles

Penalize:
- 3+ years experience
- Senior positions
- Non-AI/ML jobs
- Unrelated skills

For every job return:

id: integer
score: integer between 0 and 100
batch_ok: boolean
employment_type: Internship, Full-time, Contract or Unknown
reason: maximum 15 words

Do not assume every job accepts 2027 graduates.

If eligibility is unclear, use batch_ok=true only if
there is no explicit conflicting requirement.

If the job explicitly excludes freshers, use false.

Return valid JSON only:

{{
  "results": [
    {{
      "id": 0,
      "score": 85,
      "batch_ok": true,
      "employment_type": "Internship",
      "reason": "Strong match for entry-level GenAI skills."
    }}
  ]
}}

Jobs:
{jobs_text}
"""

    try:

        response = client.chat.completions.create(

            model=MODEL,

            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],

            temperature=0,

            response_format={
                "type": "json_object"
            },
        )

        data = json.loads(
            response.choices[0].message.content
        )

        output = {}

        for item in data.get("results", []):

            try:

                job_id = int(item["id"])

                score = max(
                    0,
                    min(100, int(item["score"])),
                )

                batch_ok = item.get(
                    "batch_ok",
                    False,
                )

                if not isinstance(batch_ok, bool):
                    batch_ok = False

                output[job_id] = {

                    "score": score,

                    "batch_ok": batch_ok,

                    "employment_type": str(
                        item.get(
                            "employment_type",
                            "Unknown",
                        )
                    ),

                    "reason": str(
                        item.get("reason", "")
                    ),
                }

            except (
                KeyError,
                ValueError,
                TypeError,
            ):

                continue

        return output

    except Exception:

        logger.exception("Groq scoring failed")

        return {}


def score_all(client, profile, jobs, progress):

    output = []

    batch_size = 10

    total = len(jobs)

    for start in range(0, total, batch_size):

        batch = jobs[
            start:start + batch_size
        ]

        results = score_batch(
            client,
            profile,
            batch,
        )

        for index, job in enumerate(batch):

            result = results.get(index)

            if result is None:

                job["match_score"] = 0
                job["batch_2027_ok"] = False
                job["employment_type"] = "Unknown"
                job["reason"] = "AI scoring unavailable"

            else:

                job["match_score"] = result["score"]

                job["batch_2027_ok"] = result["batch_ok"]

                job["employment_type"] = (
                    result["employment_type"]
                )

                job["reason"] = result["reason"]

            output.append(job)

        progress.progress(
            min(
                (start + len(batch)) / total,
                1.0,
            )
        )

    return output


# ============================================================
# STREAMLIT UI
# ============================================================

st.set_page_config(
    page_title="AI/ML Job Finder",
    page_icon="💼",
    layout="wide",
)

st.title("💼 AI/ML Job Finder")

st.caption(
    "Find recent AI/ML jobs, score them with AI "
    "and discover opportunities for the 2027 batch."
)

st.info(
    "Search window: Last 24 hours. "
    "Some job boards provide only approximate posting dates."
)

if "df" not in st.session_state:
    st.session_state["df"] = None


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("Search Settings")

    api_key = os.getenv(
        "GROQ_API_KEY",
        "",
    )

    if api_key:

        st.success("Groq API key loaded")

    else:

        api_key = st.text_input(
            "Groq API key",
            type="password",
        )

    st.caption(f"Groq model: {MODEL}")

    location = st.text_input(
        "Location",
        value="India",
    )

    per_site = st.slider(
        "Results per site per role",
        5,
        30,
        10,
    )

    selected = st.multiselect(
        "Select job roles",
        ROLES,
        default=ROLES[:10],
    )

    extra_sites = st.multiselect(
        "Additional job websites",
        list(SITE_FILTERS.keys()),
        default=list(SITE_FILTERS.keys()),
    )

    include_unverified = st.checkbox(
        "Include jobs with unverified posting dates",
        value=False,
        help=(
            "These are pages found through a past-day "
            "search, but their actual job posting date "
            "could not be confirmed."
        ),
    )

    min_score = st.slider(
        "Minimum match score",
        0,
        100,
        40,
    )

    only_batch = st.checkbox(
        "Only 2027-friendly jobs",
        value=True,
    )

    only_eligible_basic = st.checkbox(
        "Exclude obvious senior roles",
        value=True,
    )

    profile = st.text_area(
        "Candidate profile",
        DEFAULT_PROFILE,
        height=220,
    )


# ============================================================
# SEARCH EXECUTION
# ============================================================

if st.button(
    "🔍 Search Jobs Posted in Last 24 Hours",
    type="primary",
    use_container_width=True,
):

    if not api_key:

        st.error(
            "Please enter your Groq API key."
        )

        st.stop()

    if not selected:

        st.error(
            "Select at least one job role."
        )

        st.stop()

    client = Groq(api_key=api_key)

    jobs = []

    total_tasks = len(selected) * (
        1 + (1 if extra_sites else 0)
    )

    completed = 0

    progress = st.progress(0.0)

    status = st.empty()

    status.info(
        "Searching job websites for recent listings..."
    )

    with ThreadPoolExecutor(
        max_workers=4
    ) as executor:

        futures = []

        for role in selected:

            futures.append(
                executor.submit(
                    scrape_boards,
                    role,
                    location,
                    per_site,
                )
            )

            if extra_sites:

                futures.append(
                    executor.submit(
                        scrape_search_sites,
                        role,
                        extra_sites,
                        8,
                        include_unverified,
                    )
                )

        for future in as_completed(futures):

            try:

                jobs.extend(
                    future.result()
                )

            except Exception:

                logger.exception(
                    "Search task failed"
                )

            completed += 1

            progress.progress(
                completed / total_tasks
            )

    # Remove duplicates
    jobs = deduplicate_jobs(jobs)

    # Remove obvious senior roles
    if only_eligible_basic:

        jobs = [
            job for job in jobs
            if basic_eligibility(job)
        ]

    if not jobs:

        st.warning(
            "No qualifying jobs found. "
            "Try more roles or enable unverified dates."
        )

        st.session_state["df"] = None

        st.stop()

    st.success(
        f"{len(jobs)} unique jobs found."
    )

    status.info(
        "Scoring jobs with Groq AI..."
    )

    scoring_progress = st.progress(0.0)

    scored = score_all(
        client,
        profile,
        jobs,
        scoring_progress,
    )

    df = pd.DataFrame(scored)

    # Match score filter
    df = df[
        df["match_score"] >= min_score
    ]

    # 2027 batch filter
    if only_batch:

        df = df[
            df["batch_2027_ok"] == True
        ]

    df = df.sort_values(
        "match_score",
        ascending=False,
    ).reset_index(drop=True)

    columns = [
        "match_score",
        "title",
        "company",
        "location",
        "source",
        "posted",
        "date_status",
        "employment_type",
        "searched_role",
        "batch_2027_ok",
        "reason",
        "apply_link",
    ]

    st.session_state["df"] = df[columns]

    status.success(
        "Job search completed!"
    )


# ============================================================
# RESULTS
# ============================================================

df = st.session_state.get("df")

if df is not None:

    st.divider()

    st.header("📊 Job Search Results")

    if df.empty:

        st.warning(
            "No jobs match your filters. "
            "Try lowering the minimum score."
        )

        st.stop()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Matching Jobs",
        len(df),
    )

    c2.metric(
        "Excellent Matches",
        int(
            (df["match_score"] >= 80).sum()
        ),
    )

    c3.metric(
        "Internships",
        int(
            (
                df["employment_type"]
                == "Internship"
            ).sum()
        ),
    )

    c4.metric(
        "Unverified Dates",
        int(
            (
                df["date_status"]
                == "Posting date unverified"
            ).sum()
        ),
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:

        sources = sorted(
            df["source"].unique().tolist()
        )

        chosen_sources = st.multiselect(
            "Filter by website",
            sources,
            default=sources,
        )

    with col2:

        employment_types = sorted(
            df["employment_type"].unique().tolist()
        )

        chosen_types = st.multiselect(
            "Employment type",
            employment_types,
            default=employment_types,
        )

    with col3:

        score_filter = st.slider(
            "Minimum displayed score",
            0,
            100,
            min_score,
        )

    view = df[
        df["source"].isin(chosen_sources)
        & df["employment_type"].isin(chosen_types)
        & (df["match_score"] >= score_filter)
    ]

    st.subheader(
        f"Showing {len(view)} jobs"
    )

    st.dataframe(

        view,

        use_container_width=True,

        hide_index=True,

        column_config={

            "apply_link": st.column_config.LinkColumn(
                "Apply",
                display_text="Open Job",
            ),

            "match_score": st.column_config.ProgressColumn(
                "Match Score",
                min_value=0,
                max_value=100,
                format="%d%%",
            ),

            "batch_2027_ok": st.column_config.CheckboxColumn(
                "2027 Eligible",
            ),
        },
    )

    # ========================================================
    # CSV DOWNLOAD
    # ========================================================

    csv_data = view.to_csv(
        index=False
    ).encode("utf-8-sig")

    # ========================================================
    # EXCEL DOWNLOAD
    # ========================================================

    excel_buffer = io.BytesIO()

    with pd.ExcelWriter(
        excel_buffer,
        engine="openpyxl",
    ) as writer:

        view.to_excel(
            writer,
            index=False,
            sheet_name="AI ML Jobs",
        )

    c1, c2 = st.columns(2)

    with c1:

        st.download_button(
            "⬇ Download CSV",
            csv_data,
            "ai_ml_jobs_last_24_hours.csv",
            "text/csv",
            use_container_width=True,
        )

    with c2:

        st.download_button(
            "⬇ Download Excel",
            excel_buffer.getvalue(),
            "ai_ml_jobs_last_24_hours.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

else:

    st.info(
        "Configure your preferences in the sidebar "
        "and click Search Jobs."
    )
