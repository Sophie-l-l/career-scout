#!/usr/bin/env python3
"""
career-scout: CLI agent that analyzes job postings against my skills profile.

Uses Gemini function calling to autonomously:
  1. Fetch and parse a job posting
  2. Load my skills/experience profile
  3. Evaluate fit (strengths, gaps, ATS score)
  4. Log the analysis to applications-log.json

No framework — raw function calling with a ReAct-style tool loop.

Usage:
    python scout.py <job_url>
    python scout.py <job_url> --dry-run    # don't write to log
"""

import sys
import os
import json
import re
import argparse
from pathlib import Path
from datetime import datetime

import requests
from bs4 import BeautifulSoup
from google import genai
from google.genai import types

# ── config ──────────────────────────────────────────────────────

MODEL = "gemini-2.0-flash"

# paths — adjust these to your setup
PROFILE_PATH = os.environ.get(
    "SCOUT_PROFILE",
    str(Path.home() / "Documents/reference/resume/skills_profile.json"),
)
LOG_PATH = os.environ.get(
    "SCOUT_LOG",
    str(Path.home() / "Documents/reference/career-next/data/applications-log.json"),
)

# ── tool implementations ────────────────────────────────────────

def fetch_jd(url: str) -> dict:
    """Scrape a job posting URL and extract the text content."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0"
        )
    }
    try:
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()
    except requests.RequestException as e:
        return {"error": str(e)}

    soup = BeautifulSoup(resp.text, "html.parser")

    # remove noise
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    text = soup.get_text(separator="\n", strip=True)
    # collapse whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)
    # truncate if massive
    if len(text) > 8000:
        text = text[:8000] + "\n...[truncated]"

    return {"url": url, "content": text}


def read_profile() -> dict:
    """Load the candidate's skills profile from disk."""
    path = Path(PROFILE_PATH)
    if not path.exists():
        return {"error": f"profile not found at {path}"}
    with open(path) as f:
        return json.load(f)


def evaluate_fit(
    jd_summary: str,
    requirements: list[str],
    candidate_skills: list[str],
    candidate_projects: list[str],
) -> dict:
    """
    Compare JD requirements against candidate profile.
    Returns strengths, gaps with severity, and an ATS score.
    (This is called by the LLM after it has gathered context.)
    """
    # the LLM fills in the actual analysis via function calling —
    # this tool just structures the output format
    return {
        "jd_summary": jd_summary,
        "requirements": requirements,
        "candidate_skills": candidate_skills,
        "candidate_projects": candidate_projects,
        "note": "Use this data to produce strengths, gaps, and ATS score.",
    }


def log_application(
    company: str,
    role: str,
    location: str,
    url: str,
    ats_score: int,
    verdict: str,
    strengths: list[str],
    gaps: list[dict],
    skills_demanded: list[str],
    jd_summary: str,
    requirements: list[str],
    preferred: list[str],
    primary_languages: list[str],
) -> dict:
    """Append a new entry to the applications log JSON file."""
    path = Path(LOG_PATH)

    if not path.exists():
        return {"error": f"log file not found at {path}"}

    with open(path) as f:
        data = json.load(f)

    # generate id
    slug = re.sub(r"[^a-z0-9]+", "-", company.lower()).strip("-")
    role_slug = re.sub(r"[^a-z0-9]+", "-", role.lower()).strip("-")
    app_id = f"{slug}-{role_slug}-2026"

    # check for duplicate
    for app in data["applications"]:
        if app["id"] == app_id:
            return {"status": "skipped", "reason": f"entry {app_id} already exists"}

    entry = {
        "id": app_id,
        "company": company,
        "role": role,
        "location": location,
        "url": url,
        "salary": None,
        "dateLogged": datetime.now().strftime("%Y-%m-%d"),
        "status": "evaluated",
        "resumeUsed": None,
        "atsScore": ats_score,
        "jd": {
            "summary": jd_summary,
            "minRequirements": requirements,
            "preferredQualifications": preferred,
            "primaryLanguages": primary_languages,
            "workModel": None,
            "benefits": None,
        },
        "evaluation": {
            "verdict": verdict,
            "strengths": strengths,
            "gaps": gaps,
        },
        "skillsDemanded": skills_demanded,
    }

    data["applications"].append(entry)
    data["lastUpdated"] = datetime.now().strftime("%Y-%m-%d")

    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    return {"status": "logged", "id": app_id, "ats_score": ats_score}


# ── tool registry ───────────────────────────────────────────────

TOOLS = {
    "fetch_jd": fetch_jd,
    "read_profile": read_profile,
    "evaluate_fit": evaluate_fit,
    "log_application": log_application,
}

# gemini function declarations
TOOL_DECLARATIONS = [
    types.FunctionDeclaration(
        name="fetch_jd",
        description="Fetch and parse a job posting from a URL. Returns the page text content.",
        parameters=types.Schema(
            type="OBJECT",
            properties={
                "url": types.Schema(type="STRING", description="The job posting URL"),
            },
            required=["url"],
        ),
    ),
    types.FunctionDeclaration(
        name="read_profile",
        description="Load the candidate's skills, experience, and project profile from a local JSON file.",
        parameters=types.Schema(
            type="OBJECT",
            properties={},
        ),
    ),
    types.FunctionDeclaration(
        name="evaluate_fit",
        description="Structure a fit evaluation. Pass in JD requirements and candidate data to get a comparison.",
        parameters=types.Schema(
            type="OBJECT",
            properties={
                "jd_summary": types.Schema(type="STRING", description="1-2 sentence JD summary"),
                "requirements": types.Schema(
                    type="ARRAY",
                    items=types.Schema(type="STRING"),
                    description="List of JD requirements",
                ),
                "candidate_skills": types.Schema(
                    type="ARRAY",
                    items=types.Schema(type="STRING"),
                    description="Matching candidate skills",
                ),
                "candidate_projects": types.Schema(
                    type="ARRAY",
                    items=types.Schema(type="STRING"),
                    description="Relevant candidate projects",
                ),
            },
            required=["jd_summary", "requirements", "candidate_skills", "candidate_projects"],
        ),
    ),
    types.FunctionDeclaration(
        name="log_application",
        description="Write a completed evaluation to the applications log JSON file.",
        parameters=types.Schema(
            type="OBJECT",
            properties={
                "company": types.Schema(type="STRING"),
                "role": types.Schema(type="STRING"),
                "location": types.Schema(type="STRING"),
                "url": types.Schema(type="STRING"),
                "ats_score": types.Schema(type="INTEGER", description="ATS fit score 0-100"),
                "verdict": types.Schema(type="STRING", description="1-2 sentence verdict"),
                "strengths": types.Schema(
                    type="ARRAY", items=types.Schema(type="STRING"),
                    description="List of candidate strengths for this role",
                ),
                "gaps": types.Schema(
                    type="ARRAY",
                    items=types.Schema(
                        type="OBJECT",
                        properties={
                            "skill": types.Schema(type="STRING"),
                            "severity": types.Schema(type="STRING", description="high/medium/low"),
                            "note": types.Schema(type="STRING"),
                        },
                    ),
                    description="Skill gaps with severity",
                ),
                "skills_demanded": types.Schema(
                    type="ARRAY", items=types.Schema(type="STRING"),
                    description="All skills mentioned in JD",
                ),
                "jd_summary": types.Schema(type="STRING"),
                "requirements": types.Schema(
                    type="ARRAY", items=types.Schema(type="STRING"),
                ),
                "preferred": types.Schema(
                    type="ARRAY", items=types.Schema(type="STRING"),
                ),
                "primary_languages": types.Schema(
                    type="ARRAY", items=types.Schema(type="STRING"),
                ),
            },
            required=[
                "company", "role", "location", "url", "ats_score",
                "verdict", "strengths", "gaps", "skills_demanded",
                "jd_summary", "requirements", "preferred", "primary_languages",
            ],
        ),
    ),
]

# ── agent loop ──────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a career analysis agent. Your job is to evaluate how well a candidate
fits a job posting. You have tools to fetch job descriptions, read the candidate's profile,
and log your analysis.

Workflow:
1. Call fetch_jd to get the job posting content
2. Call read_profile to load the candidate's skills and experience
3. Analyze the fit — identify strengths (what matches) and gaps (what's missing)
4. Call log_application with your complete evaluation

For gaps, be specific: name the exact skill, rate severity (high = blocker,
medium = preferred but missing, low = minor), and explain what the JD asks for
vs what the candidate has.

ATS scoring guide:
- 85+: strong match, most requirements met
- 70-84: good match, minor gaps
- 55-69: moderate, some key gaps
- below 55: weak match

Be honest and precise. Don't inflate scores."""


def run_agent(url: str, dry_run: bool = False):
    """Run the ReAct-style agent loop."""

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("error: set GEMINI_API_KEY environment variable")
        print("  get one free at https://aistudio.google.com/apikey")
        sys.exit(1)

    client = genai.Client(api_key=api_key)

    tools = types.Tool(function_declarations=TOOL_DECLARATIONS)

    # start conversation
    user_msg = f"Analyze this job posting and evaluate my fit: {url}"
    if dry_run:
        user_msg += "\nDo NOT call log_application — just print the analysis."

    print(f"\n🔍 analyzing {url}\n")

    contents = [types.Content(role="user", parts=[types.Part(text=user_msg)])]

    max_turns = 10
    for turn in range(max_turns):
        # retry with backoff on rate limits
        import time
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model=MODEL,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        tools=[tools],
                        temperature=0.2,
                    ),
                )
                break
            except Exception as e:
                if "429" in str(e) and attempt < 2:
                    wait = (attempt + 1) * 10
                    print(f"  ⏳ rate limited, retrying in {wait}s...")
                    time.sleep(wait)
                else:
                    raise

        # collect all parts from the response
        parts = response.candidates[0].content.parts

        # add assistant response to history
        contents.append(types.Content(role="model", parts=parts))

        # check for function calls
        fn_calls = [p for p in parts if p.function_call]

        if not fn_calls:
            # no more tool calls — agent is done, print final text
            for p in parts:
                if p.text:
                    print(p.text)
            break

        # execute each function call
        fn_response_parts = []
        for part in fn_calls:
            fc = part.function_call
            fn_name = fc.name
            fn_args = dict(fc.args) if fc.args else {}

            print(f"  → {fn_name}({', '.join(f'{k}={repr(v)[:60]}' for k, v in fn_args.items() if k == 'url') or '...'})")

            # intercept log_application in dry-run mode
            if dry_run and fn_name == "log_application":
                result = {"status": "dry_run", "note": "would have logged"}
                print(f"  ← [dry run] skipped writing to log")
            elif fn_name in TOOLS:
                result = TOOLS[fn_name](**fn_args)
            else:
                result = {"error": f"unknown tool: {fn_name}"}

            # truncate large results for the context window
            result_str = json.dumps(result, ensure_ascii=False)
            if len(result_str) > 6000:
                result_str = result_str[:6000] + '..."}'

            fn_response_parts.append(
                types.Part(
                    function_response=types.FunctionResponse(
                        name=fn_name,
                        response=json.loads(result_str),
                    )
                )
            )

            # print status for key tools
            if fn_name == "fetch_jd" and "error" not in result:
                print(f"  ← fetched {len(result.get('content', ''))} chars")
            elif fn_name == "read_profile" and "error" not in result:
                print(f"  ← loaded profile")
            elif fn_name == "log_application" and not dry_run:
                status = result.get("status", "unknown")
                if status == "logged":
                    print(f"  ← logged as {result.get('id')} (ATS: {result.get('ats_score')})")
                else:
                    print(f"  ← {status}: {result.get('reason', '')}")

        contents.append(types.Content(role="user", parts=fn_response_parts))

    else:
        print("warning: hit max turns without finishing")

    print()


# ── CLI ─────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Analyze a job posting against your skills profile",
    )
    parser.add_argument("url", help="Job posting URL")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Analyze without writing to the log file",
    )
    args = parser.parse_args()

    run_agent(args.url, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
