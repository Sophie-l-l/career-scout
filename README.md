# career-scout

CLI tool that analyzes job postings against my skills profile using Gemini function calling.

I was manually doing this for every job application — read the JD, compare against my resume, figure out gaps, score the fit, write it all to a JSON log. Got tedious after 30+ applications, so I automated it.

## how it works

The agent uses a ReAct-style tool loop — Gemini decides which tools to call and in what order:

```
you                      agent                     tools
 |                         |                         |
 |  "analyze this JD"  -->|                         |
 |                         |-- fetch_jd(url) ------->|
 |                         |<-- page content --------|
 |                         |-- read_profile() ------>|
 |                         |<-- skills/projects -----|
 |                         |                         |
 |                         |   [reasoning: compare   |
 |                         |    requirements vs      |
 |                         |    candidate profile]   |
 |                         |                         |
 |                         |-- log_application() --->|
 |                         |<-- logged --------------|
 |  <-- verdict + score --|                         |
```

No LangChain, no framework — just raw function declarations and a tool execution loop. The LLM decides the workflow.

## usage

```bash
# set your api key (free from aistudio.google.com/apikey)
export GEMINI_API_KEY="your-key"

# point to your profile and log
export SCOUT_PROFILE="./profile.example.json"
export SCOUT_LOG="/path/to/applications-log.json"

# analyze a job posting
python scout.py "https://careers.example.com/jobs/12345"

# dry run (don't write to log)
python scout.py "https://careers.example.com/jobs/12345" --dry-run
```

## tools

| tool | what it does |
|------|-------------|
| `fetch_jd` | scrapes a job posting URL, strips HTML, returns text |
| `read_profile` | loads candidate skills/experience from a local JSON |
| `evaluate_fit` | structures the comparison between JD and profile |
| `log_application` | appends evaluation entry to applications-log.json |

## setup

```bash
pip install google-genai requests beautifulsoup4
```

Copy `profile.example.json` to your own profile and edit it.

## why no langchain

Wanted to understand the function calling loop myself instead of hiding it behind an abstraction. The whole agent is ~300 lines — tool declarations, execution loop, and 4 tool implementations. That's it.
