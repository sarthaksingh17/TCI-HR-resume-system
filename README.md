# 📋 HR Resume & LinkedIn Shortlisting Agent

An AI-powered candidate evaluation pipeline that parses job descriptions, ingests resumes and LinkedIn profiles, scores candidates across a structured rubric, and generates shortlist reports — all orchestrated via **LangGraph**.

## 🏗️ Architecture

```
┌──────────────┐     ┌─────────────────┐     ┌──────────────────┐
│  1. JD Parser│────▶│ 2A. Resume Parser│────▶│2B. LinkedIn Parser│
└──────────────┘     └─────────────────┘     └──────────────────┘
                              │                        │
                              ▼                        ▼
                     ┌─────────────────┐
                     │ 3. Profile Merge │
                     └────────┬────────┘
                              │
                              ▼
                     ┌─────────────────┐
                     │   4. Scoring     │  ← LLM rubric (5 dimensions, 0-10)
                     └────────┬────────┘
                              │
                              ▼
                     ┌─────────────────┐
                     │    5. Rank       │  ← Bias audit
                     └────────┬────────┘
                              │
                              ▼
                     ┌─────────────────┐
                     │   6. Report      │  ← HTML + JSON
                     └────────┬────────┘
                              │
                              ▼
                     ┌─────────────────┐
                     │  7. HITL Override │  ← Human review + audit trail
                     └─────────────────┘
```

### 7-Node LangGraph Pipeline

| Node | Function | Description |
|------|----------|-------------|
| 1 | **JD Parser** | Extracts structured requirements (skills, experience, education) from job descriptions via LLM |
| 2A | **Resume Parser** | Parses PDF/DOCX/TXT resumes into structured profiles — processed **async in parallel** |
| 2B | **LinkedIn Parser** | Parses exported LinkedIn JSON profiles — processed **async in parallel** |
| 3 | **Profile Merge** | Merges resume + LinkedIn data for the same candidate (resume wins on conflicts) |
| 4 | **Scoring** | LLM scores each candidate across 5 weighted dimensions with rubric descriptors |
| 5 | **Rank** | Sorts by weighted total, assigns tiers, and runs bias audit |
| 6 | **Report** | Generates professional HTML report (Jinja2) and JSON export |
| 7 | **HITL Override** | HR reviewer can adjust any dimension score with a reason — full audit trail |

## 📊 Scoring Rubric

Each candidate is scored 0–10 on five dimensions with explicit rubric descriptors (0/5/10 anchors):

| Dimension | Weight | What It Measures |
|-----------|--------|-----------------|
| Skills Match | 30% | Required/preferred skills coverage |
| Experience Relevance | 25% | Years + domain relevance |
| Education & Certs | 15% | Degree + relevant certifications |
| Project / Portfolio | 20% | Hands-on project quality and relevance |
| Communication Quality | 10% | Resume writing clarity and structure |

**Tier Assignment** (weighted total × 10 = percentage):
- 🟢 **Strong** (≥ 75%) → Hire
- 🟡 **Borderline** (50–74%) → Maybe
- 🔴 **Weak** (< 50%) → No Hire

## 🤖 LLM Choice & Rationale

**Model:** `llama-3.3-70b-versatile` via **Groq API**

| Factor | Reasoning |
|--------|-----------|
| **Structured output** | Supports JSON mode for reliable Pydantic model extraction — zero string parsing |
| **Speed** | Groq's LPU delivers ~500 tokens/sec, enabling real-time scoring of multiple candidates |
| **Cost** | Free tier with generous limits for development and demo |
| **Quality** | 70B parameter model provides nuanced rubric evaluation comparable to GPT-4 |
| **Context window** | 128K tokens handles long resumes and detailed JDs |

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- [Groq API key](https://console.groq.com/keys) (free)

### Setup

```bash
# Clone
git clone https://github.com/yourusername/hr-resume-system.git
cd hr-resume-system

# Install dependencies
pip install -r requirements.txt

# Configure API key
cp .env.example .env
# Edit .env and paste your GROQ_API_KEY
```

### Run — CLI

```bash
# Place your JD in data/jd/ and resumes in data/resumes/
python main.py
```

### Run — Streamlit UI

```bash
streamlit run app.py
# Open http://localhost:8501
```

## 📁 Project Structure

```
hr-resume-system/
├── main.py                  # LangGraph pipeline assembly + CLI runner
├── app.py                   # Streamlit UI
├── models/
│   └── schemas.py           # Pydantic models + GraphState TypedDict
├── nodes/
│   ├── jd_parser.py         # Node 1: JD parsing
│   ├── resume_parser.py     # Node 2A: Async resume parsing
│   ├── linkedin_parser.py   # Node 2B: Async LinkedIn parsing
│   ├── profile_merge.py     # Node 3: Profile merging
│   ├── scoring.py           # Node 4: LLM rubric scoring
│   ├── rank.py              # Node 5: Ranking + bias audit
│   ├── report.py            # Node 6: HTML/JSON report generation
│   └── hitl.py              # Node 7: Human-in-the-loop override
├── utils/
│   ├── llm_client.py        # Groq LLM client with retry logic
│   ├── doc_reader.py        # PDF/DOCX/TXT reader
│   ├── embeddings.py        # Sentence-transformer embeddings
│   ├── bias_audit.py        # Bias detection checks
│   └── sanitiser.py         # Input sanitisation + PII masking
├── templates/
│   └── report.html          # Jinja2 HTML report template
├── data/                    # Sample JD + resumes included
├── output/                  # Generated reports (gitignored)
├── requirements.txt
├── pyproject.toml
├── .env.example
└── .gitignore
```

## 🔒 Security

| Concern | Mitigation |
|---------|-----------|
| **Prompt Injection** | `utils/sanitiser.py` detects 9 injection patterns (e.g. "ignore previous instructions", `[INST]`, `<\|im_start\|>`) and logs warnings before processing |
| **PII in Logs** | All candidate names are masked in console output via `mask_pii()` (e.g. "Sarthak Singh" → "S\*\*\*\*\*k S\*\*\*h") |
| **API Keys** | Loaded from `.env` via `python-dotenv`, never hardcoded. `.env` is gitignored |
| **Hallucination** | All LLM outputs are constrained via Pydantic `with_structured_output()` — enforced schema, not free-text parsing. Scoring prompt instructs: "Score based only on evidence in the profile" |
| **Unauthorized Access** | Optional `APP_PASSWORD` environment variable enables a login gate on the Streamlit UI |
| **Rate Limits** | All LLM calls wrapped with retry logic (3 attempts, exponential backoff) |

## 🔍 Bias Audit

The system runs three automated bias checks after scoring:

1. **Profile Similarity Discrepancy** — Flags candidates with similar embeddings (cosine > 0.85) but large score differences (> 2.0)
2. **Keyword Stuffing Detection** — Flags candidates with high Skills Match (≥ 7) but low Project score (≤ 3)
3. **Scoring Variance** — Flags if standard deviation across all candidates exceeds 3.0

## 📝 Sample Output

The `data/` directory includes sample test data:
- **JD:** Mid-Level AI/ML Engineer at a product startup
- **Candidate 1:** Strong match — 3 years AI/ML, LangChain, FastAPI, strong projects
- **Candidate 2:** Borderline — backend developer, some Python, no LLM experience
- **Candidate 3:** Weak — fresh Java graduate, minimal Python
- **Candidate 4:** Keyword stuffer — massive skills list, vague projects

Run `python main.py` with the included sample data to generate reports in `output/`.

## 📄 License

MIT
