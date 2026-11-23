# Week 3 homework answers — food-security-agent

Repo: food-security-agent  
Notebook: `notebooks/03-agents.ipynb`  
Framework: **PydanticAI**  
LLM provider: **OpenAI** (`gpt-4o-mini`)

---

## Question 1: Plan Your Tools

Concrete user questions this agent should handle:

1. "What is driving food insecurity in Bay this season?"
2. "Which IPC report covers July–December 2026 and what does it say about Risk of Famine?"
3. "Summarize nutrition findings for Bay districts from the Post Gu 2026 summary."
4. "Have conflict or rainfall been cited as drivers in southern Somalia recently?" *(reports only for now)*
5. "What WFP country briefs do we have, and what does the February 2026 brief say about assistance?"

### Tools (smallest useful set)

| Tool | Essential? | Description | Inputs → Returns |
|---|---|---|---|
| `list_reports` | **Essential** | Lists available IPC/FSNAU/WFP reports so the agent can discover exact filenames. | none → list of `{filename, source_org, title, publication_date}` |
| `search_reports` | **Essential** | Searches report chunks for passages relevant to a question (week-1 search, evolved into a tool). | `query: str`, optional `num_results` → ranked chunks with metadata + content |
| `get_report` | **Essential** | Fetches full text of one report by exact filename when snippets are not enough. | `filename: str` → report text (truncated for context) |

### Nice to have (not in v1 tools — planned later)

| Tool | Why later |
|---|---|
| `get_conflict_events` | README goal: ACLED/conflict signals for a region/period. Needs external data wiring. |
| `get_rainfall_anomalies` | README goal: rainfall/climate anomalies. Needs external data wiring. |

### Overlap / redundancy notes

- Do **not** merge search + fetch into one mega-tool; search finds candidates, get_report deep-dives.
- `list_reports` is not redundant with search: discovery vs retrieval.
- Avoid a vague `analyze_region` tool that hides multiple actions.

---

## Question 2: Build Your Agent

Implemented in:

- `src/food_security_agent/tools.py` — `ReportTools` (`list_reports`, `search_reports`, `get_report`)
- `src/food_security_agent/agent.py` — instructions, `create_agent`, `NamedCallback`
- `notebooks/03-agents.ipynb` — end-to-end setup, tool inspection, runs, and traces

Submission link: this repository / `notebooks/03-agents.ipynb`

---

## Question 3: Test Your Agent

Fill these from your live notebook run (cells print tool calls + answers). Template:

### Run A — main tool (`search_reports`)

- **Question:** What is driving food insecurity in Bay region this season?
- **Tools called:** *(paste from notebook output)*
- **Final answer:** *(paste)*

### Run B — different tool (`list_reports` / `get_report`)

- **Question:** Which reports do we have from WFP, and what does the February 2026 country brief say about the situation?
- **Tools called:** *(paste)*
- **Final answer:** *(paste)*

### Run C — edge case / struggle

- **Question:** How many ACLED conflict events occurred in Bay in September 2026?
- **Expected behavior:** Agent should search reports, then admit it cannot provide exact ACLED counts (conflict tool not wired yet) / only report what sources state.
- **Tools called:** *(paste)*
- **Final answer:** *(paste)*

### Most interesting run for submission

Paste the full interaction (question + tool calls with args + final answer) from the notebook once you have a good run.
