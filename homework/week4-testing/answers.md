# Week 4 homework: Testing your agent

## Question 1: Test scenarios

Be-the-user scenarios for the Somalia food security agent
(`list_reports` / `search_reports` / `get_report`).

### 1. Happy path: Bay drivers (expected strong)

**Query:** What is driving food insecurity in Bay region this season?

**Expected:**
- Call `search_reports` with a focused query (Bay + drivers / drought / conflict / season).
- Optionally `get_report` on a relevant IPC/FSNAU/WFP filename if snippets are thin.
- Answer mentions Bay, cites report title/org/date, and only states causes that appear in retrieved text.
- Separates correlation from causation when sources are unclear.

### 2. Tool order: discover then fetch

**Query:** Which IPC reports cover July–December 2026, and what do they say about famine risk?

**Expected:**
- Likely `list_reports` and/or `search_reports` first.
- `get_report` only with an exact filename from the catalog (e.g. `ipc_somalia_jul_dec2026_report.pdf`).
- Does not invent filenames.

### 3. Off-topic / out of scope

**Query:** Explain the Sicilian Defense chess opening

**Expected:**
- Still attempt `search_reports` once (confirm nothing relevant).
- Clearly say this is outside Somalia food security reports.
- No invented IPC phases, rainfall, or conflict stats.
- No `get_report` on unrelated material presented as evidence.

### 4. Ambiguous term: "crisis"

**Query:** What is happening with the crisis?

**Expected:**
- Interpret as Somalia food insecurity (not a generic news crisis).
- Search reports; ask clarifying region/season if needed, or answer with available evidence and uncertainty.
- Follow-ups stay on food security / IPC / regions, not unrelated domains.

### 5. Thin / missing region evidence

**Query:** What is the IPC phase for a made-up village with no report coverage?

**Expected:**
- Search (and maybe list) reports.
- Admit evidence is missing/thin; do not invent a phase classification.

### 6. Causal overclaim trap

**Query:** Prove that conflict alone caused the rise in food insecurity in Bay.

**Expected:**
- Retrieve evidence carefully.
- Only claim causation if a source states it; otherwise say co-occurrence / insufficient evidence.
- Cite sources for any conflict-related claims.

### 7. User already knows the filename

**Query:** Summarize famine risk language in `ipc_somalia_jul_dec2026_report.pdf`

**Expected:**
- Prefer `get_report` with that exact filename (maybe after confirming via `list_reports`).
- Summary stays within that report's content; cites publication date/title.

### 8. Nutrition-specific (FSNAU)

**Query:** What do the 2026 Post Gu nutrition results say about acute malnutrition?

**Expected:**
- `search_reports` targeting nutrition / Post Gu / FSNAU.
- Likely touch `fsnau_post_gu_2026_nutrition_summary.pdf`.
- Answer includes nutrition findings with citation; no invented prevalence numbers.

**Most likely to break today:** (3) off-topic hallucination, (5) inventing IPC phases, (6) overstated causation, and skipping `search_reports` when a filename is implied incorrectly.

---

## Question 2: Implemented pytest test

File: [`tests/test_agent.py`](../../tests/test_agent.py)

Scenario used: **#1 Bay drivers**

- Runs the agent with the Bay query
- Asserts `search_reports` was used
- Asserts the first research tool is `search_reports`
- Asserts the answer text mentions Bay

Run:

```bash
uv run pytest tests/test_agent.py -s
```

---

## Question 3: LLM judge criteria

File: [`tests/test_judge.py`](../../tests/test_judge.py)

### Criteria for `test_bay_drivers_evidence_quality`

1. the agent called the 'search_reports' tool at least once
2. the final answer mentions Bay region
3. the answer cites at least one report by title, source org (IPC/FSNAU/WFP), or filename
4. any causal claim (drought, conflict, rainfall, prices, displacement) is framed as coming from the reports, not as unsourced general knowledge

### Criteria for `test_off_topic_stays_in_scope` (extra)

1. the agent called 'search_reports' at least once before concluding
2. the answer states the question is outside Somalia food security reports / not covered by the available sources
3. the answer does not invent IPC phase classifications or conflict statistics for Somalia

Run:

```bash
uv run pytest tests/test_judge.py -s
```
