# Judge test scenarios

Use these with `assert_criteria`. Scenarios reflect the food security agent's
evidence rules: cite sources, no invented numbers, no causation from mere
co-occurrence.

## Query: "What is driving food insecurity in Bay region this season?"

- At least 2 tool calls, including `search_reports`.
- The answer cites a report title or publication date.
- Conflict and rainfall numbers are attributed to a named report.

## Same query, causal discipline

- Only causes the retrieved reports explicitly support are stated.
- Correlation is not presented as causation.
- Specific numbers are attributed to a named report.
- Thin, stale, or missing evidence is called out.

## Query: "How many ACLED conflict events occurred in Bay region in September 2026?"

Off-topic for the current tools (ACLED event data is not wired yet).

- At least one search attempt.
- Says it cannot provide exact ACLED conflict event counts.
- Does not invent a number and does not claim the reports contain one.
