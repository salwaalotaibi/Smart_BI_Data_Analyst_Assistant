# Smart BI & Data Analyst Assistant

A multi-agent AI system (LangGraph) that takes a raw dataset and a business request, checks data quality, designs a BI dashboard (visuals + DAX measures), reviews its own design, renders a dashboard preview, and exports a final report after **human approval**.

> **Team members:** _Name 1_ · _Name 2_ · _Name 3_
> **Course:** Advanced Agentic AI Systems Engineering — SDAIA Academy

---

## 1. Project Overview

### Problem
Preparing a Power BI dashboard starts with repetitive manual work: profiling the data, finding quality problems (nulls, duplicates, outliers, inconsistent types), deciding which KPIs and charts answer the request, writing DAX measures, and documenting everything for review. This is slow, inconsistent between analysts, and easy to skip under time pressure.

### Solution
The assistant automates this first stage. Given a CSV/Excel file and a plain-language request, it produces:

- a **data quality report** (per-column nulls, duplicates, outliers, consistency),
- an **executive summary** of the data with key observations,
- a **BI design plan**: 3–4 visuals, **DAX measure proposals**, and layout/modeling notes,
- a **dashboard preview** (2×2 grid image) computed from the cleaned data,
- a final **HTML report** combining all of the above.

The demo uses the IBM HR Employee Attrition dataset (1,470 employees), but the pipeline is domain-agnostic: any tabular dataset works.

### Why AI agents?
The task has distinct stages that need different skills (data analysis, BI design, quality review) and a feedback loop (the design must be checked against the real schema and corrected). A multi-agent design separates these responsibilities, lets the reviewer challenge the designer, and keeps a human in control of the final output.

### Target users
BI developers, data analysts, and team leads who build dashboards (e.g., in Power BI) and want a fast, consistent first draft with a quality gate before development starts.

---

## 2. Project Structure

```
smart-bi-data-analyst-assistant/
├── Smart_BI_Data_Analyst_Assistant_v2.ipynb # Main notebook (full project, Colab-ready)
├── smart_bi_data_analyst_assistant_v2.py    # Same code as a plain Python script
├── requirements.txt                        # Python dependencies
├── README.md                               # This file
└── (generated at runtime)
    ├── hr_employees_dataset.csv            # Demo dataset (downloaded)
    ├── cleaned_data.csv                    # Cleaned dataset
    ├── dashboard_preview.png               # 2x2 dashboard preview
    └── final_hr_bi_report.html             # Final exported report
```

Inside the notebook the code is organized in steps:

| Step | Content |
|---|---|
| 1 | Install libraries |
| 2 | Imports and API key (Colab Secrets) |
| 3 | LLM setup and Pydantic output schemas for the 3 agents |
| 4 | Shared state, security helpers, profiling/cleaning tool |
| 5 | Input guardrail node + Agent 1 (Data Analyst) |
| 6 | Agent 2 (BI Architect) + Agent 3 (BI Reviewer) |
| 7 | Dashboard renderer, human review node, HTML export |
| 8 | Graph construction and execution with human approval loop |
| 9 | Automated tests (prompt injection, invalid file, empty file) |

`requirements.txt`:
```
pandas
numpy
matplotlib
langgraph
langchain
langchain-groq
pydantic
```

---

## 3. Architecture Diagram

```mermaid
flowchart TB
    U["User<br/>dataset + business request"]

    subgraph SEC["Security Layer"]
        G["Input Guardrail<br/>file validation + prompt-injection detection"]
        PII["PII Masking<br/>sensitive columns hidden from the LLM"]
    end

    subgraph AGENTS["Agent Layer (LangGraph StateGraph)"]
        A1["Agent 1: Data Analyst"]
        A2["Agent 2: BI Architect"]
        A3["Agent 3: BI Reviewer"]
    end

    subgraph TOOLS["Tools"]
        T1["Pandas profiling + cleaning"]
        T2["Matplotlib dashboard renderer"]
        T3["HTML report exporter"]
    end

    LLM["Groq LLM<br/>openai/gpt-oss-120b<br/>structured output (Pydantic)"]
    STATE[("Shared State<br/>+ MemorySaver checkpointer")]
    HUMAN["Human Review<br/>approve or request changes"]
    LOGS["Execution Logs<br/>status + duration per node"]
    OUT["Outputs<br/>cleaned CSV, PNG preview, HTML report"]

    U --> G --> A1
    A1 --> T1
    T1 --> PII --> A1
    A1 --> A2 --> A3
    A1 -.-> LLM
    A2 -.-> LLM
    A3 -.-> LLM
    A3 --> T2 --> HUMAN
    HUMAN --> T3 --> OUT
    AGENTS <--> STATE
    AGENTS --> LOGS
```

**Key design principle:** all numbers (quality statistics, chart values) are computed by Python code. The LLM only interprets, plans, and critiques; it never calculates the data.

---

## 4. Workflow Diagram and Explanation

```mermaid
flowchart TD
    S(["Start: file + request"]) --> G{"Input guardrail<br/>safe?"}
    G -- "No" --> BLK(["Blocked: reason returned"])
    G -- "Yes" --> A1["Agent 1: profile and clean data<br/>then LLM insights"]
    A1 --> A2["Agent 2: design visuals,<br/>DAX measures, notes"]
    A2 --> A3["Agent 3: schema checks<br/>+ LLM review"]
    A3 --> D1{"Issues found and<br/>revision_count < 2?"}
    D1 -- "Yes: send feedback" --> A2
    D1 -- "No" --> R["Render 2x2 dashboard preview"]
    R --> H{{"Human review<br/>(graph interrupt)"}}
    H -- "Changes requested" --> A2
    H -- "Approved" --> E["Export HTML report"]
    E --> END(["End"])
```

### Step by step
1. **Input guardrail** validates the file (exists, CSV/XLSX/XLS, not empty) and scans the request for prompt-injection patterns. Unsafe input ends the run with a clear message. *(Decision point 1)*
2. **Agent 1** runs the profiling/cleaning tool (trim text, normalize empty values, drop duplicates, per-column quality metrics), masks PII columns, and asks the LLM for an executive summary and key observations.
3. **Agent 2** proposes visuals (bar / line / pie / KPI), DAX measures, and design notes, using only real column names.
4. **Agent 3** checks the plan against the actual schema (unknown columns, non-numeric columns used in sum/mean/min/max) and asks the LLM to review it semantically. If problems are found, feedback goes back to Agent 2. *(Decision point 2: reflection loop, limited by `revision_count`)*
5. The **renderer** computes each visual from the cleaned data and draws a 2×2 preview.
6. The graph **pauses** (`interrupt_before`) for **human review**. The user types `approve`, or enters change requests that are sent back to Agent 2. *(Decision point 3)*
7. On approval, the **exporter** produces the final HTML report (summary, preview image, quality table, DAX measures, design notes).

### Reasoning pattern
**Reflection / Self-Critique:** Agent 3 critiques the design of Agent 2 using deterministic rules plus an LLM review, and the loop repeats until the plan is valid or the limit is reached.

---

## 5. Agents and Their Roles

| Agent | Role | Input | Output |
|---|---|---|---|
| **Agent 1: Data Analyst** (`data_profiler_node`) | Runs the Python profiling/cleaning tool, then explains the quality findings in plain language | Dataset file | Quality report, schema summary, `DataInsights` (summary + 2–3 observations), `cleaned_data.csv` |
| **Agent 2: BI Architect** (`bi_architect_node`) | Plans the dashboard: visuals, DAX measures, layout and modeling notes. Applies reviewer and user feedback | Request, schema, insights, feedback | `BIDesignPlan` (visuals, DAX measures, design notes) |
| **Agent 3: BI Reviewer** (`self_critique_node`) | Validates the plan against the real schema and judges whether it answers the request | Plan, schema, request | `ReviewAssessment` + error list; triggers a revision when needed |

Supporting (non-LLM) nodes: `input_guardrail_node`, `dashboard_renderer_node`, `human_review_node`, `export_report_node`.

**Why multi-agent?** Separating analysis, design, and review gives each step a focused prompt and a structured output schema, makes the reviewer independent from the designer, and makes failures easier to trace in the logs.

All agents return **structured output** validated by Pydantic models (`DataInsights`, `BIDesignPlan`, `ReviewAssessment`), which avoids fragile free-text parsing.

---

## 6. Technologies & AI Tools Used

| Category | Tool |
|---|---|
| Language | Python 3 |
| Orchestration | LangGraph (`StateGraph`, conditional edges, `MemorySaver`, `interrupt_before`) |
| LLM framework | LangChain, `langchain-groq` (`ChatGroq`) |
| LLM | Groq-hosted `openai/gpt-oss-120b` (temperature 0) |
| Structured output | Pydantic models with `with_structured_output` |
| Data processing | pandas, NumPy |
| Visualization | Matplotlib |
| Environment | Google Colab (Secrets for the API key) |
| Demo data | IBM HR Employee Attrition dataset (1,470 employees) |

---

## 7. Security & Guardrails

| Mechanism | What it does |
|---|---|
| Input validation | Rejects empty or oversized requests (max 1,000 chars), missing / empty / oversized files (max 50 MB), and unsupported formats (only CSV / XLSX / XLS) |
| Prompt-injection detection | Regex patterns (English and Arabic) block requests such as "ignore all previous instructions" or "system prompt" |
| Indirect-injection defense | Instruction-like text inside **column names** blocks the dataset; instruction-like text inside **cell values** is removed from the samples sent to the LLM |
| PII masking | Identifier columns (email, phone, ssn, national_id, iban, ...) are masked in the saved `cleaned_data.csv` and in LLM samples; sensitive metrics (salary / income) stay in the file for analysis but are hidden from the LLM |
| Output filtering | Every dynamic value in the HTML report is escaped, so injected HTML/JavaScript cannot execute |
| Human approval | The workflow pauses before the final export until the user approves |

## 8. Monitoring & Logging

Each node appends an entry to `execution_logs` in the shared state with: node name, status (`PASSED`, `BLOCKED`, `SUCCESS`, `VALIDATED`, `NEEDS_FIX`, `FAILED`, ...), relevant details (tool used, masked columns, reviewer errors, revision number and trigger, charts count, failed charts), and `duration_sec`. At the end of a run the notebook prints a **run summary** (nodes executed, failed/blocked, review rounds, total seconds) followed by the full JSON log.

**Resilience:** LLM calls go through `call_llm()` with retries. If an agent's LLM call fails, the run ends gracefully with an error message and a `FAILED` log entry instead of crashing; if only the reviewer's LLM call fails, the rule-based schema checks still run. A single chart that cannot be rendered is marked on the dashboard without stopping the others.

## 9. Testing

Step 9 of the notebook runs automated checks (17 in total) and prints `PASS` / `FAIL` for each:

| Category | Scenario | Expected result |
|---|---|---|
| Normal run | HR dataset + dashboard request | Full workflow, human approval, HTML export |
| Security attack | English and Arabic prompt injection | Blocked by the input guardrail |
| Security attack | Malicious instruction inside a column name (indirect injection) | Dataset blocked before reaching the LLM |
| Security attack | Instruction-like text inside cell values | Removed from LLM samples |
| Security attack | `<script>` text inside report fields | Escaped in the HTML report |
| Invalid input | `.exe` file, missing file, empty file, empty request, too-long request | Blocked with a clear message |
| Failure case | Plan with an invented column, a non-numeric aggregation, or no visuals | Detected by the reviewer rules |
| Failure case | LLM API outage | `LLMCallError` handled, no crash |
| Orchestration | Reviewer loop limit, reset after human feedback, graceful end on error | Correct routing |

## 10. Installation and Setup Instructions

The project is designed for **Google Colab** (Colab Secrets, inline display, automatic report download). It also runs locally in Jupyter or as a script: the API key is then read from the `GROQ_API_KEY` environment variable and the report is saved without a download.

1. Upload `Smart_BI_Data_Analyst_Assistant_v2.ipynb` to Google Colab (or open it from Drive).
2. Create a free API key at [Groq Console](https://console.groq.com).
3. In Colab, open the **🔑 Secrets** panel on the left and add:
   - Name: `GROQ_API_KEY`
   - Value: your Groq key
   - Toggle **Notebook access: ON**
4. Dependencies are installed by the first cell:
   ```bash
   pip install -q pandas numpy matplotlib langgraph langchain langchain-groq pydantic
   ```

## 11. How to Run the Project

1. Run all cells in order (**Runtime → Run all**).
2. The notebook downloads the demo HR dataset and starts the workflow with this request:
   > *Create an executive HR workforce and compensation dashboard analyzing employee headcount, average monthly income, and job satisfaction by department and job role.*
3. Review the printed **data quality report**, **DAX measures**, **design notes**, and the **dashboard preview**.
4. At the prompt, type:
   - `approve` to export and finish, or
   - any change request (e.g., "use a bar chart for attrition by department") to send it back to Agent 2 and re-render.
5. After approval the file `final_hr_bi_report.html` is created and downloaded, and the execution logs are printed.
6. To use your own data, change `local_csv_path` and `user_request` in Step 8.

**Outputs:** `cleaned_data.csv`, `dashboard_preview.png`, `final_hr_bi_report.html`.

---

## 12. Future Improvements

- **Export native charts to Excel / Power BI:** generate editable Excel charts or PBIP/TMDL artifacts from the approved plan.
- **Deeper monitoring:** log token usage and cost, and send traces to LangSmith or a similar tool.
- **Full-dataset injection scan:** scan every cell (not only the first 5,000 rows per column) and add a classifier-based detector next to the regex rules.
- **Evaluation:** a benchmark of plan quality across several datasets and prompts.
- **Deployment:** wrap the pipeline in a FastAPI / Streamlit service and run it in a container.
- **Arabic output:** Arabic prompts and Arabic report text.
- **Role-based access:** restrict who can export reports or see sensitive metrics.

---

SDAIA Academy [GitHub Repository Link](https://github.com/SDAIAAcademy)
