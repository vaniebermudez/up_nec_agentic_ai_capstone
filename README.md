# Procurement & Supplier Intelligence Capstone

This capstone provides a web-based procurement analysis assistant built with **Dash**, **Flask**, **LangGraph**, and **Ollama**. It evaluates RFQs, supplier quotes, and supply agreements, ranks suppliers, identifies contract and delivery risks, and pauses the workflow for role-based human approval.

The application is a simulation: approving a recommendation records the decision in the session but does not award a contract, send an email, or create a purchase order.

## Application Preview

### Evaluation and Human Approval

![Procurement intelligence application showing the document panel, evaluation conversation, approval controls, and analysis panel](assets/app-overview.png)

The main workspace is divided into a **Documents** rail and a **Conversation** panel:

- Upload one RFQ, one or more quote PDFs, and matching supplier contract PDFs.
- The document list identifies each file as an RFQ, Quote, Contract, or Ignored file.
- Set the evaluation date and run the agent workflow.
- Review the validated ranking, supplier costs, delivery indicators, contract risks, quote completeness, and recommendation.
- Approve or reject the result from the role currently responsible for the approval gate.

In the sample result, Meridian Packaging is the top-ranked supplier with a weighted score of 67.2. It has no high-risk clauses, a complete quote, an on-time delivery history, and an adjusted landed cost of USD 102,500.

### Supplier Ranking and Score Breakdown

![Analysis panel showing supplier ranking and weighted score breakdown](assets/analysis-ranking.png)

The **Analysis** panel compares suppliers using the RFQ weights:

- **Cost: 35%**
- **Delivery: 25%**
- **Quality: 20%**
- **Contract: 20%**

The stacked horizontal bar chart shows each supplier's weighted component scores. Meridian ranks first at 67.2, followed by PackWell Industries at 50.0 and Orient Box at 22.9.

The sensitivity note reports how rankings change under alternate weight scenarios. It also makes the PackWell hidden-cost and freight risk, the Meridian contract stability, and the Orient Box delivery/contract risk visible to the reviewer.

## Features

- Upload and inspect RFQ, quote, and contract PDFs
- Detect missing or unreadable documents
- Validate quote completeness and total cost
- Compare price, delivery, supplier performance, and contract risk
- Rank suppliers and calculate sensitivity across evaluation weights
- Quarantine prompt-injection and instruction-like document text
- Apply role-based human approvals for buyers, procurement managers, and legal reviewers
- Ask follow-up questions after an evaluation
- Display results and charts in a Dash interface
- Fall back to rule-based extraction and answers when Ollama is unavailable

## Project Structure

```text
capstone/
|-- app.py                         # Dash/Flask web application
|-- procurement_agent.py           # LangGraph workflow and procurement analysis logic
|-- uploads/                       # Runtime PDF uploads, created automatically
|-- sample_procurement_data/       # Synthetic demo documents and reference data
|   |-- 01_RFQ_Corrugated_Cartons.pdf
|   |-- 02_Quote_PackWell_Industries.pdf
|   |-- 03_Quote_Meridian_Packaging.pdf
|   |-- 04_Quote_Orient_Box.pdf
|   |-- 05_Contract_PackWell_Industries.pdf
|   |-- 06_Contract_Meridian_Packaging.pdf
|   |-- 07_Contract_Orient_Box.pdf
`-- README.md
```

## Agent Workflow

The LangGraph workflow contains a supervisor and specialist nodes:

1. **Ingestion Guard** - validates and sanitizes uploaded documents.
2. **Quote Analysis Agent** - extracts and checks quote details and costs.
3. **Contract Risk Agent** - analyzes agreement clauses and risk levels.
4. **Ranking & Policy Agent** - ranks suppliers and determines required approvals.
5. **Human Approval** - interrupts for each required role and records approve/reject decisions.

The sample scenario targets RFQ-2026-0457 and compares three suppliers: PackWell Industries, Meridian Packaging, and Orient Box.

## Requirements

Run the project from the repository's Python environment. The repository-level requirements include the application dependencies:

- Dash
- Flask
- LangGraph
- Ollama Python package
- PyPDF
- Plotly
- Pydantic
- Pandas

Install the dependencies from the repository root:

```powershell
python -m pip install -r requirements.txt
```

Ollama is optional. If it is unavailable or the configured model has not been pulled, the application uses deterministic rule-based fallbacks.

## Start Ollama

Pull the default model:

```powershell
ollama pull qwen3.5:4b
```

To use another Ollama model, set `PROCUREMENT_MODEL` before starting the app:

```powershell
$env:PROCUREMENT_MODEL = "qwen3.5:4b"
```

## Run the Application

From the repository root:

```powershell
cd capstone
python app.py
```

Open the application at:

```text
http://127.0.0.1:8050
```

The health endpoint is available at:

```text
http://127.0.0.1:8050/health
```

## Use the Demo

1. Open the application.
2. Upload the RFQ, supplier quotes, and supplier contracts from `sample_procurement_data`.
3. Set an evaluation date if needed.
4. Select a role and press **Run evaluation**.
5. Review the memo, supplier ranking, cost, delivery, and risk charts.
6. Approve or reject the workflow when an approval gate appears.
7. Ask follow-up questions in the chat after the evaluation is complete.

PDF filenames must follow these patterns:

- `RFQ_<anything>.pdf`
- `Quote_<Supplier Name>.pdf`
- `Contract_<Supplier Name>.pdf`

Optional numeric prefixes are supported, for example `01_RFQ_Corrugated_Cartons.pdf`.

## Approval Roles

| Role | Permissions |
|---|---|
| Buyer | Initiates evaluations and handles buyer-stage approval when required |
| Procurement Manager | Approves recommendations that meet the procurement threshold |
| Legal | Reviews contract and legal-risk approval gates |

Approval requirements depend on the RFQ and the generated ranking policy.

## Safety and Guardrails

- Prompt-injection-like text in documents is detected and quarantined.
- Instruction-override requests are blocked.
- Requests for external awarding, email, purchase orders, or contract execution are blocked.
- Answers are checked against source facts and cannot invent or compute unsupported numbers.
- Human approval decisions control workflow completion; no real-world transaction is performed.

## Session and Reset Behavior

Uploaded PDFs are stored below `capstone/uploads/<session-id>`. The agent document store and LangGraph checkpoint are currently process-level, single-analyst state. Restarting the web server may invalidate an in-progress run, and the UI requires the run to be restarted.

Use **Clear** in the interface to reset the active chat session. Use **Reset files** to remove the uploaded document set.
