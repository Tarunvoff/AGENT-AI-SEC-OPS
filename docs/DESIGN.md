# AISecOps — Multi-Agent Pipeline: Design Document

**Version:** 1.0  
**Date:** March 2026

---

## 1. Architecture Overview

The multi-agent pipeline is a backend subsystem embedded in the AISecOps platform. It exposes a REST API that accepts a free-text user request, fans it through four specialised LLM-backed agents in sequence, and returns a polished, reviewed report.

```
POST /tasks
    │
    ▼
┌──────────────┐
│  Orchestrator│  (runs as a FastAPI BackgroundTask)
│              │
│  ┌─────────┐ │     ┌──────────────┐
│  │ Planner │─┼────▶│  task_store  │ (in-memory dict, updates status live)
│  └─────────┘ │     └──────────────┘
│       │      │
│  ┌────▼────┐ │
│  │Research │ │
│  └─────────┘ │
│       │      │
│  ┌────▼────┐ │
│  │ Writer  │◀┼─── revision loop (up to 2×)
│  └─────────┘ │         │
│       │      │         │
│  ┌────▼────┐ │         │
│  │Reviewer │─┼─── not approved ──┘
│  └─────────┘ │
│       │ approved
└───────┼──────┘
        ▼
   status = done
```

The frontend polls `GET /tasks/{id}` every 2.5 seconds and renders real-time pipeline progress until the task reaches `done` or `failed`.

---

## 2. Agent Design Reasoning

All agents share the same **`Agent` abstract base class** (`backend/agents/base.py`), which enforces a single `async run(context) → context` interface. This makes agents interchangeable, testable in isolation, and easy to extend.

| Agent | Input keys | Output keys | Responsibility |
|---|---|---|---|
| `PlannerAgent` | `request` | `plan` | Structures the topic into sections and research questions using a JSON schema prompt |
| `ResearchAgent` | `request`, `plan` | `research` | Produces per-section research notes in markdown |
| `WriterAgent` | `request`, `plan`, `research`, `review_feedback?` | `draft` | Writes (or revises) the full report in professional markdown |
| `ReviewerAgent` | `request`, `plan`, `draft` | `approved`, `review_feedback?` | Critically evaluates the draft and returns a structured JSON verdict |

Each agent targets a low temperature (0.2–0.5) to reduce hallucination while allowing enough creativity for writing tasks.

---

## 3. Orchestrator Design

`Orchestrator` (`backend/agents/orchestrator.py`) owns one `OllamaClient` instance shared by all agents (connection-pool reuse) and one `TaskStore` singleton.

**Execution flow:**
1. Update task status → `planning`; call `PlannerAgent.run()`; persist plan.
2. Update status → `researching`; call `ResearchAgent.run()`; persist research.
3. Update status → `writing`; call `WriterAgent.run()`; persist draft.
4. Update status → `reviewing`; call `ReviewerAgent.run()`.
5. If reviewer approves → mark `done`, persist `final_output`.
6. If reviewer rejects and revisions remain → persist feedback, back to step 3.
7. If max revisions (`MAX_REVISIONS = 2`) reached → accept current draft, mark `done`.
8. On any unhandled exception → mark `failed`, persist error message.

The orchestrator is launched as a **FastAPI `BackgroundTask`**, so `POST /tasks` returns `202 Accepted` immediately with the task ID.

---

## 4. Data Flow

```
Client                  Backend API              Orchestrator         Ollama
  │                          │                        │                   │
  │── POST /tasks ──────────▶│                        │                   │
  │◀── 202 {id, status} ─────│                        │                   │
  │                          │── BackgroundTask ──────▶│                   │
  │                          │                        │── chat() ─────────▶│
  │                          │                        │◀── plan JSON ──────│
  │                          │                        │── store.update ──▶ │
  │── GET /tasks/{id} ───────▶│                        │                   │
  │◀── {status:"planning"} ──│                        │ (… continues)      │
  │── GET /tasks/{id} ───────▶│                        │                   │
  │◀── {status:"researching"}│                        │                   │
  │          …               │                        │                   │
  │◀── {status:"done", final_output: "..."} ──────────│                   │
```

---

## 5. Task State Model

```
planning → researching → writing → reviewing ──┐
                              ▲                │ approved
                              │ revision       │
                              └────────────────┘
                                               ▼
                                             done
                       (any phase can transition to) failed
```

States are stored on a `Task` dataclass in `task_store.TaskStore` (an in-memory dict, keyed by UUID). All fields (plan, research, draft, review_feedback, final_output, error, revision_count, timestamps) are available on every `GET /tasks/{id}` response.

---

## 6. API Endpoints

| Method | Path | Status | Description |
|---|---|---|---|
| `POST` | `/tasks` | `202` | Create task, start pipeline, return initial state |
| `GET` | `/tasks/{id}` | `200` / `404` | Return full task state + all outputs |
| `GET` | `/tasks` | `200` | List all tasks, newest first |

---

## 7. Frontend Implementation

**Route:** `/tasks` → `TaskRunner` page.

- **Submission form**: `<textarea>` + **Run Pipeline** button. Disabled while a task is running.
- **Progress bar**: Five animated stage pills (Planner → Researcher → Writer → Reviewer → Done). The active pill spins; completed pills show a green tick; the done pill shows a sparkle icon.
- **Collapsible output panels**: Plan, Research Notes, Draft/Final Report, Reviewer Feedback — each with a colour-coded accent (cyan, violet, amber/emerald, rose).
- **Polling**: `setInterval` at 2500 ms calls `GET /tasks/{id}`; clears on unmount or terminal state.
- **Reviewer feedback loop**: When `review_feedback` is non-null and `status === 'writing'`, the rose-accented feedback panel opens automatically so the user can see what the reviewer asked for.

---

## 8. Trade-off Discussions

### Polling vs WebSockets / SSE

| | Polling | WebSocket / SSE |
|---|---|---|
| Simplicity | ✅ trivial | ❌ needs extra infra |
| Server load | ❌ periodic requests | ✅ push on change only |
| Reconnection | ✅ automatic (just re-poll) | ❌ must handle reconnect |
| Statefulness | ✅ stateless | ❌ stateful connection |

**Decision:** Polling at 2.5 s gaps. Tasks take seconds to minutes; polling overhead is negligible. WebSocket/SSE is noted as a future improvement.

### Sync vs Async execution

All agent `run()` methods are `async`. The Orchestrator is awaited inside a `BackgroundTask` (which FastAPI runs in the asyncio event loop of the worker process). This means:
- No separate thread pool or worker process needed.
- The HTTP server remains responsive while the pipeline runs.
- Limitation: Python's GIL is not a concern here (all work is I/O-bound Ollama calls).

### Framework choices

- **FastAPI** — already in use; `BackgroundTasks` natively supports fire-and-forget async coroutines.
- **Pydantic v2** — used for all request/response schemas, matching the existing codebase.
- **React + Zustand** — existing frontend stack; `taskService` follows the same axios + typed-response pattern used throughout.
- **Ollama** — local-first, no API key required, no data leaves the machine.

---

## 9. Assumptions

1. Ollama is running locally on port 11434 with a model available (`tinyllama:latest` by default).
2. Agents degrade gracefully when Ollama is unavailable (fallback static plan/research/draft; auto-approve in reviewer).
3. Task storage is in-memory (process lifetime). On restart all tasks are lost. A persistent SQLite store (already present in `database.py`) is the natural upgrade path.
4. A single `Orchestrator` instance is shared across all API workers. If the server uses multiple processes (e.g. `--workers 4`), each process has its own task store. Use a Redis-backed store for multi-process deployments.
5. The review loop is capped at `MAX_REVISIONS = 2` (total up to 3 passes through the writer) to avoid runaway pipelines.

---

## 10. What I Would Improve with More Time

| Area | Improvement |
|---|---|
| Persistence | Replace in-memory `TaskStore` with SQLite or Redis |
| Real-time updates | Replace polling with Server-Sent Events |
| Parallel research | Fan out `ResearchAgent` calls per section simultaneously |
| Retry logic | Exponential back-off on Ollama timeouts |
| Auth | Per-user task isolation via the existing tenant system |
| Tests | Unit tests for each agent (mock `OllamaClient`); integration tests for the full pipeline |
| Streaming | Stream LLM tokens to the frontend as they arrive |
| Configuration | Pipeline parameters (model, temperature, max revisions) configurable per request |
