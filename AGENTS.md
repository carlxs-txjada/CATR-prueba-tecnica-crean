# CREAN Multi-Agent System Architecture & General Instructions

Welcome to the **CREAN Committee of Experts** multi-agent framework, built for the CREAN App de Inversiones Technical Challenge.

---

## 🏛️ 1. Architecture Overview (Committee of Experts)

The problem is tackled through a multi-agent **Committee of Experts** with strict role separation, peer review, and **LLM-as-a-Judge** verification.

```
                  ┌──────────────────────────────────────────────┐
                  │           MASTER ORCHESTRATOR AGENT          │
                  └──────────────────────┬───────────────────────┘
                                         │
 ┌───────────────────────┬───────────────┴───────────────┬───────────────────────┐
 │                       │                               │                       │
 ▼                       ▼                               ▼                       ▼
┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐
│  DATA ENGINEER   │  │   ML SCIENTIST   │  │  BUSINESS OPS    │  │  UI / DASHBOARD  │
│ (data_engineer)  │  │   (ml_scientist) │  │  (business_ops)  │  │  (ui_dashboard)  │
└────────┬─────────┘  └────────┬─────────┘  └────────┬─────────┘  └────────┬─────────┘
         │                     │                     │                     │
         └─────────────────────┴──────────┬──────────┴─────────────────────┘
                                          │
                                          ▼
                         ┌─────────────────────────────────┐
                         │       LLM-AS-A-JUDGE (EVAL)     │
                         │    (llm_judge_evaluator)        │
                         └─────────────────────────────────┘
```

---

## 👥 2. Subagent Roles & Responsibilities

| Subagent Name | Role Title | Primary Objectives & Deliverables |
| :--- | :--- | :--- |
| `expert_data_engineer` | Lead Data Engineer | ETL pipeline, SQLite extraction, join logic by `numero_id`, feature aggregations (recency, frequency, monetary, ratios), missing value imputation, export feature matrix. |
| `expert_ml_scientist` | Lead ML & Data Scientist | Target proxy formulation (Invesbot/digital engagement), XGBoost/LightGBM propensity classifier, 12-month investment volume regressor, decile & lift analysis, metrics reporting. |
| `expert_business_ops` | Financial & Business Strategy Expert | Alignment to CREAN 7 processes (Conciliación, Monetización, Monitoreo, Afiliación/Desafiliación, ANS), MLOps re-training/drift framework, business opportunity sizing, slide outline. |
| `expert_ui_dashboard` | UI/UX & Dashboard Engineer | Interactive Web Application / Dashboard showcasing deciles, segment matrix, investment projections, and customer lookup simulator. |
| `llm_judge_evaluator` | Chief Audit Judge | Automated scoring (1-10 scale across 5 dimensions), quality assurance audit against PDF requirements, gap identification. |

---

## 🛠️ 3. Skills Repository (`.agents/skills/`)

- **Domain Skills**:
  - [crean-data-pipeline](file:///.agents/skills/crean-data-pipeline/SKILL.md): Data engineering & feature creation protocol.
  - [crean-ml-modeling](file:///.agents/skills/crean-ml-modeling/SKILL.md): Machine learning, propensity, regression & decile evaluation protocol.
  - [crean-business-ops](file:///.agents/skills/crean-business-ops/SKILL.md): CREAN 7 processes, SLA/ANS & MLOps lifecycle protocol.
  - [llm-as-a-judge](file:///.agents/skills/llm-as-a-judge/SKILL.md): Automated evaluation rubric & scoring rules.
- **Engineering & Workflow Skills** (adapted from Addy Osmani's `agent-skills`):
  - [planning-and-task-breakdown](file:///.agents/skills/planning-and-task-breakdown/SKILL.md)
  - [code-review-and-quality](file:///.agents/skills/code-review-and-quality/SKILL.md)
  - [frontend-ui-engineering](file:///.agents/skills/frontend-ui-engineering/SKILL.md)
  - [spec-driven-development](file:///.agents/skills/spec-driven-development/SKILL.md)
  - [doubt-driven-development](file:///.agents/skills/doubt-driven-development/SKILL.md)
  - [documentation-and-adrs](file:///.agents/skills/documentation-and-adrs/SKILL.md)
  - [performance-optimization](file:///.agents/skills/performance-optimization/SKILL.md)
  - [observability-and-instrumentation](file:///.agents/skills/observability-and-instrumentation/SKILL.md)

---

## ⚖️ 4. LLM-as-a-Judge Evaluation Rubric

Every phase is scored across 5 dimensions:
1. **Data Integrity & ETL Quality (20%)**: Zero key corruption, clean imputations, scalable feature pipeline.
2. **ML Rigor & Model Validity (25%)**: Valid proxy choice, cross-validation, hyperparameter tuning, AUC/MAE metrics.
3. **Business Impact & Opportunity Sizing (20%)**: Realistic 12-month investment volume, commercial prioritization.
4. **Operational & MLOps Feasibility (15%)**: Alignment with CREAN 7 processes, SLAs, re-training triggers, drift metrics.
5. **Dashboard & UI Excellence (20%)**: Modern aesthetic, responsive design, interactive charts, actionable filters.

**Passing Criterion**: Overall Weighted Score >= 8.5/10 (No single section < 7.0/10).

---

## 🚀 5. Execution Roadmap

1. **Phase 1: Data Engineering Pipeline** (`expert_data_engineer`) -> Build consolidated dataset.
2. **Phase 2: ML Propensity & Investment Volume Models** (`expert_ml_scientist`) -> Train, evaluate & size opportunity.
3. **Phase 3: Business Process Architecture & MLOps** (`expert_business_ops`) -> Map CREAN 7 processes, SLA/ANS & presentation.
4. **Phase 4: Web Application Dashboard** (`expert_ui_dashboard`) -> Build interactive dashboard.
5. **Phase 5: LLM-as-a-Judge Final Audit** (`llm_judge_evaluator`) -> Audit & certify end-to-end deliverables.
