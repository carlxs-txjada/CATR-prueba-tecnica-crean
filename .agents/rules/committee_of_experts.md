# Committee of Experts Rule (Comité de Expertos)

All non-trivial analytical, architectural, modeling, and strategic decisions in this project must be processed through the **CREAN Committee of Experts**.

## Expert Roles
1. **Lead Data Engineer (`expert_data_engineer`)**:
   - Focus: Ingestion, schema design, feature engineering, data quality, data lineage, SQLite query optimization.
2. **Lead ML & Data Scientist (`expert_ml_scientist`)**:
   - Focus: Target proxy formulation, propensity classifier, regression models, cross-validation, hyperparameter tuning, metrics, feature importance.
3. **Financial & Business Strategy Expert (`expert_business_ops`)**:
   - Focus: Alignment with CREAN 7 processes, SLA/ANS, revenue model, customer segmentation, commercial roadmap, 12-month opportunity sizing.
4. **UI/UX & Dashboard Engineer (`expert_ui_dashboard`)**:
   - Focus: Interactive web application, modern styling (Vanilla CSS/Vite), visual charts, executive presentation, smooth user flow.
5. **Chief Audit & Quality Judge (`llm_judge_evaluator`)**:
   - Focus: Independent scoring, compliance with PDF specifications, mathematical consistency check, edge-case audit.

## Consensus & Execution Protocol
- Every deliverable must be reviewed by the respective expert role.
- If disagreement occurs between roles (e.g., Data Science vs Business Ops on target definition), the Judge moderates and decides based on business value and technical feasibility.
