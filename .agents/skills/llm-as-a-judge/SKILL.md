---
name: llm-as-a-judge
description: Framework for evaluating technical outputs, data pipelines, ML models, business alignment, and web dashboards against objective rubrics and CREAN PDF requirements.
---

# LLM-as-a-Judge Evaluation & Audit Protocol

This skill governs automated quality assurance and verification for the CREAN technical solution.

## Evaluation Dimensions (Score 1-10 per dimension)
1. **Data Integrity & ETL Quality (Weight: 20%)**:
   - Zero key corruption across `numero_id`.
   - Correct handling of missing values, temporal features, and scaling.
   - Traceability of variable transformations.
2. **Machine Learning Rigor & Validity (Weight: 25%)**:
   - Sound target definition / proxy selection.
   - Robust cross-validation without data leakage.
   - Clear model benchmarks, metrics (AUC, PR-AUC, MAE, R²), and feature importance.
3. **Business Impact & Opportunity Sizing (Weight: 20%)**:
   - Realistic 12-month potential investment projection.
   - Clear customer segmentation and commercial prioritization matrix.
4. **Operational & MLOps Feasibility (Weight: 15%)**:
   - Concrete mapping to CREAN's 7 processes.
   - Architecture diagrams, SLA/ANS definition, drift monitoring.
5. **Dashboard & UI Excellence (Weight: 20%)**:
   - Premium aesthetic, responsive layout, interactive charts, actionable filters.

## Minimum Passing Threshold
- Overall Weighted Score >= 8.5 / 10.
- No single category < 7.0 / 10.
