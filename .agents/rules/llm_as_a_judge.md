# LLM-as-a-Judge Quality Assurance Rule

Every major component produced for the CREAN technical challenge (Data Pipeline, ML Models, Opportunity Sizing Report, Process Architecture, Dashboard) must undergo an automated **LLM-as-a-Judge** evaluation pass before being finalized.

## Audit Workflow
1. **Inspection**: The Judge inspects the generated artifacts, execution logs, code, and visualizations.
2. **Scoring**: The Judge rates each component on a 1-10 scale across the 5 evaluation dimensions (Data Integrity, ML Rigor, Business Impact, Ops Feasibility, UI Excellence).
3. **Feedback Loop**: If any score is < 8.0, the Judge issues a specific correction prompt back to the expert agent.
4. **Final Approval**: Deliverables are certified only when the overall weighted score is >= 8.5/10.
