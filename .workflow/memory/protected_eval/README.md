# Protected Evaluation Data (Segregated)

This directory is reserved for future protected evaluation datasets, holdout tests, or out-of-sample benchmarks.

## Access Policy

- **Builders (`builder`, `builder-aux`)**: Strictly prohibited from reading or writing files in this directory.
- **Researchers (`researcher`, `researcher-aux`)**: Prohibited unless explicitly authorized by the Lead in a recorded task brief for a non-contaminating check.
- **Reviewers (`impl-test-reviewer`, `domain-evidence-reviewer`, `reviewer-aux`) and Lead (`lead`)**: May access only when explicitly authorized for holdout verification, and must never copy protected samples into shared research notes or builder prompts.

No datasets are stored here during workflow setup.
