# Changelog

## 0.1.0

- Core data model: `Finding`, `CheckResult`.
- `check_grounding`: figures and dates in an output must appear in the facts. Generalised from Sentinel's narrator check: arbitrary nested facts, explicit date ranges, character positions on findings, a note when there was nothing to check.
- `check_structure`: JSON validity, required keys and types.
- Evidence reports in Markdown and JSON with output and facts fingerprints.
- Fault-injection harness with six fault types, two of them known blind spots.
- CLI: `assay check`, `assay eval grounding`.
- 76 tests, including a parity test against the Sentinel check it was extracted from.
- Sentinel prototype added under `examples/sentinel_pipeline/`.
