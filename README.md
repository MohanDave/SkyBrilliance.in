# Assay

Deterministic verification and evidence reports for AI agent outputs.

Agents that write reports, summaries, or answers can state numbers and dates that are not in the data they were given. Assay checks an agent's output against its source facts with plain code (no second model guessing), and produces a report an auditor can file.

**Status: v0.1, early.** One check does real work today (claim grounding). Planned checks are listed in `docs/ROADMAP.md`. Not yet published to PyPI.

## What v0.1 does

| Piece | What it does |
|---|---|
| `check_grounding` | Every date and number in an output must appear in the facts (nested JSON-like data), matched at the precision written, with character positions for each finding |
| `check_structure` | Output must be valid JSON with the required keys and types |
| Evidence report | Markdown or JSON: result, findings with context, the rules applied, what the check does not prove, and SHA-256 fingerprints of the output and facts |
| Fault-injection harness | Injects known faults into clean outputs and measures what a check catches, including the faults it cannot catch |
| CLI | `assay check` (exit code 1 on failure, for CI) and `assay eval` |

## Install

```bash
pip install -e .
```

Requires Python 3.9 or later. No third-party dependencies.

## Use

Command line:

```bash
assay check output.txt --facts facts.json --date-range 2026-04-10:2026-04-12
```

Exit code 0 means every figure and date was found in the facts, 1 means at least one was not, and 2 means bad input. Add `--format json` for a machine-readable report or `--out report.md` to write a file.

Python:

```python
from assay import check_grounding
from assay.report import build_report, render_markdown

facts = [{"start": "2026-04-10", "end": "2026-04-12", "average_value": 401.7}]
text = "Sessions averaged 401.7 from 2026-04-10 to 2026-04-12. Revenue rose 12%."

result = check_grounding(text, facts, date_ranges=[("2026-04-10", "2026-04-12")])
print(result.passed)                       # False
print(result.findings[0].message)          # number '12' does not match any figure in the facts

report = build_report([result], output_text=text, facts=facts)
print(render_markdown(report))
```

## What it does not do

The grounding check proves a figure is **present** in the facts, not that it is **attributed to the right thing**. An output that swaps two real numbers passes. The evaluation reports this as a known blind spot (see `docs/methodology.md`). It also does not read numbers written as words and does not judge wording or meaning.

## Evaluate

```bash
assay eval grounding --cases 500 --seed 1
```

Latest results are in `docs/eval_grounding.md`. Read `docs/methodology.md` before quoting them: the faults that score 100% are caught by construction, and the real value of the harness is the blind spots it exposes.

## Layout

```
src/assay/
  core.py             Finding, CheckResult
  checks/
    grounding.py      figures and dates vs source facts
    structure.py      JSON shape validation
  harness/
    cases.py          synthetic clean cases
    faults.py         fault injectors
    evaluate.py       scoring and rendering
  report.py           evidence reports (Markdown / JSON)
  cli.py              assay check, assay eval
tests/                76 unit tests, including parity with Sentinel
examples/
  sentinel_pipeline/  the Sentinel prototype this library was extracted from
docs/                 concepts, methodology, roadmap, evaluation results
```

## Tests

```bash
pip install -e .
python -m unittest discover -s tests
```

## Origin

Assay was extracted from Sentinel, an anomaly-detection pipeline whose narrator had to be prevented from stating figures not in the data. `tests/test_sentinel_parity.py` confirms the extracted check agrees with the original on the same inputs.

## License

Not yet chosen. Until a licence file is added, all rights are reserved.
