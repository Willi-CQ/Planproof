# Historical product impact report

The offline builder compares an original `direct` Gemini trial with a retained
product trial. It does not rerun inference, change reference answers, or alter the
product UI. Keep generated reports, case answers and drawings in ignored private
storage. Only the reusable builder, templates and tests belong in Git.

```sh
python tools/build_impact_report.py --direct PRIVATE_DIRECT_RUN \
  --product PRIVATE_PRODUCT_RUN --pack PRIVATE_ORIGINAL_REFERENCE_PACK \
  --translations OPTIONAL_DISPLAY_TRANSLATIONS --out .artifacts/impact
node tools/export_impact_report.mjs .artifacts/impact
```

The exporter uses `frontend/node_modules/@playwright/test`. Set
`PLANPROOF_PLAYWRIGHT_MODULE` to reuse another installed module and optionally
`PLANPROOF_CHROMIUM_PATH` to use an installed Chromium executable. It blocks all
network requests, checks all case selectors, conditional timing and mobile bounds,
then exports a 3200×1800 PNG and one-page presentation PDF.

The builder verifies complete case identity, original manifest/reference hashes,
matching source/raster hashes and questions, coordinator model, raw answer/score
consistency and the direct baseline's absence of tools. Source files are not
re-rendered. Retained reports and raw trace hashes make the result reproducible.
The original evaluator is used unchanged: exact integer counts, compatible units,
and 2% area tolerance. Failures and abstentions remain in the denominator.

## Required interpretation

This is a historical end-to-end product comparison, not a controlled architecture
ablation. Settings, prompts, retries, time limits, infrastructure and provider
conditions may differ. Present overall timing alongside timing on cases where both
conditions returned answers. Explain whether improvements corrected wrong answers
or recovered earlier non-answers. Do not label a reused development cohort as an
unseen holdout, or attribute aggregate gains to individual components without an
ablation. Model-localized citations are not an independently scored accuracy axis.

Reported tokens are not monetary cost. Missing failed-call usage is unknown, not
free; cached prompt tokens are a subset of prompt tokens. Endpoint tariffs,
specialist usage/billing and allocated GPU charges must be reconciled before
claiming cheaper requests or lower cost per correct answer. The report deliberately
marks monetary efficiency unestablished when these records are absent.

Run `python -m pytest tools/test_impact_report.py -q` for audit-contract tests.

## Line graphs

Install Matplotlib into an isolated plotting environment, then run:

```sh
python tools/plot_impact_report.py .artifacts/impact/metrics.json --out .artifacts/impact
```

The offline `Planproof-Line-Graphs.html` presents only accuracy and response-time
efficiency, as requested. Each exports PNG, editable SVG and PDF; a two-panel
combined figure is also produced. The accuracy plot keeps cumulative correct
counts, with final percentages only on its endpoint labels. Its vertical scale
fits all observations with 5% headroom and retains zero (0–41 for this comparison).
This makes the difference clearer without cropping early results or changing data.
The response-time axis reads “Mean elapsed time (seconds)”; the line remains a
running mean over the fixed case order.

Lines join retained observations without smoothing. The x-axis is the frozen
case order, not a calendar or training trajectory. Cost and token usage are omitted
from the presentation. Original usage data remains in the private audit JSON;
no monetary-efficiency claim is made. Earlier token and running-percentage plots
are archived separately and are not linked from the updated viewer.
