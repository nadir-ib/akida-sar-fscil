#!/bin/bash
# Post hoc (8 Dec 2026): keyword search of the saved V4-V6 outputs for the three V8-C readings (FACTS_numbers.md item 6.4).
# Run from the project root. Positive control: the same pattern on evidence/v7_posthoc and evidence/v8c/results.
P='ausuc|bias.sweep|matched.base|common.base|chip_base|frontier'
for d in runs_atrnet runs_v6 runs_reanalysis_A docs/paper/evidence/v6 docs/paper/evidence/v6pre docs/paper/evidence/v6_reanalysis_A docs/paper/evidence/exploratory_v6 docs/paper/evidence/novel docs/paper/evidence/atrnet_novel; do
  n=$(find "$d" -type f \( -name '*.json' -o -name '*.md' -o -name '*.txt' -o -name '*.csv' \) 2>/dev/null | wc -l)
  h=$(find "$d" -type f \( -name '*.json' -o -name '*.md' -o -name '*.txt' -o -name '*.csv' \) -print0 2>/dev/null | xargs -0 -r grep -l -i -E "$P" | wc -l)
  echo "$d files=$n hits=$h"
done
echo "positive control:"
for d in docs/paper/evidence/v7_posthoc docs/paper/evidence/v8c/results; do
  h=$(find "$d" -type f \( -name '*.json' -o -name '*.md' -o -name '*.txt' -o -name '*.csv' \) -print0 | xargs -0 -r grep -l -i -E "$P" | wc -l); echo "$d hits=$h"; done
