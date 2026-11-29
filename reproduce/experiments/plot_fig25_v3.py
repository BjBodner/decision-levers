"""Figure 3 of paper_v7: cascade with cross-fitted thresholds (copy of fig25_cascade_v2.png with a corrected subtitle).

    python experiments/plot_fig25_v3.py

The only change from fig25_cascade_v2.png (audit_v6 L2) is the subtitle: "Exploratory, confirmatory test items"
becomes "Exploratory (post-unsealing), Run 1 test items", because the analysis is exploratory and the word
"confirmatory" is reserved for pre-registered decisions. The drawing code is analysis_r11.fig25_v2, reused verbatim
through inspect with the subtitle and output name replaced; the data path is analysis_r11.cmd_fig25 (reads
r11_a5_cascade_crossfit.csv and the round-10 work files; no API calls, no cache writes). Writes
experiments/figures/fig25_cascade_v3.png and leaves fig25_cascade_v2.png untouched.
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_r11 as A  # noqa: E402

src = inspect.getsource(A.fig25_v2)
old_sub = '"Exploratory, confirmatory test items"'
old_out = '"fig25_cascade_v2.png"'
assert old_sub in src and old_out in src, "fig25_v2 source changed; update this wrapper"
src = (src.replace(old_sub, '"Exploratory (post-unsealing), Run 1 test items"')
          .replace(old_out, '"fig25_cascade_v3.png"')
          .replace("def fig25_v2(", "def fig25_v3("))
exec(compile(src, "fig25_v3", "exec"), A.__dict__)  # defines A.fig25_v3 in the module namespace
A.fig25_v2 = A.fig25_v3  # cmd_fig25 calls fig25_v2 by name

if __name__ == "__main__":
    A.cmd_fig25(None)
