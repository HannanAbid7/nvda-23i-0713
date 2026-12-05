"""Track B. Frozen quality gate (policy.GATE_*)."""
from __future__ import annotations

import pandas as pd

from nvda.contracts import Candidate, GateResult, LoadedModel


def quality_gate(candidate: Candidate, incumbent: LoadedModel | None, bars: pd.DataFrame) -> GateResult:
    """Score candidate, incumbent and baseline on the newest GATE_EVAL_WINDOW labelled rows.
    Criteria: finite_probs, brier_vs_baseline (<= baseline*GATE_BASELINE_FACTOR),
    brier_vs_incumbent (<= incumbent+GATE_INCUMBENT_MARGIN; passes if no incumbent),
    up_rate_range (within GATE_UP_RATE_RANGE)."""
    raise NotImplementedError
