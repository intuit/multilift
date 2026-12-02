"""Shared utilities: TunerResult dataclass and scoring functions."""

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from multilift.typing import NDArray, PandasDF, Series
from multilift.uplift.eval import UpliftExploreEvaluator, compute_qini

_logger = logging.getLogger(__name__)

# Type alias for scoring function
ScoringFn = Callable[[np.ndarray, Series, Series, str, Sequence[str]], float]


def qini_scorer(
    tau: NDArray, t: Series, y: Series, control_name: str, treatment_names: Sequence[str]
) -> float:
    """
    Score based on Qini AUC.

    Parameters
    ----------
    tau : np.ndarray
        Predicted uplift values (n_samples, n_treatments).
    t : Series
        Treatment assignments.
    y : Series
        Observed outcomes.
    control_name : str
        Name of control group.
    treatment_names : tuple[str, ...]
        Names of treatment groups.

    Returns
    -------
    float
        Qini AUC score.
    """
    qini_auc, _ = compute_qini(tau, t, y, control_name, *treatment_names)
    return qini_auc


def top_decile_scorer(
    tau: NDArray, t: Series, y: Series, control_name: str, treatment_names: Sequence[str]
):
    """
    Score based on decile uplift.

    Parameters
    ----------
    tau : np.ndarray
        Predicted uplift values (n_samples, n_treatments).
    t : Series
        Treatment assignments.
    y : Series
        Observed outcomes.
    control_name : str
        Name of control group.
    treatment_names : tuple[str, ...]
        Names of treatment groups.

    Returns
    -------
    float
        Decile uplift score.
    """
    _evaluator = UpliftExploreEvaluator(control_name, *treatment_names)
    _logger.info("Scoring on available treatments: %s, shape: %s", t.unique().tolist(), tau.shape)
    return _evaluator.metric_avg_value_at_coverage(t, y, tau, top_fraction=0.1)


@dataclass
class TunerResult:
    """Container for hyperparameter tuning results."""

    best_params: dict[str, Any]
    best_score: float
    all_results: list[dict[str, Any]] = field(default_factory=list)

    @staticmethod
    def _is_per_treatment(params: dict[str, Any]) -> bool:
        """Check if treatment_params is a per-treatment dict-of-dicts."""
        return bool(params) and all(isinstance(v, dict) for v in params.values())

    def to_dataframe(self) -> PandasDF:
        """
        Convert results to a DataFrame.

        Returns
        -------
        PandasDF
            DataFrame with columns for each hyperparameter and the score.

            For per-treatment results, columns are prefixed with
            ``treatment_{group}_{param}``.
        """
        if not self.all_results:
            return pd.DataFrame()

        rows = []
        for result in self.all_results:
            row: dict[str, Any] = {"score": result["score"]}
            # S-Learner format (single params dict)
            for k, v in result.get("params", {}).items():
                row[k] = v
            # T-Learner control params
            for k, v in result.get("control_params", {}).items():
                row[f"control_{k}"] = v
            # T-Learner treatment params (flat or per-treatment)
            treat_params = result.get("treatment_params", {})
            if self._is_per_treatment(treat_params):
                for group, params in treat_params.items():
                    for k, v in params.items():
                        row[f"treatment_{group}_{k}"] = v
            else:
                for k, v in treat_params.items():
                    row[f"treatment_{k}"] = v
            rows.append(row)

        return pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)

    @property
    def top_n(self) -> Callable[[int], list[dict[str, Any]]]:
        """Return top N results."""

        def _top_n(n: int = 5) -> list[dict[str, Any]]:
            sorted_results = sorted(self.all_results, key=lambda x: x["score"], reverse=True)
            return sorted_results[:n]

        return _top_n
