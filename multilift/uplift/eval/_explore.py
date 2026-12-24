import warnings
from collections.abc import Sequence
from textwrap import dedent

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator

from multilift.constants import DEFAULT_RANDOM_SEED
from multilift.typing import NDArray, Series
from multilift.uplift.eval.utils import (
    _add_footnote_to_plot,
    _get_significance_stars,
    assign_bins,
    compute_best_uplift,
    compute_best_uplift_among_treatments,
    compute_binned_uplift,
    compute_qini,
)


class UpliftExploreEvaluator:
    """
    Evaluates uplift by bin for multi-arm experiments.

    This class provides methods to analyze uplift performance by binning observations
    based on predicted uplift scores and comparing actual vs predicted uplift across bins.

    Parameters
    ----------
    control_name : str
        Name/label for the control group
    *treatment_names : str
        Names/labels for treatment groups
    n_bins : int, default=10
        Number of bins to create for analysis

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from multilift.uplift.eval import UpliftExploreEvaluator
    >>> rng = np.random.default_rng(0)
    >>> t = pd.Series(["control", "treatment_A", "control", "treatment_B"] * 25)
    >>> y = pd.Series(rng.normal(10, 2, 100))
    >>> # Predicted uplift of each treatment vs control, e.g. from pipeline.predict(X)
    >>> tau = rng.uniform(-1, 5, (100, 2))
    >>> evaluator = UpliftExploreEvaluator("control", "treatment_A", "treatment_B")
    >>> _ = evaluator.plot_binned_actual_uplift(t, y, tau)
    >>> results_df = evaluator.compute_binned_uplift(t, y, tau)
    >>> summary_df = evaluator.compute_uplift(t, y, tau)
    >>> _ = evaluator.plot_treatment(t, y, tau, treatment_name="treatment_A")
    >>> recommendations = evaluator.get_recommended_treatment(tau)
    """

    def __init__(self, control_name: str, *treatment_names: str, n_bins: int = 10):
        self.control_name = control_name
        self.treatment_names = treatment_names
        self.n_bins = n_bins

    def get_recommended_treatment(self, tau: NDArray) -> pd.Series:
        """Determine which treatment is recommended for each observation.

        Pick argmax; if there's a tie at the max, choose uniformly among tied treatments.
        """
        tau = np.asarray(tau)
        rng = np.random.default_rng(DEFAULT_RANDOM_SEED)
        row_max = tau.max(axis=1, keepdims=True)
        is_max = np.isclose(tau, row_max, atol=1e-12)
        noise = rng.random(tau.shape)
        tie_break_scores = np.where(is_max, noise, -np.inf)
        chosen_idx = tie_break_scores.argmax(axis=1)
        mapping = {i: name for i, name in enumerate(self.treatment_names)}
        return pd.Series(chosen_idx).map(mapping)

    def plot_predicted_uplift(  # noqa: C901, PLR0912, PLR0915
        self,
        tau: NDArray | pd.DataFrame,
        treatment_name: str | None = None,
        treatment_idx: int | None = None,
        title: str = "Predicted Uplift Curve",
        subtitle: str | None = None,
        footnote_extra: str | Sequence[str] | None = None,
        figsize: tuple[int] = (10, 6),
        show: bool = True,
        save: bool = False,
        path: str = "predicted_uplift.png",
    ) -> None:
        """
        Plot predicted uplift curve.

        This flexible function handles both single and multi-treatment uplift models:

        - **Single-treatment models**: Automatically plots the uplift for that treatment
        - **Multi-treatment models**: by default (no treatment specified) plots
          best uplift across all treatments. Specify ``treatment_name`` or
          ``treatment_idx`` to plot a single treatment.

        Individuals are ranked by predicted uplift (highest to lowest) and plotted against
        population fraction (0-1), making it easy to identify what percentage of the
        population has positive predicted uplift.

        This plot helps answer questions like:
        - What fraction of customers should we target?
        - Where does the predicted uplift turn negative?
        - What's the distribution of predicted uplift values?
        - How does uplift vary between different treatments?

        Parameters
        ----------
        tau : array-like or DataFrame
            Predicted uplift (CATE) for each treatment vs control. Accepts a
            1-D array ``(n_samples,)`` or 2-D array ``(n_samples, n_treatments)``
            for single- or multi-treatment models, or a DataFrame with
            treatment columns.
        treatment_name : str, optional
            Name of specific treatment to plot (for multi-treatment models only).
            Must match a name in self.treatment_names (e.g., "discount").
            If None, plots best uplift across all treatments.
        treatment_idx : int, optional
            Index of specific treatment to plot (0-based). Alternative to treatment_name.
            For multi-treatment models: 0 = first treatment, 1 = second treatment, etc.
            If None, plots best uplift across all treatments.
        title : str, default="Predicted Uplift Curve"
            Main title for the plot.
        subtitle : str, optional
            Subtitle displayed below the main title. Pass None to hide subtitle.
        footnote_extra : str or list of str, optional
            Additional text to append to the automatic footnote. Can be a string or list of strings.
        figsize : tuple[int], default=(10, 6)
            Figure size (width, height) in inches.
        show : bool, default=True
            Whether to display the plot using plt.show()
        save : bool, default=False
            Whether to save the plot to a file
        path : str, default="predicted_uplift.png"
            File path for saving the plot (only used if save=True)

        Returns
        -------
        None

        Raises
        ------
        ValueError
            - If treatment_name not found in self.treatment_names
            - If treatment_idx out of range for the number of treatments

        Notes
        -----
        - The plot includes a marker showing where predicted uplift crosses zero (if applicable)
        - X-axis shows population fraction from 0 to 1 (ranked by predicted uplift)
        - Y-axis shows predicted uplift value
        - A horizontal line at y=0 helps identify positive vs negative predictions

        Examples
        --------
        **Example 1: Single-treatment model**

        >>> # Model with only one treatment arm
        >>> evaluator = UpliftExploreEvaluator("Control", "Treatment A")
        >>> tau = model.predict(test_df)  # shape: (n, 1) or (n, )
        >>> evaluator.plot_predicted_uplift(
        ...     tau=tau,
        ...     title="Treatment A Uplift Curve",
        ...     subtitle="Single-Treatment Model - Test Set"
        ... )

        **Example 2: Multi-treatment - best across all treatments (default)**

        >>> # Model with multiple treatment arms - show best uplift
        >>> evaluator = UpliftExploreEvaluator("Control", "discount", "free_shipping")
        >>> tau = model.predict(test_df)  # shape: (n, 2)
        >>> evaluator.plot_predicted_uplift(
        ...     tau=tau,
        ...     title="Best Uplift Across All Treatments",
        ...     subtitle="Offer model v1 - test set",
        ...     footnote_extra="Shows max uplift per individual"
        ... )

        **Example 3: Multi-treatment - specific treatment by name**

        >>> # Plot predicted uplift for "discount" only
        >>> evaluator.plot_predicted_uplift(
        ...     tau=tau,
        ...     treatment_name="discount",
        ...     title="Discount Uplift Curve",
        ...     subtitle="Offer model v1 | discount only"
        ... )

        **Example 4: Multi-treatment - specific treatment by index**

        >>> # Plot predicted uplift for second treatment (free shipping)
        >>> evaluator.plot_predicted_uplift(
        ...     tau=tau,
        ...     treatment_idx=1,  # 0-indexed: 0=discount, 1=free_shipping
        ...     title="Free Shipping Uplift Curve",
        ...     subtitle="Offer model v1 | free shipping only"
        ... )
        """
        if tau.shape[1] != len(self.treatment_names):
            raise ValueError("tau must have the same number of columns as treatment_names")

        # Determine number of arms and convert to numpy
        if isinstance(tau, pd.DataFrame):
            n_arms = tau.shape[1]
            tau_arr = tau.to_numpy(dtype=np.float32)
        else:
            tau_arr = np.asarray(tau, dtype=np.float32)
            n_arms = tau_arr.shape[1] if tau_arr.ndim == 2 else 1  # noqa: PLR2004

        # Determine what to plot
        if n_arms == 1:
            # Single treatment model
            tau_to_plot = tau_arr.flatten()
            treat_label = self.treatment_names[0] if self.treatment_names else "treatment"
            xlabel = (
                f"Population fraction ranked by predicted uplift for {treat_label} (high → low)"
            )
            ylabel = "Predicted Uplift"
        elif treatment_name is not None or treatment_idx is not None:
            # Multi-treatment: plot specific treatment
            if treatment_idx is None:
                if treatment_name not in self.treatment_names:
                    raise ValueError(
                        f"Treatment '{treatment_name}' not found. "
                        f"Available treatments: {self.treatment_names}"
                    )
                treatment_idx = self.treatment_names.index(treatment_name)

            if treatment_idx < 0 or treatment_idx >= n_arms:
                raise ValueError(
                    f"treatment_idx={treatment_idx} out of range. "
                    f"Model has {n_arms} treatment arms (indices 0-{n_arms - 1})"
                )

            tau_to_plot = tau_arr[:, treatment_idx]
            treat_label = self.treatment_names[treatment_idx]
            xlabel = (
                f"Population fraction ranked by predicted uplift for {treat_label} (high → low)"
            )
            ylabel = "Predicted Uplift"
        else:
            # Multi-treatment: plot best across all treatments (default)
            tau_to_plot = compute_best_uplift_among_treatments(tau_arr)
            treat_label = "best treatment"
            xlabel = "Population fraction ranked by model's best predicted uplift (high → low)"
            ylabel = "Best Predicted Uplift"

        # Create DataFrame and sort
        out = pd.DataFrame({"tau": tau_to_plot})
        out = out.sort_values("tau", ascending=False).reset_index(drop=True)

        # Plot
        fig, ax = plt.subplots(figsize=figsize, constrained_layout=False)
        x_pct = np.arange(1, len(out) + 1) / len(out)
        ax.plot(x_pct, out["tau"], linewidth=2)
        ax.axhline(0, color="black", linewidth=1, alpha=0.5)

        ax.set_xlim(0, 1)
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)

        fig.suptitle(title, fontsize=14, fontweight="bold", y=0.98)
        if subtitle:
            fig.text(0.5, 0.935, subtitle, ha="center", va="top", fontsize=10)

        ax.tick_params(axis="both", which="major", labelsize=9)
        ax.grid(True, alpha=0.3)

        plt.tight_layout(rect=[0, 0, 1, 0.90])

        # Add zero-crossing marker
        tau_vals = out["tau"].to_numpy()
        chg_idx = np.where(np.diff(np.signbit(tau_vals)))[0]

        if chg_idx.size:
            i = chg_idx[0]
            x0, x1 = x_pct[i], x_pct[i + 1]
            y0, y1 = tau_vals[i], tau_vals[i + 1]
            x_cross = x0 + (0 - y0) * (x1 - x0) / (y1 - y0)

            ax.scatter([x_cross], [0], s=160, zorder=5)

            ylo, yhi = ax.get_ylim()
            y_offset = 0.02 * (yhi - ylo)
            ax.annotate(
                f"Pred. uplift ≈ 0 at ~{x_cross * 100:.1f}th percentile",
                xy=(x_cross, 0),
                xytext=(x_cross, 0 + y_offset),
                ha="center",
                va="bottom",
                arrowprops=dict(arrowstyle="-", lw=1),
            )

        # Add footnote
        if n_arms == 1 or (treatment_name is not None or treatment_idx is not None):
            # Single treatment or specific treatment
            base_foot = dedent(f"""
            Predicted uplift for {treat_label}. Each individual ranked from highest to lowest
            predicted uplift on the horizontal axis. N = {len(out):,}
            """).strip()
        else:
            # Best across all treatments
            base_foot = dedent(f"""
            Predicted uplift for {treat_label} across all {len(self.treatment_names)} treatment
            arms for each individual, ranked from highest to lowest on the horizontal axis.
            N = {len(out):,}
            """).strip()

        if footnote_extra:
            if isinstance(footnote_extra, list | tuple):
                extra = "\n".join(s.strip() for s in footnote_extra if s is not None)
            else:
                extra = str(footnote_extra).strip()
            foot = f"{base_foot} {extra}" if extra else base_foot
        else:
            foot = base_foot

        try:
            _add_footnote_to_plot(fig, ax, foot, fontsize=9, gap_pts=8, color="0.35")
        except Exception:
            pass

        if save:
            fig.savefig(path, bbox_inches="tight")
        if show:
            plt.show()

    def compute_binned_treatment_mix(self, tau: NDArray | pd.DataFrame) -> pd.DataFrame:
        """
        Compute percent of recommended treatment by bin.

        Note: This function is most useful for multi-treatment uplift models where
        different treatments may be recommended for different individuals. For
        single-treatment models, all observations will be assigned to the same treatment.

        Parameters
        ----------
        tau : array-like or DataFrame, shape (n_samples, n_treatments)
            Predicted uplift (CATE) for each treatment vs control.
            Works with both single-treatment and multi-treatment models.

        Returns
        -------
        pd.DataFrame
            Pandas DataFrame with columns: bin, <treatment_1>, <treatment_2>, ...
            Values are fractions in [0,1] representing the proportion of each bin
            recommended for each treatment.
        """
        if tau.shape[1] != len(self.treatment_names):
            raise ValueError("tau must have the same number of columns as treatment_names")

        # Determine number of arms
        if isinstance(tau, pd.DataFrame):
            n_arms = tau.shape[1]
            tau_arr = tau.to_numpy(dtype=np.float32)
        else:
            tau_arr = np.asarray(tau, dtype=np.float32)
            n_arms = tau_arr.shape[1] if tau_arr.ndim == 2 else 1  # noqa: PLR2004

        if n_arms <= 1:
            warnings.warn(
                "Treatment mix plots are more informative for multi-treatment uplift models. "
                "With only one treatment, all observations will be assigned to the same treatment.",
                UserWarning,
                stacklevel=2,
            )

        # Compute best uplift and bins
        tau_best = compute_best_uplift(tau_arr)
        bins = assign_bins(pd.Series(tau_best), self.n_bins)
        recommended = self.get_recommended_treatment(tau_arr)

        # Create DataFrame
        df = pd.DataFrame({"bin": bins, "recommended_treatment": recommended})

        # % of rows in each bin where each treatment is recommended
        shares = (
            df.groupby("bin", observed=True)["recommended_treatment"]
            .value_counts(normalize=True)
            .rename("pct")
            .reset_index()
        )

        out = (
            shares.pivot(index="bin", columns="recommended_treatment", values="pct")
            .fillna(0.0)
            .reset_index()
        )
        out.columns.name = None

        # Reindex columns so all treatments appear (even if 0% in a bin)
        # Use treatment names if tau is a DataFrame, otherwise use column indices
        if isinstance(tau, pd.DataFrame):
            treatment_cols = list(tau.columns)
        else:
            treatment_cols = list(self.treatment_names)

        cols = ["bin", *treatment_cols]
        for c in treatment_cols:
            if c not in out.columns:
                out[c] = 0.0
        return out.reindex(columns=cols)

    def plot_binned_treatment_mix(  # noqa: PLR0915
        self,
        tau: NDArray | pd.DataFrame,
        title: str = "Recommended Treatment Mix by Bin",
        subtitle: str | None = None,
        footnote_extra: str | Sequence[str] | None = None,
        figsize: tuple[int] = (10, 6),
        show: bool = True,
        save: bool = False,
        path: str = "binned_treatment_mix.png",
    ) -> None:
        """
        Plot treatment recommendation mix by predicted uplift bin.

        Divides individuals into bins based on their predicted uplift and shows what proportion
        of each bin is recommended for each treatment. This is a stacked bar chart where each
        bar represents one bin and sums to 1.0 (100% of that bin).

        Note: This plot is most informative for multi-treatment uplift models where different
        treatments may be recommended for different individuals. For single-treatment models,
        all observations will be assigned to the same treatment, resulting in uniform bars.

        This plot helps answer questions like:
        - Are high-uplift bins dominated by one treatment recommendation?
        - How does the recommended treatment mix change across uplift bins?
        - Is the model recommending different treatments for different customer segments?

        Parameters
        ----------
        tau : array-like or DataFrame, shape (n_samples, n_treatments)
            Predicted uplift (CATE) for each treatment vs control.
            Works with both single-treatment and multi-treatment models.
            If DataFrame, columns should correspond to treatment names.
        title : str, default="Recommended Treatment Mix by Bin"
            Main title for the plot.
        subtitle : str, optional
            Subtitle displayed below the main title. Pass None to hide subtitle.
        footnote_extra : str or list of str, optional
            Additional text to append to the automatic footnote. Can be a string or list of strings.
        figsize : tuple[int], default=(10, 6)
            Figure size (width, height) in inches.
        show : bool, default=True
            Whether to display the plot using plt.show()
        save : bool, default=False
            Whether to save the plot to a file
        path : str, default="binned_treatment_mix.png"
            File path for saving the plot (only used if save=True)

        Returns
        -------
        None

        Notes
        -----
        - Each bar represents one uplift bin (from high predicted uplift to low)
        - Bars are stacked and sum to 1.0 (representing 100% of observations in that bin)
        - Colors correspond to different treatment recommendations
        - Bins are created by ranking individuals by their best predicted uplift
        - The number of bins is determined by self.n_bins (set when creating UpliftExploreEvaluator)
        - A warning will be issued for single-treatment models

        Examples
        --------
        >>> # Create evaluator with 10 bins
        >>> evaluator = UpliftExploreEvaluator("Control", "discount", "free_shipping", n_bins=10)
        >>>
        >>> # Predict uplift for test set
        >>> tau = model.predict(test_df)  # shape: (n, 2)
        >>>
        >>> # Plot treatment mix by bin
        >>> evaluator.plot_binned_treatment_mix(
        ...     tau=tau,
        ...     title="Treatment Recommendations",
        ...     subtitle="Offer model v1 - test set",
        ...     footnote_extra="Model recommends treatment based on highest predicted uplift"
        ... )
        """
        if tau.shape[1] != len(self.treatment_names):
            raise ValueError("tau must have the same number of columns as treatment_names")

        out = self.compute_binned_treatment_mix(tau)

        # Plot stacked bars
        x = np.arange(len(out))
        bottoms = np.zeros(len(out))

        fig, ax = plt.subplots(figsize=figsize)
        treatment_cols = [col for col in out.columns if col != "bin"]
        for col in treatment_cols:
            vals = out[col].to_numpy()
            ax.bar(x, vals, bottom=bottoms, label=col)
            bottoms += vals

        ax.set_ylim(0, 1)
        # Set y-axis tick labels
        yticks = ax.get_yticks()
        ax.set_yticks(yticks)
        ax.set_yticklabels([f"{tick:.1f}" for tick in yticks], fontsize=10)
        # Set x-axis ticks and labels - use actual bin numbers (1-based)
        bin_labels = out["bin"].to_numpy()  # bin numbers from assign_bins (1-based)
        ax.xaxis.set_major_locator(
            MaxNLocator(nbins=12, integer=True)
        )  # auto choose up to ~12 ticks
        ax.xaxis.set_major_formatter(
            FuncFormatter(
                lambda v, p: str(bin_labels[int(v)]) if 0 <= int(v) < len(bin_labels) else ""
            )
        )
        ax.set_xlabel("Bin", fontsize=10)
        ax.set_ylabel("Share of recommended treatment", fontsize=10)

        # Add title and subtitle
        fig.suptitle(title, fontsize=14, fontweight="bold", y=0.98)
        if subtitle:
            fig.text(0.5, 0.935, subtitle, ha="center", va="top", fontsize=10)

        ax.tick_params(axis="both", which="major", labelsize=9)

        # Make room for the outside legend
        fig.tight_layout(rect=[0, 0, 0.82, 1])

        # Legend
        leg = ax.legend(
            title="Treatment",
            loc="upper left",
            bbox_to_anchor=(1.02, 1),
            ncol=1,
            borderaxespad=0,
            frameon=True,
        )
        leg.get_frame().set_facecolor("none")  # transparent fill
        leg.get_frame().set_alpha(0)  # ensure no opacity
        leg.get_frame().set_edgecolor("none")  # optional: hide border

        # gridlines behind bars
        ax.set_axisbelow(True)
        ax.grid(True, axis="y", linestyle="--", linewidth=0.7, alpha=1)

        # Footnote
        base_foot = dedent(f"""
        Share of model-recommended treatment by predicted-uplift bin. Model recommends treatment
        based on highest predicted uplift. N = {len(tau):,} observations split evenly into
        {self.n_bins} bins
        """).strip()

        if footnote_extra:
            if isinstance(footnote_extra, list | tuple):
                extra = "\n".join(s.strip() for s in footnote_extra if s is not None)
            else:
                extra = str(footnote_extra).strip()
            foot = f"{base_foot} {extra}" if extra else base_foot
        else:
            foot = base_foot

        try:
            _add_footnote_to_plot(fig, ax, foot, fontsize=9, gap_pts=8, color="0.35")
        except Exception:
            pass  # don't fail the plot if footnote layout trips

        if save:
            fig.savefig(path, bbox_inches="tight")
        if show:
            plt.show()

    def compute_uplift(self, t: Series, y: Series, tau: NDArray) -> pd.DataFrame:
        """
        Compute uplift by bin for a multi-arm experiment.

        Parameters
        ----------
        t : Series
            Treatment assignment series (0=control, 1=treatment1, 2=treatment2, etc.)
        y : Series
            Outcome series (e.g., revenue, conversion)
        tau : NDArray, shape (n, m)
            Predicted uplift (CATE) for each treatment vs control

        Returns
        -------
        pd.DataFrame
            A summary DataFrame with actual uplift per user
        """
        if tau.shape[1] != len(self.treatment_names):
            raise ValueError("tau must have the same number of columns as treatment_names")

        df = pd.DataFrame({"t": t, "y": y})
        if isinstance(tau, pd.DataFrame):
            tau = tau.to_numpy(dtype=np.float32)

        # Add tau columns
        for i, _ in enumerate(self.treatment_names):
            df[f"tau_{i}"] = tau[:, i]

        df["tau_best"] = compute_best_uplift(tau)
        df["bin"] = assign_bins(df["tau_best"], self.n_bins)
        df["recommended_treatment"] = self.get_recommended_treatment(tau).to_numpy()

        for i, _ in enumerate(self.treatment_names):
            agg_df, assigned_bins = compute_binned_uplift(
                t,
                y,
                tau[:, i],
                control_name=self.control_name,
                treatment_name=self.treatment_names[i],
                n_bins=self.n_bins,
            )
            assigned_bins = assigned_bins.rename(f"bin_{i}")
            agg_df = agg_df.rename(
                columns={
                    self.control_name: "y_ctrl",
                    "bin": f"bin_{i}",
                    "uplift": f"tau_{i}_actual",
                    **{t: f"y_{i}" for i, t in enumerate(self.treatment_names)},
                }
            )
            df = df.join(assigned_bins)
            df = df.merge(
                agg_df[[f"tau_{i}_actual"]],
                left_on=assigned_bins.name,
                right_index=True,
                how="left",
            )

        df["tau_actual"] = pd.Series(np.nan, index=df.index, dtype=np.float32)

        for i, treatment_label in enumerate(self.treatment_names):
            mask = df["recommended_treatment"] == treatment_label
            uplift_col = f"tau_{i}_actual"
            df.loc[mask, "tau_actual"] = df.loc[mask, uplift_col].astype(np.float32)

        return df

    def compute_binned_uplift(self, t: Series, y: Series, tau: NDArray) -> pd.DataFrame:
        """
        Analyze the uplift by bin for a multi-arm experiment.

        Parameters
        ----------
        t : Series
            Treatment assignment series (0=control, 1=treatment1, 2=treatment2, etc.)
        y : Series
            Outcome series (e.g., revenue, conversion)
        tau : NDArray, shape (n, m)
            Predicted uplift (CATE) for each treatment vs control

        Returns
        -------
        pd.DataFrame
            A DataFrame with the mean outcome by bin and treatment (n_bins, 1)
        """
        eval_df = self.compute_uplift(t, y, tau)
        return eval_df.groupby(["bin"], observed=True)["tau_actual"].agg(mean="mean").reset_index()

    def _create_uplift_plot(
        self,
        results_df: pd.DataFrame,
        title: str,
        figsize: tuple[int],
        add_footnote: bool = False,
        total_observations: int | None = None,
    ) -> plt.Axes:
        """Create a standardized uplift plot from results DataFrame.

        Parameters
        ----------
        results_df : pd.DataFrame
            Pandas DataFrame with 'mean' column containing uplift values
        title : str
            Title for the plot
        figsize : tuple[int]
            Figure size
        add_footnote : bool, default=False
            Whether to add a footnote with observation count
        total_observations : int, optional
            Total number of observations for footnote

        Returns
        -------
        plt.Axes
        """
        colors = pd.Series("tab:orange", index=results_df.index)
        colors[results_df["mean"] >= 0] = "tab:green"
        colors[results_df["mean"] < 0] = "tab:red"

        # Create plot
        fig, ax = plt.subplots(figsize=figsize)
        ax.bar(results_df.index.astype(str), results_df["mean"], color=colors.tolist())
        ax.axhline(0, color="black", linestyle="-", linewidth=1, alpha=1)

        ax.set_title(title)
        ax.set_xlabel("Binned Score (model's uplift predictions ranked high → low)", fontsize=10)
        ax.set_ylabel("Actual Uplift Per User (from experiment)", fontsize=10)

        # Format y-axis with dollar signs
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"${x:,.2f}" if x != 0 else "$0"))

        # Style the plot
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, which="major", linewidth=0.8, alpha=0.35)
        ax.tick_params(axis="both", which="major", labelsize=9)

        # Add footnote if requested
        if add_footnote and total_observations is not None:
            try:
                fig = ax.get_figure()
                plt.tight_layout()
                footnote_text = dedent(f"""
                    In this graph, there are {total_observations:,}
                    observations split into {self.n_bins} bins.
                    """).strip()
                _add_footnote_to_plot(fig, ax, footnote_text, fontsize=9, gap_pts=8)
            except Exception:
                # If we can't add footnote (e.g., in subplot), just continue
                pass

        return ax

    def plot_binned_uplift(
        self,
        t: Series,
        y: Series,
        tau: NDArray,
        title: str = "Actual Uplift by Bins",
        subtitle: str | None = None,
        footnote_extra: str | Sequence[str] | None = None,
        figsize: tuple[int] = (10, 6),
        show: bool = True,
        save: bool = False,
        path: str = "uplift_bins.png",
    ) -> plt.Axes:
        """
        Plot actual uplift by predicted uplift bins.

        This function bins individuals by their predicted uplift and shows the actual
        observed uplift for each bin. This helps validate model performance by comparing
        predicted vs actual uplift patterns.

        Parameters
        ----------
        t : Series
            Treatment assignment series (values should match control_name and treatment_names)
        y : Series
            Outcome series (e.g., revenue, conversion)
        tau : NDArray, shape (n_samples, n_treatments)
            Predicted uplift (CATE) for each treatment vs control
        title : str, default="Actual Uplift by Bins"
            Main title for the plot
        subtitle : str, optional
            Subtitle displayed below the main title. Pass None to hide subtitle.
        footnote_extra : str or list of str, optional
            Additional text to append to the automatic footnote. Can be a string or list of strings.
        figsize : tuple[int], default=(10, 6)
            Figure size (width, height) in inches
        show : bool, default=True
            Whether to display the plot using plt.show()
        save : bool, default=False
            Whether to save the plot to a file
        path : str, default="uplift_bins.png"
            File path for saving the plot (only used if save=True)

        Returns
        -------
        plt.Axes
            The axes object of the plot

        Examples
        --------
        >>> evaluator = UpliftExploreEvaluator("Control", "Treatment A", "Treatment B", n_bins=10)
        >>> evaluator.plot_binned_uplift(
        ...     t=test_df["treatment"],
        ...     y=test_df["outcome"],
        ...     tau=predicted_tau,
        ...     title="Model Performance: Actual Uplift by Bin",
        ...     save=True,
        ...     path="uplift_validation.png"
        ... )
        """
        if tau.shape[1] != len(self.treatment_names):
            raise ValueError("tau must have the same number of columns as treatment_names")

        results_df = self.compute_binned_uplift(t, y, tau)
        ax = self._create_uplift_plot(
            results_df, title, figsize, add_footnote=True, total_observations=len(t)
        )

        # Add subtitle if provided
        if subtitle is not None:
            ax.set_title(subtitle, fontsize=10, pad=10, loc="center")

        # Add footnote if provided
        if footnote_extra is not None:
            try:
                fig = ax.get_figure()
                if isinstance(footnote_extra, str):
                    footnote_text = footnote_extra
                else:
                    footnote_text = " ".join(footnote_extra)
                _add_footnote_to_plot(fig, ax, footnote_text)
            except Exception:
                pass

        if save:
            ax.get_figure().savefig(path, bbox_inches="tight")
        if show:
            plt.show()

        return ax

    @staticmethod
    def _drop_missing_tau(t: Series, y: Series, tau: NDArray) -> tuple[Series, Series, NDArray]:
        """Drop rows where predicted uplift (tau) contains NaN values.

        Parameters
        ----------
        t : Series
            Treatment assignment series.
        y : Series
            Outcome series.
        tau : NDArray
            Predicted uplift array (1-D or 2-D).

        Returns
        -------
        tuple[Series, Series, NDArray]
            Filtered (t, y, tau) with NaN-tau rows removed.
        """
        tau_arr = np.asarray(tau, dtype=np.float64)
        nan_mask = np.isnan(tau_arr).any(axis=1) if tau_arr.ndim > 1 else np.isnan(tau_arr)
        n_missing = int(nan_mask.sum())

        if n_missing > 0:
            n_total = len(tau_arr)
            warnings.warn(
                f"Dropped {n_missing} out of {n_total} observations "
                f"due to missing predicted uplift (tau).",
                UserWarning,
                stacklevel=3,
            )
            keep = ~nan_mask
            t = t.iloc[keep.nonzero()[0]].reset_index(drop=True)
            y = y.iloc[keep.nonzero()[0]].reset_index(drop=True)
            tau = (
                tau_arr[keep]
                if not isinstance(tau, pd.DataFrame)
                else tau.iloc[keep.nonzero()[0]].reset_index(drop=True)
            )

        return t, y, tau

    def compute_binned_actual_uplift(  # noqa: C901, PLR0912, PLR0915
        self,
        t: Series,
        y: Series,
        tau: NDArray,
        treatment_name: str | None = None,
        treatment_idx: int | None = None,
        return_se: bool = False,
    ) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
        """
        Compute actual observed uplift by bin for the recommended treatments.

        This function bins individuals by their predicted uplift, then calculates the
        actual observed uplift for each treatment within each bin. The final combined
        uplift is a weighted average of individual treatment uplifts, weighted by the
        proportion of people recommended for each treatment in that bin.

        Parameters
        ----------
        t : Series
            Treatment assignment series (values should match control_name and treatment_names)
        y : Series
            Outcome series (e.g., revenue, conversion)
        tau : NDArray, shape (n_samples, n_treatments)
            Predicted uplift (CATE) for each treatment vs control
        treatment_name : str, optional
            Name of specific treatment to analyze. If provided, only analyzes this treatment.
            Cannot be used with treatment_idx.
        treatment_idx : int, optional
            Index of specific treatment to analyze (0-based). If provided, only analyzes
            this treatment. Cannot be used with treatment_name.
        return_se : bool, default=False
            If True, also returns a DataFrame with standard errors for each uplift estimate.
            Standard errors are computed as: SE = sqrt(var_t/n_t + var_c/n_c) where var_t
            and var_c are the variances in treatment/control groups, n_t and n_c are sizes.

        Returns
        -------
        pd.DataFrame or tuple[pd.DataFrame, pd.DataFrame]
            If ``return_se=False`` (default), returns a single DataFrame with
            uplift estimates.

            If ``return_se=True``, returns a tuple ``(uplift_df, se_df)`` where
            ``uplift_df`` contains uplift estimates and ``se_df`` contains
            matching standard errors.

            For **multi-treatment** models the uplift DataFrame contains columns
            ``bin``, ``uplift_<treatment>``, ``weight_<treatment>`` (per treatment),
            and ``combined_uplift``. The SE DataFrame contains ``bin``,
            ``se_<treatment>`` (per treatment), and ``se_combined``.

            For **single-treatment** models the uplift DataFrame contains
            ``bin`` and ``uplift``. The SE DataFrame contains ``bin`` and ``se``.

        Notes
        -----
        - Bins are created based on tau_best (highest predicted uplift)
        - Uplift for each treatment is calculated only among individuals recommended that treatment
        - Combined uplift uses recommendation proportions as weights
        - Standard errors account for sampling variability in both treatment and control groups
        - For combined uplift, SE is computed as: sqrt(sum((weight_i * SE_i)^2))
        - For single-treatment models, output columns are simplified for clarity
        - This helps validate whether the model's treatment recommendations lead to actual uplift

        Examples
        --------
        >>> evaluator = UpliftExploreEvaluator("Control", "Treatment A", "Treatment B", n_bins=10)
        >>> # Get uplift estimates only
        >>> results = evaluator.compute_binned_actual_uplift(
        ...     t=test_df["treatment"],
        ...     y=test_df["outcome"],
        ...     tau=predicted_tau
        ... )
        >>>
        >>> # Get uplift estimates with standard errors
        >>> uplift_df, se_df = evaluator.compute_binned_actual_uplift(
        ...     t=test_df["treatment"],
        ...     y=test_df["outcome"],
        ...     tau=predicted_tau,
        ...     return_se=True
        ... )
        >>> print("Uplift:", uplift_df["combined_uplift"].iloc[0])
        >>> print("SE:", se_df["se_combined"].iloc[0])
        """
        if tau.shape[1] != len(self.treatment_names):
            raise ValueError("tau must have the same number of columns as treatment_names")

        # Drop observations with missing predicted uplift
        t, y, tau = self._drop_missing_tau(t, y, tau)

        # Convert tau to numpy array if needed
        if isinstance(tau, pd.DataFrame):
            tau_arr = tau.to_numpy(dtype=np.float32)
        else:
            tau_arr = np.asarray(tau, dtype=np.float32)

        # Handle specific treatment selection
        if treatment_name is not None and treatment_idx is not None:
            raise ValueError("Cannot specify both treatment_name and treatment_idx")

        if treatment_name is not None:
            if treatment_name not in self.treatment_names:
                raise ValueError(
                    f"treatment_name='{treatment_name}' not found in treatment_names. "
                    f"Available treatments: {self.treatment_names}"
                )
            treatment_idx = self.treatment_names.index(treatment_name)

        if treatment_idx is not None:
            n_arms = tau_arr.shape[1] if tau_arr.ndim == 2 else 1  # noqa: PLR2004
            if treatment_idx < 0 or treatment_idx >= n_arms:
                raise ValueError(
                    f"treatment_idx={treatment_idx} out of range. "
                    f"Model has {n_arms} treatment arms (indices 0-{n_arms - 1})"
                )
            # Select only the specified treatment
            tau_arr = tau_arr[:, treatment_idx : treatment_idx + 1]
            treatments_to_analyze = [self.treatment_names[treatment_idx]]
        else:
            treatments_to_analyze = list(self.treatment_names)

        is_single_treatment = len(treatments_to_analyze) == 1

        # Compute tau_best and assign bins
        # For single-treatment analysis, use raw predicted uplift (no clip at 0)
        # so that negative predictions are ranked meaningfully across lower bins.
        if is_single_treatment:
            tau_best = compute_best_uplift_among_treatments(tau_arr)
        else:
            tau_best = compute_best_uplift(tau_arr)
        bins = assign_bins(pd.Series(tau_best), self.n_bins)

        # Get recommended treatment for each individual
        # For specific treatment selection, all individuals are "recommended" that treatment
        if treatment_name is not None or treatment_idx is not None:
            recommended = pd.Series([treatments_to_analyze[0]] * len(tau_arr))
        else:
            recommended = self.get_recommended_treatment(tau_arr)

        # Create working DataFrame
        df = pd.DataFrame(
            {"bin": bins, "t": t.values, "y": y.values, "recommended_treatment": recommended}
        )

        # Initialize results list
        results = []
        se_results = [] if return_se else None

        # Process each bin
        for bin_num in range(1, self.n_bins + 1):
            bin_mask = df["bin"] == bin_num
            bin_data = df[bin_mask]

            if len(bin_data) == 0:
                continue

            row = {"bin": bin_num}
            se_row = {"bin": bin_num} if return_se else None
            treatment_uplifts = []
            treatment_weights = []
            treatment_ses = []

            # Calculate uplift for each treatment
            for treat_name in treatments_to_analyze:
                # Filter to individuals recommended this treatment in this bin
                recommended_mask = bin_data["recommended_treatment"] == treat_name
                recommended_data = bin_data[recommended_mask]

                if len(recommended_data) == 0:
                    if not is_single_treatment:
                        row[f"uplift_{treat_name}"] = np.nan
                        row[f"weight_{treat_name}"] = 0.0
                        if return_se:
                            se_row[f"se_{treat_name}"] = np.nan
                    continue

                # Calculate weight (proportion recommended this treatment)
                weight = len(recommended_data) / len(bin_data)
                if not is_single_treatment:
                    row[f"weight_{treat_name}"] = weight

                # Get outcomes for those who received this treatment
                treatment_mask = recommended_data["t"] == treat_name
                treatment_outcomes = recommended_data[treatment_mask]["y"]

                # Get outcomes for those who received control (but were recommended this treatment)
                control_mask = recommended_data["t"] == self.control_name
                control_outcomes = recommended_data[control_mask]["y"]

                # Calculate uplift and standard error
                if len(treatment_outcomes) > 0 and len(control_outcomes) > 0:
                    uplift = treatment_outcomes.mean() - control_outcomes.mean()
                    if not is_single_treatment:
                        row[f"uplift_{treat_name}"] = uplift
                    treatment_uplifts.append(uplift)
                    treatment_weights.append(weight)

                    # Calculate standard error for uplift
                    if return_se:
                        n_t = len(treatment_outcomes)
                        n_c = len(control_outcomes)
                        var_t = treatment_outcomes.var(ddof=1) if n_t > 1 else 0
                        var_c = control_outcomes.var(ddof=1) if n_c > 1 else 0
                        se = np.sqrt(var_t / n_t + var_c / n_c)
                        if not is_single_treatment:
                            se_row[f"se_{treat_name}"] = se
                        treatment_ses.append(se)
                elif not is_single_treatment:
                    row[f"uplift_{treat_name}"] = np.nan
                    if return_se:
                        se_row[f"se_{treat_name}"] = np.nan

            # Calculate combined uplift as weighted average
            if len(treatment_uplifts) > 0:
                # Normalize weights to sum to 1 (in case of missing data)
                total_weight = sum(treatment_weights)
                if total_weight > 0:
                    normalized_weights = [w / total_weight for w in treatment_weights]
                    combined = sum(u * w for u, w in zip(treatment_uplifts, normalized_weights))
                    row["combined_uplift"] = combined

                    # Calculate combined SE using weighted SE formula
                    if return_se and len(treatment_ses) > 0:
                        combined_se = np.sqrt(
                            sum((w * se) ** 2 for w, se in zip(normalized_weights, treatment_ses))
                        )
                        se_row["se_combined"] = combined_se
                else:
                    row["combined_uplift"] = np.nan
                    if return_se:
                        se_row["se_combined"] = np.nan
            else:
                row["combined_uplift"] = np.nan
                if return_se:
                    se_row["se_combined"] = np.nan

            results.append(row)
            if return_se:
                se_results.append(se_row)

        # Create results DataFrame
        results_df = pd.DataFrame(results)

        # For single treatment, rename "combined_uplift" to just "uplift" for clarity
        if is_single_treatment and "combined_uplift" in results_df.columns:
            results_df = results_df.rename(columns={"combined_uplift": "uplift"})

        if return_se:
            se_df = pd.DataFrame(se_results)
            # Rename SE column for single treatment
            if is_single_treatment and "se_combined" in se_df.columns:
                se_df = se_df.rename(columns={"se_combined": "se"})
            return results_df, se_df
        return results_df

    def plot_binned_actual_uplift(  # noqa: PLR0915, C901, PLR0912
        self,
        t: Series,
        y: Series,
        tau: NDArray,
        treatment_name: str | None = None,
        treatment_idx: int | None = None,
        title: str = "Actual Uplift by Bins",
        subtitle: str | None = None,
        footnote_extra: str | Sequence[str] | None = None,
        show_ci: bool = True,
        confidence_level: float = 0.95,
        metric_format: str = "currency",
        figsize: tuple[int] = (10, 6),
        show: bool = True,
        save: bool = False,
        path: str = "binned_actual_uplift.png",
    ) -> plt.Axes:
        """
        Plot actual observed uplift by bin for the recommended treatments.

        This function bins individuals by their predicted uplift, then calculates the
        actual observed uplift for each treatment within each bin. The final combined
        uplift is a weighted average of individual treatment uplifts, weighted by the
        proportion of people recommended for each treatment in that bin.

        Parameters
        ----------
        t : Series
            Treatment assignment series (values should match control_name and treatment_names)
        y : Series
            Outcome series (e.g., revenue, conversion)
        tau : NDArray, shape (n_samples, n_treatments)
            Predicted uplift (CATE) for each treatment vs control
        treatment_name : str, optional
            Name of specific treatment to plot. If provided, only plots this treatment.
            Cannot be used with treatment_idx.
        treatment_idx : int, optional
            Index of specific treatment to plot (0-based). If provided, only plots this treatment.
            Cannot be used with treatment_name.
        title : str, default="Actual Uplift by Bins"
            Main title for the plot
        subtitle : str, optional
            Subtitle displayed below the main title
        footnote_extra : str or list of str, optional
            Additional text to append to the automatic footnote
        show_ci : bool, default=True
            Whether to show confidence interval error bars on the plot.
            If True, also affects bar coloring based on whether CI crosses zero.
        confidence_level : float, default=0.95
            Confidence level for error bars (e.g., 0.95 for 95% confidence intervals).
            Only used if show_ci=True. Confidence intervals computed: CI = mean ± z * SE.
        metric_format : str, default="number"
            Format for y-axis values: "currency" for dollar amounts, "number" for plain values
        figsize : tuple[int], default=(10, 6)
            Figure size (width, height)
        show : bool, default=True
            Whether to display the plot using plt.show()
        save : bool, default=False
            Whether to save the plot to a file
        path : str, default="binned_actual_uplift.png"
            File path for saving the plot (only used if save=True)

        Returns
        -------
        ax : plt.Axes
            The axes of the plot

        Notes
        -----
        - Bins are created based on tau_best (highest predicted uplift)
        - Uplift for each treatment is calculated only among individuals recommended that treatment
        - Combined uplift uses recommendation proportions as weights
        - Bar coloring when ``show_ci=True``: green if CI entirely above 0
          (stat. sig. positive), red if CI entirely below 0 (stat. sig. negative),
          orange if CI crosses 0 (not significant).
        - Bar coloring when ``show_ci=False``: green if point estimate >= 0,
          red if point estimate < 0.
        - Error bars show confidence intervals based on standard errors of the uplift estimates
        - Standard errors account for sampling variability within treatment and control groups
        - For combined uplift, standard errors are computed using the weighted combination formula
        - This helps validate whether the model's treatment recommendations lead to actual uplift

        Examples
        --------
        >>> evaluator = UpliftExploreEvaluator("Control", "Treatment A", "Treatment B", n_bins=10)
        >>> # Default: 95% confidence intervals
        >>> evaluator.plot_binned_actual_uplift(
        ...     t=test_df["treatment"],
        ...     y=test_df["outcome"],
        ...     tau=predicted_tau,
        ...     title="Actual Uplift by Predicted Uplift Bin",
        ...     subtitle="Test Set Results"
        ... )
        >>>
        >>> # Custom confidence level: 99% CI
        >>> evaluator.plot_binned_actual_uplift(
        ...     t=test_df["treatment"],
        ...     y=test_df["outcome"],
        ...     tau=predicted_tau,
        ...     confidence_level=0.99,
        ...     title="Actual Uplift with 99% Confidence Intervals"
        ... )
        >>>
        >>> # Analyze specific treatment only
        >>> evaluator.plot_binned_actual_uplift(
        ...     t=test_df["treatment"],
        ...     y=test_df["outcome"],
        ...     tau=predicted_tau,
        ...     treatment_name="Treatment A",
        ...     title="Treatment A: Actual Uplift by Bin"
        ... )
        >>>
        >>> # Without confidence intervals (faster, simpler coloring)
        >>> evaluator.plot_binned_actual_uplift(
        ...     t=test_df["treatment"],
        ...     y=test_df["outcome"],
        ...     tau=predicted_tau,
        ...     show_ci=False,
        ...     title="Actual Uplift by Bin (No CI)"
        ... )
        """
        if tau.shape[1] != len(self.treatment_names):
            raise ValueError("tau must have the same number of columns as treatment_names")

        # Drop observations with missing predicted uplift
        t, y, tau = self._drop_missing_tau(t, y, tau)

        # Get the computed results, with standard errors only if needed
        if show_ci:
            results_df, se_df = self.compute_binned_actual_uplift(
                t,
                y,
                tau,
                treatment_name=treatment_name,
                treatment_idx=treatment_idx,
                return_se=True,
            )

            # Determine which uplift and SE columns to use
            uplift_col = "uplift" if "uplift" in results_df.columns else "combined_uplift"
            se_col = "se" if "se" in se_df.columns else "se_combined"

            # Calculate confidence intervals using z-score
            from scipy import stats

            z_score = stats.norm.ppf((1 + confidence_level) / 2)
            ci_lower = results_df[uplift_col] - z_score * se_df[se_col]
            ci_upper = results_df[uplift_col] + z_score * se_df[se_col]
        else:
            results_df = self.compute_binned_actual_uplift(
                t,
                y,
                tau,
                treatment_name=treatment_name,
                treatment_idx=treatment_idx,
                return_se=False,
            )
            uplift_col = "uplift" if "uplift" in results_df.columns else "combined_uplift"
            ci_lower = None
            ci_upper = None

        # Determine what was analyzed for axis labels
        # Check if this is a single-treatment scenario
        n_treatments = len(self.treatment_names)
        is_specific_treatment = treatment_name is not None or treatment_idx is not None

        if is_specific_treatment or n_treatments == 1:
            # Single treatment or specific treatment selected
            if treatment_name is not None:
                ranking_label = f"Ranked by predicted uplift for {treatment_name} (high → low)"
            elif treatment_idx is not None:
                treat_label = self.treatment_names[treatment_idx]
                ranking_label = f"Ranked by predicted uplift for {treat_label} (high → low)"
            else:
                # Single treatment model - just say "Ranked by predicted uplift"
                ranking_label = "Ranked by predicted uplift (high → low)"
        else:
            # Multi-treatment model analyzing all treatments
            ranking_label = "Ranked by best predicted uplift across all treatments (high → low)"

        # Determine bar colors based on CI bounds (if available) or point estimates
        if show_ci:
            # Color based on whether CI crosses zero
            colors = pd.Series("tab:orange", index=results_df.index)  # overlaps 0
            colors[ci_lower > 0] = "tab:green"  # CI entirely > 0 (stat. sig. positive)
            colors[ci_upper < 0] = "tab:red"  # CI entirely < 0 (stat. sig. negative)
        else:
            # Color based on point estimate sign
            colors = pd.Series("tab:orange", index=results_df.index)
            colors[results_df[uplift_col] >= 0] = "tab:green"
            colors[results_df[uplift_col] < 0] = "tab:red"

        # Create bar chart
        fig, ax = plt.subplots(figsize=figsize)

        x_positions = np.arange(len(results_df))
        ax.bar(x_positions, results_df[uplift_col], color=colors.tolist())

        # Add error bars for confidence intervals (if requested)
        if show_ci:
            uplift_values = results_df[uplift_col].values
            errors_lower = uplift_values - ci_lower.values
            errors_upper = ci_upper.values - uplift_values
            errors = np.array([errors_lower, errors_upper])

            ax.errorbar(
                x_positions,
                uplift_values,
                yerr=errors,
                fmt="none",
                ecolor="black",
                elinewidth=1.5,
                capsize=4,
                capthick=1.5,
                zorder=3,
            )

        ax.set_xticks(x_positions)
        ax.set_xticklabels(results_df["bin"].astype(str))
        ax.axhline(y=0, color="black", linestyle="-", linewidth=1, alpha=1)

        ax.set_xlabel(f"Bin ({ranking_label})", fontsize=10)
        ax.set_ylabel("Actual Uplift (from experiment)", fontsize=10)
        ax.tick_params(axis="both", which="major", labelsize=9)

        # Format y-axis with dollar sign and proper decimals for currency
        if metric_format == "currency":
            from matplotlib.ticker import FuncFormatter

            def y_axis_formatter(value, pos):
                prefix = "$"
                # Always show at most 2 decimal places for currency
                return f"{prefix}{value:,.2f}"

            ax.yaxis.set_major_formatter(FuncFormatter(y_axis_formatter))

        ax.grid(True, axis="y", linestyle="--", linewidth=0.7, alpha=0.7)
        ax.set_axisbelow(True)

        # Add title and subtitle
        fig.suptitle(title, fontsize=14, fontweight="bold", y=0.98)
        if subtitle:
            fig.text(0.5, 0.935, subtitle, ha="center", va="top", fontsize=10)

        plt.tight_layout(rect=[0, 0.05, 1, 0.96])

        # Add footnote
        n_obs = len(t)

        # Determine if this is single-treatment or multi-treatment scenario
        n_treatments = len(self.treatment_names)
        is_single_treatment = (
            treatment_name is not None or treatment_idx is not None or n_treatments == 1
        )

        if show_ci:
            ci_pct = int(confidence_level * 100)
            if is_single_treatment:
                # Single treatment: simple difference in means
                base_foot = dedent(f"""
                Average observed uplift per bin.
                Error bars show {ci_pct}% confidence intervals.
                N = {n_obs:,} observations split into {self.n_bins} bins
                """).strip()
            else:
                # Multi-treatment: weighted average across treatments
                base_foot = dedent(f"""
                Actual uplift by bin, computed as weighted average across treatments where
                weights are the model's treatment recommendations.
                Error bars show {ci_pct}% confidence intervals.
                N = {n_obs:,} observations split into {self.n_bins} bins
                """).strip()
        elif is_single_treatment:
            # Single treatment: simple difference in means
            base_foot = dedent(f"""
                Average observed uplift per bin.
                N = {n_obs:,} observations split into {self.n_bins} bins
                """).strip()
        else:
            # Multi-treatment: weighted average across treatments
            base_foot = dedent(f"""
                Uplift by predicted uplift bin (ranked by best predicted uplift), weighted by
                the model's treatment recommendations.
                N = {n_obs:,} observations split into {self.n_bins} bins
                """).strip()

        if footnote_extra:
            if isinstance(footnote_extra, list | tuple):
                extra = "\n".join(s.strip() for s in footnote_extra if s is not None)
            else:
                extra = str(footnote_extra).strip()
            foot = f"{base_foot} {extra}" if extra else base_foot
        else:
            foot = base_foot

        try:
            _add_footnote_to_plot(fig, ax, foot, fontsize=9, gap_pts=8, color="0.35")
        except Exception:
            pass

        if save:
            fig.savefig(path, bbox_inches="tight")

        if show:
            plt.show()

        return ax

    def compute_cumulative_gain_table(  # noqa: PLR0915
        self,
        t: Series,
        y: Series,
        tau: NDArray,
        treatment_name: str | None = None,
        treatment_idx: int | None = None,
        population_size: int = 1,
        return_se: bool = False,
    ) -> pd.DataFrame | tuple[pd.DataFrame, pd.Series]:
        """
        Compute cumulative gain table by predicted uplift bin.

        This function bins individuals by their best predicted uplift, then calculates
        cumulative incremental gains across bins. The cumulative gain represents the
        total uplift achieved by targeting individuals in the top N bins.

        Parameters
        ----------
        t : Series
            Treatment assignment series (values should match control_name and treatment_names)
        y : Series
            Outcome series (e.g., revenue, conversion)
        tau : NDArray, shape (n_samples, n_treatments)
            Predicted uplift (CATE) for each treatment vs control
        treatment_name : str, optional
            Name of specific treatment to analyze. If provided, only analyzes this treatment.
            Cannot be used with treatment_idx.
        treatment_idx : int, optional
            Index of specific treatment to analyze (0-based). If provided, only analyzes
            this treatment. Cannot be used with treatment_name.
        population_size : int, default=1
            Target population size to scale the gains to. Default is 1 (per-person impact).
            Set to a larger number to project total impact. For example, if your test
            data has 10,000 observations, and you set population_size=1,000,000, the gains will
            be scaled up 100x to show the projected impact on 1 million customers.
        return_se : bool, default=False
            If True, also returns standard errors for cumulative gains. Returns a tuple
            (DataFrame, Series) where Series has SEs for cum_incremental_uplift.

        Returns
        -------
        pd.DataFrame or tuple[pd.DataFrame, pd.Series]
            If ``return_se=False``, returns a DataFrame with columns ``bin``,
            ``bin_n``, ``total_n``, ``coverage``, ``uplift``,
            ``total_incremental_uplift``, ``total_incremental_uplift_scaled``,
            and ``cum_incremental_uplift``.

            If ``return_se=True``, returns a tuple ``(DataFrame, Series)`` where
            the Series contains standard errors for ``cum_incremental_uplift``.

        Notes
        -----
        - Bins are created based on tau_best (highest predicted uplift)
        - Incremental gain for a bin = (uplift per person) * (number of people in bin)
        - Cumulative gain = sum of incremental gains from bin 1 to current bin
        - All gains are scaled: gain_scaled = gain * (population_size / test_size)
        - With population_size=1 (default): Shows per-person impact
        - With population_size=N: Shows total impact projected to N customers
        - This helps answer: "What total uplift do I get by targeting the top X% of customers?"
        - With large population_size: "What's the total revenue impact if I deploy to N customers?"

        Examples
        --------
        >>> evaluator = UpliftExploreEvaluator("Control", "Treatment A", "Treatment B", n_bins=10)
        >>> # Get per-person gains (default)
        >>> cg_table = evaluator.compute_cumulative_gain_table(
        ...     t=test_df["treatment"],
        ...     y=test_df["outcome"],
        ...     tau=predicted_tau
        ... )
        >>> print(cg_table[["bin", "coverage", "cum_incremental_uplift"]])
        >>> print(f"Per-person uplift: ${cg_table['cum_incremental_uplift'].max():.2f}")
        >>>
        >>> # Project gains to 1 million customer population
        >>> cg_table_scaled = evaluator.compute_cumulative_gain_table(
        ...     t=test_df["treatment"],
        ...     y=test_df["outcome"],
        ...     tau=predicted_tau,
        ...     population_size=1_000_000
        ... )
        >>> max_uplift = cg_table_scaled['cum_incremental_uplift'].max()
        >>> print(f"Total revenue impact on 1M customers: ${max_uplift:,.0f}")
        """
        # Convert tau to numpy array if needed
        if isinstance(tau, pd.DataFrame):
            tau_arr = tau.to_numpy(dtype=np.float32)
        else:
            tau_arr = np.asarray(tau, dtype=np.float32)

        # Bin on tau_best (best predicted uplift)
        tau_best = compute_best_uplift(tau_arr)
        bin_idx = assign_bins(pd.Series(tau_best), self.n_bins)
        bin_counts = pd.Series(bin_idx).value_counts().sort_index()
        bin_df = pd.DataFrame({"bin": bin_counts.index.astype(int), "bin_n": bin_counts.values})
        bin_df["total_n"] = bin_df["bin_n"].sum()
        bin_df["coverage"] = bin_df["bin_n"].cumsum() / bin_df["total_n"]

        # Get per-bin uplifts from compute_binned_actual_uplift (with SE if requested)
        if return_se:
            res, se_res = self.compute_binned_actual_uplift(
                t,
                y,
                tau,
                treatment_name=treatment_name,
                treatment_idx=treatment_idx,
                return_se=True,
            )
        else:
            res = self.compute_binned_actual_uplift(
                t,
                y,
                tau,
                treatment_name=treatment_name,
                treatment_idx=treatment_idx,
                return_se=False,
            )

        # Auto-detect the uplift metric column
        if "combined_uplift" in res.columns:
            metric_col = "combined_uplift"
            se_col = "se_combined" if return_se else None
        elif "uplift" in res.columns:
            metric_col = "uplift"
            se_col = "se" if return_se else None
        else:
            raise ValueError(
                f"No uplift column found in data. Available columns: {res.columns.tolist()}"
            )

        # Select relevant columns
        res_slim = res[["bin", metric_col]].copy()

        # Merge and compute cumulative gain fields
        cg = (
            pd.merge(bin_df, res_slim, on="bin", how="left")
            .sort_values("bin")
            .reset_index(drop=True)
        )

        # Calculate scaling factor
        test_size = cg["total_n"].iloc[0]
        scaling = population_size / test_size

        # Incremental gain = uplift per person * number of people in bin
        inc = cg[metric_col] * cg["bin_n"]
        cg["total_incremental_uplift"] = inc
        cg["total_incremental_uplift_scaled"] = inc * scaling
        # Cumulative gain = running sum of scaled incremental gains
        cg["cum_incremental_uplift"] = cg["total_incremental_uplift_scaled"].cumsum()

        if return_se:
            # Compute standard errors for cumulative gains
            # SE for incremental gain in each bin
            se_incremental = se_res[se_col].values * cg["bin_n"].values * scaling
            # SE for cumulative gain = sqrt(sum of squared SEs)
            se_cumulative = pd.Series(
                [np.sqrt(np.sum(se_incremental[: i + 1] ** 2)) for i in range(len(se_incremental))],
                index=cg.index,
            )
            return cg, se_cumulative
        return cg

    def plot_cumulative_gain_curve(  # noqa: PLR0915, C901, PLR0912, PLR0913
        self,
        t: Series,
        y: Series,
        tau: NDArray,
        treatment_name: str | None = None,
        treatment_idx: int | None = None,
        population_size: int = 1,
        title: str = "Cumulative Incremental Gain",
        subtitle: str | None = None,
        footnote_extra: str | Sequence[str] | None = None,
        metric_format: str = "currency",
        show_ci: bool = True,
        confidence_level: float = 0.95,
        show_summary_box: bool = True,
        figsize: tuple[int] = (10, 6),
        show: bool = True,
        save: bool = False,
        path: str | None = None,
    ) -> None:
        """
        Plot cumulative incremental gain curve by population coverage.

        This plot shows the total uplift achieved by targeting individuals in order
        of their predicted uplift (highest to lowest). The x-axis represents the
        fraction of the population targeted, and the y-axis shows the cumulative
        uplift achieved.

        Parameters
        ----------
        t : Series
            Treatment assignment series (values should match control_name and treatment_names)
        y : Series
            Outcome series (e.g., revenue, conversion)
        tau : NDArray, shape (n_samples, n_treatments)
            Predicted uplift (CATE) for each treatment vs control
        treatment_name : str, optional
            Name of specific treatment to plot. If provided, only plots this treatment.
            Cannot be used with treatment_idx.
        treatment_idx : int, optional
            Index of specific treatment to plot (0-based). If provided, only plots this treatment.
            Cannot be used with treatment_name.
        population_size : int, default=1
            Target population size to scale the gains to. Default is 1 (per-person impact).
            Set to a larger number to project total impact. For example, if your test
            data has 10,000 observations and you set population_size=1,000,000, the gains will
            be scaled up 100x to show the projected impact on 1 million customers.
        title : str, default="Cumulative Incremental Gain"
            Main title for the plot
        subtitle : str, optional
            Subtitle displayed below the main title. If None, automatically generates
            a subtitle showing "Uplift targeting beats treat-all by $X/customer" (default
            with population_size=1) or total impact (with population_size > 1).
        footnote_extra : str or list of str, optional
            Additional text to append to the automatic footnote
        metric_format : str, default="currency"
            Format for displaying metric values. One of ``"currency"``
            (formats as $X.XX), ``"decimal"`` (formats as X.XX), or
            ``"integer"`` (formats as X).
        show_ci : bool, default=True
            Whether to display confidence intervals as a shaded band around the curve
        confidence_level : float, default=0.95
            Confidence level for the confidence intervals (e.g., 0.95 for 95% CI)
        show_summary_box : bool, default=True
            Whether to display a summary box with key metrics in the lower left corner
        figsize : tuple[int], default=(10, 6)
            Figure size (width, height)

        Returns
        -------
        None
            Displays the plot using plt.show()

        Notes
        -----
        Plot Interpretation:

        - The curve shows cumulative uplift as you target more of the population
        - Steeper curves at the left indicate better model targeting
        - The curve helps answer: "How much total uplift if I target the top X%?"
        - Coverage ranges from 0 to 1 (0% to 100% population coverage)

        Conditional Labeling Based on population_size:

        - When population_size=1 (default): Y-axis shows "per customer", subtitle
          shows per-customer value, summary box shows per-customer values.
        - When population_size > 1: Y-axis shows scaled values, subtitle shows
          total impact, summary box shows scaled values with population size.

        Summary Box Contents:

        - Max gain at peak bin (highest cumulative uplift achieved)
        - Single treatment: the treat-all baseline (cumulative uplift at 100% coverage)
          and the value of targeting over it
        - Several treatments: for each treatment, the max gain minus the gain from giving
          that treatment to everyone ("Gain over giving everyone ...")
        - Value vs treat-none (total uplift vs no treatment)
        """
        from matplotlib.offsetbox import AnchoredOffsetbox, TextArea, VPacker

        if tau.shape[1] != len(self.treatment_names):
            raise ValueError("tau must have the same number of columns as treatment_names")

        # Define formatting functions based on metric_format
        def format_value(v: float) -> str:  # noqa: PLR0911
            if metric_format == "currency":
                # Format large currency values with M/K suffixes
                abs_v = abs(v)
                if abs_v >= 1_000_000:  # noqa: PLR2004
                    return f"${v / 1_000_000:.2f}M"
                if abs_v >= 1_000:  # noqa: PLR2004
                    return f"${v / 1_000:.2f}K"
                return f"${v:,.2f}"
            if metric_format == "decimal":
                return f"{v:.2f}"
            if metric_format == "integer":
                # Format large integers with M/K suffixes
                abs_v = abs(v)
                if abs_v >= 1_000_000:  # noqa: PLR2004
                    if v % 1_000_000 == 0:
                        return f"{int(v // 1_000_000)}M"
                    return f"{v / 1_000_000:.2f}M"
                if abs_v >= 1_000:  # noqa: PLR2004
                    if v % 1_000 == 0:
                        return f"{int(v // 1_000)}K"
                    return f"{v / 1_000:.2f}K"
                return f"{int(v):,}"
            return f"{v:,.2f}"

        # Format population size (e.g., 1,000,000 -> "1M", 5,000 -> "5K")
        def format_population(pop: int) -> str:
            if pop >= 1_000_000:  # noqa: PLR2004
                if pop % 1_000_000 == 0:
                    return f"{pop // 1_000_000}M"
                return f"{pop / 1_000_000:.1f}M"
            if pop >= 1_000:  # noqa: PLR2004
                if pop % 1_000 == 0:
                    return f"{pop // 1_000}K"
                return f"{pop / 1_000:.1f}K"
            return f"{pop:,}"

        # Compute cumulative gain table
        cg = self.compute_cumulative_gain_table(
            t,
            y,
            tau,
            treatment_name=treatment_name,
            treatment_idx=treatment_idx,
            population_size=population_size,
        )

        # Determine what was analyzed for axis labels
        # Check if this is a single-treatment scenario
        n_treatments = len(self.treatment_names)
        is_specific_treatment = treatment_name is not None or treatment_idx is not None

        if is_specific_treatment or n_treatments == 1:
            # Single treatment or specific treatment selected
            if treatment_name is not None:
                ranking_label = f"ranked by predicted uplift for {treatment_name}"
            elif treatment_idx is not None:
                treat_label = self.treatment_names[treatment_idx]
                ranking_label = f"ranked by predicted uplift for {treat_label}"
            else:
                # Single treatment model - just say "ranked by predicted uplift"
                ranking_label = "ranked by predicted uplift"
        else:
            # Multi-treatment model analyzing all treatments
            ranking_label = "ranked by best predicted uplift across all treatments"

        # Extract data for plotting
        x = cg["coverage"].values
        y_vals = cg["cum_incremental_uplift"].values
        bins = cg["bin"].values if "bin" in cg.columns else None

        # Prepend (0, 0) to start the curve at the origin
        x = np.concatenate([[0], x])
        y_vals = np.concatenate([[0], y_vals])

        # Compute confidence intervals if requested
        if show_ci:
            from scipy import stats

            z_score = stats.norm.ppf((1 + confidence_level) / 2)
            _, se_cumulative = self.compute_cumulative_gain_table(
                t,
                y,
                tau,
                treatment_name=treatment_name,
                treatment_idx=treatment_idx,
                population_size=population_size,
                return_se=True,
            )
            ci_low = y_vals[1:] - z_score * se_cumulative.values  # Skip first point (0,0)
            ci_high = y_vals[1:] + z_score * se_cumulative.values
            # Prepend 0 for the origin point
            ci_low = np.concatenate([[0], ci_low])
            ci_high = np.concatenate([[0], ci_high])
        else:
            ci_low = None
            ci_high = None

        # Find peak and final values (adjusting indices for the prepended point)
        peak_idx = int(np.argmax(y_vals))
        peak_bin = int(bins[peak_idx - 1]) if bins is not None and peak_idx > 0 else None
        peak_val = float(y_vals[peak_idx])
        final_val = float(y_vals[-1])
        additional_vs_final = peak_val - final_val

        # Create plot
        fig, ax = plt.subplots(figsize=figsize)

        # Confidence band (if enabled and available)
        if show_ci and ci_low is not None and ci_high is not None:
            ax.fill_between(x, ci_low, ci_high, alpha=0.2, color="#2E86AB")

        # Main curve
        ax.plot(x, y_vals, marker="o", linewidth=2, markersize=8, color="#2E86AB")

        # Zero baseline (solid line)
        ax.axhline(0, linewidth=1.5, linestyle="-", color="#000000", alpha=0.8, zorder=1)

        # Treat-all baseline (final bin value)
        #  - only show for single-treatment or specific treatment
        if is_specific_treatment or n_treatments == 1:
            ax.axhline(
                final_val, linewidth=1.2, linestyle="--", color="#444444", alpha=0.7, zorder=0
            )

        # Peak value lines and marker
        max_color = "#1a7f37"  # dark green
        ax.axhline(peak_val, linewidth=1.0, linestyle=":", color=max_color, alpha=0.95, zorder=0)
        ax.axvline(x[peak_idx], linewidth=1.0, linestyle=":", color=max_color, alpha=0.95, zorder=0)
        ax.scatter(
            [x[peak_idx]],
            [peak_val],
            s=60,
            color=max_color,
            edgecolor="white",
            linewidth=0.9,
            zorder=3,
        )

        ax.set_xlabel(f"Coverage (fraction of population {ranking_label})", fontsize=10)

        # Y-axis label depends on whether we're showing per-person or total impact
        if population_size > 1:
            pop_str = format_population(population_size)
            ylabel = f"Cumulative incremental gain (scaled to {pop_str} customers)"
            ax.set_ylabel(ylabel, fontsize=10)
        else:
            ax.set_ylabel("Cumulative incremental gain (per customer)", fontsize=10)

        # Custom Y-axis formatter to show "in millions" or "in thousands"
        # instead of scientific notation
        from matplotlib.ticker import FuncFormatter

        def y_axis_formatter(value, pos):
            abs_val = abs(value)
            prefix = "$" if metric_format == "currency" else ""
            if abs_val >= 1_000_000:  # noqa: PLR2004
                return f"{prefix}{value / 1_000_000:.1f}"
            if abs_val >= 1_000:  # noqa: PLR2004
                return f"{prefix}{value / 1_000:.1f}"
            # For all other values (including small ones), show 2 decimal places max
            return f"{prefix}{value:,.2f}"

        # Determine scale and add label to y-axis
        max_y = max(abs(y_vals.min()), abs(y_vals.max()))
        if show_ci:
            max_y = max(max_y, abs(ci_low.min()), abs(ci_high.max()))

        # Always apply formatter (for currency symbol, etc.)
        ax.yaxis.set_major_formatter(FuncFormatter(y_axis_formatter))

        # Add scale label for large values
        if max_y >= 1_000_000:  # noqa: PLR2004
            # Add "in millions" text inside the plot (upper left)
            ax.text(
                0.02,
                0.98,
                "(in millions)",
                transform=ax.transAxes,
                fontsize=9,
                va="top",
                ha="left",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray", alpha=0.8),
            )
        elif max_y >= 1_000:  # noqa: PLR2004
            # Add "in thousands" text inside the plot (upper left)
            ax.text(
                0.02,
                0.98,
                "(in thousands)",
                transform=ax.transAxes,
                fontsize=9,
                va="top",
                ha="left",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray", alpha=0.8),
            )

        ax.tick_params(axis="both", which="major", labelsize=9)
        ax.grid(True, axis="both", linestyle="--", linewidth=0.7, alpha=0.7)
        ax.set_axisbelow(True)

        # Add title
        fig.suptitle(title, fontsize=14, fontweight="bold", y=0.98)

        # Add subtitle (auto-generate if not provided)
        if subtitle is None:
            # For multi-treatment (all treatments shown), compare to treat-none
            # For single-treatment or specific treatment, compare to treat-all
            if not is_specific_treatment and n_treatments > 1:
                # Multi-treatment scenario: show value vs treat-none (peak value)
                if population_size > 1:
                    subtitle = f"Uplift targeting beats treat-none by {format_value(peak_val)}"
                else:
                    subtitle = (
                        f"Uplift targeting beats treat-none by {format_value(peak_val)}/customer"
                    )
            # Single-treatment or specific treatment: show value vs treat-all
            elif population_size > 1:
                subtitle = (
                    f"Uplift targeting beats treat-all by {format_value(additional_vs_final)}"
                )
            else:
                value_str = format_value(additional_vs_final)
                subtitle = f"Uplift targeting beats treat-all by {value_str}/customer"
        fig.text(0.5, 0.935, subtitle, ha="center", va="top", fontsize=10)

        # Initial layout adjustment
        plt.tight_layout(rect=[0, 0.05, 1, 0.96])

        # Reserve space for summary box if needed
        box_height_frac = 0.13 if show_summary_box else 0.0
        gap_between_frac = 0.01 if show_summary_box else 0.0
        reserved_for_box = box_height_frac + gap_between_frac

        # Add footnote with reserved space for box below it
        n_obs = len(t)

        # Customize first line for multi-treatment vs single-treatment
        if not is_specific_treatment and n_treatments > 1:
            first_line = (
                "Cumulative incremental gain from treating with "
                "model recommended treatment by population coverage."
            )
        else:
            first_line = "Cumulative incremental gain by population coverage."

        # Add line descriptions (conditional based on scenario)
        if is_specific_treatment or n_treatments == 1:
            # Single-treatment or specific treatment: show both lines
            line_descriptions = (
                "Green dotted lines mark the peak gain (optimal targeting). "
                "Gray dashed line shows treat-all baseline (100% coverage)."
            )
        else:
            # Multi-treatment: only show green lines (no treat-all baseline)
            line_descriptions = "Green dotted lines mark the peak gain (optimal targeting)."

        if show_ci and ci_low is not None:
            ci_pct = int(confidence_level * 100)
            base_foot = dedent(f"""
            {first_line}
            {line_descriptions}
            Shaded band shows {ci_pct}% confidence interval.
            N = {n_obs:,} observations split into {self.n_bins} bins
            """).strip()
        else:
            base_foot = dedent(f"""
            {first_line}
            {line_descriptions}
            N = {n_obs:,} observations split into {self.n_bins} bins
            """).strip()

        if footnote_extra:
            if isinstance(footnote_extra, list | tuple):
                extra = "\n".join(s.strip() for s in footnote_extra if s is not None)
            else:
                extra = str(footnote_extra).strip()
            foot = f"{base_foot} {extra}" if extra else base_foot
        else:
            foot = base_foot

        try:
            _footnote_ax, _footnote_height_frac = _add_footnote_to_plot(
                fig,
                ax,
                foot,
                fontsize=9,
                gap_pts=8,
                color="0.35",
                extra_reserved_frac=reserved_for_box,
            )
        except Exception:
            pass

        # Add summary box in the reserved strip at the bottom
        if show_summary_box:
            # Labels depend on whether we're showing per-person or total impact
            if population_size > 1:
                pop_str = format_population(population_size)
                unit_label = f" (scaled to {pop_str})"
            else:
                unit_label = "/customer"

            # Different summary box for multi-treatment (all) vs single/specific treatment
            if not is_specific_treatment and n_treatments > 1:
                # Multi-treatment scenario: show per-treatment uplift vs treat-all
                lines = []

                # Line 1: Max gain (same for all scenarios)
                line1 = TextArea(
                    f"Max gain (uplift, bin={peak_bin}): {format_value(peak_val)}{unit_label}",
                    textprops=dict(color=max_color, fontsize=9),
                )
                lines.append(line1)

                # Lines 2-N: the plotted policy's peak vs giving everyone one treatment
                for treat_name in self.treatment_names:
                    cg_treatment = self.compute_cumulative_gain_table(
                        t, y, tau, treatment_name=treat_name, population_size=population_size
                    )
                    treat_all_val = float(cg_treatment["cum_incremental_uplift"].iloc[-1])
                    margin = peak_val - treat_all_val
                    sign = "+" if margin >= 0 else "-"
                    line_treatment = TextArea(
                        f"Gain over giving everyone {treat_name}: "
                        f"{sign}{format_value(abs(margin))}{unit_label}",
                        textprops=dict(fontsize=9),
                    )
                    lines.append(line_treatment)

                # Last line: Value vs Treat-None
                line_last = TextArea(
                    f"Value vs Treat-None: +{format_value(peak_val)}{unit_label}",
                    textprops=dict(fontsize=9),
                )
                lines.append(line_last)

                vbox = VPacker(children=lines, align="left", pad=0, sep=2)
            else:
                # Single-treatment or specific treatment: original 4-line format
                line1 = TextArea(
                    f"Max gain (uplift, bin={peak_bin}): {format_value(peak_val)}{unit_label}",
                    textprops=dict(color=max_color, fontsize=9),
                )
                line2 = TextArea(
                    f"Treat-All (bin={self.n_bins}): {format_value(final_val)}{unit_label}",
                    textprops=dict(fontsize=9),
                )
                line3 = TextArea(
                    f"Value of uplift vs Treat-All: "
                    f"+{format_value(additional_vs_final)}{unit_label}",
                    textprops=dict(fontsize=9),
                )
                line4 = TextArea(
                    f"Value vs Treat-None: +{format_value(peak_val)}{unit_label}",
                    textprops=dict(fontsize=9),
                )

                vbox = VPacker(children=[line1, line2, line3, line4], align="left", pad=0, sep=2)

            # Calculate where the footnote ends (y position where footnote starts)
            # The footnote is positioned at extra_reserved_frac (bottom of footnote strip)
            # We want the box to start at the very bottom (y=0)
            # This ensures the box sits in the reserved space below the footnote
            box_y_position = -0.05

            # Place box in the reserved strip at the very bottom
            anchored = AnchoredOffsetbox(
                loc="lower left",
                child=vbox,
                frameon=True,
                bbox_to_anchor=(0.02, box_y_position),
                bbox_transform=fig.transFigure,
                borderpad=0.4,
            )
            anchored.patch.set_facecolor("white")
            anchored.patch.set_alpha(0.95)
            anchored.patch.set_edgecolor("gray")
            fig.add_artist(anchored)

        if save:
            fig.savefig(path, bbox_inches="tight")
        if show:
            plt.show()

    def plot_treatment(  # noqa: C901
        self,
        t: Series,
        y: Series,
        tau: NDArray,
        treatment_name: str | None = None,
        treatment_idx: int | None = None,
        title: str | None = None,
        subtitle: str | None = None,
        footnote_extra: str | Sequence[str] | None = None,
        figsize: tuple[int] = (10, 6),
        show: bool = True,
        save: bool = False,
        path: str = "uplift_bins.png",
    ) -> plt.Axes:
        """
        Plot actual uplift by bins for a specific treatment.

        This function analyzes a single treatment arm from a multi-treatment experiment,
        binning individuals by their predicted uplift for that specific treatment and
        showing the actual observed uplift.

        Parameters
        ----------
        t : Series
            Treatment assignment series (values should match control_name and treatment_names)
        y : Series
            Outcome series (e.g., revenue, conversion)
        tau : NDArray, shape (n_samples, n_treatments)
            Predicted uplift (CATE) for each treatment vs control
        treatment_name : str, optional
            Name of the treatment to plot. Must match a name in self.treatment_names.
            If None, treatment_idx must be provided.
        treatment_idx : int, optional
            Index of the treatment to plot (0-based).
            If None, treatment_name must be provided.
        title : str, optional
            Main title for the plot. If None, auto-generates title with treatment name.
        subtitle : str, optional
            Subtitle displayed below the main title. Pass None to hide subtitle.
        footnote_extra : str or list of str, optional
            Additional text to append to the automatic footnote. Can be a string or list of strings.
        figsize : tuple[int], default=(10, 6)
            Figure size (width, height) in inches
        show : bool, default=True
            Whether to display the plot using plt.show()
        save : bool, default=False
            Whether to save the plot to a file
        path : str, default="uplift_bins.png"
            File path for saving the plot (only used if save=True)

        Returns
        -------
        plt.Axes
            The axes object of the plot

        Raises
        ------
        ValueError
            If neither treatment_name nor treatment_idx is provided

        Examples
        --------
        >>> evaluator = UpliftExploreEvaluator("Control", "Treatment A", "Treatment B", n_bins=10)
        >>> # Plot specific treatment by name
        >>> evaluator.plot_treatment(
        ...     t=test_df["treatment"],
        ...     y=test_df["outcome"],
        ...     tau=predicted_tau,
        ...     treatment_name="Treatment A"
        ... )
        >>> # Plot specific treatment by index
        >>> evaluator.plot_treatment(
        ...     t=test_df["treatment"],
        ...     y=test_df["outcome"],
        ...     tau=predicted_tau,
        ...     treatment_idx=0,
        ...     save=True,
        ...     path="treatment_a_uplift.png"
        ... )
        """
        if tau.shape[1] != len(self.treatment_names):
            raise ValueError("tau must have the same number of columns as treatment_names")

        if treatment_name is None and treatment_idx is None:
            raise ValueError("Either treatment_name or treatment_idx must be provided")

        if treatment_idx is None:
            treatment_idx = self.treatment_names.index(treatment_name)

        if treatment_name is None:
            treatment_name = self.treatment_names[treatment_idx]

        eval_df = self.compute_uplift(t, y, tau)
        results_df = (
            eval_df.groupby([f"bin_{treatment_idx}"], observed=True)[f"tau_{treatment_idx}_actual"]
            .agg(mean="mean")
            .reset_index()
        )

        # Auto-generate title if not provided
        if title is None:
            title = f"Actual Uplift by Bins for {treatment_name}"

        ax = self._create_uplift_plot(results_df, title, figsize)

        # Add subtitle if provided
        if subtitle is not None:
            ax.set_title(subtitle, fontsize=10, pad=10, loc="center")

        # Add footnote if provided
        if footnote_extra is not None:
            try:
                fig = ax.get_figure()
                if isinstance(footnote_extra, str):
                    footnote_text = footnote_extra
                else:
                    footnote_text = " ".join(footnote_extra)
                _add_footnote_to_plot(fig, ax, footnote_text)
            except Exception:
                pass

        if save:
            ax.get_figure().savefig(path, bbox_inches="tight")
        if show:
            plt.show()

        return ax

    def plot_uplift_distribution(  # noqa: C901, PLR0912, PLR0915
        self,
        tau: NDArray | pd.DataFrame,
        treatment_name: str | None = None,
        treatment_idx: int | None = None,
        title: str = "Predicted Uplift Distribution",
        subtitle: str | None = None,
        footnote_extra: str | Sequence[str] | None = None,
        figsize: tuple[int] = (12, 6),
        bins: int = 50,
        include_best_tau: bool = True,
        show: bool = True,
        save: bool = False,
        path: str = "uplift_distribution.png",
    ) -> None:
        """
        Plot the distribution of predicted uplift values by treatment.

        Creates histogram(s) showing the distribution of predicted uplift values. For
        multi-treatment models, displays a faceted plot with one subplot per treatment
        (unless a specific treatment is selected). For single-treatment models, displays
        a single histogram.

        Parameters
        ----------
        tau : NDArray or pd.DataFrame, shape (n_samples, n_treatments)
            Predicted uplift (CATE) for each treatment vs control.
            If DataFrame, columns should correspond to treatment names.
        treatment_name : str, optional
            Name of specific treatment to plot. If provided, only plots this treatment.
            Cannot be used with treatment_idx.
        treatment_idx : int, optional
            Index of specific treatment to plot (0-based). If provided, only plots
            this treatment. Cannot be used with treatment_name.
        title : str, default="Predicted Uplift Distribution"
            Main title for the plot
        subtitle : str, optional
            Subtitle displayed below the main title
        footnote_extra : str or list of str, optional
            Additional text to append to the automatic footnote
        figsize : tuple[int], default=(12, 6)
            Figure size (width, height) in inches. For multi-treatment plots,
            width is adjusted automatically based on number of treatments.
        bins : int, default=50
            Number of bins for the histogram
        include_best_tau : bool, default=True
            If True and multi-treatment model, adds an extra subplot showing the
            distribution of the best (maximum) predicted uplift across all treatments.
        show : bool, default=True
            Whether to display the plot using plt.show()
        save : bool, default=False
            Whether to save the plot to a file
        path : str, default="uplift_distribution.png"
            File path for saving the plot (only used if save=True)

        Returns
        -------
        None

        Notes
        -----
        - Histograms show the frequency distribution of predicted uplift values
        - Vertical dashed line indicates the mean uplift for each treatment
        - For multi-treatment models, subplots are arranged in a single row
        - Useful for understanding the range and distribution of model predictions
        - Can help identify if the model predicts mostly positive, negative, or mixed uplifts

        Examples
        --------
        >>> evaluator = UpliftEvaluator("Control", "Treatment A", "Treatment B", n_bins=10)
        >>>
        >>> # Plot all treatments (multi-treatment model)
        >>> evaluator.plot_uplift_distribution(
        ...     tau=predicted_tau,
        ...     title="Predicted Uplift Distributions",
        ...     subtitle="Offer model v1 - test set"
        ... )
        >>>
        >>> # Plot specific treatment only
        >>> evaluator.plot_uplift_distribution(
        ...     tau=predicted_tau,
        ...     treatment_name="Treatment A",
        ...     title="Treatment A: Predicted Uplift Distribution"
        ... )
        >>>
        >>> # Plot with more bins for finer detail
        >>> evaluator.plot_uplift_distribution(
        ...     tau=predicted_tau,
        ...     bins=100,
        ...     title="High Resolution Uplift Distribution"
        ... )
        """
        if tau.shape[1] != len(self.treatment_names):
            raise ValueError("tau must have the same number of columns as treatment_names")

        # Convert tau to numpy array if needed
        if isinstance(tau, pd.DataFrame):
            tau_arr = tau.to_numpy(dtype=np.float32)
        else:
            tau_arr = np.asarray(tau, dtype=np.float32)

        # Ensure tau is 2D
        if tau_arr.ndim == 1:
            tau_arr = tau_arr.reshape(-1, 1)

        # Handle specific treatment selection
        if treatment_name is not None and treatment_idx is not None:
            raise ValueError("Cannot specify both treatment_name and treatment_idx")

        if treatment_name is not None:
            if treatment_name not in self.treatment_names:
                raise ValueError(
                    f"treatment_name='{treatment_name}' not found in treatment_names. "
                    f"Available treatments: {self.treatment_names}"
                )
            treatment_idx = self.treatment_names.index(treatment_name)

        if treatment_idx is not None:
            n_arms = tau_arr.shape[1]
            if treatment_idx < 0 or treatment_idx >= n_arms:
                raise ValueError(
                    f"treatment_idx={treatment_idx} out of range. "
                    f"Model has {n_arms} treatment arms (indices 0-{n_arms - 1})"
                )
            # Select only the specified treatment
            tau_arr = tau_arr[:, treatment_idx : treatment_idx + 1]
            treatments_to_plot = [self.treatment_names[treatment_idx]]
        else:
            treatments_to_plot = list(self.treatment_names)

        n_treatments = len(treatments_to_plot)

        # Determine if we should add best_tau subplot
        is_multi_treatment = tau_arr.shape[1] > 1
        add_best_tau = include_best_tau and is_multi_treatment and treatment_idx is None

        # Calculate number of subplots
        n_subplots = n_treatments + (1 if add_best_tau else 0)

        # Adjust figure size for multiple treatments
        if n_subplots > 1:
            adjusted_figsize = (figsize[0] * min(n_subplots, 3) / 2, figsize[1])
        else:
            adjusted_figsize = figsize

        # Create subplots
        fig, axes = plt.subplots(1, n_subplots, figsize=adjusted_figsize, squeeze=False)
        axes = axes.flatten()

        # Plot histogram for each treatment
        for i, (treatment, ax) in enumerate(zip(treatments_to_plot, axes)):
            uplift_values = tau_arr[:, i]

            # Create histogram
            ax.hist(uplift_values, bins=bins, color="steelblue", alpha=0.7, edgecolor="black")

            # Add mean line
            mean_uplift = uplift_values.mean()
            std_uplift = uplift_values.std()
            ax.axvline(
                mean_uplift,
                color="red",
                linestyle="--",
                linewidth=2,
                label=f"Mean: {mean_uplift:.2f}, Std: {std_uplift:.2f}",
            )

            # Formatting
            ax.set_xlabel(f"Predicted uplift for {treatment}", fontsize=10)
            ax.set_ylabel("Frequency", fontsize=10)
            ax.tick_params(axis="both", labelsize=9)
            ax.set_title(treatment, fontsize=11, fontweight="bold")
            ax.legend(loc="upper right", fontsize=10)
            ax.grid(True, axis="y", linestyle="--", linewidth=0.7, alpha=0.7)
            ax.set_axisbelow(True)

        # Add best_tau subplot if requested
        if add_best_tau:
            best_tau_values = tau_arr.max(axis=1)
            ax_best = axes[n_treatments]  # Last subplot

            # Create histogram
            ax_best.hist(
                best_tau_values, bins=bins, color="darkgreen", alpha=0.7, edgecolor="black"
            )

            # Add mean line
            mean_best = best_tau_values.mean()
            std_best = best_tau_values.std()
            ax_best.axvline(
                mean_best,
                color="red",
                linestyle="--",
                linewidth=2,
                label=f"Mean: {mean_best:.2f}, Std: {std_best:.2f}",
            )

            # Formatting
            ax_best.set_xlabel("Predicted uplift for best treatment", fontsize=10)
            ax_best.set_ylabel("Frequency", fontsize=10)
            ax_best.tick_params(axis="both", labelsize=9)
            ax_best.set_title("Best Tau", fontsize=11, fontweight="bold")
            ax_best.legend(loc="upper right", fontsize=10)
            ax_best.grid(True, axis="y", linestyle="--", linewidth=0.7, alpha=0.7)
            ax_best.set_axisbelow(True)

        # Add main title and subtitle
        fig.suptitle(title, fontsize=14, fontweight="bold", y=0.98)
        if subtitle:
            fig.text(0.5, 0.93, subtitle, ha="center", va="top", fontsize=10)

        plt.tight_layout(rect=[0, 0.05, 1, 0.96 if subtitle else 0.92])

        # Add footnote
        n_obs = tau_arr.shape[0]
        if n_treatments == 1:
            base_foot = f"Distribution of predicted uplift values. N = {n_obs:,} observations"
        else:
            base_foot = (
                f"N = {n_obs:,} observations. "
                f"Distribution of predicted uplift values for each treatment"
            )

        if footnote_extra:
            if isinstance(footnote_extra, list | tuple):
                extra = "\n".join(s.strip() for s in footnote_extra if s is not None)
            else:
                extra = str(footnote_extra).strip()
            foot = f"{base_foot} {extra}" if extra else base_foot
        else:
            foot = base_foot

        try:
            _add_footnote_to_plot(fig, axes[0], foot, fontsize=9, gap_pts=8, color="0.35")
        except Exception:
            pass

        if save:
            fig.savefig(path, bbox_inches="tight")
        if show:
            plt.show()

    # ==================== Metric Functions ====================

    def metric_max_business_value(
        self,
        t: Series,
        y: Series,
        tau: NDArray,
        treatment_name: str | None = None,
        treatment_idx: int | None = None,
        population_size: int = 1,
        return_ci: bool = False,
        confidence_level: float = 0.95,
    ) -> tuple[float, float] | tuple[float, float, float, float]:
        """
        Calculate the maximum business value achievable by treating the optimal percentage.

        This function finds the optimal point on the cumulative gain curve where business value
        is maximized. It bins individuals by their predicted uplift and calculates cumulative gains
        for each bin, returning both the maximum value and the population coverage that achieves it.

        Parameters
        ----------
        t : Series
            Treatment assignment series (values should match control_name and treatment_names)
        y : Series
            Outcome series (e.g., revenue, conversion)
        tau : NDArray, shape (n_samples, n_treatments)
            Predicted uplift (CATE) for each treatment vs control
        treatment_name : str, optional
            Name of specific treatment to analyze. If provided, only analyzes this treatment.
            Cannot be used with treatment_idx.
        treatment_idx : int, optional
            Index of specific treatment to analyze (0-based). If provided,
            only analyzes this treatment.
            Cannot be used with treatment_name.
        population_size : int, default=1
            Target population size to scale the gains to. Default is 1 (per-person impact).
            Set to a larger number to project total impact. For example, if your test
            data has 10,000 observations and you set population_size=1,000,000, the gains will
            be scaled up 100x to show the projected impact on 1 million customers.
        return_ci : bool, default=False
            If True, returns confidence intervals for the
            max business value along with the estimate.
        confidence_level : float, default=0.95
            Confidence level for intervals (e.g., 0.95 for 95% CI). Only used if return_ci=True.

        Returns
        -------
        tuple[float, float] or tuple[float, float, float, float]
            If return_ci=False (default), returns (max_business_value, optimal_coverage).
            If return_ci=True, returns (max_business_value, optimal_coverage, ci_low, ci_high).
            max_business_value is the maximum cumulative business value achievable.
            optimal_coverage is the fraction of population (0 to 1) to treat.
            ci_low and ci_high are confidence interval bounds for max business value.

        Notes
        -----
        - The function finds the optimal targeting strategy by identifying the peak
          of the cumulative gain curve
        - "Optimal coverage" represents what percentage of the population should receive treatment
        - With population_size=1 (default): Returns per-person impact
        - With population_size>1: Returns total impact scaled to that population size
        - Coverage is determined by n_bins (e.g., with n_bins=10, coverage will be multiples of 10%)
        - Confidence intervals are computed from the standard errors of cumulative gains

        Examples
        --------
        >>> evaluator = UpliftExploreEvaluator("Control", "Treatment A", "Treatment B", n_bins=10)
        >>>
        >>> # Example 1: Per-person maximum value
        >>> max_val, optimal_cov = evaluator.metric_max_business_value(
        ...     t=test_df["treatment"],
        ...     y=test_df["outcome"],
        ...     tau=predicted_tau
        ... )
        >>> print(f"Max value per customer: ${max_val:.2f}")
        >>> print(f"Treat top {optimal_cov*100:.0f}% of customers")
        >>> # Output: "Max value per customer: $12.50"
        >>> #         "Treat top 60% of customers"
        >>>
        >>> # Example 2: Total value for 1 million customers
        >>> max_val, optimal_cov = evaluator.metric_max_business_value(
        ...     t=test_df["treatment"],
        ...     y=test_df["outcome"],
        ...     tau=predicted_tau,
        ...     population_size=1_000_000
        ... )
        >>> print(f"Max total value: ${max_val:,.0f}")
        >>> print(
        ...     f"Optimal strategy: Treat top {optimal_cov*100:.0f}% "
        ...     f"({int(optimal_cov*1_000_000):,} customers)"
        ... )
        >>> # Output: "Max total value: $12,500,000"
        >>> #         "Optimal strategy: Treat top 60% (600,000 customers)"
        >>>
        >>> # Example 3: Analyze specific treatment only
        >>> max_val, optimal_cov = evaluator.metric_max_business_value(
        ...     t=test_df["treatment"],
        ...     y=test_df["outcome"],
        ...     tau=predicted_tau,
        ...     treatment_name="Treatment A",
        ...     population_size=500_000
        ... )
        >>> print(f"Treatment A max value: ${max_val:,.0f} at {optimal_cov*100:.0f}% coverage")
        >>>
        >>> # Example 4: With confidence intervals
        >>> max_val, optimal_cov, ci_low, ci_high = evaluator.metric_max_business_value(
        ...     t=test_df["treatment"],
        ...     y=test_df["outcome"],
        ...     tau=predicted_tau,
        ...     return_ci=True,
        ...     confidence_level=0.95
        ... )
        >>> print(f"Max value: ${max_val:.2f} (95% CI: ${ci_low:.2f}
        to ${ci_high:.2f})")
        >>> print(f"Optimal coverage: {optimal_cov*100:.0f}%")
        """
        if tau.shape[1] != len(self.treatment_names):
            raise ValueError("tau must have the same number of columns as treatment_names")

        # Get the cumulative gain table (with SE if CI requested)
        if return_ci:
            cg, se_cumulative = self.compute_cumulative_gain_table(
                t,
                y,
                tau,
                treatment_name=treatment_name,
                treatment_idx=treatment_idx,
                population_size=population_size,
                return_se=True,
            )
        else:
            cg = self.compute_cumulative_gain_table(
                t,
                y,
                tau,
                treatment_name=treatment_name,
                treatment_idx=treatment_idx,
                population_size=population_size,
            )

        # Find the maximum cumulative gain and the coverage at which it occurs
        max_idx = cg["cum_incremental_uplift"].idxmax()
        max_business_value = float(cg.loc[max_idx, "cum_incremental_uplift"])
        optimal_coverage = float(cg.loc[max_idx, "coverage"])

        if return_ci:
            from scipy import stats

            # Get the standard error at the optimal point
            se_at_max = float(se_cumulative.iloc[max_idx])

            # Calculate confidence interval
            z_score = stats.norm.ppf((1 + confidence_level) / 2)
            ci_low = max_business_value - z_score * se_at_max
            ci_high = max_business_value + z_score * se_at_max

            return max_business_value, optimal_coverage, float(ci_low), float(ci_high)

        return max_business_value, optimal_coverage

    def metric_ate_optimal_policy(  # noqa: C901, PLR0912, PLR0915
        self,
        t: Series,
        y: Series,
        tau: NDArray,
        treatment_name: str | None = None,
        treatment_idx: int | None = None,
        return_ci: bool = False,
        confidence_level: float = 0.95,
        threshold: float | None = None,
    ) -> float | tuple[float, float, float]:
        """
        Calculate the Average Treatment Effect (ATE) of the optimal treatment policy.

        By default the policy assigns every individual the treatment with the highest
        predicted uplift, even when that uplift is negative. With ``threshold``, individuals
        whose highest predicted uplift is not above it are left untreated, the same rule as
        ``UpliftRegressorPipeline.policy``. This metric evaluates the average effect per
        individual of following that policy.

        For single-treatment models, this is the standard ATE: mean(y|treatment) - mean(y|control).
        For multi-treatment models, this is the weighted average treatment effect where weights
        are the proportion of individuals recommended each treatment, and effects are calculated
        only among those who were actually assigned their recommended treatment.

        Parameters
        ----------
        t : Series
            Treatment assignment series (values should match control_name and treatment_names)
        y : Series
            Outcome series (e.g., revenue, conversion)
        tau : NDArray, shape (n_samples, n_treatments)
            Predicted uplift (CATE) for each treatment vs control
        treatment_name : str, optional
            Name of specific treatment to analyze. If provided, only analyzes this treatment.
            Cannot be used with treatment_idx.
        treatment_idx : int, optional
            Index of specific treatment to analyze (0-based). If provided, only analyzes
            this treatment. Cannot be used with treatment_name.
        return_ci : bool, default=False
            If True, returns confidence intervals along with the ATE.
        confidence_level : float, default=0.95
            Confidence level for intervals (e.g., 0.95 for 95% CI). Only used if return_ci=True.
        threshold : float, optional
            Minimum predicted uplift for an individual to be treated. Untreated individuals
            count as zero effect, so the result stays an average over everyone. Cannot be
            used with treatment_name or treatment_idx.

        Returns
        -------
        float or tuple[float, float, float]
            If return_ci=False: Returns the ATE as a single float
            If return_ci=True: Returns tuple (ate, ci_low, ci_high)

        Notes
        -----
        **Single Treatment Case:**

        - Calculates standard ATE: mean(y | t=treatment) - mean(y | t=control)
        - This is the average effect across the entire test population

        **Multi-Treatment Case (Optimal Policy):**

        - For each treatment, calculates: mean(y | t=i, recommended=i)
        - mean(y | t=control, recommended=i)
        - Weights each treatment effect by the proportion of people recommended that treatment
        - Returns: Σ [weight_i * treatment_effect_i]
        - This represents the expected ATE if everyone follows the model's recommendations
        - With ``threshold``, people left untreated contribute zero, and the weights stay
          shares of everyone, so the result is the gain per person over treating no one

        **Confidence Intervals:**

        - Calculated using standard errors: SE = sqrt(var_t/n_t + var_c/n_c)
        - CI = ATE ± z * SE, where z is the z-score for the specified confidence level
        - For multi-treatment, uses weighted combination of individual SEs

        Examples
        --------
        >>> evaluator = UpliftExploreEvaluator("Control", "Treatment A", "Treatment B", n_bins=10)
        >>>
        >>> # Example 1: Simple ATE (single treatment or analyzing one treatment)
        >>> ate = evaluator.metric_ate_optimal_policy(
        ...     t=test_df["treatment"],
        ...     y=test_df["outcome"],
        ...     tau=predicted_tau
        ... )
        >>> print(f"ATE of optimal policy: ${ate:.2f}")
        >>> # Output: "ATE of optimal policy: $8.45"
        >>>
        >>> # Example 2: ATE with confidence intervals
        >>> ate, ci_low, ci_high = evaluator.metric_ate_optimal_policy(
        ...     t=test_df["treatment"],
        ...     y=test_df["outcome"],
        ...     tau=predicted_tau,
        ...     return_ci=True,
        ...     confidence_level=0.95
        ... )
        >>> print(f"ATE: ${ate:.2f} (95% CI: ${ci_low:.2f} to ${ci_high:.2f})")
        >>> # Output: "ATE: $8.45 (95% CI: $7.20 to $9.70)"
        >>>
        >>> # Example 3: ATE for specific treatment
        >>> ate = evaluator.metric_ate_optimal_policy(
        ...     t=test_df["treatment"],
        ...     y=test_df["outcome"],
        ...     tau=predicted_tau,
        ...     treatment_name="Treatment A"
        ... )
        >>> print(f"ATE for Treatment A: ${ate:.2f}")
        """
        from scipy import stats

        if tau.shape[1] != len(self.treatment_names):
            raise ValueError("tau must have the same number of columns as treatment_names")

        # Convert tau to numpy array if needed
        if isinstance(tau, pd.DataFrame):
            tau_arr = tau.to_numpy(dtype=np.float32)
        else:
            tau_arr = np.asarray(tau, dtype=np.float32)

        # Handle specific treatment selection
        if treatment_name is not None and treatment_idx is not None:
            raise ValueError("Cannot specify both treatment_name and treatment_idx")

        if treatment_name is not None:
            if treatment_name not in self.treatment_names:
                raise ValueError(
                    f"treatment_name '{treatment_name}' not found in {self.treatment_names}"
                )
            treatment_idx = self.treatment_names.index(treatment_name)

        if threshold is not None and treatment_idx is not None:
            raise ValueError("threshold cannot be combined with treatment_name or treatment_idx")

        # Determine if this is a single-treatment scenario
        n_treatments = len(self.treatment_names)
        is_single_treatment = treatment_idx is not None or (n_treatments == 1 and threshold is None)

        if is_single_treatment:
            # Single treatment case: standard ATE
            if treatment_idx is not None:
                treat_name = self.treatment_names[treatment_idx]
            else:
                treat_name = self.treatment_names[0]

            # Filter to treatment and control groups
            treatment_mask = t == treat_name
            control_mask = t == self.control_name

            treatment_outcomes = y[treatment_mask]
            control_outcomes = y[control_mask]

            # Calculate ATE
            ate = float(treatment_outcomes.mean() - control_outcomes.mean())

            if return_ci:
                # Calculate standard error
                n_t = len(treatment_outcomes)
                n_c = len(control_outcomes)
                var_t = treatment_outcomes.var(ddof=1) if n_t > 1 else 0
                var_c = control_outcomes.var(ddof=1) if n_c > 1 else 0
                se = np.sqrt(var_t / n_t + var_c / n_c)

                # Calculate CI
                z_score = stats.norm.ppf((1 + confidence_level) / 2)
                ci_low = ate - z_score * se
                ci_high = ate + z_score * se

                return ate, float(ci_low), float(ci_high)
            return ate

        # Multi-treatment case: weighted ATE across recommended treatments
        # Get recommended treatment for each individual
        if threshold is None:
            recommended = self.get_recommended_treatment(tau_arr)
        else:
            recommended = self._get_recommended_policy(tau_arr, threshold)

        # Create a dataframe for easier manipulation
        data = pd.DataFrame({"t": t, "y": y, "recommended": recommended.to_numpy()})

        treatment_effects = []
        treatment_weights = []
        treatment_ses = []

        # Calculate effect for each treatment
        for treat_name in self.treatment_names:
            # Filter to individuals recommended this treatment
            recommended_data = data[data["recommended"] == treat_name]

            if len(recommended_data) == 0:
                continue

            # Calculate weight (proportion recommended this treatment)
            weight = len(recommended_data) / len(data)

            # Get outcomes for those who received this treatment (and were recommended it)
            treatment_outcomes = recommended_data[recommended_data["t"] == treat_name]["y"]

            # Get outcomes for those who received control (but were recommended this treatment)
            control_outcomes = recommended_data[recommended_data["t"] == self.control_name]["y"]

            # Calculate treatment effect
            if len(treatment_outcomes) > 0 and len(control_outcomes) > 0:
                effect = treatment_outcomes.mean() - control_outcomes.mean()
                treatment_effects.append(effect)
                treatment_weights.append(weight)

                # Calculate standard error if needed
                if return_ci:
                    n_t = len(treatment_outcomes)
                    n_c = len(control_outcomes)
                    var_t = treatment_outcomes.var(ddof=1) if n_t > 1 else 0
                    var_c = control_outcomes.var(ddof=1) if n_c > 1 else 0
                    se = np.sqrt(var_t / n_t + var_c / n_c)
                    treatment_ses.append(se)

        # Calculate weighted average ATE
        if len(treatment_effects) > 0:
            # Untreated individuals keep their share of the weight, with zero effect.
            untreated_weight = float((recommended == self.control_name).mean())
            total_weight = sum(treatment_weights) + untreated_weight
            normalized_weights = [w / total_weight for w in treatment_weights]
            ate = float(sum(eff * w for eff, w in zip(treatment_effects, normalized_weights)))

            if return_ci:
                # Calculate weighted SE
                weighted_se = np.sqrt(
                    sum((w * se) ** 2 for w, se in zip(normalized_weights, treatment_ses))
                )

                # Calculate CI
                z_score = stats.norm.ppf((1 + confidence_level) / 2)
                ci_low = ate - z_score * weighted_se
                ci_high = ate + z_score * weighted_se

                return ate, float(ci_low), float(ci_high)
            return ate
        # Nothing estimable: zero if the threshold leaves everyone untreated, else unknown
        nobody_treated = threshold is not None and (recommended == self.control_name).all()
        ate = 0.0 if nobody_treated else np.nan
        return (ate, ate, ate) if return_ci else ate

    def metric_avg_value_at_coverage(
        self,
        t: Series,
        y: Series,
        tau: NDArray,
        treatment_name: str | None = None,
        treatment_idx: int | None = None,
        top_fraction: float = 0.1,
        population_size: int = 1,
        return_ci: bool = False,
        confidence_level: float = 0.95,
    ) -> float | tuple[float, float, float]:
        """
        Calculate the average business value per person at a specified population coverage level.

        This function calculates the cumulative gain at a specified population coverage level
        (default: 10%) and returns the average value per person. It answers: "What's the average
        value per customer if I treat the top X% of people ranked by predicted uplift?"

        Parameters
        ----------
        t : Series
            Treatment assignment series (values should match control_name and treatment_names)
        y : Series
            Outcome series (e.g., revenue, conversion)
        tau : NDArray, shape (n_samples, n_treatments)
            Predicted uplift (CATE) for each treatment vs control
        treatment_name : str, optional
            Name of specific treatment to analyze. If provided, only analyzes this treatment.
            Cannot be used with treatment_idx.
        treatment_idx : int, optional
            Index of specific treatment to analyze (0-based). If provided,
            only analyzes this treatment.
            Cannot be used with treatment_name.
        top_fraction : float, default=0.1
            The population coverage level (e.g., 0.1 for 10% coverage, 0.2 for 20% coverage).
            Must be between 0 and 1. Represents the fraction of the population (ranked by
            predicted uplift) to evaluate.
        population_size : int, default=1
            Target population size to scale the result to. Default is 1 (per-person impact).
            Set to a larger number to get total impact for that population. The per-person
            calculation remains the same: total_value / (top_fraction `*` population_size).
        return_ci : bool, default=False
            If True, returns confidence intervals for the per-person value along with the estimate.
        confidence_level : float, default=0.95
            Confidence level for intervals (e.g., 0.95 for 95% CI). Only used if return_ci=True.

        Returns
        -------
        float or tuple[float, float, float]
            If ``return_ci=False`` (default), returns the average business value
            per person at the specified coverage level.

            If ``return_ci=True``, returns a tuple ``(avg_value, ci_low, ci_high)``
            where ``avg_value`` is the average business value per person,
            ``ci_low`` is the lower bound, and ``ci_high`` is the upper bound of
            the confidence interval.

        Notes
        -----
        - This metric is calculated from the cumulative gain curve at the specified coverage level
        - The function finds the bin closest to the desired coverage (top_fraction)
        - Average value = cumulative_gain_at_coverage / (coverage * population_size)
        - Useful for answering: "If I deploy to 10% coverage, what's the average value per person?"
        - Can be used to compare different targeting strategies (10% vs 20% coverage, etc.)
        - Confidence intervals are computed from the standard error of cumulative gain
          at the target coverage
        - CI = value +/- z * (SE / num_people_treated), where z is the z-score
          for the specified confidence level

        Examples
        --------
        >>> evaluator = UpliftExploreEvaluator("Control", "Treatment A", "Treatment B", n_bins=20)
        >>>
        >>> # Example 1: Average value at 10% coverage (default)
        >>> value = evaluator.metric_avg_value_at_coverage(
        ...     t=test_df["treatment"],
        ...     y=test_df["outcome"],
        ...     tau=predicted_tau
        ... )
        >>> print(f"Avg value per person (10% coverage): ${value:.2f}")
        >>> # Output: "Avg value per person (10% coverage): $15.30"
        >>>
        >>> # Example 2: Compare different coverage levels
        >>> value_5pct = evaluator.metric_avg_value_at_coverage(
        ...     t=test_df["treatment"],
        ...     y=test_df["outcome"],
        ...     tau=predicted_tau,
        ...     top_fraction=0.05
        ... )
        >>> value_20pct = evaluator.metric_avg_value_at_coverage(
        ...     t=test_df["treatment"],
        ...     y=test_df["outcome"],
        ...     tau=predicted_tau,
        ...     top_fraction=0.20
        ... )
        >>> print(f"5% coverage: ${value_5pct:.2f}/person, 20% coverage: ${value_20pct:.2f}/person")
        >>> # Output: "5% coverage: $22.40/person, 20% coverage: $11.20/person"
        >>>
        >>> # Example 3: Total impact calculation for 1M customers at 10% coverage
        >>> value = evaluator.metric_avg_value_at_coverage(
        ...     t=test_df["treatment"],
        ...     y=test_df["outcome"],
        ...     tau=predicted_tau,
        ...     population_size=1_000_000
        ... )
        >>> total_impact = value * (0.1 * 1_000_000)  # value/person * num people
        >>> print(f"Per person: ${value:.2f}, Total for 100K customers: ${total_impact:,.0f}")
        >>> # Output: "Per person: $15.30, Total for 100K customers: $1,530,000"
        >>>
        >>> # Example 4: Analyze specific treatment at 10% coverage
        >>> value = evaluator.metric_avg_value_at_coverage(
        ...     t=test_df["treatment"],
        ...     y=test_df["outcome"],
        ...     tau=predicted_tau,
        ...     treatment_name="Treatment A",
        ...     top_fraction=0.1
        ... )
        >>> print(f"Treatment A avg value (10% coverage): ${value:.2f}/person")
        >>>
        >>> # Example 5: With confidence intervals
        >>> value, ci_low, ci_high = evaluator.metric_avg_value_at_coverage(
        ...     t=test_df["treatment"],
        ...     y=test_df["outcome"],
        ...     tau=predicted_tau,
        ...     top_fraction=0.1,
        ...     return_ci=True,
        ...     confidence_level=0.95
        ... )
        >>> print(
        ...     f"Avg value (10% coverage): ${value:.2f} "
        ...     f"(95% CI: ${ci_low:.2f} to ${ci_high:.2f})"
        ... )
        """
        if tau.shape[1] != len(self.treatment_names):
            raise ValueError("tau must have the same number of columns as treatment_names")

        # Validate top_fraction
        if not 0 < top_fraction <= 1:
            raise ValueError(f"top_fraction must be between 0 and 1, got {top_fraction}")

        # Get the cumulative gain table (with SE if CI requested)
        if return_ci:
            cg, se_cumulative = self.compute_cumulative_gain_table(
                t,
                y,
                tau,
                treatment_name=treatment_name,
                treatment_idx=treatment_idx,
                population_size=population_size,
                return_se=True,
            )
        else:
            cg = self.compute_cumulative_gain_table(
                t,
                y,
                tau,
                treatment_name=treatment_name,
                treatment_idx=treatment_idx,
                population_size=population_size,
            )

        # Find the bin closest to the desired top_fraction
        # coverage column contains cumulative coverage (0 to 1)
        idx_closest = (cg["coverage"] - top_fraction).abs().idxmin()

        # Get the cumulative gain at this coverage
        cumulative_gain = float(cg.loc[idx_closest, "cum_incremental_uplift"])
        actual_coverage = float(cg.loc[idx_closest, "coverage"])

        # Calculate per-person value
        # cumulative_gain is already scaled by population_size
        # We want: gain / number_of_people_treated
        # number_of_people_treated = actual_coverage * population_size
        num_people_treated = actual_coverage * population_size
        value_per_person = (
            cumulative_gain / num_people_treated if num_people_treated > 0 else np.nan
        )

        if return_ci:
            from scipy import stats

            # Get the standard error at the target coverage
            se_at_coverage = float(se_cumulative.iloc[idx_closest])

            # SE for per-person value: SE(cumulative_gain) / num_people_treated
            se_per_person = (
                se_at_coverage / num_people_treated if num_people_treated > 0 else np.nan
            )

            # Calculate confidence interval
            z_score = stats.norm.ppf((1 + confidence_level) / 2)
            ci_low = value_per_person - z_score * se_per_person
            ci_high = value_per_person + z_score * se_per_person

            return float(value_per_person), float(ci_low), float(ci_high)

        return float(value_per_person)

    def metric_predicted_uplift_at_coverage(  # noqa: PLR0915,C901
        self,
        tau: NDArray | pd.DataFrame,
        top_fraction: float = 0.1,
        treatment_name: str | None = None,
        treatment_idx: int | None = None,
    ) -> float:
        """
        Calculate the predicted uplift at a specified population coverage threshold.

        This function answers: "What is the predicted uplift value at the X% coverage
        threshold?" (i.e., the uplift of the marginal person at that cutoff).

        Unlike metric_avg_value_at_coverage which uses actual experimental outcomes,
        this function uses only the model's predictions (tau) to find the predicted
        uplift value at the exact coverage threshold point.

        Parameters
        ----------
        tau : NDArray or pd.DataFrame, shape (n_samples, n_treatments)
            Predicted uplift (CATE) for each treatment vs control.
            If DataFrame, columns should correspond to treatment names.
        top_fraction : float, default=0.1
            The fraction of the population to treat (0 < top_fraction <= 1).
            E.g., 0.1 means treat the top 10% of people ranked by predicted uplift.
        treatment_name : str, optional
            Name of specific treatment to analyze. If provided, only analyzes this treatment.
            Cannot be used with treatment_idx.
        treatment_idx : int, optional
            Index of specific treatment to analyze (0-based). If provided, only analyzes
            this treatment. Cannot be used with treatment_name.

        Returns
        -------
        float
            The predicted uplift at the coverage threshold (the marginal person's uplift).

        Notes
        -----
        - For single-treatment models: Ranks individuals by their predicted uplift for
          that treatment and returns the uplift of the person at the X% threshold
        - For multi-treatment models (when no specific treatment is selected): Ranks
          individuals by their best predicted uplift across all treatments, then
          returns the uplift at the threshold point
        - This is a model-based metric (uses only tau, not actual outcomes)
        - Useful for: setting targeting thresholds, understanding where uplift drops off,
          and determining coverage cutoff points
        - Returns the uplift of the marginal individual at the coverage boundary,
          not the average of everyone above the threshold

        Examples
        --------
        >>> evaluator = UpliftEvaluator("Control", "Treatment A", "Treatment B", n_bins=10)
        >>>
        >>> # Example 1: What's the predicted uplift at the 10% threshold?
        >>> predicted_uplift = evaluator.metric_predicted_uplift_at_coverage(
        ...     tau=predicted_tau,
        ...     top_fraction=0.1
        ... )
        >>> print(f"Predicted uplift at 10% coverage: ${predicted_uplift:.2f}")
        >>> # Output: "Predicted uplift at 10% coverage: $45.32"
        >>>
        >>> # Example 2: What about at the 25% threshold?
        >>> predicted_uplift = evaluator.metric_predicted_uplift_at_coverage(
        ...     tau=predicted_tau,
        ...     top_fraction=0.25
        ... )
        >>> print(f"Predicted uplift at 25% coverage: ${predicted_uplift:.2f}")
        >>>
        >>> # Example 3: For a specific treatment only
        >>> predicted_uplift = evaluator.metric_predicted_uplift_at_coverage(
        ...     tau=predicted_tau,
        ...     top_fraction=0.15,
        ...     treatment_name="Treatment A"
        ... )
        >>> print(f"Treatment A predicted uplift at 15% threshold: ${predicted_uplift:.2f}")
        >>>
        >>> # Example 4: Compare predicted vs actual
        >>> predicted = evaluator.metric_predicted_uplift_at_coverage(
        ...     tau=predicted_tau,
        ...     top_fraction=0.2
        ... )
        >>> actual = evaluator.metric_avg_value_at_coverage(
        ...     t=test_df["treatment"],
        ...     y=test_df["outcome"],
        ...     tau=predicted_tau,
        ...     top_fraction=0.2
        ... )
        >>> print(f"Model predicts: ${predicted:.2f}, Actual: ${actual:.2f}")
        """
        if tau.shape[1] != len(self.treatment_names):
            raise ValueError("tau must have the same number of columns as treatment_names")

        # Validate top_fraction
        if not 0 < top_fraction <= 1:
            raise ValueError(f"top_fraction must be between 0 and 1, got {top_fraction}")

        # Convert tau to numpy array if needed
        if isinstance(tau, pd.DataFrame):
            tau_arr = tau.to_numpy(dtype=np.float32)
        else:
            tau_arr = np.asarray(tau, dtype=np.float32)

        # Ensure tau is 2D
        if tau_arr.ndim == 1:
            tau_arr = tau_arr.reshape(-1, 1)

        # Handle specific treatment selection
        if treatment_name is not None and treatment_idx is not None:
            raise ValueError("Cannot specify both treatment_name and treatment_idx")

        if treatment_name is not None:
            if treatment_name not in self.treatment_names:
                raise ValueError(
                    f"treatment_name='{treatment_name}' not found in treatment_names. "
                    f"Available treatments: {self.treatment_names}"
                )
            treatment_idx = self.treatment_names.index(treatment_name)

        if treatment_idx is not None:
            n_arms = tau_arr.shape[1]
            if treatment_idx < 0 or treatment_idx >= n_arms:
                raise ValueError(
                    f"treatment_idx={treatment_idx} out of range. "
                    f"Model has {n_arms} treatment arms (indices 0-{n_arms - 1})"
                )
            # Select only the specified treatment
            tau_arr = tau_arr[:, treatment_idx : treatment_idx + 1]

        n_samples = tau_arr.shape[0]
        is_single_treatment = tau_arr.shape[1] == 1

        if is_single_treatment:
            # For single treatment: rank by that treatment's uplift
            uplift_values = tau_arr[:, 0]
            sorted_uplift = np.sort(uplift_values)[::-1]  # descending order
            # Get the uplift at the threshold (the last person to be treated)
            threshold_idx = int(np.ceil(top_fraction * n_samples)) - 1
            threshold_idx = max(0, min(threshold_idx, n_samples - 1))  # boundary check
            uplift_at_threshold = sorted_uplift[threshold_idx]
        else:
            # For multi-treatment: rank by best uplift
            # Get the best uplift for each individual
            tau_best = tau_arr.max(axis=1)
            sorted_best_uplift = np.sort(tau_best)[::-1]  # descending order
            # Get the uplift at the threshold
            threshold_idx = int(np.ceil(top_fraction * n_samples)) - 1
            threshold_idx = max(0, min(threshold_idx, n_samples - 1))  # boundary check
            uplift_at_threshold = sorted_best_uplift[threshold_idx]

        return float(uplift_at_threshold)

    def describe_average_customer(  # noqa: C901, PLR0912, PLR0915
        self,
        tau: NDArray | pd.DataFrame,
        X: pd.DataFrame,
        covariates: list[str],
        rollout_threshold: float = 0.0,
        covariate_names: dict[str, str] | None = None,
        trim_outliers: float | None = None,
        categorical_covariates: list[str] | None = None,
        show_significance: bool = False,
    ) -> pd.DataFrame:
        """
        Describe the average characteristics of customers by recommended treatment group.

        This function segments customers based on the model's treatment recommendations
        (applying a rollout rule/threshold), then calculates the average value of specified
        covariates for each segment. This helps answer: "What do customers recommended for
        each treatment look like on average?"

        Parameters
        ----------
        tau : NDArray or pd.DataFrame, shape (n_samples, n_treatments)
            Predicted uplift (CATE) for each treatment vs control.
            If DataFrame, columns should correspond to treatment names.
        X : pd.DataFrame
            DataFrame containing the covariate features to describe.
            Must have the same number of rows as tau.
        covariates : list[str]
            List of column names from X to include in the description.
            E.g., ["py_revenue", "py_agi", "age"]
        rollout_threshold : float, default=0.0
            Threshold for the rollout rule. Customers with best predicted uplift
            above this threshold are assigned their best treatment; others are
            assigned to Control. Default is 0.0 (only treat if positive uplift).
        covariate_names : dict[str, str], optional
            Optional dictionary mapping covariate column names to display names.
            E.g., {"py_revenue": "Prior Year Revenue", "py_agi": "Adjusted Gross Income"}.
            If not provided, original column names are used.
        trim_outliers : float, optional
            If provided, trims outliers before calculating means. Removes values below
            the trim_outliers percentile and above the (100 - trim_outliers) percentile.
            E.g., trim_outliers=1 removes the bottom 1% and top 1% of values for each
            covariate. Default is None (no trimming).
        categorical_covariates : list[str], optional
            List of covariate names that are categorical. These will be one-hot encoded
            and the proportion of each category will be shown for each treatment group.
            E.g., ["filing_status", "state"] will show the distribution of categories
            within each treatment group.
        show_significance : bool, default=False
            If True, adds significance stars to treatment group values indicating
            whether they are statistically different from the Control group.
            Uses t-test for numeric covariates and chi-square test for categorical.
            Stars indicate: 1 star = p < 0.1, 2 stars = p < 0.05, 3 stars = p < 0.01

        Returns
        -------
        pd.DataFrame
            DataFrame with covariates as rows (plus a ``"count"`` row showing
            sample sizes) and treatment groups as columns (``"Control"``,
            ``treatment_1``, ``treatment_2``, etc.). Values are the mean of
            each covariate for each group.

        Notes
        -----
        - Customers are assigned to treatments based on their best predicted
          uplift: if it is <= ``rollout_threshold`` they are assigned to Control,
          otherwise to the best treatment.
        - For multi-treatment models, "best treatment" is the one with highest uplift
        - This is purely predictive (uses only tau and X, not actual outcomes)
        - Useful for understanding which customer segments are targeted for each treatment
        - Can help validate that the model is making sensible recommendations
        - Values are rounded to 3 decimal places; count row shows integers
        - To suppress scientific notation when displaying, set
          ``pd.options.display.float_format = '{:.3f}'.format`` before printing.

        Examples
        --------
        >>> evaluator = UpliftExploreEvaluator("Control", "Treatment A", "Treatment B", n_bins=10)
        >>>
        >>> # Example 1: Basic usage with default rollout rule (uplift > 0)
        >>> description = evaluator.describe_average_customer(
        ...     tau=predicted_tau,
        ...     X=test_df,
        ...     covariates=["py_revenue", "py_agi", "age"]
        ... )
        >>> print(description)
        >>>
        >>> # Example 2: More conservative rollout (only treat if uplift > $10)
        >>> description = evaluator.describe_average_customer(
        ...     tau=predicted_tau,
        ...     X=test_df,
        ...     covariates=["py_revenue", "py_agi", "age"],
        ...     rollout_threshold=10.0
        ... )
        >>> print(description)
        >>>
        >>> # Example 3: Include many covariates
        >>> description = evaluator.describe_average_customer(
        ...     tau=predicted_tau,
        ...     X=test_df,
        ...     covariates=[
        ...         "py_revenue", "py_agi", "age", "state_count",
        ...         "has_dependents", "filing_status"
        ...     ]
        ... )
        >>> # Save to CSV for reporting
        >>> description.to_csv("customer_segments.csv")
        >>>
        >>> # Example 4: Use custom display names
        >>> description = evaluator.describe_average_customer(
        ...     tau=predicted_tau,
        ...     X=test_df,
        ...     covariates=["py_total_revenue", "py_tax_amount_total_income", "py_tax_agi_grp"],
        ...     covariate_names={
        ...         "py_total_revenue": "Prior Year Revenue",
        ...         "py_tax_amount_total_income": "Total Income",
        ...         "py_tax_agi_grp": "AGI Group"
        ...     }
        ... )
        >>> print(description)
        >>>
        >>> # Example 5: Trim outliers to get more robust averages
        >>> description = evaluator.describe_average_customer(
        ...     tau=predicted_tau,
        ...     X=test_df,
        ...     covariates=["py_total_revenue", "py_tax_amount_total_income"],
        ...     trim_outliers=1.0  # Remove bottom 1% and top 1%
        ... )
        >>> print(description)  # More robust to extreme values
        >>>
        >>> # Example 6: Include categorical variables
        >>> description = evaluator.describe_average_customer(
        ...     tau=predicted_tau,
        ...     X=test_df,
        ...     covariates=["py_revenue", "filing_status", "state"],
        ...     categorical_covariates=["filing_status", "state"]
        ... )
        >>> print(description)  # Shows proportions for each category
        >>>
        >>> # Example 7: Show statistical significance
        >>> description = evaluator.describe_average_customer(
        ...     tau=predicted_tau,
        ...     X=test_df,
        ...     covariates=["py_revenue", "py_agi", "filing_status"],
        ...     categorical_covariates=["filing_status"],
        ...     show_significance=True
        ... )
        >>> print(description)  # Adds * ** *** to indicate significance vs Control
        """
        if tau.shape[1] != len(self.treatment_names):
            raise ValueError("tau must have the same number of columns as treatment_names")

        # Convert tau to numpy array if needed
        if isinstance(tau, pd.DataFrame):
            tau_arr = tau.to_numpy(dtype=np.float32)
        else:
            tau_arr = np.asarray(tau, dtype=np.float32)

        # Ensure tau is 2D
        if tau_arr.ndim == 1:
            tau_arr = tau_arr.reshape(-1, 1)

        # Validate dimensions
        if tau_arr.shape[0] != len(X):
            raise ValueError(
                f"tau and X must have the same number of rows. "
                f"Got tau: {tau_arr.shape[0]}, X: {len(X)}"
            )

        # Validate covariates
        missing_covariates = [col for col in covariates if col not in X.columns]
        if missing_covariates:
            raise ValueError(f"The following covariates are not in X: {missing_covariates}")

        # Validate categorical_covariates
        if categorical_covariates is None:
            categorical_covariates = []
        else:
            missing_categorical = [col for col in categorical_covariates if col not in covariates]
            if missing_categorical:
                raise ValueError(
                    f"categorical_covariates must be a subset of argument supplied in "
                    f"covariates parameter. Missing: {missing_categorical}"
                )

        # Separate numeric and categorical covariates
        numeric_covariates = [col for col in covariates if col not in categorical_covariates]

        # Get the best uplift for each individual
        tau_best = tau_arr.max(axis=1)

        # Get recommended treatment using the existing method
        recommended_treatments = self.get_recommended_treatment(tau_arr)

        # Apply rollout threshold: if best uplift <= threshold, assign to Control
        recommended = []
        for i, best_uplift in enumerate(tau_best):
            if best_uplift <= rollout_threshold:
                recommended.append("Control")
            else:
                # Use the recommended treatment from get_recommended_treatment
                recommended.append(recommended_treatments.iloc[i])

        # Create a DataFrame with recommendations
        recommendation_df = pd.DataFrame({"recommended": recommended})

        # Get unique groups in the order: Control, then treatments
        groups = ["Control", *list(self.treatment_names)]
        groups = [g for g in groups if g in recommendation_df["recommended"].unique()]

        # Store raw data for significance testing if needed
        raw_data_by_group = {}
        for group in groups:
            mask = recommendation_df["recommended"] == group
            raw_data_by_group[group] = X.loc[mask.to_numpy(), covariates]

        # Calculate means/proportions for each covariate by group
        results = {}
        for group in groups:
            group_data = raw_data_by_group[group]
            group_results = {}

            # Handle numeric covariates
            if numeric_covariates:
                numeric_data = group_data[numeric_covariates]

                # Apply outlier trimming if requested (only for numeric)
                if trim_outliers is not None:
                    MAX_TRIM_PERCENTAGE = 50
                    if not 0 < trim_outliers < MAX_TRIM_PERCENTAGE:
                        raise ValueError(
                            f"trim_outliers must be between 0 and {MAX_TRIM_PERCENTAGE}, "
                            f"got {trim_outliers}"
                        )
                    # For each numeric covariate, trim outliers
                    trimmed_data = numeric_data.copy()
                    for col in numeric_covariates:
                        lower_percentile = trim_outliers
                        upper_percentile = 100 - trim_outliers
                        lower_bound = numeric_data[col].quantile(lower_percentile / 100)
                        upper_bound = numeric_data[col].quantile(upper_percentile / 100)
                        # Set outliers to NaN (they'll be excluded from mean calculation)
                        trimmed_data.loc[
                            (numeric_data[col] < lower_bound) | (numeric_data[col] > upper_bound),
                            col,
                        ] = np.nan
                    group_results.update(trimmed_data.mean().to_dict())
                else:
                    group_results.update(numeric_data.mean().to_dict())

            # Handle categorical covariates (one-hot encode and show proportions)
            if categorical_covariates:
                for cat_col in categorical_covariates:
                    cat_data = group_data[cat_col]
                    # Get value counts as proportions
                    proportions = cat_data.value_counts(normalize=True)
                    # Add each category as a separate row
                    for category, proportion in proportions.items():
                        # Create row name as "covariate_name: category_value"
                        row_name = f"{cat_col}: {category}"
                        group_results[row_name] = proportion

            results[group] = pd.Series(group_results)

        # Create results DataFrame
        result_df = pd.DataFrame(results)

        # Round to 3 decimals for mean values
        result_df = result_df.round(3)

        # Add difference columns with significance stars if requested
        if show_significance and "Control" in result_df.columns:
            from scipy import stats

            # For each treatment group (excluding Control)
            treatment_groups = [g for g in groups if g != "Control"]
            control_data = raw_data_by_group["Control"]

            # We'll build a new DataFrame with interleaved columns
            new_columns = ["Control"]
            for treatment_group in treatment_groups:
                new_columns.append(treatment_group)
                new_columns.append(f"{treatment_group} Diff")

            # Create new DataFrame with the interleaved column structure
            new_result_df = pd.DataFrame(index=result_df.index)
            new_result_df["Control"] = result_df["Control"]

            for treatment_group in treatment_groups:
                treatment_data = raw_data_by_group[treatment_group]

                # Copy treatment column
                new_result_df[treatment_group] = result_df[treatment_group]

                # Create difference column (as object dtype to hold strings with stars)
                diff_col_name = f"{treatment_group} Diff"
                new_result_df[diff_col_name] = pd.Series(dtype=object)

                # Test numeric covariates with t-test
                for col in numeric_covariates:
                    if col in result_df.index:
                        control_values = control_data[col].dropna()
                        treatment_values = treatment_data[col].dropna()

                        if len(control_values) > 1 and len(treatment_values) > 1:
                            # Calculate difference
                            control_mean = result_df.loc[col, "Control"]
                            treatment_mean = result_df.loc[col, treatment_group]
                            diff = treatment_mean - control_mean

                            # Two-sample t-test
                            _, p_value = stats.ttest_ind(
                                treatment_values, control_values, equal_var=False
                            )
                            stars = _get_significance_stars(p_value)

                            # Format difference with stars
                            new_result_df.loc[col, diff_col_name] = f"{diff:.3f}{stars}"

                # Test categorical covariates with t-test on proportions
                for cat_col in categorical_covariates:
                    control_cat = control_data[cat_col]
                    treatment_cat = treatment_data[cat_col]

                    # Get all categories for this variable
                    all_categories = set(control_cat.unique()) | set(treatment_cat.unique())

                    for category in all_categories:
                        row_name = f"{cat_col}: {category}"
                        if row_name in result_df.index:
                            # Get proportions
                            control_prop = (control_cat == category).mean()
                            treatment_prop = (treatment_cat == category).mean()
                            diff = treatment_prop - control_prop

                            # Create binary indicators for t-test
                            control_binary = (control_cat == category).astype(int)
                            treatment_binary = (treatment_cat == category).astype(int)

                            if len(control_binary) > 1 and len(treatment_binary) > 1:
                                # Two-sample t-test on binary indicator
                                _, p_value = stats.ttest_ind(
                                    treatment_binary, control_binary, equal_var=False
                                )
                                stars = _get_significance_stars(p_value)

                                # Format difference with stars
                                new_result_df.loc[row_name, diff_col_name] = f"{diff:.3f}{stars}"

            result_df = new_result_df

        # Add count row (as integers, not floats)
        count_row = {}
        if show_significance and "Control" in result_df.columns:
            # Need to add counts for both treatment and diff columns
            count_row["Control"] = int((recommendation_df["recommended"] == "Control").sum())
            for treatment_group in [g for g in groups if g != "Control"]:
                mask = recommendation_df["recommended"] == treatment_group
                count_row[treatment_group] = int(mask.sum())
                # No count for diff columns - leave as None
                count_row[f"{treatment_group} Diff"] = None
        else:
            for group in groups:
                mask = recommendation_df["recommended"] == group
                count_row[group] = int(mask.sum())

        # Append count as a new row
        count_df = pd.DataFrame([count_row], index=["count"])
        result_df = pd.concat([result_df, count_df])

        # Apply custom covariate names if provided
        if covariate_names is not None:
            # Create a mapping for renaming, check both original covariates and result_df index
            # This handles both regular covariates and categorical one-hot encoded columns
            rename_mapping = {}
            for idx in result_df.index:
                if idx in covariate_names:
                    rename_mapping[idx] = covariate_names[idx]
            result_df = result_df.rename(index=rename_mapping)

        # Ensure count row has integer type for non-diff columns (convert to int to avoid .0)
        if "count" in result_df.index:
            for col in result_df.columns:
                # Only convert to int if not a diff column and not None
                if "Diff" not in col and pd.notna(result_df.loc["count", col]):
                    result_df.loc["count", col] = int(result_df.loc["count", col])

        return result_df

    def permutation_test(  # noqa: C901, PLR0912, PLR0915
        self,
        t: pd.Series,
        y: pd.Series,
        tau: NDArray | pd.DataFrame,
        metric: str = "max_business_value",
        n_permutations: int = 1000,
        random_seed: int = 42,
        treatment_name: str | None = None,
        treatment_idx: int | None = None,
        population_size: int = 1,
        top_fraction: float = 0.1,
        title: str | None = None,
        subtitle: str | None = None,
        footnote_extra: str | Sequence[str] | None = None,
        figsize: tuple[int] = (10, 6),
    ) -> tuple[float, list[float]]:
        """
        Perform a permutation test by shuffling treatment labels and computing business value.

        This function tests whether the observed metric value is statistically significant by
        comparing it against a null distribution generated by randomly shuffling treatment
        assignments. The test answers the question: "If I randomly reassign who got which
        treatment (shuffle t), but still use my model's original predictions (original tau),
        do I still get good business value/Qini/etc.?"

        If the model is good, randomly reassigning treatments should destroy the predictive
        value, and the observed metric should be significantly better than the permuted values.

        Parameters
        ----------
        t : pd.Series
            Treatment assignment series (values should match control_name and treatment_names)
        y : pd.Series
            Outcome series (e.g., revenue, conversion)
        tau : NDArray or pd.DataFrame
            Pre-computed predicted uplift. This will be used for both observed and permuted
            calculations (original predictions are kept fixed while treatments are shuffled).
        metric : str, default="max_business_value"
            Which metric to use for the permutation test. One of
            ``"max_business_value"`` (default), ``"qini"``, or
            ``"avg_value_at_coverage"``.
        n_permutations : int, default=1000
            Number of permutations to perform (M)
        random_seed : int, default=42
            Random seed for reproducibility
        treatment_name : str, optional
            Name of specific treatment to analyze. Used for "max_business_value" and
            "avg_value_at_coverage" metrics.
        treatment_idx : int, optional
            Index of specific treatment to analyze. Used for "max_business_value" and
            "avg_value_at_coverage" metrics.
        population_size : int, default=1
            Target population size to scale gains. Used for "max_business_value" and
            "avg_value_at_coverage" metrics.
        top_fraction : float, default=0.1
            Fraction of top predicted uplift population to evaluate. Used for
            "avg_value_at_coverage" metric only. Must be between 0 and 1.
        title : str, optional
            Title for the histogram plot. If None, a default title based on the metric is used.
        subtitle : str, optional
            Subtitle displayed below the main title
        footnote_extra : str or list of str, optional
            Additional text to append to the automatic footnote
        figsize : tuple[int], default=(10, 6)
            Figure size (width, height)

        Returns
        -------
        tuple[float, list[float]]
            A tuple ``(observed_value, permuted_values)`` where
            ``observed_value`` is the actual metric with true treatment
            assignments and ``permuted_values`` is a list of metric values
            from permuted treatment assignments.

        Notes
        -----
        - Creates a histogram showing the null distribution (permuted values)
        - Red vertical line indicates the observed value from actual data
        - If observed value is far in the tail, it suggests true treatment effect
        - Uses reproducible random seeds for each permutation
        - P-value can be calculated as: (# permuted >= observed) / n_permutations
        - Supported metrics: ``"max_business_value"`` (tests if targeting strategy
          maximizes business value), ``"qini"`` (tests if model predictions
          correlate with actual uplift), and ``"avg_value_at_coverage"`` (tests
          average value at a specific coverage threshold).

        Examples
        --------
        >>> evaluator = UpliftExploreEvaluator("Control", "Treatment_A", "Treatment_B")
        >>>
        >>> # Test max business value (default)
        >>> observed, permuted = evaluator.permutation_test(
        ...     t=test_treatments,
        ...     y=test_outcomes,
        ...     tau=predicted_tau,
        ...     n_permutations=1000
        ... )
        >>>
        >>> # Test Qini coefficient
        >>> observed_qini, permuted_qini = evaluator.permutation_test(
        ...     t=test_treatments,
        ...     y=test_outcomes,
        ...     tau=predicted_tau,
        ...     metric="qini",
        ...     n_permutations=1000
        ... )
        >>>
        >>> # Test average value at 10% coverage
        >>> observed_avg, permuted_avg = evaluator.permutation_test(
        ...     t=test_treatments,
        ...     y=test_outcomes,
        ...     tau=predicted_tau,
        ...     metric="avg_value_at_coverage",
        ...     top_fraction=0.1,
        ...     n_permutations=1000
        ... )
        >>>
        >>> # Calculate p-value
        >>> p_value = sum(p >= observed for p in permuted) / len(permuted)
        >>> print(f"P-value: {p_value:.4f}")
        >>>
        >>> # Interpretation: Low p-value means your model's predictions are significantly
        >>> # better than random. If p-value is high, the model may not be capturing
        >>> # real treatment effects.
        """
        if tau.shape[1] != len(self.treatment_names):
            raise ValueError("tau must have the same number of columns as treatment_names")

        # Validate metric parameter
        valid_metrics = ["max_business_value", "qini", "avg_value_at_coverage"]
        if metric not in valid_metrics:
            msg = f"metric must be one of {valid_metrics}, got '{metric}'"
            raise ValueError(msg)

        # Warn if top_fraction is specified but metric is not avg_value_at_coverage
        DEFAULT_TOP_FRACTION = 0.1
        if top_fraction != DEFAULT_TOP_FRACTION and metric != "avg_value_at_coverage":
            warnings.warn(
                f"top_fraction parameter is only used with metric='avg_value_at_coverage', "
                f"but metric='{metric}' was specified. The top_fraction value will be ignored.",
                UserWarning,
                stacklevel=2,
            )

        # Set default title based on metric if not provided
        if title is None:
            if metric == "max_business_value":
                title = "Permutation Test: Business Value Distribution"
            elif metric == "qini":
                title = "Permutation Test: Qini Coefficient Distribution"
            elif metric == "avg_value_at_coverage":
                title = f"Permutation Test: Avg Value at {top_fraction:.0%} Coverage"

        # Ensure data has clean indices for alignment
        t_reset = t.reset_index(drop=True)
        y_reset = y.reset_index(drop=True)

        # Use provided tau for observed value
        tau_observed = tau.reset_index(drop=True) if hasattr(tau, "reset_index") else tau
        if isinstance(tau_observed, pd.DataFrame):
            tau_observed = tau_observed.values

        # Calculate observed metric value with actual treatment assignments
        if metric == "max_business_value":
            observed_value, _ = self.metric_max_business_value(
                t=t_reset,
                y=y_reset,
                tau=tau_observed,
                treatment_name=treatment_name,
                treatment_idx=treatment_idx,
                population_size=population_size,
                return_ci=False,
            )
            metric_label = "Maximum Business Value"
        elif metric == "qini":
            observed_value, _ = compute_qini(
                tau_observed,
                t_reset,
                y_reset,
                self.control_name,
                *self.treatment_names,
            )
            metric_label = "Qini Coefficient"
        elif metric == "avg_value_at_coverage":
            observed_value = self.metric_avg_value_at_coverage(
                t=t_reset,
                y=y_reset,
                tau=tau_observed,
                top_fraction=top_fraction,
                treatment_name=treatment_name,
                treatment_idx=treatment_idx,
                population_size=population_size,
                return_ci=False,
            )
            metric_label = f"Avg Value at {top_fraction:.0%} Coverage"

        # Perform permutations
        # Key insight: Keep tau (predictions) fixed, shuffle t (treatment assignments)
        # This tests if the model's predictions still work when treatments are randomly reassigned
        permuted_values = []

        for i in range(n_permutations):
            # Shuffle treatment assignments to break the treatment-outcome relationship
            t_shuffled = t_reset.sample(frac=1, random_state=random_seed + i).reset_index(drop=True)

            # Calculate metric value with shuffled treatments but ORIGINAL predictions
            # This tests: "Do my predictions still work if I randomly reassign treatments?"
            if metric == "max_business_value":
                perm_value, _ = self.metric_max_business_value(
                    t=t_shuffled,
                    y=y_reset,
                    tau=tau_observed,  # Use original tau, not re-predicted
                    treatment_name=treatment_name,
                    treatment_idx=treatment_idx,
                    population_size=population_size,
                    return_ci=False,
                )
            elif metric == "qini":
                perm_value, _ = compute_qini(
                    tau_observed,  # Use original tau, not re-predicted
                    t_shuffled,
                    y_reset,
                    self.control_name,
                    *self.treatment_names,
                )
            elif metric == "avg_value_at_coverage":
                perm_value = self.metric_avg_value_at_coverage(
                    t=t_shuffled,
                    y=y_reset,
                    tau=tau_observed,  # Use original tau, not re-predicted
                    top_fraction=top_fraction,
                    treatment_name=treatment_name,
                    treatment_idx=treatment_idx,
                    population_size=population_size,
                    return_ci=False,
                )

            permuted_values.append(perm_value)

        # Create histogram plot
        fig, ax = plt.subplots(figsize=figsize)

        ax.hist(permuted_values, bins=50, alpha=0.7, color="skyblue", edgecolor="black")
        ax.axvline(
            observed_value,
            color="red",
            linestyle="--",
            linewidth=2,
            label=f"Actual {metric_label.lower()} = {observed_value:.2f}",
        )

        ax.set_xlabel(metric_label, fontsize=11)
        ax.set_ylabel("Frequency", fontsize=11)
        ax.tick_params(axis="both", labelsize=9)

        # Add title and subtitle (consistent with other plots)
        fig.suptitle(title, fontsize=14, fontweight="bold", y=0.98)
        if subtitle:
            fig.text(0.5, 0.935, subtitle, ha="center", va="top", fontsize=10)

        ax.legend(fontsize=10)
        ax.grid(True, axis="y", alpha=0.3)

        # Calculate and display p-value
        p_value = sum(p >= observed_value for p in permuted_values) / n_permutations
        n_perm_above = sum(p >= observed_value for p in permuted_values)
        ax.text(
            0.02,
            0.98,
            f"P-value = {p_value:.4f}\n({n_perm_above}/{n_permutations} permutations ≥ observed)",
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        )

        # Add footnote (consistent with other plots)
        if metric == "max_business_value":
            metric_name = "business value"
        elif metric == "qini":
            metric_name = "Qini coefficient"
        elif metric == "avg_value_at_coverage":
            metric_name = f"average value at {top_fraction:.0%} coverage"

        base_foot = (
            f"Permutation test: Treatment labels were randomly shuffled {n_permutations:,} times "
            f"while keeping model predictions fixed. For each shuffle, {metric_name} "
            "was calculated. The histogram shows the null distribution; the red line shows "
            "the observed value with actual labels."
        )

        if footnote_extra:
            if isinstance(footnote_extra, list | tuple):
                extra = " ".join(s.strip() for s in footnote_extra if s is not None)
            else:
                extra = str(footnote_extra).strip()
            footnote = f"{base_foot} {extra}" if extra else base_foot
        else:
            footnote = base_foot

        fig.text(
            0.5,
            0.01,
            footnote,
            ha="center",
            fontsize=9,
            wrap=True,
        )

        plt.tight_layout(rect=[0, 0.05, 1, 0.96 if subtitle else 0.92])
        plt.show()

        return observed_value, permuted_values

    def _get_recommended_policy(
        self,
        tau: NDArray,
        threshold: float,
    ) -> pd.Series:
        """Get recommended policy for each observation based on uplift predictions.

        Unlike get_recommended_treatment, this method includes a threshold check
        and recommends control when max uplift <= threshold.
        """
        best_uplift = np.max(tau, axis=1)
        best_treatment_idx = np.argmax(tau, axis=1)
        recommendations = np.where(
            best_uplift > threshold,
            np.array(self.treatment_names)[best_treatment_idx],
            self.control_name,
        )
        return pd.Series(recommendations)

    def _get_slice_indices(
        self,
        tau: NDArray,
        top_fraction: float,
        fraction_range: tuple[float, float] | None,
    ) -> NDArray:
        """Get indices of observations in the specified slice based on uplift ranking."""
        n_samples = len(tau)
        best_uplift = np.max(tau, axis=1) if tau.ndim > 1 else tau
        ranks = np.argsort(np.argsort(best_uplift)[::-1])
        percentiles = ranks / n_samples

        if fraction_range is not None:
            low, high = fraction_range
            mask = (percentiles >= low) & (percentiles < high)
        else:
            mask = percentiles < top_fraction

        return np.where(mask)[0]

    def _build_crosstab(
        self,
        recs1: pd.Series,
        recs2: pd.Series,
        all_categories: list[str],
        normalize: bool,
    ) -> pd.DataFrame:
        """Build a crosstab of recommendations from two models with totals."""
        crosstab = pd.crosstab(recs1, recs2, normalize="all" if normalize else False)

        for cat in all_categories:
            if cat not in crosstab.index:
                crosstab.loc[cat] = 0
            if cat not in crosstab.columns:
                crosstab[cat] = 0

        crosstab = crosstab.reindex(index=all_categories, columns=all_categories, fill_value=0)

        # Add totals row and column
        crosstab["Total"] = crosstab.sum(axis=1)
        crosstab.loc["Total"] = crosstab.sum(axis=0)

        return crosstab

    def _compute_detailed_overlap(self, tau1: NDArray, tau2: NDArray, n_bins: int) -> pd.DataFrame:
        """Compute detailed bin distribution for model overlap."""
        bins1 = assign_bins(pd.Series(tau1), n_bins)
        bins2 = assign_bins(pd.Series(tau2), n_bins)

        top_bin = 1
        model1_top_mask = bins1 == top_bin
        model2_top_mask = bins2 == top_bin

        dist_model1_top_in_model2 = bins2[model1_top_mask].value_counts(normalize=True).sort_index()
        dist_model2_top_in_model1 = bins1[model2_top_mask].value_counts(normalize=True).sort_index()

        all_bins = pd.Index(range(1, n_bins + 1), name="bin")
        dist_model1_top_in_model2 = dist_model1_top_in_model2.reindex(all_bins, fill_value=0.0)
        dist_model2_top_in_model1 = dist_model2_top_in_model1.reindex(all_bins, fill_value=0.0)

        result = pd.DataFrame(
            {
                "model1_top_in_model2_bins": dist_model1_top_in_model2,
                "model2_top_in_model1_bins": dist_model2_top_in_model1,
            }
        )
        result.index.name = "bin"
        return result

    def compare_model_overlap(
        self,
        tau1: NDArray,
        tau2: NDArray,
        top_fraction: float = 0.1,
        detailed: bool = False,
        n_bins: int | None = None,
    ) -> float | pd.DataFrame:
        """
        Compare overlap between top segments of two uplift models.

        This method answers the question: "What percent of people in the top decile
        (or top_fraction) are the same across two models?"

        Parameters
        ----------
        tau1 : array-like
            Predicted uplift from model 1. Can be 1D or 2D array.
            If 2D, the best uplift across treatments is used.
        tau2 : array-like
            Predicted uplift from model 2. Can be 1D or 2D array.
            If 2D, the best uplift across treatments is used.
        top_fraction : float, default=0.1
            Fraction of population to consider as "top" segment (e.g., 0.1 = top 10%).
        detailed : bool, default=False
            If False, returns only the overlap percentage.
            If True, returns a DataFrame showing the distribution of each model's
            top segment across the other model's deciles.
        n_bins : int, optional
            Number of bins to use for the detailed breakdown. If None, uses
            the evaluator's n_bins attribute.

        Returns
        -------
        float or pd.DataFrame
            If detailed=False: Percentage of overlap (0-1) between top segments.
            If detailed=True: DataFrame with two columns showing distribution of
            each model's top segment across the other model's bins.

        Examples
        --------
        >>> evaluator = UpliftExploreEvaluator("Control", "Treat A", "Treat B")
        >>> tau1 = model1.predict(X)
        >>> tau2 = model2.predict(X)
        >>> # Simple overlap percentage
        >>> overlap = evaluator.compare_model_overlap(tau1, tau2, top_fraction=0.1)
        >>> print(f"Top decile overlap: {overlap:.1%}")
        Top decile overlap: 65.3%

        >>> # Detailed breakdown
        >>> breakdown = evaluator.compare_model_overlap(tau1, tau2, detailed=True)
        >>> print(breakdown)

        Notes
        -----
        This comparison only makes sense when both models are predicting uplift
        for the same (or comparable) treatments. Comparing models trained on
        different treatments would not yield meaningful results.
        """
        tau1 = np.asarray(tau1)
        tau2 = np.asarray(tau2)

        if tau1.shape[0] != tau2.shape[0]:
            raise ValueError(
                f"tau1 and tau2 must have the same number of observations. "
                f"Got {tau1.shape[0]} and {tau2.shape[0]}."
            )

        # Flatten to 1D: use best uplift across treatments if multi-treatment
        if tau1.ndim > 1 and tau1.shape[1] > 1:
            tau1 = compute_best_uplift_among_treatments(tau1)
        else:
            tau1 = tau1.flatten()

        if tau2.ndim > 1 and tau2.shape[1] > 1:
            tau2 = compute_best_uplift_among_treatments(tau2)
        else:
            tau2 = tau2.flatten()

        n_samples = len(tau1)
        top_n = int(np.ceil(n_samples * top_fraction))

        top_indices_1 = set(np.argsort(tau1)[::-1][:top_n])
        top_indices_2 = set(np.argsort(tau2)[::-1][:top_n])

        overlap_count = len(top_indices_1 & top_indices_2)
        overlap_fraction = overlap_count / top_n

        if not detailed:
            return overlap_fraction

        n_bins = n_bins or self.n_bins
        return self._compute_detailed_overlap(tau1, tau2, n_bins)

    def compare_treatment_recommendations(  # noqa: PLR0915
        self,
        tau1: NDArray,
        tau2: NDArray,
        threshold1: float = 0.0,
        threshold2: float = 0.0,
        top_fraction: float | None = None,
        fraction_range: tuple[float, float] | None = None,
        detailed: bool = False,
        normalize: bool = True,
    ) -> dict[str, float] | dict[str, pd.DataFrame]:
        """
        Compare treatment recommendations between two uplift models.

        This method analyzes whether two models recommend the same treatment
        for users in a specified slice (e.g., top decile) of the population.

        Parameters
        ----------
        tau1 : array-like, shape (n_samples, n_treatments)
            Predicted uplift from model 1.
        tau2 : array-like, shape (n_samples, n_treatments)
            Predicted uplift from model 2.
        threshold1 : float, default=0.0
            Threshold for model 1 recommendations. If max uplift <= threshold1,
            control is recommended.
        threshold2 : float, default=0.0
            Threshold for model 2 recommendations. If max uplift <= threshold2,
            control is recommended.
        top_fraction : float, optional
            Fraction of population to consider as "top" segment (e.g., 0.1 = top 10%).
            If None (default), analyzes the entire population.
            Ignored if fraction_range is provided.
        fraction_range : tuple[float, float], optional
            Custom range of percentiles to analyze, e.g., (0.05, 0.15) for the
            5th to 15th percentile from the top. Overrides top_fraction if provided.
        detailed : bool, default=False
            If False, returns agreement rates for each model's slice.
            If True, returns crosstab DataFrames showing recommendation distributions.
        normalize : bool, default=True
            If True, crosstab values are proportions (sum to 1.0).
            If False, crosstab values are counts. Only applies when detailed=True.

        Returns
        -------
        dict[str, float] or dict[str, pd.DataFrame]
            If ``detailed=False``, returns a dict with agreement rates:
            ``"overall_agreement"`` (overall agreement rate across all users, or
            sliced users if top_fraction/fraction_range specified),
            ``"model1_slice_agreement"`` and ``"model2_slice_agreement"``
            (only present when slicing is applied).

            If ``detailed=True``, returns a dict with crosstab DataFrames:
            ``"overall"`` (crosstab for all or sliced users),
            ``"model1_slice"`` and ``"model2_slice"`` (only present when
            slicing is applied).

        Examples
        --------
        >>> evaluator = UpliftExploreEvaluator("Control", "Treat A", "Treat B")
        >>> tau1 = model1.predict(X)
        >>> tau2 = model2.predict(X)

        >>> # Entire population agreement
        >>> agreement = evaluator.compare_treatment_recommendations(tau1, tau2)
        >>> print(f"Overall agreement: {agreement['overall_agreement']:.1%}")

        >>> # Top decile only
        >>> agreement = evaluator.compare_treatment_recommendations(
        ...     tau1, tau2, top_fraction=0.1
        ... )
        >>> print(f"Agreement in Model 1's top decile: {agreement['model1_slice_agreement']:.1%}")

        >>> # Detailed crosstabs for entire population
        >>> crosstabs = evaluator.compare_treatment_recommendations(
        ...     tau1, tau2, detailed=True
        ... )
        >>> print(crosstabs["overall"])

        >>> # Custom slice (5th to 15th percentile)
        >>> result = evaluator.compare_treatment_recommendations(
        ...     tau1, tau2, fraction_range=(0.05, 0.15)
        ... )

        >>> # Different thresholds for each model
        >>> result = evaluator.compare_treatment_recommendations(
        ...     tau1, tau2, threshold1=5.0, threshold2=0.0
        ... )

        Notes
        -----
        This comparison only makes sense when both models are predicting uplift
        for the same treatments.

        - If no slicing (``top_fraction=None`` and ``fraction_range=None``),
          analyzes agreement across the entire population.
        - If slicing is specified, analyzes both directions:
          (1) users in Model 1's top slice and whether they get the same
          recommendation from Model 2, and (2) the reverse.
        """
        tau1 = np.asarray(tau1)
        tau2 = np.asarray(tau2)

        if tau1.shape[0] != tau2.shape[0]:
            raise ValueError(
                f"tau1 and tau2 must have the same number of observations. "
                f"Got {tau1.shape[0]} and {tau2.shape[0]}."
            )

        n_treatments = len(self.treatment_names)
        if tau1.shape[1] != n_treatments or tau2.shape[1] != n_treatments:
            raise ValueError(
                f"Number of treatments in tau arrays must match treatment_names. "
                f"Got tau1: {tau1.shape[1]}, tau2: {tau2.shape[1]}, "
                f"treatment_names: {n_treatments}."
            )

        recs1 = self._get_recommended_policy(tau1, threshold1)
        recs2 = self._get_recommended_policy(tau2, threshold2)

        all_categories = [self.control_name, *list(self.treatment_names)]

        # Check if slicing is requested
        use_slicing = top_fraction is not None or fraction_range is not None

        if not use_slicing:
            # No slicing - analyze entire population
            if not detailed:
                overall_agreement = (recs1 == recs2).mean()
                return {"overall_agreement": overall_agreement}
            overall_crosstab = self._build_crosstab(recs1, recs2, all_categories, normalize)
            return {"overall": overall_crosstab}

        # Slicing requested - analyze both model's slices
        slice_indices_1 = self._get_slice_indices(tau1, top_fraction, fraction_range)
        slice_indices_2 = self._get_slice_indices(tau2, top_fraction, fraction_range)

        recs1_in_slice1 = recs1.iloc[slice_indices_1]
        recs2_in_slice1 = recs2.iloc[slice_indices_1]

        recs1_in_slice2 = recs1.iloc[slice_indices_2]
        recs2_in_slice2 = recs2.iloc[slice_indices_2]

        if not detailed:
            agreement1 = (recs1_in_slice1 == recs2_in_slice1).mean()
            agreement2 = (recs1_in_slice2 == recs2_in_slice2).mean()
            return {
                "model1_slice_agreement": agreement1,
                "model2_slice_agreement": agreement2,
            }

        # detailed=True with slicing
        crosstab1 = self._build_crosstab(
            recs1_in_slice1, recs2_in_slice1, all_categories, normalize
        )
        crosstab1.index.name = "Model 1 Recommends"
        crosstab1.columns.name = "Model 2 Recommends"

        crosstab2 = self._build_crosstab(
            recs2_in_slice2, recs1_in_slice2, all_categories, normalize
        )
        crosstab2.index.name = "Model 2 Recommends"
        crosstab2.columns.name = "Model 1 Recommends"

        return {
            "model1_slice": crosstab1,
            "model2_slice": crosstab2,
        }

    def compare_rank_correlation(  # noqa: C901, PLR0912, PLR0915
        self,
        tau1: NDArray,
        tau2: NDArray,
        method: str = "kendall",
        top_fraction: float | None = None,
        fraction_range: tuple[float, float] | None = None,
        slice_by: str = "both",
        plot: bool = False,
        figsize: tuple[int, int] = (8, 8),
        vmin: float | None = None,
        vmax: float | None = None,
    ) -> float:
        """
        Compare rank correlation between two uplift models.

        This method measures how similarly two models rank individuals,
        regardless of the absolute uplift values they predict.

        Parameters
        ----------
        tau1 : array-like
            Predicted uplift from model 1. Can be 1D or 2D array.
            If 2D, the best uplift across treatments is used.
        tau2 : array-like
            Predicted uplift from model 2. Can be 1D or 2D array.
            If 2D, the best uplift across treatments is used.
        method : str, default="kendall"
            Correlation method: "kendall" or "spearman".
        top_fraction : float, optional
            If provided, only include individuals in the top X% (e.g., 0.1 = top 10%).
            The slice is determined by ``slice_by`` parameter.
        fraction_range : tuple[float, float], optional
            Custom range of percentiles, e.g., (0.05, 0.15) for 5th to 15th percentile.
            Overrides top_fraction if provided.
        slice_by : str, default="both"
            How to determine the slice. One of ``"model1"`` (Model 1's top
            segment), ``"model2"`` (Model 2's top segment), or ``"both"``
            (intersection of both models' top segments).
        plot : bool, default=False
            If True, display a scatter plot of Model 1 ranks vs Model 2 ranks.
        figsize : tuple[int, int], default=(8, 8)
            Figure size for the scatter plot.
        vmin : float, optional
            Minimum value for hexbin color scale. If None, uses data minimum.
            Useful for consistent color scales across multiple comparison plots.
        vmax : float, optional
            Maximum value for hexbin color scale. If None, uses data maximum.
            Useful for consistent color scales across multiple comparison plots.

        Returns
        -------
        float
            The rank correlation coefficient (-1 to +1).
            +1 = perfect agreement, 0 = no relationship, -1 = complete reversal.

        Examples
        --------
        >>> evaluator = UpliftExploreEvaluator("Control", "Treat A", "Treat B")
        >>> tau1 = model1.predict(X)
        >>> tau2 = model2.predict(X)
        >>> # Overall rank correlation
        >>> corr = evaluator.compare_rank_correlation(tau1, tau2)
        >>> print(f"Kendall correlation: {corr:.3f}")

        >>> # Correlation among top 20% of both models
        >>> corr = evaluator.compare_rank_correlation(
        ...     tau1, tau2, top_fraction=0.2, slice_by="both"
        ... )

        >>> # With scatter plot
        >>> corr = evaluator.compare_rank_correlation(tau1, tau2, plot=True)

        >>> # With consistent color scale across multiple plots
        >>> corr_1_2 = evaluator.compare_rank_correlation(tau1, tau2, plot=True, vmin=1, vmax=100)
        >>> corr_1_3 = evaluator.compare_rank_correlation(tau1, tau3, plot=True, vmin=1, vmax=100)
        """
        from scipy.stats import kendalltau, spearmanr

        tau1 = np.asarray(tau1)
        tau2 = np.asarray(tau2)

        if tau1.shape[0] != tau2.shape[0]:
            raise ValueError(
                f"tau1 and tau2 must have the same number of observations. "
                f"Got {tau1.shape[0]} and {tau2.shape[0]}."
            )

        if method not in ("kendall", "spearman"):
            raise ValueError(f"method must be 'kendall' or 'spearman', got '{method}'")

        if slice_by not in ("model1", "model2", "both"):
            raise ValueError(f"slice_by must be 'model1', 'model2', or 'both', got '{slice_by}'")

        # Flatten to 1D: use best uplift across treatments if multi-treatment
        if tau1.ndim > 1 and tau1.shape[1] > 1:
            tau1 = compute_best_uplift_among_treatments(tau1)
        else:
            tau1 = tau1.flatten()

        if tau2.ndim > 1 and tau2.shape[1] > 1:
            tau2 = compute_best_uplift_among_treatments(tau2)
        else:
            tau2 = tau2.flatten()

        # Compute ranks (1 = highest uplift)
        ranks1 = len(tau1) - np.argsort(np.argsort(tau1))
        ranks2 = len(tau2) - np.argsort(np.argsort(tau2))

        # Apply slicing if requested
        if top_fraction is not None or fraction_range is not None:
            indices1 = self._get_slice_indices(tau1, top_fraction or 0.1, fraction_range)
            indices2 = self._get_slice_indices(tau2, top_fraction or 0.1, fraction_range)

            if slice_by == "model1":
                mask = np.isin(np.arange(len(tau1)), indices1)
            elif slice_by == "model2":
                mask = np.isin(np.arange(len(tau2)), indices2)
            else:  # both
                mask = np.isin(np.arange(len(tau1)), indices1) & np.isin(
                    np.arange(len(tau2)), indices2
                )

            ranks1 = ranks1[mask]
            ranks2 = ranks2[mask]

        # Compute correlation
        if method == "kendall":
            corr, _ = kendalltau(ranks1, ranks2)
        else:
            corr, _ = spearmanr(ranks1, ranks2)

        # Plot if requested
        if plot:
            _fig, ax = plt.subplots(figsize=figsize)

            # Use hexbin to show density with optional vmin/vmax
            hexbin = ax.hexbin(
                ranks1,
                ranks2,
                gridsize=30,
                cmap="Blues",
                mincnt=1,
                alpha=0.8,
                vmin=vmin,
                vmax=vmax,
            )
            plt.colorbar(hexbin, ax=ax, label="Count")

            # Add diagonal reference line
            min_rank = min(ranks1.min(), ranks2.min())
            max_rank = max(ranks1.max(), ranks2.max())
            ax.plot(
                [min_rank, max_rank],
                [min_rank, max_rank],
                "r--",
                linewidth=2,
                label="Perfect agreement",
            )

            ax.set_xlabel("Model 1 Rank (1 = highest uplift)", fontsize=11)
            ax.set_ylabel("Model 2 Rank (1 = highest uplift)", fontsize=11)

            title = f"Rank Comparison ({method.capitalize()} correlation: {corr:.3f})"
            ax.set_title(title, fontsize=12, fontweight="bold")

            # Add subtitle if sliced
            if top_fraction is not None or fraction_range is not None:
                if fraction_range:
                    slice_desc = f"{fraction_range[0]:.0%} to {fraction_range[1]:.0%}"
                else:
                    slice_desc = f"top {top_fraction:.0%}"
                subtitle = f"Slice: {slice_desc} (by {slice_by}), n={len(ranks1):,}"
                ax.text(0.5, 1.02, subtitle, transform=ax.transAxes, ha="center", fontsize=10)

            ax.legend(loc="upper left")
            ax.grid(True, alpha=0.3)

            plt.tight_layout()
            plt.show()

        return corr

    def summarize_treatment_margins(  # noqa: PLR0915
        self,
        tau: NDArray,
        threshold: float | None = None,
        top_fraction: float | None = None,
        fraction_range: tuple[float, float] | None = None,
    ) -> dict[str, float | pd.DataFrame]:
        """
        Summarize treatment margins to understand model decisiveness.

        This method analyzes how decisive the model is in choosing treatments.
        For each individual, it computes the margin between the best and second-best
        treatment uplift. Larger margins indicate more confident/decisive predictions.

        Parameters
        ----------
        tau : array-like, shape (n_samples, n_treatments)
            Predicted uplift for each treatment vs control.
        threshold : float, optional
            Margin threshold for "clear winner". If None (default), uses 1 standard
            deviation of the best uplift distribution across all individuals.
        top_fraction : float, optional
            If provided, only analyze individuals in the top X% (e.g., 0.1 = top 10%).
            Based on best uplift ranking.
        fraction_range : tuple[float, float], optional
            Custom range of percentiles, e.g., (0.05, 0.15) for 5th to 15th percentile.
            Overrides top_fraction if provided.

        Returns
        -------
        dict
            Dictionary with the following keys:

            - "threshold": The margin threshold used for "clear winner" determination.
            - "summary": DataFrame with columns ``recommended_treatment``,
              ``count``, ``mean_margin``, ``median_margin``, ``std_margin``, and
              ``pct_clear_winner`` (proportion with margin > threshold, 0-1).
              Includes an "Overall" row summarizing all individuals.
            - "treatment_<idx>_details": For each treatment (0-indexed), a DataFrame
              showing what the second-best treatment was, with the same statistics.
              Returns None for treatments with no recommendations.
              Example keys: "treatment_0_details", "treatment_1_details".

        Examples
        --------
        >>> evaluator = UpliftExploreEvaluator("Control", "Treat A", "Treat B")
        >>> tau = model.predict(X)
        >>> result = evaluator.summarize_treatment_margins(tau)
        >>> print(f"Clear winner threshold: {result['threshold']:.2f}")
        >>> print(result['summary'])
        >>> print(result['treatment_0_details'])  # Detailed breakdown for first treatment

        >>> # Top decile only
        >>> result = evaluator.summarize_treatment_margins(tau, top_fraction=0.1)

        >>> # Custom threshold
        >>> result = evaluator.summarize_treatment_margins(tau, threshold=5.0)

        Notes
        -----
        For single-treatment models, a warning is issued and the function returns
        metrics based on uplift vs control (margin is the uplift itself).
        """
        import warnings

        tau = np.asarray(tau)

        if tau.ndim == 1 or (tau.ndim == 2 and tau.shape[1] == 1):  # noqa: PLR2004
            warnings.warn(
                "Single-treatment model detected. Margins are computed as uplift vs control "
                "(best treatment vs doing nothing). For multi-treatment models, margin is "
                "the gap between best and second-best treatment.",
                UserWarning,
                stacklevel=2,
            )
            tau = tau.reshape(-1, 1)
            single_treatment = True
        else:
            single_treatment = False

        n_treatments = tau.shape[1]

        # Apply slicing if requested
        if top_fraction is not None or fraction_range is not None:
            best_uplift_all = np.max(tau, axis=1)
            indices = self._get_slice_indices(best_uplift_all, top_fraction or 0.1, fraction_range)
            tau = tau[indices]

        # Compute best and second-best uplift
        if single_treatment:
            best_uplift = tau.flatten()
            second_best_uplift = np.zeros(len(best_uplift))
            margins = best_uplift  # Margin vs control
        else:
            sorted_tau = np.sort(tau, axis=1)[:, ::-1]
            best_uplift = sorted_tau[:, 0]
            second_best_uplift = sorted_tau[:, 1] if n_treatments > 1 else np.zeros(len(tau))
            margins = best_uplift - second_best_uplift

        # Determine threshold
        if threshold is None:
            threshold = np.std(best_uplift)

        # Get recommended treatment and second-best treatment
        best_treatment_idx = np.argmax(tau, axis=1)
        recommendations = np.where(
            best_uplift > 0,
            np.array(self.treatment_names)[best_treatment_idx],
            self.control_name,
        )

        # Get second-best treatment for detailed breakdown
        if not single_treatment and n_treatments > 1:
            # Create augmented array with control (uplift=0) as first column
            tau_with_control = np.column_stack([np.zeros(len(tau)), tau])
            # Sort all options (control + treatments) to find second-best
            sorted_indices = np.argsort(tau_with_control, axis=1)[:, ::-1]
            second_best_idx = sorted_indices[:, 1]
            # Map indices: 0 = control, 1+ = treatments
            all_options = np.array([self.control_name, *self.treatment_names])
            second_best_treatments = all_options[second_best_idx]
        else:
            second_best_treatments = np.array([self.control_name] * len(tau))

        # Build DataFrame
        df = pd.DataFrame(
            {
                "recommended_treatment": recommendations,
                "second_best_treatment": second_best_treatments,
                "margin": margins,
                "is_clear": margins > threshold,
            }
        )

        # Compute stats by recommended treatment
        stats = (
            df.groupby("recommended_treatment", observed=True)
            .agg(
                count=("margin", "size"),
                mean_margin=("margin", "mean"),
                median_margin=("margin", "median"),
                std_margin=("margin", "std"),
                pct_clear_winner=("is_clear", "mean"),
            )
            .reset_index()
        )

        # Add overall row
        overall = pd.DataFrame(
            {
                "recommended_treatment": ["Overall"],
                "count": [len(df)],
                "mean_margin": [df["margin"].mean()],
                "median_margin": [df["margin"].median()],
                "std_margin": [df["margin"].std()],
                "pct_clear_winner": [df["is_clear"].mean()],
            }
        )

        summary = pd.concat([stats, overall], ignore_index=True)

        # Create detailed breakdown for each treatment
        result = {"threshold": threshold, "summary": summary}

        # For each treatment (except control), create detailed breakdown
        for idx, treatment in enumerate(self.treatment_names):
            # Filter to rows where this treatment was recommended
            treatment_df = df[df["recommended_treatment"] == treatment].copy()

            if len(treatment_df) == 0:
                result[f"treatment_{idx}_details"] = None
                continue

            # Compute stats by second-best treatment
            second_best_stats = (
                treatment_df.groupby("second_best_treatment", observed=True)
                .agg(
                    count=("margin", "size"),
                    mean_margin=("margin", "mean"),
                    median_margin=("margin", "median"),
                    std_margin=("margin", "std"),
                    pct_clear_winner=("is_clear", "mean"),
                )
                .reset_index()
            )

            # Add overall row for this treatment
            treatment_overall = pd.DataFrame(
                {
                    "second_best_treatment": ["Overall"],
                    "count": [len(treatment_df)],
                    "mean_margin": [treatment_df["margin"].mean()],
                    "median_margin": [treatment_df["margin"].median()],
                    "std_margin": [treatment_df["margin"].std()],
                    "pct_clear_winner": [treatment_df["is_clear"].mean()],
                }
            )

            treatment_details = pd.concat([second_best_stats, treatment_overall], ignore_index=True)
            result[f"treatment_{idx}_details"] = treatment_details

        return result

    def compare_feature_importance(  # noqa: PLR0915
        self,
        importance1: NDArray,
        importance2: NDArray,
        feature_names: list[str],
        top_n: int = 10,
        detailed: bool = False,
        sort_by: str = "model1_importance",
        unique_top_n: int = 15,
    ) -> dict | pd.DataFrame:
        """
        Compare feature importance between two uplift models.

        This method analyzes whether two models rely on similar features
        for making predictions.

        Parameters
        ----------
        importance1 : array-like
            Feature importance values from model 1 (e.g., ``feature_importances_``,
            SHAP values, or permutation importance).
        importance2 : array-like
            Feature importance values from model 2.
        feature_names : list[str]
            Names of the features corresponding to the importance arrays.
        top_n : int, default=10
            Number of top features to use for overlap calculation.
        detailed : bool, default=False
            If False, returns summary metrics only.
            If True, returns detailed DataFrame with per-feature comparison.
        sort_by : str, default="model1_importance"
            How to sort the detailed DataFrame. One of ``"model1_importance"``
            (sort by model 1's importance, high to low),
            ``"model2_importance"`` (sort by model 2's importance, high to low),
            or ``"abs_rank_diff"`` (sort by absolute rank difference, high to
            low — features with zero importance in both models are filtered out).
        unique_top_n : int, default=15
            Number of unique features to show in model1_unique and model2_unique tables.
            Only applies when detailed=True.

        Returns
        -------
        dict or pd.DataFrame
            If ``detailed=False``, returns a dictionary with summary metrics:
            ``"top_N_overlap"`` (proportion of top N features that overlap, 0-1),
            ``"top_N_overlap_count"`` (number of features in both top N), and
            ``"mean_rank_diff"`` (average absolute rank difference across all features).

            If ``detailed=True``, returns a dictionary with DataFrames:

            - ``"comparison"``: Main comparison DataFrame with columns
              ``feature``, ``model1_importance``, ``model2_importance``,
              ``model1_rank``, ``model2_rank``, ``rank_diff``,
              ``abs_rank_diff``, and ``in_both_topN``.
            - ``"model1_unique"``: Top features important in model 1 but zero
              in model 2.
            - ``"model2_unique"``: Top features important in model 2 but zero
              in model 1.

        Examples
        --------
        >>> evaluator = UpliftExploreEvaluator("Control", "Treat A", "Treat B")
        >>> pipeline1 = UpliftRegressorPipeline.load("model1.joblib")
        >>> pipeline2 = UpliftRegressorPipeline.load("model2.joblib")
        >>> importance1 = pipeline1.model.learner.feature_importances_
        >>> importance2 = pipeline2.model.learner.feature_importances_
        >>> feature_names = pipeline1.get_feature_names(raw=False)
        >>> # Simple summary
        >>> summary = evaluator.compare_feature_importance(importance1, importance2, feature_names)
        >>> print(f"Top 10 overlap: {summary['top_10_overlap']:.1%}")

        >>> # Detailed comparison
        >>> details = evaluator.compare_feature_importance(
        ...     importance1, importance2, feature_names, detailed=True
        ... )
        >>> print(details.head(10))

        >>> # Sort by disagreement
        >>> details = evaluator.compare_feature_importance(
        ...     importance1, importance2, feature_names,
        ...     detailed=True, sort_by="abs_rank_diff"
        ... )
        """
        importance1 = np.asarray(importance1)
        importance2 = np.asarray(importance2)

        if len(importance1) != len(importance2):
            raise ValueError(
                f"importance1 and importance2 must have the same length. "
                f"Got {len(importance1)} and {len(importance2)}."
            )

        if len(importance1) != len(feature_names):
            raise ValueError(
                f"Length of importance arrays must match feature_names. "
                f"Got importance length: {len(importance1)}, feature_names: {len(feature_names)}."
            )

        if sort_by not in ("model1_importance", "model2_importance", "abs_rank_diff"):
            raise ValueError(
                f"sort_by must be 'model1_importance', 'model2_importance', or 'abs_rank_diff', "
                f"got '{sort_by}'"
            )

        # Compute ranks (1 = most important)
        ranks1 = len(importance1) - np.argsort(np.argsort(importance1))
        ranks2 = len(importance2) - np.argsort(np.argsort(importance2))

        # Build DataFrame
        df = pd.DataFrame(
            {
                "feature": feature_names,
                "model1_importance": importance1,
                "model2_importance": importance2,
                "model1_rank": ranks1,
                "model2_rank": ranks2,
            }
        )

        df["rank_diff"] = df["model1_rank"] - df["model2_rank"]
        df["abs_rank_diff"] = df["rank_diff"].abs()

        # Identify top N features
        top_n_model1 = set(df.nsmallest(top_n, "model1_rank")["feature"])
        top_n_model2 = set(df.nsmallest(top_n, "model2_rank")["feature"])
        df["in_both_topN"] = df["feature"].isin(top_n_model1 & top_n_model2)

        if not detailed:
            overlap_count = len(top_n_model1 & top_n_model2)
            return {
                f"top_{top_n}_overlap": overlap_count / top_n,
                f"top_{top_n}_overlap_count": overlap_count,
                "mean_rank_diff": df["abs_rank_diff"].mean(),
            }

        # Filter out zero-in-both when sorting by rank difference
        comparison_df = df.copy()
        if sort_by == "abs_rank_diff":
            comparison_df = comparison_df[
                (comparison_df["model1_importance"] != 0)
                | (comparison_df["model2_importance"] != 0)
            ]

        # Sort comparison DataFrame
        if sort_by == "model1_importance":
            comparison_df = comparison_df.sort_values("model1_importance", ascending=False)
        elif sort_by == "model2_importance":
            comparison_df = comparison_df.sort_values("model2_importance", ascending=False)
        else:  # abs_rank_diff
            comparison_df = comparison_df.sort_values("abs_rank_diff", ascending=False)

        comparison_df = comparison_df.reset_index(drop=True)

        # Find unique features: important in one model but zero in the other
        model1_unique = (
            df[(df["model1_rank"] <= top_n) & (df["model2_importance"] == 0)]
            .nsmallest(unique_top_n, "model1_rank")[
                ["feature", "model1_importance", "model1_rank", "model2_importance", "model2_rank"]
            ]
            .reset_index(drop=True)
        )

        model2_unique = (
            df[(df["model2_rank"] <= top_n) & (df["model1_importance"] == 0)]
            .nsmallest(unique_top_n, "model2_rank")[
                ["feature", "model1_importance", "model1_rank", "model2_importance", "model2_rank"]
            ]
            .reset_index(drop=True)
        )

        return {
            "comparison": comparison_df,
            "model1_unique": model1_unique,
            "model2_unique": model2_unique,
        }

    def analyze_subgroup_performance(  # noqa: C901, PLR0912, PLR0915
        self,
        tau: NDArray,
        y: Series,
        t: Series,
        subgroups: Series | NDArray | list[Series | NDArray],
        top_fraction: float | None = None,
        fraction_range: tuple[float, float] | None = None,
    ) -> pd.DataFrame:
        """
        Analyze model performance across subgroups.

        This method evaluates how well the model performs for different customer
        segments or cohorts by computing actual uplift within each subgroup.

        Parameters
        ----------
        tau : array-like, shape (n_samples, n_treatments)
            Predicted uplift for each treatment vs control.
        y : Series
            Actual outcomes (e.g., revenue, conversion).
        t : Series
            Actual treatment assignments.
        subgroups : Series, array-like, or list of Series/arrays
            Grouping variable(s) defining subgroups. Pass a single Series
            (e.g., ``X["age_bucket"]``) or a list of Series
            (e.g., ``[X["age_bucket"], X["state"]]``) for cross-tabulation.
        top_fraction : float, optional
            If provided, only analyze individuals in the top X% by predicted uplift.
        fraction_range : tuple[float, float], optional
            Custom range of percentiles, e.g., (0.05, 0.15) for 5th to 15th percentile.
            Overrides top_fraction if provided.

        Returns
        -------
        pd.DataFrame
            DataFrame with the grouping column(s) from ``subgroups`` plus
            columns ``count``, ``mean_pred_uplift``,
            ``mean_actual_uplift_best``, and
            ``mean_actual_uplift_treatment_<idx>`` for each treatment.

        Examples
        --------
        >>> evaluator = UpliftExploreEvaluator("Control", "Treat A", "Treat B")
        >>> tau = model.predict(X)
        >>> # Analyze by age bucket
        >>> result = evaluator.analyze_subgroup_performance(tau, y, t, X["age_bucket"])

        >>> # Analyze top decile only
        >>> result = evaluator.analyze_subgroup_performance(
        ...     tau, y, t, X["age_bucket"], top_fraction=0.1
        ... )

        >>> # Multiple grouping variables
        >>> result = evaluator.analyze_subgroup_performance(
        ...     tau, y, t, [X["age_bucket"], X["state"]]
        ... )

        Notes
        -----
        Actual uplift is computed as the difference in mean outcomes between
        treatment and control groups within each subgroup (ATE estimation).
        """
        tau = np.asarray(tau)
        y = pd.Series(y).reset_index(drop=True)
        t = pd.Series(t).reset_index(drop=True)

        # Handle single or multiple subgroup columns
        if not isinstance(subgroups, list):
            subgroups = [subgroups]

        # Convert to Series and reset index
        subgroup_series = []
        for i, sg_item in enumerate(subgroups):
            if isinstance(sg_item, pd.Series):
                sg_reset = sg_item.reset_index(drop=True)
                subgroup_series.append(
                    sg_reset.rename(f"subgroup_{i}" if sg_reset.name is None else sg_reset.name)
                )
            else:
                subgroup_series.append(pd.Series(sg_item, name=f"subgroup_{i}"))

        # Apply slicing if requested
        if top_fraction is not None or fraction_range is not None:
            best_uplift = np.max(tau, axis=1) if tau.ndim > 1 else tau.flatten()
            indices = self._get_slice_indices(best_uplift, top_fraction or 0.1, fraction_range)
            tau = tau[indices]
            y = y.iloc[indices].reset_index(drop=True)
            t = t.iloc[indices].reset_index(drop=True)
            subgroup_series = [sg.iloc[indices].reset_index(drop=True) for sg in subgroup_series]

        # Compute predicted uplift (best across treatments)
        if tau.ndim > 1 and tau.shape[1] > 1:
            pred_uplift_best = compute_best_uplift_among_treatments(tau)
        else:
            pred_uplift_best = tau.flatten()

        # Build DataFrame
        df = pd.DataFrame({"y": y, "t": t, "pred_uplift_best": pred_uplift_best})
        for sg in subgroup_series:
            df[sg.name] = sg.values

        # Add treatment-specific predicted uplifts
        if tau.ndim > 1:
            for i in range(tau.shape[1]):
                df[f"pred_uplift_treatment_{i}"] = tau[:, i]

        # Group by subgroups
        groupby_cols = [sg.name for sg in subgroup_series]

        results = []

        for group_key, group_df in df.groupby(groupby_cols, observed=True):
            # Ensure group_key is iterable
            group_vals_tuple = group_key if isinstance(group_key, tuple) else (group_key,)

            row = dict(zip(groupby_cols, group_vals_tuple))
            row["count"] = len(group_df)
            row["mean_pred_uplift"] = group_df["pred_uplift_best"].mean()

            # Compute actual uplift for best treatment
            mean_y_control = group_df[group_df["t"] == self.control_name]["y"].mean()
            mean_y_treated = group_df[group_df["t"] != self.control_name]["y"].mean()
            row["mean_actual_uplift_best"] = mean_y_treated - mean_y_control

            # Compute actual uplift for each treatment
            if tau.ndim > 1:
                for i, treatment in enumerate(self.treatment_names):
                    mean_y_treatment = group_df[group_df["t"] == treatment]["y"].mean()
                    row[f"mean_actual_uplift_treatment_{i}"] = mean_y_treatment - mean_y_control

            results.append(row)

        return pd.DataFrame(results)

    def analyze_disagreements(  # noqa: C901, PLR0912, PLR0915
        self,
        tau1: NDArray,
        tau2: NDArray,
        X: pd.DataFrame,
        covariates: list[str],
        threshold1: float = 0.0,
        threshold2: float = 0.0,
        categorical_covariates: list[str] | None = None,
        detailed: bool = False,
        top_fraction: float | None = None,
        fraction_range: tuple[float, float] | None = None,
    ) -> dict[str, float | pd.DataFrame]:
        """
        Analyze disagreements between two models' treatment recommendations.

        When two models recommend different treatments for the same customers,
        this function identifies those disagreements and describes the characteristics
        of customers where models disagree.

        Parameters
        ----------
        tau1 : array-like, shape (n_samples, n_treatments)
            Predicted uplift from model 1.
        tau2 : array-like, shape (n_samples, n_treatments)
            Predicted uplift from model 2.
        X : pd.DataFrame
            DataFrame containing customer features/covariates.
        covariates : list[str]
            List of column names from X to describe (e.g., ["age", "revenue", "state"]).
            Include both continuous and categorical variables here.
        threshold1 : float, default=0.0
            Rollout threshold for model 1. Recommend treatment if uplift > threshold1.
        threshold2 : float, default=0.0
            Rollout threshold for model 2. Recommend treatment if uplift > threshold2.
        categorical_covariates : list[str], optional
            List of covariate names that are categorical (must also be in covariates list).
            These will be one-hot encoded and proportions shown for each category.
            E.g., ["state", "filing_status"].
            Warning: If any categorical has > 5 unique values, a warning will be issued.
        detailed : bool, default=False
            If False, return simple Agree vs Disagree breakdown.
            If True, return detailed breakdown by (model1_rec, model2_rec) pairs.
        top_fraction : float, optional
            If provided, only analyze disagreements among top X% by model 1's predictions.
        fraction_range : tuple[float, float], optional
            Custom percentile range (e.g., (0.05, 0.15)) based on model 1's predictions.
            Overrides top_fraction if provided.

        Returns
        -------
        dict
            Dictionary with ``"agreement_rate"`` (float, proportion of
            customers where models agree) and ``"results"`` (DataFrame with
            disagreement analysis).

            When ``detailed=False`` the DataFrame contains columns
            ``agreement_status``, ``count``, ``pct_of_total``, plus columns
            for each continuous covariate (averages) and one-hot columns for
            categorical covariates (proportions).

            When ``detailed=True`` the DataFrame contains columns
            ``model1_rec``, ``model2_rec``, ``count``, ``pct_of_total``,
            plus the same covariate columns.

        Examples
        --------
        >>> evaluator = UpliftExploreEvaluator("Control", "Treat A", "Treat B")
        >>> result = evaluator.analyze_disagreements(
        ...     tau1, tau2, X,
        ...     covariates=["age", "revenue", "state"],
        ...     categorical_covariates=["state"],
        ...     threshold1=0.0,
        ...     threshold2=0.0,
        ...     detailed=True
        ... )
        >>> print(f"Agreement rate: {result['agreement_rate']:.2%}")
        >>> print(result['results'])

        >>> # Focus on top 20% customers only
        >>> result = evaluator.analyze_disagreements(
        ...     tau1, tau2, X,
        ...     covariates=["age", "revenue"],
        ...     top_fraction=0.2
        ... )

        Notes
        -----
        - Slicing (top_fraction/fraction_range) is based on model 1's predictions
        - Disagreement occurs when model1_rec != model2_rec
        - Useful for understanding which customer segments models disagree about
        - Categorical variables are one-hot encoded and proportions shown
        - For continuous variables, means are shown
        """
        tau1 = np.asarray(tau1)
        tau2 = np.asarray(tau2)
        X = X.reset_index(drop=True)

        if categorical_covariates is None:
            categorical_covariates = []

        # Validate categorical_covariates are in covariates
        for cat_cov in categorical_covariates:
            if cat_cov not in covariates:
                msg = f"Categorical covariate '{cat_cov}' must be in covariates list."
                raise ValueError(msg)

        # Check for high-cardinality categoricals and issue warnings
        import warnings

        max_categories = 5
        for cat_cov in categorical_covariates:
            n_unique = X[cat_cov].nunique()
            if n_unique > max_categories:
                warnings.warn(
                    f"Categorical variable '{cat_cov}' has {n_unique} categories (> 5). "
                    "Consider grouping categories or using a different variable "
                    "for clearer analysis.",
                    stacklevel=2,
                )

        # Separate continuous and categorical covariates
        continuous_covariates = [cov for cov in covariates if cov not in categorical_covariates]

        # Separate continuous and categorical covariates
        continuous_covariates = [cov for cov in covariates if cov not in categorical_covariates]

        # Apply slicing if requested (based on model 1)
        if top_fraction is not None or fraction_range is not None:
            best_uplift1 = np.max(tau1, axis=1) if tau1.ndim > 1 else tau1.flatten()
            indices = self._get_slice_indices(best_uplift1, top_fraction or 0.1, fraction_range)
            tau1 = tau1[indices]
            tau2 = tau2[indices]
            X = X.iloc[indices].reset_index(drop=True)

        # Get recommendations from both models
        recs1 = self._get_recommended_policy(tau1, threshold1)
        recs2 = self._get_recommended_policy(tau2, threshold2)

        # Calculate agreement
        agrees = recs1 == recs2
        agreement_rate = agrees.mean()

        # Build DataFrame with all data
        df = X[covariates].copy()
        df["model1_rec"] = recs1.values
        df["model2_rec"] = recs2.values
        df["agrees"] = agrees.values

        # One-hot encode categorical variables
        categorical_dummies = {}
        for cat_cov in categorical_covariates:
            dummies = pd.get_dummies(df[cat_cov], prefix=cat_cov)
            categorical_dummies[cat_cov] = dummies
            df = pd.concat([df, dummies], axis=1)

        n_total = len(df)

        if not detailed:
            # Simple breakdown: Agree vs Disagree
            results = []

            for agreement_status in ["Agree", "Disagree"]:
                is_group = df["agrees"] == (agreement_status == "Agree")
                group_df = df[is_group]

                row = {"agreement_status": agreement_status}
                row["count"] = len(group_df)
                row["pct_of_total"] = len(group_df) / n_total

                # Calculate mean for continuous covariates
                for cov in continuous_covariates:
                    row[cov] = group_df[cov].mean()

                # Calculate proportions for categorical covariates
                for cat_cov in categorical_covariates:
                    for col in categorical_dummies[cat_cov].columns:
                        row[col] = group_df[col].mean()

                results.append(row)

            results_df = pd.DataFrame(results)

        else:
            # Detailed breakdown by (model1_rec, model2_rec) pairs
            results = []

            for (rec1, rec2), group_df in df.groupby(["model1_rec", "model2_rec"], observed=True):
                row = {
                    "model1_rec": rec1,
                    "model2_rec": rec2,
                    "count": len(group_df),
                    "pct_of_total": len(group_df) / n_total,
                }

                # Calculate mean for continuous covariates
                for cov in continuous_covariates:
                    row[cov] = group_df[cov].mean()

                # Calculate proportions for categorical covariates
                for cat_cov in categorical_covariates:
                    for col in categorical_dummies[cat_cov].columns:
                        row[col] = group_df[col].mean()

                results.append(row)

            results_df = pd.DataFrame(results)
            # Sort by count descending
            results_df = results_df.sort_values("count", ascending=False).reset_index(drop=True)

        return {"agreement_rate": agreement_rate, "results": results_df}

    def compute_calibration(  # noqa: PLR0915
        self, t: Series, y: Series, tau: NDArray
    ) -> pd.DataFrame:
        """Compare mean predicted and observed uplift by bin for every treatment.

        For each treatment, individuals are ranked by their predicted uplift for that
        treatment and split into ``n_bins`` bins (bin 1 holds the highest predictions).
        In each bin, the mean predicted uplift is compared with the observed uplift:
        the mean outcome of individuals assigned to the treatment minus the mean outcome
        of control individuals in the same bin.

        Parameters
        ----------
        t : Series
            Treatment assignment series (values should match ``control_name`` and
            ``treatment_names``).
        y : Series
            Outcome series (e.g., revenue, conversion).
        tau : NDArray, shape (n_samples, n_treatments)
            Predicted uplift (CATE) for each treatment vs control. A 1D array is
            accepted when the evaluator has a single treatment.

        Returns
        -------
        pd.DataFrame
            One row per bin and treatment, with columns ``bin``, ``treatment``,
            ``count`` (individuals in the bin), ``n_control``, ``n_treatment``,
            ``mean_pred_uplift``, ``mean_actual_uplift`` and ``calibration_error``
            (actual minus predicted). ``mean_actual_uplift`` and ``calibration_error``
            are NaN when a bin has no control or treatment observations.

        Raises
        ------
        ValueError
            If ``tau`` has the wrong number of columns for the evaluator's treatments,
            or if ``t``, ``y`` and ``tau`` do not have the same number of rows.

        Notes
        -----
        Each treatment is binned on its own predictions, so bin boundaries can differ
        between treatments. Rows with a missing prediction (NaN) are dropped, matching
        the other evaluator methods.
        """
        t_series = pd.Series(t).reset_index(drop=True)
        y_series = pd.Series(y).reset_index(drop=True)
        if isinstance(tau, pd.DataFrame):
            tau_arr = tau.to_numpy(dtype=np.float64)
        else:
            tau_arr = np.asarray(tau, dtype=np.float64)
        if tau_arr.ndim == 1:
            if len(self.treatment_names) != 1:
                raise ValueError("tau must have the same number of columns as treatment_names")
            tau_arr = tau_arr.reshape(-1, 1)
        if tau_arr.ndim != 2 or tau_arr.shape[1] != len(self.treatment_names):  # noqa: PLR2004
            raise ValueError("tau must have the same number of columns as treatment_names")
        if not (len(t_series) == len(y_series) == tau_arr.shape[0]):
            raise ValueError("t, y, and tau must have the same number of rows")

        t_series, y_series, tau_arr = self._drop_missing_tau(t_series, y_series, tau_arr)
        t_arr = t_series.to_numpy()
        y_arr = y_series.to_numpy()

        columns = [
            "bin",
            "treatment",
            "count",
            "n_control",
            "n_treatment",
            "mean_pred_uplift",
            "mean_actual_uplift",
            "calibration_error",
        ]
        rows: list[dict[str, object]] = []
        for i, treatment_name in enumerate(self.treatment_names):
            predictions = tau_arr[:, i]
            bins = assign_bins(pd.Series(predictions), self.n_bins)
            for bin_num in range(1, self.n_bins + 1):
                mask = (bins == bin_num).to_numpy()
                if not mask.any():
                    continue
                bin_t = t_arr[mask]
                bin_y = y_arr[mask]
                control_y = bin_y[bin_t == self.control_name]
                treatment_y = bin_y[bin_t == treatment_name]
                mean_pred = float(predictions[mask].mean())
                if len(control_y) > 0 and len(treatment_y) > 0:
                    mean_actual = float(treatment_y.mean() - control_y.mean())
                    calibration_error = mean_actual - mean_pred
                else:
                    mean_actual = np.nan
                    calibration_error = np.nan
                rows.append(
                    {
                        "bin": bin_num,
                        "treatment": treatment_name,
                        "count": int(mask.sum()),
                        "n_control": len(control_y),
                        "n_treatment": len(treatment_y),
                        "mean_pred_uplift": mean_pred,
                        "mean_actual_uplift": mean_actual,
                        "calibration_error": calibration_error,
                    }
                )

        return pd.DataFrame(rows, columns=columns)

    def plot_calibration(
        self,
        t: Series,
        y: Series,
        tau: NDArray,
        title: str = "Uplift Calibration",
        figsize: tuple[int, int] = (10, 6),
        show: bool = True,
        save: bool = False,
        path: str = "uplift_calibration.png",
    ) -> plt.Axes:
        """Plot mean predicted uplift against observed uplift by bin and treatment.

        Each point is one bin for one treatment from :meth:`compute_calibration`.
        Points near the dashed diagonal line indicate predictions that match the
        observed uplift.

        Parameters
        ----------
        t : Series
            Treatment assignment series (values should match ``control_name`` and
            ``treatment_names``).
        y : Series
            Outcome series (e.g., revenue, conversion).
        tau : NDArray, shape (n_samples, n_treatments)
            Predicted uplift (CATE) for each treatment vs control.
        title : str, default="Uplift Calibration"
            Title of the plot.
        figsize : tuple[int, int], default=(10, 6)
            Figure size (width, height) in inches.
        show : bool, default=True
            Whether to display the plot using ``plt.show()``.
        save : bool, default=False
            Whether to save the plot to a file.
        path : str, default="uplift_calibration.png"
            File path for saving the plot (only used if ``save=True``).

        Returns
        -------
        plt.Axes
            The axes of the plot.

        See Also
        --------
        compute_calibration : The table plotted by this method.
        """
        calibration = self.compute_calibration(t, y, tau)
        _fig, ax = plt.subplots(figsize=figsize)

        colors = (
            plt.rcParams["axes.prop_cycle"]
            .by_key()
            .get("color", ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9"])
        )
        for idx, treatment_name in enumerate(self.treatment_names):
            rows = calibration[calibration["treatment"] == treatment_name]
            ax.scatter(
                rows["mean_pred_uplift"],
                rows["mean_actual_uplift"],
                s=80,
                alpha=0.75,
                color=colors[idx % len(colors)],
                edgecolors="black",
                linewidth=0.8,
                label=treatment_name,
                zorder=3,
            )

        values = calibration[["mean_pred_uplift", "mean_actual_uplift"]].to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        if finite.size > 0:
            low = float(finite.min())
            high = float(finite.max())
            pad = 0.05 * (high - low) if high > low else 0.5
        else:
            low, high, pad = 0.0, 1.0, 0.0
        ax.plot(
            [low - pad, high + pad],
            [low - pad, high + pad],
            "--",
            color="black",
            linewidth=1,
            alpha=0.7,
            label="Perfect Calibration",
            zorder=1,
        )

        ax.set_xlabel("Mean Predicted Uplift")
        ax.set_ylabel("Mean Actual Uplift")
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)

        if save:
            ax.figure.savefig(path, bbox_inches="tight")
        if show:
            plt.show()

        return ax

    def validate_uplift_predictions(  # noqa: PLR0915
        self,
        tau: NDArray,
        y: Series,
        t: Series,
        treatment_idx: int,
        n_bins: int | None = None,
        plot: bool = False,
        figsize: tuple[int, int] = (10, 6),
    ) -> pd.DataFrame:
        """
        Validate uplift model predictions against actual outcomes (calibration check).

        This function checks if the model's predicted uplift values are calibrated
        to actual observed uplift. Customers are binned by their predicted uplift,
        and within each bin, predicted uplift is compared to actual uplift.

        Parameters
        ----------
        tau : array-like, shape (n_samples,) or (n_samples, n_treatments)
            Predicted uplift for each treatment vs control.
            For multi-treatment models, must specify which treatment to validate.
        y : Series
            Actual outcomes (e.g., revenue, conversion).
        t : Series
            Actual treatment assignments.
        treatment_idx : int
            Index of the treatment to validate (0-indexed).
            For single treatment: use 0.
            For multi-treatment: specify which treatment column to validate (0, 1, 2, ...).
        n_bins : int, optional
            Number of bins to create. If None, uses self.n_bins from evaluator.
        plot : bool, default=False
            If True, creates a calibration plot showing predicted vs actual uplift.
        figsize : tuple[int, int], default=(10, 6)
            Figure size for the plot (if plot=True).

        Returns
        -------
        pd.DataFrame
            DataFrame with columns ``bin``, ``count``, ``pred_uplift_min``,
            ``pred_uplift_max``, ``mean_pred_uplift``, ``mean_actual_uplift``,
            and ``calibration_error`` (actual minus predicted).

        Examples
        --------
        >>> evaluator = UpliftExploreEvaluator("Control", "Treatment A", n_bins=10)
        >>> # Single treatment validation
        >>> result = evaluator.validate_uplift_predictions(
        ...     tau, y, t, treatment_idx=0, plot=True
        ... )

        >>> # Multi-treatment: validate Treatment B (index 1)
        >>> evaluator = UpliftExploreEvaluator("Control", "Treat A", "Treat B")
        >>> result = evaluator.validate_uplift_predictions(
        ...     tau, y, t, treatment_idx=1, n_bins=20
        ... )

        Notes
        -----
        - For multi-treatment models, this validates ONE treatment at a time.
          It does NOT validate "best" uplift across treatments, as that would
          be methodologically problematic due to selection bias.
        - Actual uplift is computed as: mean(y | t=treatment) - mean(y | t=control)
          using only observations where t equals the specified treatment or control.
        - Calibration error = 0 indicates perfect calibration
        - Calibration error > 0 indicates under-prediction (actual > predicted)
        - Calibration error < 0 indicates over-prediction (predicted > actual)
        - The calibration plot shows a diagonal line (y=x) for perfect calibration
        """
        tau = np.asarray(tau)
        y = pd.Series(y).reset_index(drop=True)
        t = pd.Series(t).reset_index(drop=True)

        if n_bins is None:
            n_bins = self.n_bins

        # Handle 1D or 2D tau
        if tau.ndim == 1:
            if treatment_idx != 0:
                msg = (
                    f"tau is 1D (single treatment), but treatment_idx={treatment_idx}. "
                    "Use treatment_idx=0."
                )
                raise ValueError(msg)
            pred_uplift = tau
            treatment_name = self.treatment_names[0]
        else:
            if treatment_idx < 0 or treatment_idx >= tau.shape[1]:
                msg = (
                    f"treatment_idx={treatment_idx} is out of bounds. "
                    f"tau has {tau.shape[1]} treatments (valid indices: 0-{tau.shape[1]-1})."
                )
                raise ValueError(msg)
            pred_uplift = tau[:, treatment_idx]
            treatment_name = self.treatment_names[treatment_idx]

        # Create bins based on predicted uplift
        df = pd.DataFrame({"pred_uplift": pred_uplift, "y": y, "t": t})
        df["bin"] = assign_bins(df["pred_uplift"], n_bins)

        # Calculate actual uplift within each bin
        results = []
        for bin_num in range(1, n_bins + 1):
            bin_df = df[df["bin"] == bin_num]

            if len(bin_df) == 0:
                continue

            # Calculate actual uplift for this treatment
            control_mask = bin_df["t"] == self.control_name
            treatment_mask = bin_df["t"] == treatment_name

            mean_y_control = bin_df.loc[control_mask, "y"].mean()
            mean_y_treatment = bin_df.loc[treatment_mask, "y"].mean()

            # Skip bin if we don't have both control and treatment observations
            if pd.isna(mean_y_control) or pd.isna(mean_y_treatment):
                continue

            actual_uplift = mean_y_treatment - mean_y_control

            row = {
                "bin": bin_num,
                "count": len(bin_df),
                "pred_uplift_min": bin_df["pred_uplift"].min(),
                "pred_uplift_max": bin_df["pred_uplift"].max(),
                "mean_pred_uplift": bin_df["pred_uplift"].mean(),
                "mean_actual_uplift": actual_uplift,
                "calibration_error": actual_uplift - bin_df["pred_uplift"].mean(),
            }
            results.append(row)

        results_df = pd.DataFrame(results)

        # Create calibration plot if requested
        if plot:
            import matplotlib.pyplot as plt

            _fig, ax = plt.subplots(figsize=figsize)

            # Plot points
            ax.scatter(
                results_df["mean_pred_uplift"],
                results_df["mean_actual_uplift"],
                s=100,
                alpha=0.6,
                edgecolors="black",
                linewidth=1.5,
            )

            # Plot perfect calibration line (y=x)
            min_val = min(
                results_df["mean_pred_uplift"].min(), results_df["mean_actual_uplift"].min()
            )
            max_val = max(
                results_df["mean_pred_uplift"].max(), results_df["mean_actual_uplift"].max()
            )
            ax.plot(
                [min_val, max_val],
                [min_val, max_val],
                "r--",
                linewidth=2,
                label="Perfect Calibration",
            )

            ax.set_xlabel("Mean Predicted Uplift", fontsize=12)
            ax.set_ylabel("Mean Actual Uplift", fontsize=12)
            ax.set_title(f"Calibration Plot: {treatment_name} vs {self.control_name}", fontsize=14)
            ax.legend()
            ax.grid(True, alpha=0.3)

            plt.tight_layout()
            plt.show()

        return results_df
