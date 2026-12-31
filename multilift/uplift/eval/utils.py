import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy.stats import sem

from multilift.typing import NDArray, PandasDF, Series

# np.trapz was removed in NumPy 2.0, replaced by np.trapezoid
_trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


def compute_best_uplift(tau: NDArray) -> NDArray:
    """
    Compute the best positive uplift among all recipes (including control).

    Parameters
    ----------
    tau : array-like, shape (n, m)
        Predicted uplift (CATE) for each treatment vs control.

    Returns
    -------
    best_uplift : array-like
        Best positive uplift (0 if both negative).
    """
    return np.maximum(0, np.max(tau, axis=1))


def compute_best_uplift_among_treatments(tau: NDArray) -> NDArray:
    """
    Compute the best positive uplift from two treatment arms.

    Parameters
    ----------
    tau : array-like, shape (n, m)
        Predicted uplift (CATE) for each treatment vs control.

    Returns
    -------
    best_uplift : array-like
        Best uplift among all treatments (negative if best treatment has negative predicted uplift).
    """
    return np.max(tau, axis=1)


def compute_ipw(arm_assignments: NDArray, normalize: bool = True) -> NDArray:
    """
    Compute inverse propensity weights based on arm assignment proportions.

    Parameters
    ----------
    arm_assignments : array-like
        Actual arm assignments (0=control, 1=B, 2=C).

    normalize: bool
        Whether to normalize the weights to sum to the number of observations.

    Returns
    -------
    weights : array-like
        Inverse propensity weights.
    """
    arm_series = pd.Series(arm_assignments)
    prop = arm_series.value_counts(normalize=True).to_dict()
    raw_weights = arm_series.map(lambda a: 1.0 / prop[a]).to_numpy()

    if normalize:
        norm_factor = len(arm_series) / raw_weights.sum()
        return raw_weights * norm_factor
    return raw_weights


def compute_qini_auc(uplift_curve: NDArray, total_uplift: float) -> float:
    """
    Compute area under the Qini curve.

    Parameters
    ----------
    uplift_curve : array-like
        Cumulative uplift values.
    total_uplift : float
        Total uplift across the full experiment.

    Returns
    -------
    auc : float
        Area under the Qini curve.
    """
    n = len(uplift_curve)
    pop_frac = np.arange(1, n + 1) / n
    baseline = pop_frac * total_uplift
    qini = uplift_curve - baseline
    return _trapz(qini, pop_frac)


def compute_pop_frac(data: NDArray | PandasDF) -> NDArray:
    """
    Compute population fraction for each observation.

    Parameters
    ----------
    data : DataFrame or array-like

    Returns
    -------
    pop_frac : array-like
        Population fraction for each observation.
    """
    n = len(data)
    return np.arange(1, n + 1) / n


def compute_qini(
    tau: NDArray, t: Series, y: Series, control_name: str, *treatment_names: str
) -> tuple[float, PandasDF]:
    """
    Calculate Qini AUC for multi-arm uplift predictions.

    Parameters
    ----------
    tau : array-like, shape (n, m)
        Predicted uplift (CATE) for each treatment vs control.
    t : array-like, shape (n,)
        Actual arm assignments (control_name, treatment_names[0], treatment_names[1], ...).
    y : array-like, shape (n,)
        Observed outcome (e.g. revenue).
    control_name : str
        Name of the control arm.
    treatment_names : str
        Names of the treatment arms.

    Returns
    -------
    qini_auc : float
        Area under the Qini curve.

    data : DataFrame
        A DataFrame with pop_frac, uplift, qini columns.

    Notes
    -----
    Each individual is ranked by their best positive predicted uplift. Moving down the
    ranking, the curve counts the outcome of individuals whose observed arm matches the arm
    the policy picks for them, minus the outcome of individuals in the control arm, with
    inverse-propensity weights.
    """
    num_treatments = tau.shape[1]
    if len(treatment_names) != num_treatments:
        raise ValueError(
            f"Number of treatment names ({len(treatment_names)}) "
            f"must match number of treatments ({num_treatments})."
        )

    df = pd.DataFrame({"arm": t, "y": y})

    # Compute policy decision
    df["best_uplift"] = compute_best_uplift(tau)
    best_treatment_idx = np.argmax(tau, axis=1)
    treatment_names_arr = np.array(treatment_names)
    best_treatment_names = treatment_names_arr[best_treatment_idx]
    df["policy_arm"] = np.where(df["best_uplift"] == 0, control_name, best_treatment_names)

    # Compute inverse propensity weights
    df["wgt"] = compute_ipw(df["arm"], normalize=True)
    df["y_w"] = df["y"] * df["wgt"]

    # Sort by predicted uplift (descending)
    df = df.sort_values("best_uplift", ascending=False).reset_index(drop=True)

    # Count outcomes only when the customer received the arm the policy picks for them.
    # Matched controls cancel against the control baseline; unmatched controls are subtracted.
    matched_cum = (df["y_w"] * (df["arm"] == df["policy_arm"])).cumsum()
    ctrl_cum = (df["y_w"] * (df["arm"] == control_name)).cumsum()
    uplift_curve = matched_cum - ctrl_cum

    pop_frac = compute_pop_frac(df)

    total_uplift = uplift_curve.iloc[-1]
    random_targeting = pop_frac * total_uplift

    qini = uplift_curve - random_targeting
    qini_auc = _trapz(qini, pop_frac)

    return qini_auc, pd.DataFrame(
        {
            "pop_frac": pop_frac,
            "uplift": uplift_curve,
            "qini": qini,
            "random_targeting": random_targeting,
        }
    )


def plot_uplift_bins(
    t: Series,
    y: Series,
    tau: Series,
    control_name: str,
    *treatment_names: str,
    ax: plt.Axes = None,
    n_bins: int = 10,
    name: str = "Uplift Bins",
    figsize: tuple[int] = (10, 6),
) -> plt.Axes:
    """
    Plot the uplift bins.

    Parameters
    ----------
    t: Series
        The treatment Series.
    y: Series
        The target Series.
    tau: Series
        The uplift Series.
    control_name: str
        The name of the control treatment.
    treatment_names: str
        The names of the treatment treatments.
    ax: plt.Axes
        The axes of the plot.
    n_bins: int
        The number of bins.
    name: str
        The name of the plot.
    figsize: tuple[int]
        The size of the figure.

    Returns
    -------
    plt.Axes
        The axes of the plot.
    """
    bin_df = pd.DataFrame({"t": t, "y": y, "tau": tau})
    bin_df = bin_df.sort_values("tau", ascending=False).reset_index(drop=True)
    bin_df["t"] = bin_df["t"].map(
        {control_name: "control"} | {v: "treatment" for v in treatment_names}
    )
    bin_df["bin"] = pd.qcut(bin_df.index, q=n_bins, labels=range(1, n_bins + 1))

    grouped = (
        bin_df.groupby(["bin", "t"], observed=True)["y"]
        .agg(mean="mean", sem=lambda x: sem(x, nan_policy="omit"), count="count")
        .reset_index()
    )
    bin_df = grouped.pivot(index="bin", columns="t", values=["mean", "sem"]).sort_index()
    bin_df[("mean", "actual_uplift")] = bin_df["mean"]["treatment"] - bin_df["mean"]["control"]
    bin_df[("sem", "actual_uplift")] = np.sqrt(
        bin_df["sem"]["treatment"] ** 2 + bin_df["sem"]["control"] ** 2
    )

    if ax is None:
        _fig, ax = plt.subplots(figsize=figsize)
    else:
        pass

    colors = ["red" if x < 0 else "green" for x in bin_df["mean"]["actual_uplift"]]
    ax.bar(
        bin_df.index.astype(str),
        bin_df["mean"]["actual_uplift"],
        yerr=bin_df["sem"]["actual_uplift"],
        capsize=4,
        color=colors,
    )
    ax.axhline(0, color="black", linestyle="--", linewidth=1, alpha=1)
    ax.set_xlabel("Bin")
    ax.set_ylabel("Actual Uplift Mean ($)")
    ax.set_title(name)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return ax


def plot_qini_curve(
    qini_df: PandasDF,
    title: str = "",
    figsize: tuple[int] = (10, 6),
    show: bool = True,
    save: bool = False,
    path: str = "qini_curve.png",
) -> plt.Axes:
    """
    Plot the Qini curve.

    Parameters
    ----------
    qini_df : DataFrame
        A DataFrame with pop_frac, uplift, qini columns.
    title : str, optional
        Title for the entire figure (centered above both subplots).
    figsize : tuple[int], optional
        The size of the figure (default is (10, 6)).
    show : bool, optional
        Whether to show the plot (default is True).
    save : bool, optional
        Whether to save the plot (default is False).
    path : str, optional
        The path to save the plot (default is "qini_curve.png").

    Returns
    -------
    plt.Axes
        The axes of the plot.
    """
    plt.style.use("default")
    fig, axs = plt.subplots(1, 2, figsize=figsize)

    q_auc = _trapz(qini_df["qini"], qini_df["pop_frac"])

    # Left subplot: Uplift Curve
    axs[0].plot(qini_df["pop_frac"], qini_df["uplift"], label="Uplift", linewidth=2)
    axs[0].plot(
        qini_df["pop_frac"], qini_df["random_targeting"], "k--", label="Random Targeting", alpha=0.5
    )
    axs[0].set_xlabel("Population Fraction")
    axs[0].set_ylabel("Cumulative Uplift")
    axs[0].set_title("Uplift Curve")
    axs[0].legend()
    axs[0].grid(True, alpha=0.3)

    # Right subplot: Qini Curve
    axs[1].plot(qini_df["pop_frac"], qini_df["qini"], label="Qini", linewidth=2)
    axs[1].fill_between(qini_df["pop_frac"], 0, qini_df["qini"], alpha=0.2)
    axs[1].axhline(y=0, color="k", linestyle="--", alpha=0.6, label="Random Targeting")
    axs[1].set_xlabel("Population Fraction")
    axs[1].set_ylabel("Qini (Above Random)")
    axs[1].set_title("Qini Curve")
    axs[1].legend()
    axs[1].grid(True, alpha=0.3)
    axs[1].text(
        0.05,
        0.95,
        f"Qini AUC: {q_auc:.0f}",
        transform=axs[1].transAxes,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
    )

    # Add centered title above both subplots
    if title:
        fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)

    # Adjust layout to prevent overlap
    plt.tight_layout()

    if save:
        plt.savefig(path, bbox_inches="tight")

    if show:
        plt.show()

    return axs


def assign_bins(scores: pd.Series, n_bins: int) -> pd.Series:
    """
    Map numeric scores to 1...n bins by rank.

    Avoids qcut duplicate-edge errors. Uses a stable tie-break
    (method="first"). NaNs are kept but excluded from the rank.
    Converts percentile rank to bins via ceil(pct * n_bins).
    High scores map to bin 1 when descending=True.

    Example
    ----------
    n_bins=2
    scores = [0.9, 0.9, 0.9, 0.7]
    pct = [0.25, 0.50, 0.75, 1.00] → bins = [1, 1, 2, 2]
    Equal 0.9s split across bins because their ranks straddle the 50% boundary.

    Parameters
    ----------
    scores : pd.Series
        Numeric scores to bin.
    n_bins : int
        Number of bins.

    Returns
    -------
    pd.Series
        Binned scores.
    """
    ranks = scores.rank(method="first", ascending=False, na_option="keep", pct=True)
    bins = np.ceil(ranks * n_bins).astype("Int64")  # 1..n, preserves NaN
    return bins.clip(1, n_bins)


def _add_footnote_to_plot(
    fig,
    ax,
    text: str,
    fontsize: int = 9,
    gap_pts: int = 6,
    color: str = "0.35",
    extra_reserved_frac: float = 0.0,
):
    """Add a wrapped footnote below the x-axis, reserving extra bottom space if requested."""
    # Let Matplotlib arrange layout first
    plt.tight_layout()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    _width_px, height_px = fig.canvas.get_width_height()
    pos = ax.get_position()

    # Create temporary axes to measure text height
    temp_ax = fig.add_axes([pos.x0, 0, pos.width, 1e-3])
    temp_ax.set_axis_off()
    temp_text = temp_ax.text(
        0,
        1,
        text,
        ha="left",
        va="top",
        fontsize=fontsize,
        wrap=True,
        transform=temp_ax.transAxes,
        color=color,
    )
    fig.canvas.draw()
    note_height_frac = temp_text.get_window_extent(renderer=renderer).height / height_px
    temp_ax.remove()

    # Calculate gap and adjust bottom margin (including extra reserved space)
    gap_frac = ((gap_pts / 72.0) * fig.dpi) / height_px
    new_bottom = pos.y0 + note_height_frac + gap_frac + extra_reserved_frac
    fig.subplots_adjust(bottom=new_bottom)
    fig.canvas.draw()

    # Create final footnote axes above the reserved strip
    pos = ax.get_position()  # Get updated position
    note_ax = fig.add_axes([pos.x0, extra_reserved_frac, pos.width, note_height_frac])
    note_ax.set_axis_off()
    note_ax.text(
        0,
        0,
        text,
        ha="left",
        va="bottom",
        fontsize=fontsize,
        wrap=True,
        transform=note_ax.transAxes,
        color=color,
    )
    return note_ax, note_height_frac


def compute_binned_uplift(
    t: Series,
    y: Series,
    tau: Series,
    control_name: str | None = None,
    treatment_name: str | None = None,
    n_bins: int = 10,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Compute uplift by bin for a single-treatment uplift experiment.

    If control_name and treatment_name are provided, the function also computes
    the uplift for each bin.

    Parameters
    ----------
    t : Series
        Treatment assignment series (0=control, 1=treatment1, 2=treatment2, etc.)
    y : Series
        Outcome series (e.g., revenue, conversion)
    tau : Series
        Predicted uplift (CATE) for the treatment vs control

    control_name : str, optional
        Name/label for the control group

    treatment_name : str, optional
        Name/label for the treatment group

    n_bins : int, default=10
        Number of bins to create for analysis

    Returns
    -------
    tuple
        A tuple containing:
        - A DataFrame with the mean outcome by bin and treatment
        - A Series with the bin assignment for each observation
    """
    # check if only a single treatment is provided
    if tau.ndim > 1 and tau.shape[1] > 1:
        raise ValueError("Only a single treatment can be provided")

    df = pd.DataFrame({"t": t, "y": y, "tau": tau}).copy()
    df["bin"] = assign_bins(df["tau"], n_bins)

    grouped = df.groupby(["bin", "t"], observed=True)["y"].agg(mean="mean").reset_index()

    agg_df = grouped.pivot(index="bin", columns="t", values="mean").sort_index()
    if control_name and treatment_name:
        agg_df["uplift"] = agg_df[treatment_name] - agg_df[control_name]

    return agg_df, df["bin"]


def _get_significance_stars(p_value: float) -> str:
    """
    Convert p-value to significance stars.

    Parameters
    ----------
    p_value : float
        The p-value from a statistical test

    Returns
    -------
    str
        Significance stars: *** for p<0.01, ** for p<0.05, * for p<0.1, empty string otherwise
    """
    # Define significance thresholds
    P_VALUE_HIGH_SIGNIFICANCE = 0.01
    P_VALUE_MEDIUM_SIGNIFICANCE = 0.05
    P_VALUE_LOW_SIGNIFICANCE = 0.1

    if p_value < P_VALUE_HIGH_SIGNIFICANCE:
        return "***"
    if p_value < P_VALUE_MEDIUM_SIGNIFICANCE:
        return "**"
    if p_value < P_VALUE_LOW_SIGNIFICANCE:
        return "*"
    return ""
