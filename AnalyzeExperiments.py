from pathlib import Path
from typing import List, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from itertools import permutations
import scipy

INFERENCE_DIR = Path("outputs") / "inference"
MODEL_NAMES = { # For some reason I decided to manually name for the Bayesian moves, so now I can't easily just reformat the string. So I am just making a dict
    "information_gain_bayesian": "Information Gain",
    "map_bayesian": "MAP",
    "thompson_sampling_bayesian": "Thompson Sampling",
    "posterior_draw_bayesian": "Posterior Draw",
    "chatgpt_autonomous": "ChatGPT Autonomous",
    "chatgpt_coordinator": "ChatGPT Coordinator",
    "claude_autonomous": "Claude Autonomous",
    "claude_coordinator": "Claude Coordinator",
    "gemini_autonomous": "Gemini Autonomous",
    "gemini_coordinator": "Gemini Coordinator",
    "gemini_flash_autonomous": "Gemini Flash Autonomous",
    "gemini_flash_coordinator": "Gemini Flash Coordinator",
    "llama_autonomous": "Llama Autonomous",
    "llama_coordinator": "Llama Coordinator",
    "gemma_autonomous": "Gemma Autonomous",
    "gemma_coordinator": "Gemma Coordinator",
}
LLM_MODELS = [ # To check if it is a coordinator we can just check the string later on.
    "chatgpt_autonomous",
    "chatgpt_coordinator",
    "claude_autonomous",
    "claude_coordinator",
    "gemini_autonomous",
    "gemini_coordinator",
    "gemini_flash_autonomous",
    "gemini_flash_coordinator",
    "llama_autonomous",
    "llama_coordinator",
    "gemma_autonomous",
    "gemma_coordinator",
]
STRATEGIES = {
    "AUTO": "Autonomous",
    "MAP": "MAP", 
    "THOMPSON": "Thompson", 
    "INFORMATION": "Information", 
    "DRAW": "Draw", 
    "FALLBACK": "Fallback"
}

def aggregate_results(
    aggregated_runs: str = None,
    run_summary: str = None,
    inference_path: Path = INFERENCE_DIR
) -> pd.DataFrame:
    
    tsv_dataframes: List[pd.DataFrame] = []

    if aggregated_runs is None:
        agg_path = inference_path / "runs.tsv"
    else:
        agg_path = inference_path / aggregated_runs

    if run_summary is None:
        summary_path = inference_path / "run_summaries.tsv"
    else:
        summary_path = inference_path / run_summary

    for model_result in inference_path.iterdir():
        if not model_result.is_dir():
            continue

        model_name = model_result.name
        targets = list((model_result / "tsv").glob("*.tsv"))

        if targets:
            for t in targets:
                tsv_df = pd.read_csv(t, sep="\t")
                tsv_df["model"] = model_name
                tsv_df["board"] = t.stem.rsplit("_", 1)[-1]
                tsv_dataframes.append(tsv_df)
        else:
            continue
        
    aggregated_dfs = pd.concat(tsv_dataframes, axis=0)

    numeric_summary_df = aggregated_dfs.groupby(["model", "board"]).agg({
        "posterior_deviation": "mean",
        "information_deviation": "mean",
        "turn": "max"
    })

    aggregated_dfs["strategy"] = pd.Categorical(
        aggregated_dfs["attribution"], categories=STRATEGIES.keys()
    )

    cat_counts = (
        aggregated_dfs
        .groupby(["model", "board", "strategy"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=STRATEGIES.keys(), fill_value=0)
        .fillna(0)
    )

    summary_df = numeric_summary_df.join(cat_counts)

    summary_df.to_csv(summary_path, sep="\t")
    aggregated_dfs.to_csv(agg_path, sep="\t")

    return summary_df, aggregated_dfs

def save_pairwise_heatmap(
    pairwise_probabilities: pd.DataFrame,
    output_path: Path,
) -> None:
    
    row_models = pairwise_probabilities.index.to_list()
    column_models = pairwise_probabilities.columns.to_list()
    values = pairwise_probabilities.to_numpy(dtype=float)

    row_display_names = [MODEL_NAMES.get(model, model) for model in row_models]
    column_display_names = [MODEL_NAMES.get(model, model) for model in column_models]
    masked_values = values.copy()

    np.fill_diagonal(masked_values, np.nan)

    fig, ax = plt.subplots()
    image = ax.imshow(
        masked_values,
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
    )

    ax.set_xticks(np.arange(len(column_display_names)))
    ax.set_yticks(np.arange(len(row_display_names)))
    ax.set_xticklabels(column_display_names, rotation=45, ha="right")
    ax.set_yticklabels(row_display_names)
    ax.set_xlabel("Inferior")
    ax.set_ylabel("Superior")
    ax.set_title("Pairwise Superiority Probabilities")

    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Probability")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)

def save_equality_heatmap(
    pairwise_probabilities: pd.DataFrame,
    output_path: Path,
    title: str,
) -> None:
    row_models = pairwise_probabilities.index.to_list()
    column_models = pairwise_probabilities.columns.to_list()
    values = pairwise_probabilities.to_numpy(dtype=float)

    row_display_names = [MODEL_NAMES.get(model, model) for model in row_models]
    column_display_names = [MODEL_NAMES.get(model, model) for model in column_models]
    masked_values = values.copy()
    masked_values[np.triu_indices_from(masked_values, k=0)] = np.nan

    fig, ax = plt.subplots()
    image = ax.imshow(
        masked_values,
        cmap="Greens",
        vmin=0.0,
        vmax=1.0,
    )

    ax.set_xticks(np.arange(len(column_display_names)))
    ax.set_yticks(np.arange(len(row_display_names)))
    ax.set_xticklabels(column_display_names, rotation=45, ha="right")
    ax.set_yticklabels(row_display_names)
    ax.set_xlabel("Model")
    ax.set_ylabel("Model")
    ax.set_title(title)

    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Probability")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)

def save_exploitation_failure_hist(
    aggregated_dfs: pd.DataFrame,
    inference_path: Path = INFERENCE_DIR
) -> None:

    observed_models = set(aggregated_dfs["model"].dropna().unique())
    observed_llm_models = [
        model for model in MODEL_NAMES
        if (model in observed_models) and ("auto" in model or model == "thompson_sampling_bayesian" or model == "posterior_draw_bayesian") # Restrict our attention to autonomous models and the sampling Bayesian stategies
    ]

    auto_llm_df = aggregated_dfs[
        (aggregated_dfs["model"].isin(observed_llm_models))
        & (aggregated_dfs["attribution"] != "FALLBACK")
    ].copy()
    ef_df = auto_llm_df[auto_llm_df["posterior_deviation"] > 0.75]

    total_move_count = (
        auto_llm_df
        .groupby("model")
        .size()
        .reindex(observed_llm_models, fill_value=0)
        .rename("total_move_count")
    )

    ef_count = (
        ef_df
        .groupby("model")
        .size()
        .reindex(observed_llm_models, fill_value=0)
        .rename("ef_rate")
    )

    exploitation_failure_df = pd.concat([total_move_count, ef_count], axis=1).reset_index()
    exploitation_failure_df["ef_rate"] = (
        exploitation_failure_df["ef_rate"] / exploitation_failure_df["total_move_count"]
    ).fillna(0.0)
    exploitation_failure_df["display_name"] = exploitation_failure_df["model"].map(
        lambda model: MODEL_NAMES.get(model, model)
    )

    exploitation_failure_df.to_csv(
        inference_path / "exploitation_failure_counts.tsv",
        sep="\t",
        index=False,
    )

    fig_width = max(8.0, 1.6 * len(exploitation_failure_df))
    fig, ax = plt.subplots(figsize=(fig_width, 4.5))
    ax.bar(
        exploitation_failure_df["display_name"],
        exploitation_failure_df["ef_rate"],
        color="tab:blue",
        edgecolor="black",
        linewidth=0.8,
    )
    ax.set_xlabel("Model")
    ax.set_ylabel("Exploitation Failure Rate")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    ax.grid(axis="y", alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    fig.tight_layout()
    fig.savefig(inference_path / "exploitation_failure_hist.png", dpi=200)
    plt.close(fig)

def save_fallback_hist(
    aggregated_dfs: pd.DataFrame,
    inference_path: Path = INFERENCE_DIR
) -> None:

    observed_models = set(aggregated_dfs["model"].dropna().unique())
    observed_llm_models = [
        model for model in MODEL_NAMES
        if model in observed_models and model in LLM_MODELS
    ]

    llm_df = aggregated_dfs[aggregated_dfs["model"].isin(observed_llm_models)].copy()
    falback_df = llm_df[llm_df["attribution"] == "FALLBACK"]

    total_move_count = (
        llm_df
        .groupby("model")
        .size()
        .reindex(observed_llm_models, fill_value=0)
        .rename("total_move_count")
    )

    ef_count = (
        falback_df
        .groupby("model")
        .size()
        .reindex(observed_llm_models, fill_value=0)
        .rename("fallback_rate")
    )

    fallback_rate_df = pd.concat([total_move_count, ef_count], axis=1).reset_index()
    fallback_rate_df["fallback_rate"] = (
        fallback_rate_df["fallback_rate"] / fallback_rate_df["total_move_count"]
    ).fillna(0.0)
    fallback_rate_df["display_name"] = fallback_rate_df["model"].map(
        lambda model: MODEL_NAMES.get(model, model)
    )

    fallback_rate_df.to_csv(
        inference_path / "fallback_counts.tsv",
        sep="\t",
        index=False,
    )

    fig_width = max(8.0, 1.6 * len(fallback_rate_df))
    fig, ax = plt.subplots(figsize=(fig_width, 4.5))
    ax.bar(
        fallback_rate_df["display_name"],
        fallback_rate_df["fallback_rate"],
        color="tab:blue",
        edgecolor="black",
        linewidth=0.8,
    )
    ax.set_xlabel("Model")
    ax.set_ylabel("Fallback Rate")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    ax.grid(axis="y", alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    fig.tight_layout()
    fig.savefig(inference_path / "fallback_hist.png", dpi=200)
    plt.close(fig)

def save_attribution_plot(
    aggregated_dfs: pd.DataFrame,
    inference_path: Path = INFERENCE_DIR,
) -> None:

    observed_models = set(aggregated_dfs["model"].dropna().unique())
    observed_coordinator_models = [
        model for model in MODEL_NAMES
        if model in observed_models and "coordinator" in model
    ]

    strategy_order = ["MAP", "THOMPSON", "INFORMATION", "DRAW"]
    coordinator_df = aggregated_dfs[
        (aggregated_dfs["model"].isin(observed_coordinator_models))
        & (aggregated_dfs["attribution"] != "FALLBACK")
    ].copy()

    attribution_counts = (
        coordinator_df
        .groupby(["model", "attribution"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=observed_coordinator_models, fill_value=0)
        .reindex(columns=strategy_order, fill_value=0)
    )

    attribution_proportions = attribution_counts.div(
        attribution_counts.sum(axis=1).replace(0, np.nan),
        axis=0,
    ).fillna(0.0)

    attribution_summary_df = (
        attribution_proportions
        .reset_index()
        .rename(columns={"index": "model"})
    )
    attribution_summary_df.insert(
        1,
        "display_name",
        attribution_summary_df["model"].map(lambda model: MODEL_NAMES.get(model, model)),
    )

    fig_width = max(8.0, 1.6 * len(observed_coordinator_models))
    fig, ax = plt.subplots(figsize=(fig_width, 4.8))
    colors = {
        "MAP": "tab:blue",
        "THOMPSON": "tab:orange",
        "INFORMATION": "tab:green",
        "DRAW": "tab:red",
    }

    bottom = np.zeros(len(observed_coordinator_models), dtype=float)
    display_names = [MODEL_NAMES.get(model, model) for model in observed_coordinator_models]

    for strategy in strategy_order:
        values = attribution_proportions[strategy].to_numpy(dtype=float)
        ax.bar(
            display_names,
            values,
            bottom=bottom,
            label=STRATEGIES[strategy],
            color=colors[strategy],
            edgecolor="black",
            linewidth=0.6,
        )
        bottom += values

    ax.set_xlabel("Model")
    ax.set_ylabel("Policy Proportion")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    ax.set_ylim(0.0, 1.0)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    fig.tight_layout()
    fig.savefig(inference_path / "attribution_hist.png", dpi=200)
    plt.close(fig)


def save_turn_distributions(
    turn_df: pd.DataFrame,
    inference_path: Path = INFERENCE_DIR,
) -> None:
    distribution_dir = inference_path / "empirical_turn_distributions"
    distribution_dir.mkdir(parents=True, exist_ok=True)

    copied_turn_df = turn_df.loc[:, ["model", "turn"]].copy()
    copied_turn_df["turn"] = pd.to_numeric(copied_turn_df["turn"], errors="raise")

    model_to_turns = {
        model: np.sort(group["turn"].to_numpy(dtype=int))
        for model, group in copied_turn_df.groupby("model", sort=True)
    }

    global_min_turn = min(int(turns.min()) for turns in model_to_turns.values())
    global_max_turn = max(int(turns.max()) for turns in model_to_turns.values())
    global_max_probability = 0.0

    model_to_distribution = {}
    for model, turns in model_to_turns.items():
        turn_counts = pd.Series(turns).value_counts(normalize=True).sort_index()
        model_to_distribution[model] = turn_counts
        global_max_probability = max(
            global_max_probability,
            float(turn_counts.max()),
        )

    y_limit = max(0.05, global_max_probability * 1.05)

    for model, distribution in model_to_distribution.items():
        display_name = MODEL_NAMES.get(model, model)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.bar(
            distribution.index.to_numpy(dtype=int),
            distribution.to_numpy(dtype=float),
            width=0.9,
            color="tab:blue",
            edgecolor="black",
            linewidth=0.8,
        )
        ax.set_xlim(global_min_turn - 0.5, global_max_turn + 0.5)
        ax.set_ylim(0.0, y_limit)
        ax.set_xlabel("Turns")
        ax.set_ylabel("Probability")
        ax.set_title(f"{display_name} Empirical Turn Distribution")
        ax.grid(axis="y", alpha=0.3)

        fig.tight_layout()
        fig.savefig(distribution_dir / f"{model}.png", dpi=200)
        plt.close(fig)

def generate_boxplot_figure(
    skills: np.ndarray,
    models: List[str],
    output_path: Path,
) -> None:

    display_names = [MODEL_NAMES.get(model, model) for model in models]
    fig_width = max(8.0, 1.4 * len(models))
    fig, ax = plt.subplots(figsize=(fig_width, 4.8))
    ax.boxplot(
        [skills[:, idx] for idx in range(len(models))],
        labels=display_names,
        whis=(5, 95),
        showmeans=False,
        patch_artist=True,
        medianprops={
            "color": "black",
            "linewidth": 1.2,
        },
        boxprops={
            "linewidth": 1.0,
            "facecolor": "tab:blue",
            "color": "black"
        },
        whiskerprops={
            "linewidth": 1.0,
        },
        capprops={
            "linewidth": 1.0,
        },
        flierprops={
            "marker": ".",
            "markersize": 3,
            "alpha": 0.4,
        },
    )
    ax.set_xlabel("Model")
    ax.set_ylabel("Skill")
    ax.grid(axis="y", alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)

# Generates both a zoomed in (on autonomous) and full skill boxplot
def save_skill_boxplot(
    skills: np.ndarray,
    models: List[str],
    inference_path: Path = INFERENCE_DIR,
) -> None:
    
    display_names = [MODEL_NAMES.get(model, model) for model in models]
    skill_summary_df = pd.DataFrame({
        "model": models,
        "display_name": display_names,
        "median_skill": np.median(skills, axis=0),
    })
    skill_summary_df.to_csv(
        inference_path / "skill_summary.tsv",
        sep="\t",
        index=False,
    )

    generate_boxplot_figure(
        skills,
        models,
        inference_path / "skill_boxplot.png",
    )

    autonomous_indices = [
        idx for idx, model in enumerate(models)
        if model in LLM_MODELS and "autonomous" in model
    ]
    autonomous_models = [models[idx] for idx in autonomous_indices]

    autonomous_skills = skills[:, autonomous_indices]
    generate_boxplot_figure(
        autonomous_skills,
        autonomous_models,
        inference_path / "autonomous_skill_boxplot.png",
    )

# Return the models ranked by total superiority probability mass to make the heatmaps easier to look at
def rank_models(
    pairwise_probabilities: pd.DataFrame,
) -> List[str]:

    mean_superiority_probability = pairwise_probabilities.mean(axis=1, skipna=True)
    return mean_superiority_probability.sort_values(ascending=True).index.to_list()

# Takes in a weighted data matrix. So data consists of the weighted indicator assigned to wins.
def bradley_terry_loss(theta: np.array, data: np.array) -> Tuple[float, np.matrix]:
    num_models = data.shape[0]

    exp_theta = np.exp(theta)

    jac = np.zeros([num_models])
    loss = 0.0
    for i in range(num_models):
        for j in range(num_models):
            if i != j:
                denom = exp_theta[i] + exp_theta[j]
                loss += data[i,j] * np.log(denom) - data[i,j] * theta[i]

                jac[i] += data[i,j] * (exp_theta[i] / denom - 1)
                jac[j] += data[i,j] * (exp_theta[j] / denom)
    
    # Slight regularization to add identifiability
    loss += 1e-6 * np.sum(theta**2)

    return loss, jac


# Perform a Bayesian bootstrap and compute pairwise win probabilities under each reweighing under the empirical distribution to produce posteriors probabilities of methods being superior
def compare_models(
    turn_df: pd.DataFrame,
    bayesian_bootstraps: int = 10000,
    inference_path: Path = INFERENCE_DIR,
) -> pd.DataFrame:

    rng = np.random.default_rng()

    copied_turn_df = turn_df.loc[:, ["model", "turn"]].copy()
    copied_turn_df["turn"] = pd.to_numeric(copied_turn_df["turn"], errors="raise")

    model_to_turns = {
        model: np.sort(group["turn"].to_numpy(dtype=int))
        for model, group in copied_turn_df.groupby("model", sort=True)
    }

    models = list(model_to_turns)
    n_models = len(models)
    pairs = [(i, j) for i, j in permutations(range(n_models), 2)]

    # Compute pairwise indicator matrices for the turn of one model being less than the turn of another. 
    # We do this in both directions because we are excluding equality and therefore can't recover one from the other.
    indicators = {
        (i, j): (model_to_turns[models[i]][:, None] < model_to_turns[models[j]][None, :]).astype(float)
        for i, j in pairs
    }

    superiority_probability = np.zeros([n_models, n_models])
    skills = []

    for b in range(1, bayesian_bootstraps+1):
        model_weights = {
            i: rng.dirichlet(np.ones(len(model_to_turns[models[i]])))
            for i in range(n_models)
        }

        wins = np.zeros([n_models, n_models])
        for i, j in pairs:
            win_prob = model_weights[i] @ indicators[(i, j)] @ model_weights[j]
            wins[i,j] = win_prob * model_weights[i].shape[0] * model_weights[j].shape[0]
            superiority_probability[i, j] += (win_prob > 0.5)
        
        # Fit Bradley-Terry
        theta0 = np.zeros([n_models])

        result = scipy.optimize.minimize(
            fun=bradley_terry_loss,
            x0=theta0,
            args=(wins,),
            jac=True,
            method="BFGS",
        )

        skills.append(np.exp(result["x"]))

        if b % 100 == 0:
            print(f"Completed bootstrap {b}/{bayesian_bootstraps}")
    
    skills = np.asarray(skills, dtype=float)
    save_skill_boxplot(skills, models, inference_path)

    superiority_probability /= bayesian_bootstraps
    superiority_probability_df = pd.DataFrame(
        superiority_probability,
        index=models,
        columns=models,
    )
    model_order = rank_models(superiority_probability_df)
    superiority_probability_df = superiority_probability_df.loc[model_order, model_order]
    superiority_probability_df.to_csv(
        inference_path / "superiority_probabilities.tsv",
        sep="\t",
    )

    save_pairwise_heatmap(
        superiority_probability_df, 
        inference_path / "superiority_probabilities.png"
    )

    equality_probability_df = 1.0 - superiority_probability_df - superiority_probability_df.T
    equality_probability_df = equality_probability_df.clip(lower=0.0, upper=1.0)

    for i in range(len(equality_probability_df)):
        equality_probability_df.iloc[i, i] = np.nan

    equality_probability_df.to_csv(
        inference_path / "equality_probabilities.tsv",
        sep="\t",
    )
    save_equality_heatmap(
        equality_probability_df,
        inference_path / "equality_probabilities.png",
        "Pairwise Equality Probabilities",
    )

    return superiority_probability_df

if __name__ == "__main__":
    summary_df, aggregated_dfs = aggregate_results()

    turn_df = summary_df.reset_index()[["model", "board", "turn"]]
    save_exploitation_failure_hist(aggregated_dfs)
    save_fallback_hist(aggregated_dfs)
    save_attribution_plot(aggregated_dfs)
    save_turn_distributions(turn_df)
    compare_models(turn_df)
