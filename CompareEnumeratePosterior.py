from pathlib import Path
from typing import Sequence, Callable, List
import time
import matplotlib.pyplot as plt
import numpy as np
import BenchmarkBattleMode
import BoardSMC
import Game

BOARD_SIZE = 10
BOAT_SIZES = BoardSMC.STANDARD_BOATS
INFERENCE_DIR = Path("outputs") / "inference"
MISS_POSITION = Game.Position(5, 4)
HIT_POSITION = Game.Position(4, 6)
SMC_ITERATIONS = 10
SMC_NUM_PARTICLES = 2000
SMC_MUTATION_ITERATIONS = 5
LLM_DRAWS = 100
DIRICHLET_CONCENTRATION = 0.05

# A Temperature of 1 is technically what I use for Llama and Gemma because log_softmax doesn't rescale the logits at all.
API_REQUESTS = [
    (
        "ChatGPT", 
        lambda x,y,z: BenchmarkBattleMode.request_openai_choice(x,y,z,1.0)
    ),
    (
        "Claude", 
        lambda x,y,z: BenchmarkBattleMode.request_anthropic_choice(x,y,z,1.0)
    ),
    (
        "Gemini Flash", 
        lambda x,y,z: BenchmarkBattleMode.request_google_model_choice(x,y,BenchmarkBattleMode.GOOGLE_FLASH_MODEL,z,1.0)
    ),
]

def sample_llm(
    tracking_board: Game.Board,
    remaining_boats: Sequence[int],
    request_fun: Callable[[str, str, List[str]], str],
) -> list[list[float]]:
    grid = [
        [0.0 for _ in range(BOARD_SIZE)]
        for _ in range(BOARD_SIZE) # Default the dirichlet concentration. The MAP in this setting acts like pseudo-counts
    ]
    valid_positions = [
        pos
        for pos in tracking_board.all_positions()
        if tracking_board.get_cell(pos) == Game.CellState.UNKNOWN
    ]
    for pos in valid_positions:
        grid[pos.x][pos.y] = DIRICHLET_CONCENTRATION

    total_attempts = 0
    draws = 0
    while draws < LLM_DRAWS:
        try:
            total_attempts += 1
            target = BenchmarkBattleMode.choose_autonomous_candidate(
                tracking_board,
                remaining_boats,
                request_fun,
            )

            grid[target.x][target.y] += 1
            draws += 1
        except Exception as e:
            print(f"Error while sampling: {e}\nRetrying in 20 seconds...")
            time.sleep(20.0)
        
        if total_attempts > 2.5 * LLM_DRAWS: # I don't retry elsewhere in my code, so I just want to make sure I prevent a run-away API request situation.
            print(f"WARNING: You have exceeded {2.5 * LLM_DRAWS} attempts! We are killing this sampling procedure at {draws} succesful draws.")
            break

    total_mass = DIRICHLET_CONCENTRATION * len(valid_positions) + draws

    normalized_grid = [
        [
            g / total_mass for g in arr
        ]
        for arr in grid
    ]

    return normalized_grid
    

def choice_prob_grid(
    choice_probabilities: dict[str, float],
) -> list[list[float]]:
    grid = [
        [0.0 for _ in range(BOARD_SIZE)]
        for _ in range(BOARD_SIZE)
    ]

    for choice, probability in choice_probabilities.items(): # Convert coordinates to locations
        x = ord(choice[0]) - ord("A")
        y = int(choice[1:]) - 1
        grid[x][y] = probability

    return grid

def plot_probability_heatmap(ax, grid, title: str, vmax: float = 1.0) -> None:
    heatmap = np.array(grid, dtype=float).T[::-1, :]
    image = ax.imshow(heatmap, origin="lower", cmap="hot", vmin=0.0, vmax=vmax)
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_xticks(range(heatmap.shape[1]))
    ax.set_yticks(range(heatmap.shape[0]))
    ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Probability")

def compute_probs(
    rng: np.random.Generator,
    tracking_board: Game.Board,
    remaining_boats: Sequence[int],
) -> tuple[list[list[float]], dict[str, float], dict[str, float]]:
    _, posterior = BoardSMC.board_smc(
        rng,
        list(remaining_boats),
        tracking_board,
        iterations=SMC_ITERATIONS,
        num_particles=SMC_NUM_PARTICLES,
        mutation_iterations=SMC_MUTATION_ITERATIONS,
        verbose=False,
    )

    system_prompt, prompt, choices = BenchmarkBattleMode.build_autonomous_prompt(
        tracking_board,
        remaining_boats,
    )
    _, llama_choice_probabilities = BenchmarkBattleMode.llama_enumerate(
        system_prompt,
        prompt,
        choices,
    )
    _, gemma_choice_probabilities = BenchmarkBattleMode.gemma_enumerate(
        system_prompt,
        prompt,
        choices,
    )

    return posterior, llama_choice_probabilities, gemma_choice_probabilities

def compute_api_probs(
    tracking_board: Game.Board,
    remaining_boats: Sequence[int],
) -> dict[str, list[list[float]]]:
    return {
        model_name: sample_llm(tracking_board, remaining_boats, request_fun)
        for model_name, request_fun in API_REQUESTS
    }


def save_comparison_plot(
    posterior: list[list[float]],
    llama_choice_probabilities: dict[str, float],
    gemma_choice_probabilities: dict[str, float],
    output_path: Path,
) -> None:
    llama_grid = choice_prob_grid(llama_choice_probabilities)
    gemma_grid = choice_prob_grid(gemma_choice_probabilities)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    plot_probability_heatmap(axes[0], posterior, "Posterior Probability")
    plot_probability_heatmap(axes[1], llama_grid, "Llama Probability")
    plot_probability_heatmap(axes[2], gemma_grid, "Gemma Probability")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)

def save_api_comparison_plot(
    posterior: list[list[float]],
    api_probabilities: dict[str, list[list[float]]],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(1, len(api_probabilities) + 1, figsize=(5 * (len(api_probabilities) + 1), 5))

    plot_probability_heatmap(axes[0], posterior, "Posterior Probability")
    for ax, (model_name, grid) in zip(axes[1:], api_probabilities.items()):
        plot_probability_heatmap(ax, grid, f"{model_name} Estimated Probability")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)

def compare_methods() -> None:
    INFERENCE_DIR.mkdir(parents=True, exist_ok=True)

    miss_board = Game.Board(BOARD_SIZE)
    miss_board.add_to_board(misses=[MISS_POSITION], hits=[])

    miss_posterior, miss_llama_probs, miss_gemma_probs = (
        compute_probs(
            np.random.default_rng(seed=0),
            miss_board,
            BOAT_SIZES,
        )
    )
    miss_output_path = INFERENCE_DIR / "miss_open_llm.png"
    save_comparison_plot(
        miss_posterior,
        miss_llama_probs,
        miss_gemma_probs,
        miss_output_path,
    )
    miss_api_output_path = INFERENCE_DIR / "miss_api_llm.png"
    save_api_comparison_plot(
        miss_posterior,
        compute_api_probs(miss_board, BOAT_SIZES),
        miss_api_output_path,
    )

    hit_board = Game.Board(BOARD_SIZE)
    hit_board.add_to_board(misses=[], hits=[HIT_POSITION])

    hit_posterior, hit_llama_probs, hit_gemma_probs = (
        compute_probs(
            np.random.default_rng(seed=1),
            hit_board,
            BOAT_SIZES,
        )
    )
    hit_output_path = INFERENCE_DIR / "hit_open_llm.png"
    save_comparison_plot(
        hit_posterior,
        hit_llama_probs,
        hit_gemma_probs,
        hit_output_path,
    )
    hit_api_output_path = INFERENCE_DIR / "hit_api_llm.png"
    save_api_comparison_plot(
        hit_posterior,
        compute_api_probs(hit_board, BOAT_SIZES),
        hit_api_output_path,
    )


if __name__ == "__main__":
    compare_methods()
