from __future__ import annotations
import json
import shutil
from pathlib import Path
from typing import Optional, Sequence
import matplotlib.pyplot as plt
import numpy as np
import BenchmarkBattleMode
import BoardSMC
import Game
import InteractiveMode
import LlmReplay


DEFAULT_BOARD_SIZE = 10
DEFAULT_BOAT_SIZES = BoardSMC.STANDARD_BOATS
DEFAULT_NUM_BOARDS = 50
SIMULATION_DIR = Path("outputs") / "simulation"
INFERENCE_DIR = Path("outputs") / "inference"
BOARDS_PATH = SIMULATION_DIR / "boards.json"


def reformat_str(text: str) -> str:
    return text.lower().replace(" ", "_")


def placement_to_dict(placement: Game.Placement) -> dict:
    return {
        "anchor_x": int(placement.anchor.x),
        "anchor_y": int(placement.anchor.y),
        "is_vertical": placement.is_vertical,
        "size": int(placement.size)
    }


def placement_from_dict(payload: dict) -> Game.Placement:
    return Game.Placement(
        anchor=Game.Position(payload["anchor_x"], payload["anchor_y"]),
        is_vertical=payload["is_vertical"],
        size=payload["size"],
    )

# Save our boards to a json file
def save_simulated_boards(
    rng: np.random.Generator,
    board_size: int = DEFAULT_BOARD_SIZE,
    boat_sizes: Sequence[int] = DEFAULT_BOAT_SIZES,
    num_boards: int = DEFAULT_NUM_BOARDS,
    output_path: Path = BOARDS_PATH,
    initial_index: int = 0
) -> None:
    if output_path.exists():
        print(f"Using cached simulation at {output_path.resolve()}.")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)

    boards = []
    for board_index in range(1, num_boards + 1):
        _, ships = InteractiveMode.initialize_fleet(rng, board_size, boat_sizes)
        boards.append(
            {
                "board_id": f"board_{initial_index + board_index:03d}",
                "placements": [
                    placement_to_dict(ship.placement) for ship in ships
                ],
            }
        )

    payload = {
        "board_size": board_size,
        "boat_sizes": list(boat_sizes),
        "boards": boards,
    }

    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {num_boards} boards to {output_path.resolve()}.")

# Siimulate boards from json
def load_simulated_boards(
    input_path: Path = BOARDS_PATH,
) -> tuple[int, list[int], list[dict]]:
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    return payload["board_size"], list(payload["boat_sizes"]), list(payload["boards"])

# Given a board size and placement json dict, generate a ground truth board
def instantiate_board(board_size: int, placements_payload: Sequence[dict]) -> tuple[Game.Board, list[InteractiveMode.ShipState]]:
    board = Game.Board(board_size)
    placements = [placement_from_dict(item) for item in placements_payload]
    board.add_to_board(boats=placements)
    ships = [InteractiveMode.ShipState(placement=placement) for placement in placements]
    return board, ships

def choose_strategy_target(
    rng: np.random.Generator,
    tracking_board: Game.Board,
    remaining_boats: Sequence[int],
    candidates: Sequence[Game.Position],
    posterior,
    particles,
    strategy_type: str,
    request_choice=None,
) -> tuple[Game.Position, str]:
    if strategy_type == "map":
        if posterior is None:
            return rng.choice(list(candidates)), "FALLBACK"
        return LlmReplay.choose_map(rng, tracking_board, posterior), "MAP"

    if strategy_type == "thompson":
        if not particles:
            return rng.choice(list(candidates)), "FALLBACK"
        return LlmReplay.choose_thompson(rng, tracking_board, particles), "THOMPSON"

    if strategy_type == "information":
        if posterior is None:
            return rng.choice(list(candidates)), "FALLBACK"
        max_posterior_prob = max(posterior[pos.x][pos.y] for pos in candidates)
        if max_posterior_prob > 0.9:
            return LlmReplay.choose_map(rng, tracking_board, posterior), "MAP"
        return LlmReplay.choose_information(rng, tracking_board, posterior), "INFORMATION"

    if strategy_type == "draw":
        if posterior is None:
            return rng.choice(list(candidates)), "FALLBACK"
        return LlmReplay.choose_draw(rng, tracking_board, posterior), "DRAW"

    if strategy_type == "autonomous":
        return BenchmarkBattleMode.safely_choose_autonomous(
            rng,
            tracking_board,
            remaining_boats,
            request_choice,
            "Replay_Autonomous",
        )

    if strategy_type == "coordinator":
        map_target = None if posterior is None else LlmReplay.choose_map(rng, tracking_board, posterior)
        thompson_target = None if not particles else LlmReplay.choose_thompson(rng, tracking_board, particles)
        information_target = None if posterior is None else LlmReplay.choose_information(rng, tracking_board, posterior)
        draw_target = None if posterior is None else LlmReplay.choose_draw(rng, tracking_board, posterior)
        return BenchmarkBattleMode.safely_choose_coordinator(
            rng,
            tracking_board,
            remaining_boats,
            request_choice,
            "Replay_Coordinator",
            MAP=map_target,
            Thompson=thompson_target,
            Information=information_target,
            Draw=draw_target,
        )

    raise ValueError(f"Unknown strategy type: {strategy_type}")


def write_tsv(records: Sequence[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["turn\tmove\tattribution\tresult\tposterior_deviation\tinformation_deviation"]
    for record in records:
        lines.append(
            f"{record['turn']}\t{record['move']}\t{record['attribution']}\t{record['result']}\t"
            f"{record['posterior_deviation']:.6f}\t{record['information_deviation']:.6f}"
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

# Have a separate function for rendering MAP, IG, and DRAW moves
def save_metric_heatmap_frame(
    heatmap,
    posterior_deviations: Sequence[float],
    information_deviations: Sequence[float],
    hit_turns: Sequence[int],
    output_path: Path,
    total_turns: int,
    title: str,
    heatmap_title: str,
    heatmap_cmap: str,
    heatmap_vmin: float,
    heatmap_vmax: float,
    colorbar_label: str,
) -> None:
    heatmap_grid = np.array(heatmap, dtype=float).T[::-1, :]

    fig = plt.figure(figsize=(12, 5))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.05])
    ax_metric = fig.add_subplot(grid[0, 0])
    ax_heatmap = fig.add_subplot(grid[0, 1])
    cax = fig.add_subplot(grid[0, 2])

    turns = list(range(1, len(posterior_deviations) + 1))
    ax_metric.plot(
        turns,
        posterior_deviations,
        color="0.35",
        linewidth=1.8,
        label="Posterior Deviation",
    )
    ax_metric.plot(
        turns,
        information_deviations,
        color="tab:purple",
        linewidth=1.8,
        label="Information Deviation",
    )
    ax_metric.set_title(title)
    ax_metric.set_xlabel("Turn")
    ax_metric.set_ylabel("Max - Choice")
    ax_metric.set_xlim(1, max(1, total_turns))
    ax_metric.set_ylim(0.0, 1.0)
    for hit_turn in hit_turns:
        ax_metric.axvline(hit_turn, color="tab:red", linestyle="--", linewidth=0.8, alpha=0.9)
    ax_metric.grid(True, alpha=0.3)
    if turns:
        ax_metric.legend(loc="upper right", fontsize=8, frameon=True)

    image = ax_heatmap.imshow(
        heatmap_grid,
        origin="lower",
        cmap=heatmap_cmap,
        vmin=heatmap_vmin,
        vmax=heatmap_vmax,
    )
    ax_heatmap.set_title(heatmap_title)
    ax_heatmap.set_xlabel("x")
    ax_heatmap.set_ylabel("y")
    ax_heatmap.set_xticks(range(heatmap_grid.shape[1]))
    ax_heatmap.set_yticks(range(heatmap_grid.shape[0]))
    fig.colorbar(image, cax=cax, label=colorbar_label)

    fig.subplots_adjust(left=0.07, right=0.95, bottom=0.12, top=0.90, wspace=0.30)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def replay_board(
    rng: np.random.Generator,
    board_id: str,
    board_size: int,
    boat_sizes: Sequence[int],
    placements_payload: Sequence[dict],
    strategy_name: str,
    strategy_type: str,
    request_choice,
    strategy_root: Path,
    duration_ms: int = 500,
) -> None:
    strategy_slug = reformat_str(strategy_name)
    gif_dir = strategy_root / "gifs"
    tsv_dir = strategy_root / "tsv"
    frames_root = strategy_root / "frames"
    gif_dir.mkdir(parents=True, exist_ok=True)
    tsv_dir.mkdir(parents=True, exist_ok=True)
    frames_root.mkdir(parents=True, exist_ok=True)

    gif_path = gif_dir / f"{strategy_slug}_{board_id}.gif"
    tsv_path = tsv_dir / f"{strategy_slug}_{board_id}.tsv"
    frame_dir = frames_root / board_id

    if gif_path.exists() and tsv_path.exists():
        print(f"Skipping {strategy_name} on {board_id}; outputs already exist.")
        return

    if frame_dir.exists():
        shutil.rmtree(frame_dir)
    frame_dir.mkdir(parents=True, exist_ok=True)

    if gif_path.exists():
        gif_path.unlink()
    if tsv_path.exists():
        tsv_path.unlink()

    target_board, target_ships = instantiate_board(board_size, placements_payload)
    tracking_board = Game.Board(board_size)
    remaining_boats = list(boat_sizes)

    frame_paths: list[Path] = []
    posterior_deviations: list[float] = []
    information_deviations: list[float] = []
    choice_sources: list[str] = []
    hit_turns: list[int] = []
    turn_records: list[dict] = []
    turn_number = 1
    total_turns = board_size * board_size

    while True:
        candidates = [
            pos
            for pos in tracking_board.all_positions()
            if tracking_board.get_cell(pos) == Game.CellState.UNKNOWN
        ]
        if not candidates:
            break

        posterior = None
        particles = []
        if remaining_boats:
            try:
                particles, posterior = BoardSMC.board_smc(
                    rng,
                    list(remaining_boats),
                    tracking_board,
                    iterations=10,
                    num_particles=2000,
                    mutation_iterations=3,
                    geometric_decay=0.75,
                    verbose=False,
                )
            except ValueError as exc:
                print(f"SMC failed on {board_id} turn {turn_number}; using fallback behavior: {exc}")
        else:
            posterior = [
                [0.0 for _ in range(board_size)] for _ in range(board_size)
            ]

        target, attribution = choose_strategy_target(
            rng,
            tracking_board,
            remaining_boats,
            candidates,
            posterior,
            particles,
            strategy_type,
            request_choice=request_choice,
        )

        posterior_deviation, information_deviation = LlmReplay.compute_deviations(
            candidates,
            posterior,
            target,
        )
        posterior_deviations.append(posterior_deviation)
        information_deviations.append(information_deviation)
        choice_sources.append(attribution)

        if target_board.get_cell(target) == Game.CellState.BOAT:
            hit_turns.append(turn_number)

        frame_path = frame_dir / f"turn_{turn_number:03d}.png"
        if strategy_type == "map": # I like the heatmap visual and also, it makes more sense for this method.
            save_metric_heatmap_frame(
                posterior,
                posterior_deviations,
                information_deviations,
                hit_turns,
                frame_path,
                total_turns,
                "MAP Deviations from Max",
                "Posterior Heatmap",
                "hot",
                0.0,
                1.0,
                "Posterior",
            )
        elif strategy_type == "information":
            information_gain = InteractiveMode.build_information_gain(posterior)
            save_metric_heatmap_frame(
                information_gain,
                posterior_deviations,
                information_deviations,
                hit_turns,
                frame_path,
                total_turns,
                "Information Gain Deviations from Max",
                "Information Gain",
                "PuBu",
                0.0,
                1.0,
                "Bits",
            )
        elif strategy_type == "draw":
            save_metric_heatmap_frame(
                posterior,
                posterior_deviations,
                information_deviations,
                hit_turns,
                frame_path,
                total_turns,
                "Posterior Draw Deviations from Max",
                "Posterior Heatmap",
                "hot",
                0.0,
                1.0,
                "Posterior",
            )
        elif strategy_type == "thompson":
            save_metric_heatmap_frame(
                posterior,
                posterior_deviations,
                information_deviations,
                hit_turns,
                frame_path,
                total_turns,
                "Thompson Deviations from Max",
                "Posterior Heatmap",
                "hot",
                0.0,
                1.0,
                "Posterior",
            )
        else:
            LlmReplay.save_heatmap_frame(
                tracking_board,
                posterior_deviations,
                information_deviations,
                hit_turns,
                frame_path,
                total_turns,
                strategy_name,
            )
        frame_paths.append(frame_path)

        hit, sunk, sunk_ship = InteractiveMode.resolve_attack(
            target,
            target_board,
            target_ships,
            tracking_board=tracking_board,
        )
        result = "hit" if hit else "miss"
        if sunk and sunk_ship is not None:
            InteractiveMode.remove_one_boat_size(remaining_boats, sunk_ship.placement.size)

        turn_records.append(
            {
                "turn": turn_number,
                "move": str(target),
                "attribution": attribution,
                "result": result,
                "posterior_deviation": posterior_deviation,
                "information_deviation": information_deviation,
            }
        )

        print(
            f"{strategy_name} on {board_id}, turn {turn_number}: Attacked {target} and resulted in a {result}, "
            f"Attribution = {attribution}, Posterior deviation = {posterior_deviation:.4f}, "
            f"Information deviation = {information_deviation:.4f}."
        )

        if all(ship.sunk for ship in target_ships):
            break

        turn_number += 1

    LlmReplay.build_gif(frame_paths, gif_path, duration_ms)
    write_tsv(turn_records, tsv_path)
    shutil.rmtree(frame_dir) # Remove frames after we've build the gif
    print(f"Saved replay GIF to {gif_path.resolve()}.")
    print(f"Saved replay TSV to {tsv_path.resolve()}.")


def run_inference_mode(
    rng: np.random.Generator,
    boards_path: Path = BOARDS_PATH,
) -> None:
    if not boards_path.exists():
        raise FileNotFoundError(
            f"No saved boards found at {boards_path}. Run simulation mode first."
        )

    print("Available Strategies:")
    print("1. MAP Bayesian")
    print("2. Thompson Sampling Bayesian")
    print("3. Information Gain Bayesian")
    print("4. Posterior Draw Bayesian")
    print("5. ChatGPT Autonomous")
    print("6. ChatGPT Coordinator")
    print("7. Claude Autonomous")
    print("8. Claude Coordinator")
    print("9. Gemini Autonomous")
    print("10. Gemini Coordinator")
    print("11. Gemini Flash Autonomous")
    print("12. Gemini Flash Coordinator")
    print("13. Llama Autonomous")
    print("14. Llama Coordinator")
    print("15. Gemma Autonomous")
    print("16. Gemma Coordinator")

    names = [
        "MAP Bayesian",
        "Thompson Sampling Bayesian",
        "Information Gain Bayesian",
        "Posterior Draw Bayesian",
        "ChatGPT Autonomous",
        "ChatGPT Coordinator",
        "Claude Autonomous",
        "Claude Coordinator",
        "Gemini Autonomous",
        "Gemini Coordinator",
        "Gemini Flash Autonomous",
        "Gemini Flash Coordinator",
        "Llama Autonomous",
        "Llama Coordinator",
        "Gemma Autonomous",
        "Gemma Coordinator",
    ]

    strategy_types = [
        "map",
        "thompson",
        "information",
        "draw",
        "autonomous",
        "coordinator",
        "autonomous",
        "coordinator",
        "autonomous",
        "coordinator",
        "autonomous",
        "coordinator",
        "autonomous",
        "coordinator",
        "autonomous",
        "coordinator",
    ]

    request_choices = [
        None,
        None,
        None,
        None,
        BenchmarkBattleMode.request_openai_choice,
        BenchmarkBattleMode.request_openai_choice,
        BenchmarkBattleMode.request_anthropic_choice,
        BenchmarkBattleMode.request_anthropic_choice,
        BenchmarkBattleMode.request_google_choice,
        BenchmarkBattleMode.request_google_choice,
        BenchmarkBattleMode.request_google_flash_choice,
        BenchmarkBattleMode.request_google_flash_choice,
        BenchmarkBattleMode.request_llama_choice,
        BenchmarkBattleMode.request_llama_choice,
        BenchmarkBattleMode.request_gemma_choice,
        BenchmarkBattleMode.request_gemma_choice,
    ]

    while True:
        selection = int(input("Select Strategy (i.e., 1 for MAP Bayesian): "))
        if 1 <= selection <= len(names):
            break
        print("Invalid choice!")

    strategy_name = names[selection - 1]
    strategy_type = strategy_types[selection - 1]
    request_choice = request_choices[selection - 1]
    strategy_root = INFERENCE_DIR / reformat_str(strategy_name)
    board_size, boat_sizes, boards = load_simulated_boards(boards_path)

    for board_payload in boards:
        replay_board(
            rng,
            board_id=board_payload["board_id"],
            board_size=board_size,
            boat_sizes=boat_sizes,
            placements_payload=board_payload["placements"],
            strategy_name=strategy_name,
            strategy_type=strategy_type,
            request_choice=request_choice,
            strategy_root=strategy_root,
        )


if __name__ == "__main__":
    rng = np.random.default_rng()

    print("Available Modes:")
    print("1. Simulation")
    print("2. Inference")

    while True:
        mode_selection = int(input("Select Mode: "))
        if mode_selection in (1, 2):
            break
        print("Invalid choice!")

    if mode_selection == 1:
        # AUX runs are for approaches that we can evaluate for free and aren't constrained by cost.
        print("Type AUX if you would like to simulate auxillary boards. Otherwise, enter anything else.") # This is just to make sure we really want to run on aux. In most cases (LLMs) the answer will be no.
        is_aux = input("> ") == "AUX"

        if not is_aux:
            save_simulated_boards(rng)
        else:
            save_simulated_boards(rng, num_boards=250, output_path=SIMULATION_DIR/"aux_boards.json", initial_index=DEFAULT_NUM_BOARDS) 
    else:
        print("Type AUX if you would like to run on auxillary boards. Otherwise, enter anything else.")
        is_aux = input("> ") == "AUX"

        if not is_aux:
            run_inference_mode(rng)
        else:
            run_inference_mode(rng, boards_path=SIMULATION_DIR/"aux_boards.json")
