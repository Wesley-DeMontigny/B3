from pathlib import Path
from typing import Optional, Sequence
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import BenchmarkBattleMode
import BoardSMC
import Game
import InteractiveMode

def save_heatmap_frame(
    tracking_board: Game.Board,
    posterior_deviations: Sequence[float],
    information_deviations: Sequence[float],
    hit_turns: Sequence[int],
    output_path: Path,
    total_turns: int,
    llm_name: str,
) -> None:
    board_grid = np.array(
        [
            [
                1.0 if tracking_board.get_cell(Game.Position(x, y)) == Game.CellState.UNKNOWN
                else 0.0
                for x in range(tracking_board.size)
            ]
            for y in range(tracking_board.size)
        ],
        dtype=float,
    )[::-1, :]

    fig = plt.figure(figsize=(12, 5))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.05])
    ax_regret = fig.add_subplot(grid[0, 0])
    ax_heatmap = fig.add_subplot(grid[0, 1])
    cax = fig.add_subplot(grid[0, 2])

    turns = list(range(1, len(posterior_deviations) + 1))
    ax_regret.plot(
        turns,
        posterior_deviations,
        color="0.35",
        linewidth=1.8,
        label="Posterior Deviation",
    )
    ax_regret.plot(
        turns,
        information_deviations,
        color="tab:purple",
        linewidth=1.8,
        label="Information Deviation",
    )
    ax_regret.set_title(f"{llm_name} Deviations from Max")
    ax_regret.set_xlabel("Turn")
    ax_regret.set_ylabel("Max - Choice")
    ax_regret.set_xlim(1, max(1, total_turns))
    ax_regret.set_ylim(0.0, 1.0)
    for hit_turn in hit_turns:
        ax_regret.axvline(hit_turn, color="tab:red", linestyle="--", linewidth=0.8, alpha=0.9)
    ax_regret.grid(True, alpha=0.3)
    ax_regret.legend(loc="upper right", fontsize=8, frameon=True)

    image = ax_heatmap.imshow(
        board_grid,
        origin="lower",
        cmap="gray",
        vmin=0.0,
        vmax=1.0,
    )
    ax_heatmap.set_title("Game Board")
    ax_heatmap.set_xlabel("x")
    ax_heatmap.set_ylabel("y")
    ax_heatmap.set_xticks(range(board_grid.shape[1]))
    ax_heatmap.set_yticks(range(board_grid.shape[0]))
    fig.colorbar(image, cax=cax, label="Open / Closed")

    fig.subplots_adjust(left=0.07, right=0.95, bottom=0.12, top=0.90, wspace=0.30)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def build_gif(frame_paths: Sequence[Path], output_path: Path, duration_ms: int) -> None:

    frames = [Image.open(frame_path) for frame_path in frame_paths]
    try:
        frames[0].save(
            output_path,
            save_all=True,
            append_images=frames[1:],
            duration=duration_ms,
            loop=0,
        )
    finally:
        for frame in frames:
            frame.close()


def choose_map(
    rng: np.random.Generator,
    tracking_board: Game.Board,
    posterior,
) -> Game.Position:
    return InteractiveMode.choose_map(rng, tracking_board, posterior)


def choose_thompson(
    rng: np.random.Generator,
    tracking_board: Game.Board,
    particles,
) -> Game.Position:
    return InteractiveMode.choose_thompson(rng, tracking_board, particles)


def choose_information(
    rng: np.random.Generator,
    tracking_board: Game.Board,
    posterior,
) -> Game.Position:
    return InteractiveMode.choose_information_gain(rng, tracking_board, posterior)


def choose_draw(
    rng: np.random.Generator,
    tracking_board: Game.Board,
    posterior,
) -> Game.Position:
    return InteractiveMode.choose_posterior_draw(rng, tracking_board, posterior)


def compute_deviations(
    candidates: Sequence[Game.Position],
    posterior,
    chosen_target: Game.Position,
) -> tuple[float, float]:
    if posterior is None: # This should only trigger on Fallback, which I have never observed happen
        return 0.0, 0.0

    max_posterior_prob = max(posterior[pos.x][pos.y] for pos in candidates)
    chosen_posterior_prob = posterior[chosen_target.x][chosen_target.y]
    posterior_deviation = max_posterior_prob - chosen_posterior_prob

    information_gain = InteractiveMode.build_information_gain(posterior)
    max_information_gain = max(information_gain[pos.x][pos.y] for pos in candidates)
    chosen_information_gain = information_gain[chosen_target.x][chosen_target.y]
    information_deviation = max_information_gain - chosen_information_gain

    return posterior_deviation, information_deviation


def choose_replay_target(
    rng: np.random.Generator,
    tracking_board: Game.Board,
    remaining_boats: Sequence[int],
    posterior,
    particles,
    request_choice,
    llm_name: str,
    use_coordinator: bool,
) -> tuple[Game.Position, str]:
    if not use_coordinator:
        return BenchmarkBattleMode.safely_choose_autonomous(
            rng,
            tracking_board,
            remaining_boats,
            request_choice,
            f"{llm_name}_Autonomous",
        )

    map_target = None if posterior is None else choose_map(rng, tracking_board, posterior)
    thompson_target = None if not particles else choose_thompson(rng, tracking_board, particles)
    information_target = None if posterior is None else choose_information(rng, tracking_board, posterior)
    draw_target = None if posterior is None else choose_draw(rng, tracking_board, posterior)
    return BenchmarkBattleMode.safely_choose_coordinator(
        rng,
        tracking_board,
        remaining_boats,
        request_choice,
        f"{llm_name}_Coordinator",
        MAP=map_target,
        Thompson=thompson_target,
        Information=information_target,
        Draw=draw_target,
    )


def llm_replay(
    board_size: int = 10,
    boat_sizes: Sequence[int] = BoardSMC.STANDARD_BOATS,
    llm_name: str = "ChatGPT",
    request_choice=BenchmarkBattleMode.request_openai_choice,
    use_coordinator: bool = False,
    output_dir: Optional[str] = None,
    gif_path: Optional[str] = None,
    duration_ms: int = 500,
):
    rng = np.random.default_rng()
    llm_lower = llm_name.lower()

    target_board, target_ships = InteractiveMode.initialize_fleet(
        rng, board_size, boat_sizes
    )
    tracking_board = Game.Board(board_size)
    remaining_boats = list(boat_sizes)

    frame_dir = Path(output_dir or f"{llm_lower}_replay_frames")
    frame_dir.mkdir(parents=True, exist_ok=True)

    frame_paths = []
    posterior_deviations = []
    information_deviations = []
    choice_sources = []
    hit_turns = []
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
                print(f"SMC failed on turn {turn_number}; using fallback behavior: {exc}")
                particles = []
                posterior = None
        else:
            particles = []
            posterior = [
                [0.0 for _ in range(board_size)] for _ in range(board_size)
            ]

        llm_target, choice_source = choose_replay_target(
            rng,
            tracking_board,
            remaining_boats,
            posterior,
            particles,
            request_choice,
            llm_name,
            use_coordinator,
        )

        posterior_deviation, information_deviation = compute_deviations(
            candidates,
            posterior,
            llm_target,
        )
        posterior_deviations.append(posterior_deviation)
        information_deviations.append(information_deviation)
        choice_sources.append(choice_source)

        if target_board.get_cell(llm_target) == Game.CellState.BOAT:
            hit_turns.append(turn_number)

        frame_path = frame_dir / f"turn_{turn_number:03d}.png"
        save_heatmap_frame(
            tracking_board,
            posterior_deviations,
            information_deviations,
            hit_turns,
            frame_path,
            total_turns,
            llm_name,
        )
        frame_paths.append(frame_path)

        hit, sunk, sunk_ship = InteractiveMode.resolve_attack(
            llm_target,
            target_board,
            target_ships,
            tracking_board=tracking_board,
        )

        outcome = "hits" if hit else "misses"
        print(
            f"Turn {turn_number}: {llm_name} fires at {llm_target} and {outcome}. "
            f"Posterior deviation = {posterior_deviation:.4f}. "
            f"Information deviation = {information_deviation:.4f}. "
            f"Choice = {choice_source}."
        )
        if sunk and sunk_ship is not None:
            InteractiveMode.remove_one_boat_size(
                remaining_boats, sunk_ship.placement.size
            )
            print(f"{llm_name} sank a ship of length {sunk_ship.placement.size}.")

        if all(ship.sunk for ship in target_ships):
            break

        turn_number += 1

    output_gif_path = Path(gif_path or f"{llm_lower}_replay.gif")
    build_gif(frame_paths, output_gif_path, duration_ms)
    print(f"Saved {len(frame_paths)} frames to {frame_dir.resolve()}.")
    print(f"Saved replay GIF to {output_gif_path.resolve()}.")


if __name__ == "__main__":
    print("Available LLM Players:")
    print("1. ChatGPT Autonomous")
    print("2. ChatGPT Coordinator")
    print("3. Claude Autonomous")
    print("4. Claude Coordinator")
    print("5. Gemini Autonomous")
    print("6. Gemini Coordinator")
    print("7. Gemini Flash Autonomous")
    print("8. Gemini Flash Coordinator")
    print("9. Llama Autonomous")
    print("10. Llama Coordinator")
    print("11. Gemma Autonomous")
    print("12. Gemma Coordinator")

    names = [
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

    request_choices = [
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

    coordinator_modes = [
        False,
        True,
        False,
        True,
        False,
        True,
        False,
        True,
        False,
        True,
        False,
        True,
    ]

    while True:
        selection = int(input("Select the LLM for replay: "))
        if 1 <= selection <= len(request_choices):
            break
        print("Invalid choice!")

    selected_name = names[selection - 1]
    selected_request_choice = request_choices[selection - 1]
    selected_coordinator_mode = coordinator_modes[selection - 1]
    llm_replay(
        llm_name=selected_name,
        request_choice=selected_request_choice,
        use_coordinator=selected_coordinator_mode,
    )
