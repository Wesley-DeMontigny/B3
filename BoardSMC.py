import numpy as np
from dataclasses import dataclass
from typing import List
import Game
import copy
from pathlib import Path
import matplotlib.pyplot as plt

@dataclass
class BoardParticle:
    placements: List[Game.Placement]
    log_weight: float

STANDARD_BOATS = [5, 4, 3, 3, 2]

def sample_prior(
    rng: np.random.Generator,
    boat_sizes: List[int],
    board: Game.Board,
    reset_board: bool = True,
    max_attempts: int = 32,
) -> BoardParticle:
    last_error = None

    # We need to try multiple times sometimes - some orderings will back us into a corner.
    for _ in range(max_attempts):
        boats = []
        boat_order = rng.permutation(boat_sizes)

        try:
            for b in boat_order:
                placement = board.add_boat_randomly(rng, b)
                boats.append(placement)
        except ValueError as exc:
            last_error = exc
            board.remove_from_board(boats=boats)
            continue

        if reset_board:
            board.remove_from_board(boats=boats)

        return BoardParticle(boats, 0.0)

    raise ValueError(
        f"Failed to sample a prior board after {max_attempts} permutations."
    ) from last_error

def resample(
    rng: np.random.Generator, particles: List[BoardParticle]
) -> List[BoardParticle]:
    log_weights = np.array([p.log_weight for p in particles])
    max_val = np.max(log_weights)
    
    adjusted_log_weights = np.exp(log_weights - max_val)
    normalizing_factor = np.sum(adjusted_log_weights)

    probs = adjusted_log_weights / normalizing_factor
    
    # Multinomial resampling w/ deep copy
    resampled_particles = [copy.deepcopy(particle) for particle in rng.choice(particles, size=len(particles), replace=True, p=probs)]

    for p in resampled_particles:
        p.log_weight = 0.0

    return resampled_particles

def mutate(
    rng: np.random.Generator,
    particle: BoardParticle,
    board: Game.Board,
    alpha: float,
) -> None:
    ln_a = np.log(alpha)

    cur_log_prob = ln_a * board.unsatisfied_hits

    random_move = rng.integers(0, len(particle.placements))
    cur_placement = particle.placements[random_move]

    board.remove_from_board(boats=[cur_placement])

    try:
        new_placement = board.add_boat_randomly(rng, cur_placement.size)
    except ValueError:
        board.add_to_board(boats=[cur_placement])
        return

    new_log_prob = ln_a * board.unsatisfied_hits

    ratio = new_log_prob - cur_log_prob
    log_u = np.log(rng.uniform())

    if log_u <= ratio: # Accept
        particle.placements[random_move] = new_placement
    else: # Reject
        board.remove_from_board(boats=[new_placement])
        board.add_to_board(boats=[cur_placement])

def save_posterior_heatmap(grid, output_path: str) -> None:
    posterior = np.array(grid, dtype=float).T[::-1, :]

    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(posterior, origin="lower", cmap="hot", vmin=0.0, vmax=1.0)
    ax.set_title("Posterior Hit Probability")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_xticks(range(posterior.shape[1]))
    ax.set_yticks(range(posterior.shape[0]))
    fig.colorbar(image, ax=ax, label="Probability")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)

# We want the boats to be an input because this way we don't have to worry about tracking used up boats
def board_smc(
    rng: np.random.Generator,
    boats: List[int],
    board: Game.Board,
    iterations: int,
    num_particles: int,
    mutation_iterations: int,
    geometric_decay: float = 0.9,
    verbose: bool = True,
):
    working_board = board.copy() # We need to do this because otherwise we risk
    alpha = 1.0
    particles = []
    for p in range(num_particles):
        particles.append(sample_prior(rng, boats, working_board, True))
    
    if board.unsatisfied_hits == 0:
        grid = [
            [0 for _ in range(board.size)] for _ in range(board.size)
        ]

        for p in particles:
            for placement in p.placements:
                for pos in placement.cells():
                    grid[pos.x][pos.y] += 1

        for x in range(board.size):
            for y in range(board.size):
                grid[x][y] /= num_particles

        return particles, grid # Our prior is just as good as anything else if we don't have hits to account for.

    for i in range(1, iterations+1):
        particles = resample(rng, particles)

        for p in particles:
            working_board.add_to_board(boats = p.placements)
            
            for _ in range(mutation_iterations):
                mutate(rng, p, working_board, alpha)

            if i < iterations:
                p.log_weight += working_board.unsatisfied_hits * np.log(geometric_decay) # Reweight using importance weights for the next posterior. By using our bridging distribution, this is entirely defined through the geometric decay and the current unsatisfied_hits
            else: # Final reweighing is strict agreement with game state
                if working_board.unsatisfied_hits > 0:
                    p.log_weight = -np.inf
                else:
                    p.log_weight = 0.0

            working_board.remove_from_board(boats = p.placements)

        if verbose:
            print(f"Finished SMC Iteration {i}")

        if i < iterations:
            alpha *= geometric_decay

    # Final reweighing to get from our last set of particles. This reduces to the true posterior, which is uniform across valid placement schemes and has no support for invalid schemes
    valid_set = []
    for p in particles:
        if p.log_weight != -np.inf:
            valid_set.append(p)
    
    num_pruned = num_particles - len(valid_set)
    if verbose:
        print(f"SMC pruned {num_pruned}/{num_particles} board states from the final importance sampling iteration.")

    if not valid_set:
        raise ValueError("SMC produced no valid final board states.")

    grid = [
        [0 for _ in range(board.size)] for _ in range(board.size)
    ]

    for p in valid_set:
        for placement in p.placements:
            for pos in placement.cells():
                grid[pos.x][pos.y] += 1

    valid_len = len(valid_set)
    for x in range(board.size):
        for y in range(board.size):
            grid[x][y] /= valid_len

    return valid_set, grid
        

if __name__ == "__main__":
    rng = np.random.default_rng(seed=0)

    game_board = Game.Board(10)

    misses = [Game.Position(3,4), Game.Position(6,3)]
    hits = [Game.Position(2,2)]

    game_board.add_to_board(misses=misses, hits=hits)

    _, posterior = board_smc(rng, STANDARD_BOATS, game_board, 50, 1000, 5)

    output_path = Path("posterior_heatmap.png")
    save_posterior_heatmap(posterior, output_path)
    print(f"Saved posterior heatmap to {output_path.resolve()}")
