from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Set
import numpy as np
import BoardSMC
import Game

# Arbitrary policy for the bot.
CoordinatePolicy = Callable[[np.random.Generator, Game.Board, Sequence[int]], tuple[Game.Position, str] | Game.Position]


@dataclass
class ShipState:
    placement: Game.Placement
    hits: Set[Game.Position] = field(default_factory=set)
    sunk: bool = False

    def register_hit(self, pos: Game.Position) -> bool:
        self.hits.add(pos)
        if not self.sunk and len(self.hits) == self.placement.size:
            self.sunk = True
        return self.sunk


def initialize_fleet(
    rng: np.random.Generator, board_size: int, boat_sizes: Sequence[int]
) -> tuple[Game.Board, List[ShipState]]:
    
    board = Game.Board(board_size)
    particle = BoardSMC.sample_prior(rng, list(boat_sizes), board, reset_board=False)
    ships = [ShipState(placement=placement) for placement in particle.placements]

    return board, ships


def parse_coordinate(raw: str, board_size: int) -> Optional[Game.Position]:
    text = raw.strip().upper().replace(" ", "")
    if not text:
        return None

    if "," in text:
        left, right = text.split(",", maxsplit=1)
        if left.isdigit() and right.isdigit():
            x = int(left) - 1
            y = int(right) - 1
            if 0 <= x < board_size and 0 <= y < board_size:
                return Game.Position(x, y)
        return None

    letters = "".join(ch for ch in text if ch.isalpha())
    digits = "".join(ch for ch in text if ch.isdigit())

    if len(letters) != 1 or not digits:
        return None

    x = ord(letters) - ord("A")
    y = int(digits) - 1

    if 0 <= x < board_size and 0 <= y < board_size:
        return Game.Position(x, y)

    return None


def combine_boards(left: Game.Board, right: Game.Board) -> str:
    left_lines = left.render_lines(
        reveal_ships=True,
        title="Your Board",
        show_borders=False,
    )
    right_lines = right.render_lines(
        reveal_ships=False,
        title="Enemy Board",
        show_borders=True,
    )
    width = max(len(line) for line in left_lines)

    combined = [
        f"{left_line:<{width}}    {right_line}"
        for left_line, right_line in zip(left_lines, right_lines)
    ]
    return "\n".join(combined)


def find_ship_at(ships: Sequence[ShipState], pos: Game.Position) -> Optional[ShipState]:
    for ship in ships:
        if ship.placement.contains(pos):
            return ship
    return None


def mark_sunk_ship(tracking_board: Game.Board, ship: ShipState):
    tracking_board.add_to_board(
        boats=[ship.placement],
        border_state=Game.CellState.LOCKED_BORDER,
    )


def ship_is_sunk(ship: ShipState, board: Game.Board) -> bool:
    return all(
        board.get_cell(cell) == Game.CellState.ACTUAL_HIT
        for cell in ship.placement.cells()
    )


def refresh_live_ship_borders(
    target_board: Game.Board, target_ships: Sequence[ShipState]
) -> None:
    live_placements = [
        ship.placement for ship in target_ships if not ship.sunk
    ]
    target_board.rebuild_boat_borders(live_placements)


def remove_one_boat_size(remaining_boats: List[int], ship_size: int):
    for index, size in enumerate(remaining_boats):
        if size == ship_size:
            del remaining_boats[index]
            return


def choose_map(
    rng: np.random.Generator,
    tracking_board: Game.Board,
    posterior,
) -> Game.Position:
    candidates = [
        pos
        for pos in tracking_board.all_positions()
        if tracking_board.get_cell(pos) == Game.CellState.UNKNOWN
    ]
    if not candidates:
        raise ValueError("No valid moves remain for the bot.")

    max_prob = max(posterior[pos.x][pos.y] for pos in candidates)
    best_moves = [
        pos for pos in candidates if posterior[pos.x][pos.y] == max_prob
    ]
    return rng.choice(best_moves)


def choose_thompson(
    rng: np.random.Generator,
    tracking_board: Game.Board,
    particles,
) -> Game.Position:
    candidates = [
        pos
        for pos in tracking_board.all_positions()
        if tracking_board.get_cell(pos) == Game.CellState.UNKNOWN
    ]
    if not candidates:
        raise ValueError("No valid moves remain for the bot.")

    chosen = rng.choice(particles)
    particle_candidates = [
        cell
        for placement in chosen.placements
        for cell in placement.cells()
        if tracking_board.get_cell(cell) == Game.CellState.UNKNOWN
    ]

    if particle_candidates:
        return rng.choice(particle_candidates)

    return rng.choice(candidates)


def build_information_gain(posterior):
    return [
        [
            -p * np.log2(p + 1e-12) - (1 - p) * np.log2(1 - p + 1e-12)
            for p in row
        ]
        for row in posterior
    ]


def choose_information_gain(
    rng: np.random.Generator,
    tracking_board: Game.Board,
    posterior,
) -> Game.Position:
    candidates = [
        pos
        for pos in tracking_board.all_positions()
        if tracking_board.get_cell(pos) == Game.CellState.UNKNOWN
    ]
    if not candidates:
        raise ValueError("No valid moves remain for the bot.")

    information_gain = build_information_gain(posterior)
    max_ig = max(information_gain[pos.x][pos.y] for pos in candidates)
    best_moves = [
        pos for pos in candidates if information_gain[pos.x][pos.y] == max_ig
    ]
    return rng.choice(best_moves)


def choose_posterior_draw(
    rng: np.random.Generator,
    tracking_board: Game.Board,
    posterior,
) -> Game.Position:
    candidates = [
        pos
        for pos in tracking_board.all_positions()
        if tracking_board.get_cell(pos) == Game.CellState.UNKNOWN
    ]
    if not candidates:
        raise ValueError("No valid moves remain for the bot.")

    normalization_constant = sum(
        posterior[pos.x][pos.y] for pos in candidates
    )
    if normalization_constant <= 0:
        return rng.choice(candidates)

    weights = [
        posterior[pos.x][pos.y] / normalization_constant for pos in candidates
    ]
    return rng.choice(candidates, p=weights)


def resolve_attack(
    pos: Game.Position,
    target_board: Game.Board,
    target_ships: Sequence[ShipState],
    tracking_board: Optional[Game.Board] = None,
):
    cell = target_board.get_cell(pos)
    if cell in (Game.CellState.MISS, Game.CellState.ACTUAL_HIT):
        return False, False, None

    if cell == Game.CellState.BOAT:
        target_board.add_to_board(hits=[pos])
        if tracking_board is not None:
            tracking_board.add_to_board(hits=[pos])

        ship = find_ship_at(target_ships, pos)
        sunk = False
        if ship is not None:
            ship.register_hit(pos)
            sunk = ship_is_sunk(ship, target_board)
            ship.sunk = sunk

        if sunk:
            if tracking_board is not None and ship is not None:
                mark_sunk_ship(tracking_board, ship)
            refresh_live_ship_borders(target_board, target_ships)
        return True, sunk, ship

    target_board.add_to_board(misses=[pos])
    if tracking_board is not None:
        tracking_board.add_to_board(misses=[pos])
    return False, False, None

# Choose the MAP cell to fire at. This exploits very well.
def map_policy(
    rng: np.random.Generator,
    tracking_board: Game.Board,
    remaining_boats: Sequence[int],
) -> tuple[Game.Position, str]:
    candidates = [
        pos
        for pos in tracking_board.all_positions()
        if tracking_board.get_cell(pos) == Game.CellState.UNKNOWN
    ]
    if not candidates:
        raise ValueError("No valid moves remain for the bot.")

    try:
        _, posterior = BoardSMC.board_smc(
            rng,
            list(remaining_boats),
            tracking_board,
            iterations=10,
            num_particles=2000,
            mutation_iterations=3,
            geometric_decay=0.75,
            verbose=False,
        )
    except ValueError as e:
        print(f"SMC Sampler Failed! Defaulting to random choice: {e}")
        return rng.choice(candidates), "FALLBACK"

    return choose_map(rng, tracking_board, posterior), "MAP"

# Draw a realization from our posterior and then we target a ship under that hypothesis. This takes into account the joint distribution of the ships, but doesn't exploit as well
def thompson_policy(
    rng: np.random.Generator,
    tracking_board: Game.Board,
    remaining_boats: Sequence[int],
) -> tuple[Game.Position, str]:
    candidates = [
        pos
        for pos in tracking_board.all_positions()
        if tracking_board.get_cell(pos) == Game.CellState.UNKNOWN
    ]
    if not candidates:
        raise ValueError("No valid moves remain for the bot.")

    try:
        particles, _ = BoardSMC.board_smc(
            rng,
            list(remaining_boats),
            tracking_board,
            iterations=10,
            num_particles=2000,
            mutation_iterations=3,
            geometric_decay=0.75,
            verbose=False,
        )
    except ValueError as e:
        print(f"SMC Sampler Failed! Defaulting to random choice: {e}")
        return rng.choice(candidates), "FALLBACK"

    return choose_thompson(rng, tracking_board, particles), "THOMPSON"

# Information gain objective with a conditional MAP search to ensure ships are exploited
def information_gain_policy(
    rng: np.random.Generator,
    tracking_board: Game.Board,
    remaining_boats: Sequence[int],
) -> tuple[Game.Position, str]:
    candidates = [
        pos
        for pos in tracking_board.all_positions()
        if tracking_board.get_cell(pos) == Game.CellState.UNKNOWN
    ]
    if not candidates:
        raise ValueError("No valid moves remain for the bot.")

    try:
        _, posterior = BoardSMC.board_smc(
            rng,
            list(remaining_boats),
            tracking_board,
            iterations=10,
            num_particles=2000,
            mutation_iterations=3,
            geometric_decay=0.75,
            verbose=False,
        )
    except ValueError as e:
        print(f"SMC Sampler Failed! Defaulting to random choice: {e}")
        return rng.choice(candidates), "FALLBACK"

    # Ensure exploitation in extreme cases
    max_prob = max(posterior[pos.x][pos.y] for pos in candidates)
    if max_prob > 0.9:
        return choose_map(rng, tracking_board, posterior), "MAP"

    # Otherwise just attempt to gain information
    return choose_information_gain(rng, tracking_board, posterior), "INFORMATION"

# Pure information gain lacks a MAP policy. This should only be called by LLMs
def pure_information_gain_policy(
    rng: np.random.Generator,
    tracking_board: Game.Board,
    remaining_boats: Sequence[int],
) -> tuple[Game.Position, str]:
    candidates = [
        pos
        for pos in tracking_board.all_positions()
        if tracking_board.get_cell(pos) == Game.CellState.UNKNOWN
    ]
    if not candidates:
        raise ValueError("No valid moves remain for the bot.")

    try:
        _, posterior = BoardSMC.board_smc(
            rng,
            list(remaining_boats),
            tracking_board,
            iterations=10,
            num_particles=2000,
            mutation_iterations=3,
            geometric_decay=0.75,
            verbose=False,
        )
    except ValueError as e:
        print(f"SMC Sampler Failed! Defaulting to random choice: {e}")
        return rng.choice(candidates), "FALLBACK"

    return choose_information_gain(rng, tracking_board, posterior), "INFORMATION"

# Draw a random candidate weighted by their marginal posterior probability of hitting
def posterior_draw_policy(
    rng: np.random.Generator,
    tracking_board: Game.Board,
    remaining_boats: Sequence[int],
) -> tuple[Game.Position, str]:
    candidates = [
        pos
        for pos in tracking_board.all_positions()
        if tracking_board.get_cell(pos) == Game.CellState.UNKNOWN
    ]
    if not candidates:
        raise ValueError("No valid moves remain for the bot.")

    try:
        _, posterior = BoardSMC.board_smc(
            rng,
            list(remaining_boats),
            tracking_board,
            iterations=10,
            num_particles=2000,
            mutation_iterations=3,
            geometric_decay=0.75,
            verbose=False,
        )
    except ValueError as e:
        print(f"SMC Sampler Failed! Defaulting to random choice: {e}")
        return rng.choice(candidates), "FALLBACK"

    return choose_posterior_draw(rng, tracking_board, posterior), "DRAW"

def prompt_for_target(enemy_tracking_board: Game.Board) -> Game.Position:
    while True:
        raw = input("Choose a target (e.g. A5 or 3,4): ")
        pos = parse_coordinate(raw, enemy_tracking_board.size)
        if pos is None:
            print("That coordinate was not recognized. Try something like A5.")
            continue

        if enemy_tracking_board.get_cell(pos) != Game.CellState.UNKNOWN:
            print("You have already fired there. Pick a new target.")
            continue

        return pos


def interactive_battleship(
    board_size: int = 10,
    boat_sizes: Sequence[int] = BoardSMC.STANDARD_BOATS,
    bot_policy: CoordinatePolicy = map_policy,
):
    rng = np.random.default_rng()

    player_board, player_ships = initialize_fleet(rng, board_size, boat_sizes)
    bot_board, bot_ships = initialize_fleet(rng, board_size, boat_sizes)

    player_tracking = Game.Board(board_size)
    bot_tracking = Game.Board(board_size)

    player_remaining_boats = list(boat_sizes)
    bot_remaining_boats = list(boat_sizes)

    turn_number = 1

    while True:
        print(f"\nTurn {turn_number}")
        print(combine_boards(player_board, player_tracking))

        player_target = prompt_for_target(player_tracking)
        hit, sunk, sunk_ship = resolve_attack(
            player_target, bot_board, bot_ships, tracking_board=player_tracking
        )

        if hit:
            print(f"You hit an enemy ship at {player_target}.")
            if sunk and sunk_ship is not None:
                remove_one_boat_size(player_remaining_boats, sunk_ship.placement.size)
                print(f"You sank the enemy ship of length {sunk_ship.placement.size}.")
        else:
            print(f"You missed at {player_target}.")

        if all(ship.sunk for ship in bot_ships):
            print("\nFinal boards:")
            print(combine_boards(player_board, player_tracking))
            print("\nYou win.")
            return

        bot_choice = bot_policy(rng, bot_tracking, bot_remaining_boats)
        bot_target = bot_choice[0] if isinstance(bot_choice, tuple) else bot_choice
        bot_hit, bot_sunk, bot_sunk_ship = resolve_attack(
            bot_target, player_board, player_ships, tracking_board=bot_tracking
        )

        if bot_hit:
            print(f"Bayes fires at {bot_target} and hits.")
            if bot_sunk and bot_sunk_ship is not None:
                remove_one_boat_size(bot_remaining_boats, bot_sunk_ship.placement.size)
                print(f"Bayes sank one of your ships of length {bot_sunk_ship.placement.size}.")
        else:
            print(f"Bayes fires at {bot_target} and misses.")

        if all(ship.sunk for ship in player_ships):
            print("\nFinal boards:")
            print(combine_boards(player_board, player_tracking))
            print("\nBayes wins.")
            return

        turn_number += 1


if __name__ == "__main__":
    interactive_battleship(bot_policy=map_policy)
