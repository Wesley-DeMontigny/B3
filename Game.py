from dataclasses import dataclass
from enum import Enum
from typing import List
import numpy as np

@dataclass
class Position:
    x: int
    y: int
    
    def __hash__(self) -> int:
        return hash((self.y, self.x))

    def __eq__(self, other) -> bool:
        if not isinstance(other, Position):
            return False
        return self.x == other.x and self.y == other.y

    def __str__(self) -> str:
        return f"{chr(ord('A') + self.x)}{self.y + 1}"

class CellState(Enum):
    UNKNOWN = 0
    MISS = 1
    HYPOTHETICAL_HIT = 2 # A hit that has yet to be fulfilled by a boat
    ACTUAL_HIT = 3 # A hit fulfilled by a boat position underneath
    BOAT = 4
    BORDER = 5
    LOCKED_BORDER = 6 # We need a different border because within the mutation kernel it is possible to wipe out borders. We need a difference between actual and hypothetical borders.

@dataclass
class Placement:
    anchor: Position
    is_vertical: bool
    size: int

    def cells(self) -> List[Position]:
        return [
            Position(
                self.anchor.x + (0 if self.is_vertical else i),
                self.anchor.y + (i if self.is_vertical else 0),
            )
            for i in range(self.size)
        ]

    def border(self, exclude_boat = True) -> List[Position]:
        ship_cells = set(self.cells())
        border_cells = set()

        for cell in ship_cells:
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    neighbor = Position(cell.x + dx, cell.y + dy)

                    if exclude_boat and neighbor not in ship_cells:
                        border_cells.add(neighbor)
                    elif not exclude_boat:
                        border_cells.add(neighbor)

        return list(border_cells)

    def contains(self, pos: Position) -> bool:
        return pos in self.cells()


class Board:
    def __init__(self, size: int, use_boat_borders: bool = True):
        self.size = size
        self.use_boat_borders = use_boat_borders # I want this True by default because borders induce some interesting constraints on the geometry
        self.grid = [
            [CellState.UNKNOWN for _ in range(size)]
            for _ in range(size)
        ]
        self.unsatisfied_hits = 0

    def copy(self) -> "Board":
        copied = Board(self.size, use_boat_borders=self.use_boat_borders)
        copied.grid = [column.copy() for column in self.grid]
        copied.unsatisfied_hits = self.unsatisfied_hits
        return copied

    def add_to_board(self, boats: List[Placement] = [], hits: List[Position] = [], misses: List[Position] = [], boat_borders = True, border_state: CellState = CellState.BORDER) -> None:
        for b in boats:
            if boat_borders and self.use_boat_borders:
                border_cells = b.border()
                for c in border_cells:
                    if self.get_cell(c) == CellState.UNKNOWN: # Avoid updating a MISS or a HIT
                        self.set_cell(c, border_state)
            boat_cells = b.cells()
            for c in boat_cells:
                cell_state = self.get_cell(c)
                if cell_state == CellState.UNKNOWN:
                    self.set_cell(c, CellState.BOAT)
                elif cell_state == CellState.HYPOTHETICAL_HIT:
                    self.set_cell(c, CellState.ACTUAL_HIT)
                    self.unsatisfied_hits -= 1
        
        for h in hits:
            cell_state = self.get_cell(h)
            if cell_state == CellState.BOAT:
                self.set_cell(h, CellState.ACTUAL_HIT)
            else:
                self.set_cell(h, CellState.HYPOTHETICAL_HIT)
                self.unsatisfied_hits += 1

        for m in misses:
            self.set_cell(m, CellState.MISS)

    def remove_boat_borders(self, boats: List[Placement] = []) -> None:
        if not self.use_boat_borders:
            return
        for b in boats:
            border_cells = b.border(exclude_boat=True)
            for c in border_cells:
                if self.get_cell(c) == CellState.BORDER: # Avoid updating a MISS or HIT
                    self.set_cell(c, CellState.UNKNOWN)

    def rebuild_boat_borders(self, boats: List[Placement]) -> None:
        if not self.use_boat_borders:
            return
        for pos in self.all_positions():
            if self.get_cell(pos) == CellState.BORDER:
                self.set_cell(pos, CellState.UNKNOWN)

        for boat in boats:
            for border_cell in boat.border(exclude_boat=True):
                if self.get_cell(border_cell) == CellState.UNKNOWN:
                    self.set_cell(border_cell, CellState.BORDER)

    def remove_from_board(self, boats: List[Placement] = [], hits: List[Position] = [], misses: List[Position] = [], boat_borders = True) -> None:
        for b in boats:
            if boat_borders and self.use_boat_borders:
                border_cells = b.border()
                for c in border_cells:
                    if self.get_cell(c) == CellState.BORDER: # Avoid updating a MISS or a HIT
                        self.set_cell(c, CellState.UNKNOWN)
            boat_cells = b.cells()
            for c in boat_cells:
                cell_state = self.get_cell(c)
                if cell_state == CellState.BOAT:
                    self.set_cell(c, CellState.UNKNOWN)
                elif cell_state == CellState.ACTUAL_HIT:
                    self.set_cell(c, CellState.HYPOTHETICAL_HIT)
                    self.unsatisfied_hits += 1
        
        for h in hits:
            cell_state = self.get_cell(h)
            if cell_state == CellState.HYPOTHETICAL_HIT:
                self.set_cell(h, CellState.UNKNOWN)
                self.unsatisfied_hits -= 1
            elif cell_state == CellState.ACTUAL_HIT:
                self.set_cell(h, CellState.BOAT)

        for m in misses:
            self.set_cell(m, CellState.UNKNOWN)

    def add_boat_randomly(
        self, rng: np.random.Generator, length: int
    ) -> Placement:
        valid_placements = self.get_valid_placements(length)

        if not valid_placements:
            raise ValueError(f"No valid placements remain for boat length {length}.")

        random_placement = rng.choice(valid_placements)

        self.add_to_board(boats = [random_placement])

        return random_placement

    def set_cell(self, pos: Position, state: CellState) -> None: # For setting, just silently fail if it is outside the grid
        if pos.x < 0 or pos.x >= self.size:
            return
        if pos.y < 0 or pos.y >= self.size:
            return
        self.grid[pos.x][pos.y] = state

    def get_cell(self, pos: Position) -> CellState:
        if pos.x < 0 or pos.x >= self.size:
            return None
        if pos.y < 0 or pos.y >= self.size:
            return None
        
        return self.grid[pos.x][pos.y]

    def all_positions(self): # Efficiently iterate over positions
        for x in range(self.size):
            for y in range(self.size):
                yield Position(x, y)


    def cell_symbol(
        self,
        pos: Position,
        reveal_ships: bool = True,
        show_borders: bool = False,
    ) -> str:
        state = self.get_cell(pos)

        if state == CellState.UNKNOWN:
            return "."
        if state == CellState.MISS:
            return "o"
        if state in (CellState.ACTUAL_HIT, CellState.HYPOTHETICAL_HIT):
            return "x"
        if state == CellState.BOAT:
            return "S" if reveal_ships else "."
        if state in (CellState.BORDER, CellState.LOCKED_BORDER):
            return "#" if show_borders else "."
        return "."

    def render_lines(
        self,
        reveal_ships: bool = True,
        title: str = "",
        show_borders: bool = False,
    ) -> List[str]:
        lines = []
        if title:
            lines.append(title)

        header = "   " + " ".join(chr(ord("A") + x) for x in range(self.size))
        lines.append(header)

        for y in range(self.size):
            row_label = f"{y + 1:>2}"
            row_cells = [
                self.cell_symbol(
                    Position(x, y),
                    reveal_ships=reveal_ships,
                    show_borders=show_borders,
                )
                for x in range(self.size)
            ]
            lines.append(f"{row_label} " + " ".join(row_cells))

        return lines

    def print_board(
        self,
        reveal_ships: bool = True,
        title: str = "",
        show_borders: bool = False,
    ) -> None:
        for line in self.render_lines(
            reveal_ships=reveal_ships,
            title=title,
            show_borders=show_borders,
        ):
            print(line)
        print()

    # Find valid contiguous set of blocks that do not correspond to MISS or BOAT.
    def get_valid_placements(self, length: int) -> List[Placement]:
        placements = []
        restrictions = [CellState.MISS, CellState.BOAT, CellState.ACTUAL_HIT]
        if self.use_boat_borders:
            restrictions.extend([CellState.BORDER, CellState.LOCKED_BORDER])

        for x in range(self.size):
            for y in range(self.size):
                if self.grid[x][y] == CellState.MISS or self.grid[x][y] == CellState.BOAT:
                    continue
                vert_valid = True
                hori_valid = True
                for offset in range(length):
                    if y + offset >= self.size or self.grid[x][y+offset] in restrictions:
                        vert_valid = False
                    if x + offset >= self.size or self.grid[x+offset][y] in restrictions:
                        hori_valid = False
                    
                if vert_valid:
                    new_placement = Placement(Position(x, y), True, length)
                    placements.append(new_placement)
                if hori_valid:
                    new_placement = Placement(Position(x, y), False, length)
                    placements.append(new_placement)

        return placements


# For testing
if __name__ == "__main__":
    rng = np.random.default_rng(seed=0)
    
    game_board = Board(10)

    misses = [Position(3,4), Position(6,3)]

    game_board.add_to_board(misses=misses)

    boat_sizes = [5, 4, 3, 3, 2]
    rng.shuffle(boat_sizes)

    boats = []
    
    for b in boat_sizes:
        p = game_board.add_boat_randomly(rng, b)
        
        boats.append(p)

    game_board.remove_boat_borders(boats=boats)
    game_board.print_board()
