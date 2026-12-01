# pachi-numba: a translation of Pachi (GPL-2.0-only), October 2026; see NOTICE.
"""A Pachi player: a board and the UCT engine, like the C interface of pachi-py.

Points are numbered row by row from the top-left corner (``0`` is A9 on
9x9); ``-1`` is a pass, ``-2`` a resignation. Colors are Pachi's: 1 black,
2 white.
"""

import numpy as np

from . import board as pb
from . import random as fast
from .move import PASS, is_pass, is_resign
from .uct.uct import UctEngine

# C Pachi asserts at least 500 simulations per move (GJ_MINGAMES). Fewer
# give a weaker player, for example a ladder of opponents; it has no C
# reference. The check of a pass still runs 500 simulations.
MIN_PLAYOUTS = 1


class PachiPlayer:
    """Pachi's UCT engine (one thread, no pondering, Chinese rules).

    Parameters
    ----------
    size : int
        Board side.
    komi : float
        Komi for white.
    seed : int, optional
        Seed of the random numbers (C: ``fast_srandom`` of the main thread).
    resign_threshold : float
        Pachi resigns when the win chance of its best move is below this
        (C option ``resign_threshold``; default 0.2, 0 never resigns).
    pass_all_alive : bool
        Pass only when every stone on the board is alive: Pachi captures the
        opponent's dead stones before it passes (C: ``genmove`` with
        ``pass_all_alive``, the GTP command ``kgs-genmove_cleanup``). Then a
        count of the board as it stands, all stones alive, gives the result.
        False (the default) passes once the game is decided and leaves dead
        stones to ``black_margin``.
    pass_when_settled : bool
        Not in C. Pass only when every empty point belongs to one color in
        the count of the board as it stands (eyes do; a region that touches
        both colors does not); otherwise play the second-best move. Pachi
        plays to win, not to win by much: without this it passes a won game
        while stray stones of the opponent still make its area neutral, and
        a count of the board as it stands then gives a smaller margin.
        False (the default) passes as C does.

    Examples
    --------
    >>> player = PachiPlayer(size=9, komi=7.5, seed=1)
    >>> point = player.genmove(color=1, playouts=500)
    """

    def __init__(self, size=9, komi=7.5, seed=None, resign_threshold=0.2,
                 pass_all_alive=False, pass_when_settled=False):
        self.board = pb.board_init(size)
        self.board.komi[0] = komi
        pb.board_set_rules(self.board, "chinese")
        self.engine = UctEngine(self.board, resign_threshold=resign_threshold)
        self.pass_all_alive = bool(pass_all_alive)
        self.pass_when_settled = bool(pass_when_settled)
        if seed is not None:
            self.seed(seed)

    @property
    def size(self):
        return int(pb.real_board_size(self.board))

    def seed(self, seed):
        fast.fast_srandom(self.engine.rng, np.uint64(seed))

    def _coord(self, point):
        if point == -1:
            return PASS
        size = self.size
        return pb.board_size(self.board) * (size - point // size) + point % size + 1

    def _point(self, coord):
        if is_pass(coord):
            return -1
        if is_resign(coord):
            return -2
        size = self.size
        return (size - int(coord) // (size + 2)) * size + int(coord) % (size + 2) - 1

    def play(self, point, color):
        """Play a move not chosen by Pachi; returns False if it is illegal."""
        coord = self._coord(point)
        trial = pb.board_duplicate(self.board)
        if pb.board_play(trial, coord, color) < 0:
            return False
        self.engine.notify_play(self.board, coord, color)
        pb.board_play(self.board, coord, color)
        return True

    def genmove(self, color, playouts):
        """Let Pachi choose and play a move with ``playouts`` simulations."""
        if playouts < MIN_PLAYOUTS:
            raise ValueError(f"Pachi needs at least {MIN_PLAYOUTS} playouts")
        coord = self.engine.genmove(self.board, color, playouts,
                                    pass_all_alive=self.pass_all_alive,
                                    pass_when_settled=self.pass_when_settled)
        if not is_resign(coord):
            pb.board_play(self.board, coord, color)
        return self._point(coord)

    def black_margin(self):
        """Black's area minus white's area minus komi, dead groups removed."""
        dead = np.asarray(self.engine.dead_group_list(self.board), np.int32)
        return -float(pb.board_official_score(self.board, dead, len(dead)))

    def stone(self, point):
        """0 empty, 1 black, 2 white."""
        return int(self.board.b[self._coord(point)])
