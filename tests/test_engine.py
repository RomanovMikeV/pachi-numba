"""The UCT engine: the same moves as the C original over whole games."""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import reference  # noqa: E402
from pachi_numba import board as pb  # noqa: E402
from pachi_numba.player import PachiPlayer  # noqa: E402


@pytest.fixture(scope="module")
def c():
    return reference.load()


def opponent_dead_stones(player, color):
    """Stones of the opponent of ``color`` in the groups Pachi judges dead."""
    dead = player.engine.dead_group_list(player.board)
    return [int(coord) for coord in dead if player.board.b[int(coord)] == 3 - color]


def play_game(c, seed, playouts, opponent_share, max_moves=200, pass_all_alive=False):
    """Pachi against itself, or against random moves for some of the moves.

    Returns the moves; every move and the final margin must equal C's. With
    ``pass_all_alive``, Pachi must never pass while the opponent has dead
    stones on the board.
    """
    handle = c.pachi_new(9, 7.5, 1)
    c.pachi_seed(seed)
    ours = PachiPlayer(9, 7.5, seed=seed, pass_all_alive=pass_all_alive)
    c_genmove = c.pachi_genmove_cleanup if pass_all_alive else c.pachi_genmove
    generator = np.random.default_rng(seed)
    color = 1
    passes = 0
    moves = []
    for step in range(max_moves):
        if generator.random() < opponent_share:
            # An outside move: a random legal point (or pass), told to both.
            candidates = [p for p in range(81) if ours.stone(p) == 0]
            generator.shuffle(candidates)
            point = -1
            for candidate in candidates[:20]:
                if ours.play(candidate, color):
                    point = candidate
                    break
            if point == -1:
                assert ours.play(-1, color)
            assert c.pachi_play(handle, point, color) == 1, (seed, step)
            move = point
        else:
            theirs = c_genmove(handle, color, playouts)
            move = ours.genmove(color, playouts)
            assert move == theirs, (seed, step, moves)
            if pass_all_alive and move == -1:
                assert not opponent_dead_stones(ours, color), (seed, step, moves)
        moves.append(move)
        if move == -2:
            break
        passes = passes + 1 if move == -1 else 0
        if passes == 2:
            break
        color = 3 - color
    for point in range(81):
        assert ours.stone(point) == c.pachi_stone(handle, point)
    assert ours.black_margin() == c.pachi_black_margin(handle), (seed, moves)
    c.pachi_free(handle)
    return moves


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_self_play_games_equal_c(c, seed):
    moves = play_game(c, seed, playouts=500, opponent_share=0.0)
    assert len(moves) > 20


@pytest.mark.parametrize("seed", [4, 5, 6])
def test_games_against_random_moves_equal_c(c, seed):
    """Outside moves exercise tree promotion, symmetry flips and resets."""
    play_game(c, seed, playouts=500, opponent_share=0.4)


def test_more_playouts_equal_c(c):
    play_game(c, 7, playouts=1500, opponent_share=0.2, max_moves=40)


def test_resign_threshold_option():
    """C's option resign_threshold: 1 resigns on the first search, 0 never."""
    eager = PachiPlayer(9, 7.5, seed=3, resign_threshold=1.0)
    assert eager.genmove(1, 1000) == -2  # every win chance is below 1
    never = PachiPlayer(9, 7.5, seed=3, resign_threshold=0.0)
    color = 1
    for _ in range(12):
        assert never.genmove(color, 1000) != -2
        color = 3 - color


@pytest.mark.parametrize("seed", [4, 5])
def test_pass_all_alive_games_equal_c(c, seed):
    """The cleanup mode (C: kgs-genmove_cleanup): the same moves as C, and no
    pass while the opponent's dead stones are on the board."""
    play_game(c, seed, playouts=500, opponent_share=0.4, pass_all_alive=True)


@pytest.mark.parametrize("playouts", [1, 50, 200])
def test_fewer_simulations_than_c_play_whole_games(playouts):
    """Below C's minimum of 500 every move is legal and the game is scored."""
    player = PachiPlayer(9, 7.5, seed=playouts)
    color, passes = 1, 0
    for _ in range(200):
        move = player.genmove(color, playouts)
        if move == -2 or passes + (move == -1) == 2:
            break
        assert move == -1 or player.stone(move) == color  # played on the board
        passes = passes + 1 if move == -1 else 0
        color = 3 - color
    assert np.isfinite(player.black_margin())


def test_no_simulations_is_an_error():
    with pytest.raises(ValueError):
        PachiPlayer(9, 7.5, seed=1).genmove(1, 0)


def unsettled(player):
    return bool(pb.board_has_unsettled_points(player.board))


def test_unsettled_points_of_small_positions():
    player = PachiPlayer(9, 7.5, seed=1)
    assert unsettled(player)  # an empty board belongs to nobody
    player.play(40, 1)
    assert not unsettled(player)  # one stone: every empty point touches black only
    player.play(10, 2)
    assert unsettled(player)  # one region touches both colors
    walls = PachiPlayer(9, 7.5, seed=1)
    for row in range(9):
        walls.play(row * 9 + 3, 1)  # a black wall on column D
        walls.play(row * 9 + 4, 2)  # a white wall on column E
    assert not unsettled(walls)  # black owns A-C, white owns F-J


def play_against_early_passes(seed, playouts, pass_when_settled, own_moves=4):
    """Pachi (white) against a player that plays ``own_moves`` random moves,
    then passes. Returns whether Pachi passed while points were unsettled,
    and white's margin in the count of the final board as it stands."""
    pachi = PachiPlayer(9, 7.5, seed=seed, resign_threshold=0.0, pass_all_alive=True,
                        pass_when_settled=pass_when_settled)
    generator = np.random.default_rng(seed)
    passed_unsettled = False
    last_was_pass = False
    for move_number in range(200):
        if move_number % 2 == 1:
            move = pachi.genmove(2, playouts)
            passed_unsettled = passed_unsettled or (move == -1 and unsettled(pachi))
        elif move_number // 2 < own_moves:
            candidates = [p for p in range(81) if pachi.stone(p) == 0]
            generator.shuffle(candidates)
            move = next(point for point in candidates if pachi.play(point, 1))
        else:
            move = -1
            assert pachi.play(move, 1)
        if move == -1 and last_was_pass:
            break
        last_was_pass = move == -1
    white_margin = float(pb.board_official_score(pachi.board, np.zeros(1, np.int32), 0))
    return passed_unsettled, white_margin


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_pass_when_settled_plays_until_every_point_has_an_owner(seed):
    passed_unsettled, white_margin = play_against_early_passes(seed, 100, True)
    assert not passed_unsettled
    assert white_margin > 60  # black's few stones are captured, the board is white's


def test_without_pass_when_settled_pachi_passes_won_games_early():
    """The default (as C): some of these games end with neutral points."""
    results = [play_against_early_passes(seed, 100, False) for seed in range(6)]
    assert any(passed_unsettled for passed_unsettled, _ in results)
