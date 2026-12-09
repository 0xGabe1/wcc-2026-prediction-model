import chess
import numpy as np
import polars as pl
import pytest

from features import clock_model as cm
from features import live_models as lm
from features import maia_baseline as mb
from features import position_model as pm
from features import tension
from pipeline.live_engine import LiveGame, Ply, extra_game_probs, parse_round


def _params(spec: pm.Spec, seed: int = 0) -> dict:
    coef = np.random.default_rng(seed).normal(0, 0.2, len(spec.eta) + len(spec.log_c))
    return {"name": spec.name, "eta": list(spec.eta), "log_c": list(spec.log_c), "coef": list(coef)}


# A mid-game position not in time trouble (so the live cap on time trouble does not bind).
POS = {"cp": 37, "ply": 31, "white_elo": 2782.0, "black_elo": 2710.0, "cw": 3600.0, "cb": 4100.0}
MAIA = {"p_white": 0.31, "p_draw": 0.52, "p_black": 0.17, "entropy": 1.4}
FEN = "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R2QKB1R w KQ - 0 9"


def _batch_cols() -> pm.Cols:
    """The columns training builds for the same position (batch path: cm.cols_of + material + Maia)."""
    board = chess.Board(FEN)
    npm, pawns, queens, ocb = tension.material(board)
    df = pl.DataFrame(
        {
            "cp": [POS["cp"]],
            "ply": [POS["ply"]],
            "white_standard": [POS["white_elo"]],
            "black_standard": [POS["black_elo"]],
            "clock_white": [POS["cw"]],
            "clock_black": [POS["cb"]],
            "control40": [True],
            "increment": [cm.wcc_increment(POS["ply"])],
            **{k: [v] for k, v in MAIA.items()},
            "npm": [npm],
            "pawns": [pawns],
            "queens": [queens],
            "ocb": [ocb],
        }
    )
    return lm.columns(df)


def _live_base() -> pm.Cols:
    return cm.live_columns(
        POS["cp"], POS["ply"], POS["white_elo"], POS["black_elo"], POS["cw"], POS["cb"]
    )


@pytest.mark.parametrize("name", ["material", "maia"])
def test_live_matches_training_columns(name: str) -> None:
    spec = lm.SPECS[name]
    params = _params(spec)
    batch = pm.predict(spec, np.array(params["coef"]), _batch_cols())[0]
    if name == "material":
        live = lm.material_probs(params, _live_base(), chess.Board(FEN))
    else:
        live = lm.maia_probs(params, _live_base(), MAIA, POS["ply"])
    assert live == pytest.approx(tuple(batch), abs=1e-12)
    assert sum(live) == pytest.approx(1.0)


def test_material_features_change_the_material_model_only() -> None:
    params = _params(lm.SPECS["material"])
    endgame = chess.Board("8/5k2/8/3r4/8/2R5/5K2/8 w - - 0 60")
    a = lm.material_probs(params, _live_base(), chess.Board(FEN))
    b = lm.material_probs(params, _live_base(), endgame)
    assert a != pytest.approx(b)
    assert lm.board_material(endgame)["npm"][0] == pytest.approx(1.0)  # two rooks = 10 pawns, / 10


def test_maia_columns_match_the_report_features() -> None:
    cols = lm.maia_cols(MAIA, 31)
    ref = mb.maia_columns(*(np.array([MAIA[k]]) for k in lm.MAIA_KEYS), np.array([31]))
    for k in ref:
        assert cols[k] == pytest.approx(ref[k])


PGN = """[White "Sindarov, Javokhir"]
[Black "Gukesh D"]
[WhiteElo "2782"]
[BlackElo "2710"]
[Result "*"]

1. d4 { [%clk 1:59:53] } 1... d5 { [%clk 1:59:34] } *
"""


def test_extra_models_apply_from_move_11_and_give_the_result_at_the_end() -> None:
    mat, mai = _params(lm.SPECS["material"]), _params(lm.SPECS["maia"])
    plies = [Ply(i, "x", chess.STARTING_FEN, 6000.0 - i, "e2e4") for i in range(1, 31)]
    game = LiveGame("Sindarov, Javokhir", "Gukesh D", 2782.0, 2710.0, "*", plies)
    assert extra_game_probs(mat, mai, game, 19, 20, MAIA) == (None, None)  # before move 11
    m, x = extra_game_probs(mat, mai, game, 25, 20, MAIA)
    assert m is not None and x is not None and sum(m) == pytest.approx(1.0)
    assert (
        extra_game_probs(mat, mai, game, 25, 20, None)[1] is None
    )  # Maia missing: other model goes on
    over = LiveGame(game.white, game.black, 2782.0, 2710.0, "0-1", plies)
    assert extra_game_probs(mat, mai, over, 30, -500, MAIA) == ((0, 0, 1), (0, 0, 1))


def test_parse_round_keeps_uci_moves() -> None:
    g = parse_round(PGN)
    assert [p.uci for p in g.plies] == ["d2d4", "d7d5"]
