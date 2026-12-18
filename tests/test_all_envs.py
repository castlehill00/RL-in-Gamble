"""Comprehensive rule-integrity, zero-sum, info-hiding, and clone unit tests for all 7 games.

Runnable both standalone (`python -m tests.test_all_envs`) and via `pytest`.
"""

from __future__ import annotations

import itertools
import sys
import traceback
import numpy as np

from src.envs import (
    ALL_GAMES,
    BankerNiuNiuEnv,
    BlackjackEnv,
    HULHEEnv,
    InBetweenEnv,
    LiarsDiceEnv,
    ShowHandEnv,
    ZhaJinHuaEnv,
    make_env,
)
from src.envs.cards import (
    compare_zjh_hands,
    evaluate_holdem,
    evaluate_niuniu_5,
    evaluate_showhand_5,
    evaluate_showhand_partial,
    evaluate_zjh_hand,
)
from src.envs.liars_dice import CHALLENGE_ACTION, encode_bid
from src.agents import RandomAgent, make_heuristic_agent


def _approx(a: float, b: float, tol: float = 1e-5) -> bool:
    return abs(float(a) - float(b)) <= tol


# ---------------------------------------------------------------------------
# 1. Card Evaluator Exactness Tests
# ---------------------------------------------------------------------------
def _brute_eval_5_holdem(cards5):
    ranks = sorted((c >> 2 for c in cards5), reverse=True)
    suits = [c & 3 for c in cards5]
    is_flush = len(set(suits)) == 1
    unique = sorted(set(ranks), reverse=True)
    is_straight = False
    st_hi = 0
    if len(unique) == 5:
        if unique[0] - unique[4] == 4:
            is_straight = True
            st_hi = unique[0] + 1
        elif unique == [12, 3, 2, 1, 0]:  # A-2-3-4-5 wheel
            is_straight = True
            st_hi = 4
    counts = {}
    for r in ranks:
        counts[r] = counts.get(r, 0) + 1
    groups = sorted(counts.items(), key=lambda x: (x[1], x[0]), reverse=True)
    if is_flush and is_straight:
        return (8, st_hi)
    if groups[0][1] == 4:
        return (7, groups[0][0], groups[1][0])
    if groups[0][1] == 3 and groups[1][1] == 2:
        return (6, groups[0][0], groups[1][0])
    if is_flush:
        return (5, *ranks)
    if is_straight:
        return (4, st_hi)
    if groups[0][1] == 3:
        return (3, groups[0][0], groups[1][0], groups[2][0])
    if groups[0][1] == 2 and groups[1][1] == 2:
        return (2, groups[0][0], groups[1][0], groups[2][0])
    if groups[0][1] == 2:
        return (1, groups[0][0], groups[1][0], groups[2][0], groups[3][0])
    return (0, *ranks)


def _brute_eval_7_holdem(cards7):
    return max(_brute_eval_5_holdem(c5) for c5 in itertools.combinations(cards7, 5))


def test_holdem_7card_evaluator_matches_bruteforce():
    rng = np.random.default_rng(42)
    deck = np.arange(52)
    for _ in range(1000):
        rng.shuffle(deck)
        h1 = deck[:7].tolist()
        h2 = deck[7:14].tolist()
        fast_cmp = int(np.sign(evaluate_holdem(h1) - evaluate_holdem(h2)))
        b1 = _brute_eval_7_holdem(h1)
        b2 = _brute_eval_7_holdem(h2)
        brute_cmp = 1 if b1 > b2 else (-1 if b1 < b2 else 0)
        assert fast_cmp == brute_cmp, f"Mismatch on {h1} vs {h2}: fast={fast_cmp}, brute={brute_cmp}"


def test_showhand_28card_flush_beats_fullhouse_and_suit_tiebreak():
    flush_spades = [0 * 4 + 3, 1 * 4 + 3, 2 * 4 + 3, 4 * 4 + 3, 6 * 4 + 3]  # 8,9,T,Q,A♠
    full_house_aces = [6 * 4 + 0, 6 * 4 + 1, 6 * 4 + 2, 5 * 4 + 0, 5 * 4 + 1]  # AAAKK
    assert evaluate_showhand_5(flush_spades) > evaluate_showhand_5(full_house_aces)

    low_st = [6 * 4 + 0, 0 * 4 + 1, 1 * 4 + 2, 2 * 4 + 3, 3 * 4 + 0]  # A-8-9-T-J
    q_st = [0 * 4 + 0, 1 * 4 + 1, 2 * 4 + 2, 3 * 4 + 3, 4 * 4 + 0]    # 8-9-T-J-Q
    assert evaluate_showhand_5(low_st)[0] == 4
    assert evaluate_showhand_5(q_st) > evaluate_showhand_5(low_st)
    assert evaluate_showhand_partial([6 * 4 + 3]) > evaluate_showhand_partial([6 * 4 + 2])


def test_zjh_235_special_beats_trips_only():
    trips_aces = [12 * 4 + 0, 12 * 4 + 1, 12 * 4 + 2]
    unsuited_235 = [0 * 4 + 0, 1 * 4 + 1, 3 * 4 + 2]
    suited_235 = [0 * 4 + 0, 1 * 4 + 0, 3 * 4 + 0]
    pair_twos = [0 * 4 + 0, 0 * 4 + 1, 2 * 4 + 2]
    assert compare_zjh_hands(unsuited_235, trips_aces, enable_235=True) == 1
    assert compare_zjh_hands(trips_aces, unsuited_235, enable_235=True) == -1
    assert compare_zjh_hands(unsuited_235, pair_twos, enable_235=True) == -1
    assert compare_zjh_hands(suited_235, trips_aces, enable_235=True) == -1
    assert evaluate_zjh_hand(suited_235)[0] == 3


def test_niuniu_multipliers_and_tiebreak():
    wuhua = [9 * 4 + 0, 10 * 4 + 0, 11 * 4 + 0, 9 * 4 + 1, 10 * 4 + 1]
    assert evaluate_niuniu_5(wuhua)[0] == 11 and evaluate_niuniu_5(wuhua)[3] == 5

    niuniu = [8 * 4 + 0, 8 * 4 + 1, 8 * 4 + 2, 2 * 4 + 0, 4 * 4 + 0]
    assert evaluate_niuniu_5(niuniu)[0] == 10 and evaluate_niuniu_5(niuniu)[3] == 3

    niu8 = [8 * 4 + 0, 8 * 4 + 1, 8 * 4 + 2, 1 * 4 + 0, 3 * 4 + 0]
    assert evaluate_niuniu_5(niu8)[0] == 8 and evaluate_niuniu_5(niu8)[3] == 2


# ---------------------------------------------------------------------------
# 2. Per-Game Authentic Rule Tests
# ---------------------------------------------------------------------------
def test_blackjack_authentic_rules():
    env = BlackjackEnv(seed=10)
    env.reset(seed=10)
    assert env.shoe_size == 312 and env.cut_card == 234

    # Natural 3:2 payout
    env.shoe = np.array([0, 8, 9, 7] + [4] * 308, dtype=np.int16)
    env.shoe_pos = 0
    env.seen_counts[:] = 0.0
    _, rew, done, info = env.step(2)  # Bet 4x
    assert not done and _approx(rew[0], 6.0) and info["outcome"] == "player_natural_bj"

    # Dealer hole un-leaked + Late Surrender (-0.5x)
    env.reset(seed=11)
    env.shoe = np.array([8, 0, 6, 5, 9, 9] + [4] * 306, dtype=np.int16)
    env.shoe_pos = 0
    env.seen_counts[:] = 0.0
    st, _, _, _ = env.step(1)  # Bet 2x
    assert env.seen_counts[5] == 0.0  # hole card NOT revealed yet
    assert st["action_mask"][9]
    _, rew_s, _, _ = env.step(9)
    assert _approx(rew_s[0], -1.0)

    # Dealer S17 stands on Soft 17 (A+6)
    env.reset(seed=12)
    env.shoe = np.array([9, 0, 7, 5, 2] + [4] * 307, dtype=np.int16)
    env.shoe_pos = 0
    env.seen_counts[:] = 0.0
    env.step(0)
    _, rew_stand, _, info_st = env.step(6)
    assert info_st["dealer_total"] == 17 and _approx(rew_stand[0], 1.0)

    # Split Aces auto-stand and pay 1:1 (NOT 3:2)
    env.reset(seed=13)
    env.shoe = np.array([0, 5, 0, 9, 9, 9, 3] + [4] * 305, dtype=np.int16)
    env.shoe_pos = 0
    env.seen_counts[:] = 0.0
    st, _, _, _ = env.step(0)
    assert st["action_mask"][8]
    _, rew_sp, _, _ = env.step(8)
    assert _approx(rew_sp[0], 2.0)


def test_hulhe_4raise_cap_and_blinds_option():
    env = HULHEEnv(seed=21)
    st = env.reset(seed=21)
    sb = env.button
    bb = 1 - sb
    assert env.current_player == sb
    # SB limps -> BB MUST get preflop option (still street 0!)
    st1, _, done, _ = env.step(1)
    assert not done and env.street == 0 and env.current_player == bb
    assert not st1["action_mask"][0]  # BB cannot fold when check is free
    # Cap test: 4 consecutive Bet/Raises on preflop -> 5th raise MUST be masked out!
    for r in range(4):
        st_r, _, done, _ = env.step(2)
        assert not done
    assert not st_r["action_mask"][2], "Raise cap=4 must disallow 5th raise!"
    # Call advances to Flop where BB acts first!
    st_flop, _, done, _ = env.step(1)
    assert not done and env.street == 1 and env.current_player == bb


def test_showhand_speaking_order_and_allin():
    env = ShowHandEnv(seed=31)
    env.reset(seed=31)
    # Upcard leader must speak first on street 0
    k0 = evaluate_showhand_partial(env._visible_upcards(0))
    k1 = evaluate_showhand_partial(env._visible_upcards(1))
    expected_speaker = 0 if k0 > k1 else 1
    assert env.current_player == expected_speaker
    # Check-check through streets 0 -> 1 -> 2; verify All-In unlocks on Street 2+
    for s in range(2):
        env.step(1)  # Check
        st, _, done, _ = env.step(1)  # Check -> advances street
        assert not done and env.street == s + 1
    assert st["action_mask"][6], "Show Hand (All-in) must be legal on Street 2+"
    st_ai, _, done, _ = env.step(6)  # Show Hand All-in
    assert not done and st_ai["action_mask"][0] and st_ai["action_mask"][2]
    assert not st_ai["action_mask"][3]  # Cannot re-raise facing all-in
    _, rew, done, info = env.step(2)  # Opponent calls All-in -> showdown
    assert done and info["all_in"] and _approx(np.sum(rew), 0.0)
    assert _approx(abs(rew[0]), 50.0)


def test_in_between_authentic_post_penalties_and_zerosum():
    env = InBetweenEnv(seed=7)
    env.reset(seed=7)
    env.posts = (4, 10)
    env.pot = 8.0
    env.deck[env.deck_pos] = 2 * 4 + 0  # rank 4 -> hit post -2x
    p = env.current_player
    _, rew, _, info = env.step(2)  # Half pot = 4.0 -> -8.0 cash
    assert info["outcome"] == "hit_post_2x"
    assert _approx(info["raw_hand_pnl"], -8.0)
    assert _approx(np.sum(rew), 0.0) and _approx(rew[p], -4.0)

    env.posts = (7, 7)
    env.pot = 16.0
    env.deck[env.deck_pos] = 5 * 4 + 1  # rank 7 -> pair hit post -3x
    _, rew2, _, info2 = env.step(4)  # Quarter = 4.0 -> -12.0 cash
    assert info2["outcome"] == "pair_hit_post_3x"
    assert _approx(info2["raw_hand_pnl"], -12.0)
    assert _approx(np.sum(rew2), 0.0)


def test_zha_jin_hua_blind_masking_and_compare_rules():
    env = ZhaJinHuaEnv(seed=5)
    st = env.reset(seed=5)
    p0 = env.current_player
    assert np.all(st["obs"][2:20] == 0.0)  # Strict blind card masking!
    assert st["action_mask"][0] and st["action_mask"][1] and not st["action_mask"][4] and not st["action_mask"][7]

    st_seen, rew_look, done, _ = env.step(0)  # Look
    assert not done and np.all(rew_look == 0.0) and env.current_player == p0
    assert st_seen["obs"][0] == 1.0 and np.any(st_seen["obs"][2:8] > 0.0)
    c_before = env.contrib[p0]
    env.step(4)  # Seen_Call = 2.0
    assert _approx(env.contrib[p0] - c_before, 2.0)

    p1 = env.current_player
    c1_before = env.contrib[p1]
    env.step(1)  # Blind_Call = 1.0 (exact half!)
    assert _approx(env.contrib[p1] - c1_before, 1.0)

    # Round 2 Compare tie -> initiator loses!
    st_r2 = env.get_state(env.current_player)
    assert st_r2["action_mask"][7]
    env.hands[0] = [12 * 4 + 0, 11 * 4 + 1, 9 * 4 + 2]
    env.hands[1] = [12 * 4 + 3, 11 * 4 + 2, 9 * 4 + 1]
    initiator = env.current_player
    _, rew_cmp, done_cmp, _ = env.step(7)
    assert done_cmp and rew_cmp[initiator] < 0.0 and _approx(np.sum(rew_cmp), 0.0)


def test_liars_dice_zhai_transition_and_wild_rules():
    env = LiarsDiceEnv(seed=9)
    env.reset(seed=9)
    env.dice = np.array([[1, 1, 3, 4, 5], [2, 3, 5, 6, 6]], dtype=np.int8)
    env.dice_counts[:] = 0
    for p in (0, 1):
        for d in env.dice[p]:
            env.dice_counts[p, d - 1] += 1

    st1, _, _, _ = env.step(encode_bid(3, 3, is_zhai=False))
    assert st1["action_mask"][encode_bid(3, 2, is_zhai=True)]
    assert not st1["action_mask"][encode_bid(3, 2, is_zhai=False)]

    st2, _, _, _ = env.step(encode_bid(3, 3, is_zhai=True))
    assert not st2["action_mask"][encode_bid(3, 6, is_zhai=False)]
    assert st2["action_mask"][encode_bid(4, 2, is_zhai=False)]

    challenger = env.current_player
    _, rew, done, info = env.step(CHALLENGE_ACTION)
    assert done and info["actual_count"] == 2 and _approx(rew[challenger], 1.0) and _approx(np.sum(rew), 0.0)


def test_banker_niuniu_blind_bidding_and_zero_sum():
    env = BankerNiuNiuEnv(seed=3)
    st0 = env.reset(seed=3)
    assert env.current_player == 0 and st0["action_mask"][0:5].all() and not st0["action_mask"][5:9].any()

    st1, _, done, _ = env.step(4)  # P0 bids 4x
    assert not done and env.current_player == 1 and np.all(st1["obs"][26:32] == 0.0)  # Blind!

    st2, _, done, _ = env.step(2)  # P1 bids 2x -> P0 Banker(4x)
    assert not done and env.banker == 0 and env.banker_mult == 4 and env.current_player == 1
    assert st2["action_mask"][5:9].all()

    _, rew, done, final_info = env.step(8)  # P1 bets 5x
    assert done and _approx(np.sum(rew), 0.0)
    assert _approx(abs(rew[0]), 4 * 5 * final_info["hand_mult"])


def test_full_rollouts_zerosum_and_clone_all_games():
    for game_name in ALL_GAMES:
        env = make_env(game_name, seed=100)
        rand_agent = RandomAgent(seed=200)
        heur_agent = make_heuristic_agent(game_name, seed=300)

        for ep in range(60):
            st = env.reset(seed=1000 + ep)
            agent_pair = (rand_agent, heur_agent) if ep % 2 == 0 else (heur_agent, rand_agent)
            steps = 0
            cloned_checked = False
            while not env.done:
                p = env.current_player
                assert st["obs"].shape == (env.obs_dim,)
                assert not np.any(np.isnan(st["obs"]))
                assert np.any(st["action_mask"]), f"No legal action in {game_name} step {steps}"

                if not cloned_checked and steps == 1:
                    c_env = env.clone()
                    legal_a = int(np.flatnonzero(st["action_mask"])[0])
                    c_env.step(legal_a)
                    assert env.step_count == steps
                    cloned_checked = True

                ag = agent_pair[p] if env.num_players == 2 else (rand_agent if ep % 2 == 0 else heur_agent)
                action = ag.act(st)
                st, rew, done, _ = env.step(action)
                if env.is_zero_sum:
                    assert abs(float(np.sum(rew))) < 1e-4, f"Zero-sum violated in {game_name}: {rew}"
                steps += 1
                assert steps < 1000, f"Infinite loop detected in {game_name}"

            payoffs = env.get_payoffs()
            if env.is_zero_sum:
                assert abs(float(np.sum(payoffs))) < 1e-4, f"Episode zero-sum violated in {game_name}: {payoffs}"


if __name__ == "__main__":
    tests = [
        test_holdem_7card_evaluator_matches_bruteforce,
        test_showhand_28card_flush_beats_fullhouse_and_suit_tiebreak,
        test_zjh_235_special_beats_trips_only,
        test_niuniu_multipliers_and_tiebreak,
        test_blackjack_authentic_rules,
        test_hulhe_4raise_cap_and_blinds_option,
        test_showhand_speaking_order_and_allin,
        test_in_between_authentic_post_penalties_and_zerosum,
        test_zha_jin_hua_blind_masking_and_compare_rules,
        test_liars_dice_zhai_transition_and_wild_rules,
        test_banker_niuniu_blind_bidding_and_zero_sum,
        test_full_rollouts_zerosum_and_clone_all_games,
    ]
    passed = 0
    for fn in tests:
        try:
            fn()
            print(f"[PASS] {fn.__name__}")
            passed += 1
        except Exception as e:
            print(f"[FAIL] {fn.__name__}: {e}")
            traceback.print_exc()
            sys.exit(1)
    print(f"\nAll {passed}/{len(tests)} rule-integrity & rollout tests PASSED!")
