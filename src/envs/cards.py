"""Fast lookup-table hand evaluators for Hold'em, HK Show Hand (28-card), Zha Jin Hua, and Niu Niu."""

from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple
import numpy as np

# ---------------------------------------------------------------------------
# Standard 52-card encoding:
#   card in 0..51 -> rank = card // 4 (0=2, 1=3, ..., 11=K, 12=A)
#                    suit = card % 4  (0=♦, 1=♣, 2=♥, 3=♠)
# ---------------------------------------------------------------------------
RANK_STR_52 = "23456789TJQKA"
SUIT_STR = "♦♣♥♠"

# Precompute O(1) lookup tables over all 13-bit rank masks (0..8191)
_POPCOUNT = [0] * 8192
_HIGH_BIT = [-1] * 8192
_BIT_STRAIGHT = [0] * 8192  # returns high rank code: 4 for A2345 (wheel), ..., 12 for TJQKA; 0 if none
_TOP2_SCORE = [0] * 8192
_TOP3_SCORE = [0] * 8192
_TOP5_SCORE = [0] * 8192


def _init_lookup_tables() -> None:
    straight_masks = [
        (0b1111100000000, 12),  # T J Q K A
        (0b0111110000000, 11),  # 9 T J Q K
        (0b0011111000000, 10),  # 8 9 T J Q
        (0b0001111100000, 9),   # 7 8 9 T J
        (0b0000111110000, 8),   # 6 7 8 9 T
        (0b0000011111000, 7),   # 5 6 7 8 9
        (0b0000001111100, 6),   # 4 5 6 7 8
        (0b0000000111110, 5),   # 3 4 5 6 7
        (0b0000000011111, 4),   # 2 3 4 5 6
        (0b1000000001111, 3),   # A 2 3 4 5 (wheel -> high card 5 = rank index 3)
    ]
    for mask in range(8192):
        _POPCOUNT[mask] = mask.bit_count()
        if mask:
            _HIGH_BIT[mask] = mask.bit_length() - 1
        # Straight detection (returns rank + 1 so 0 means no straight; wheel = 4, broadway = 13)
        for sm, hi in straight_masks:
            if (mask & sm) == sm:
                _BIT_STRAIGHT[mask] = hi + 1
                break
        # Top-k bit scores
        bits = [b for b in range(12, -1, -1) if (mask >> b) & 1]
        if len(bits) >= 2:
            _TOP2_SCORE[mask] = (bits[0] << 4) | bits[1]
        if len(bits) >= 3:
            _TOP3_SCORE[mask] = (bits[0] << 8) | (bits[1] << 4) | bits[2]
        if len(bits) >= 5:
            _TOP5_SCORE[mask] = (
                (bits[0] << 16)
                | (bits[1] << 12)
                | (bits[2] << 8)
                | (bits[3] << 4)
                | bits[4]
            )


_init_lookup_tables()


def card52_to_str(card: int) -> str:
    return f"{RANK_STR_52[card >> 2]}{SUIT_STR[card & 3]}"


# ---------------------------------------------------------------------------
# 1. Texas Hold'em 5-to-7 card exact O(1) evaluator (returns comparable int)
# ---------------------------------------------------------------------------
def evaluate_holdem(cards: Sequence[int]) -> int:
    """Evaluate 5, 6, or 7 cards under standard Texas Hold'em rules.

    Returns a single comparable integer where strictly larger means strictly stronger hand.
    Bit layout: (category << 20) | sub_score
    Categories: 8=SF, 7=Quads, 6=FullHouse, 5=Flush, 4=Straight, 3=Trips, 2=TwoPair, 1=Pair, 0=High
    """
    s0 = s1 = s2 = s3 = 0
    for c in cards:
        bit = 1 << (c >> 2)
        suit = c & 3
        if suit == 0:
            s0 |= bit
        elif suit == 1:
            s1 |= bit
        elif suit == 2:
            s2 |= bit
        else:
            s3 |= bit

    # Check flush / straight flush first
    flush_mask = 0
    if _POPCOUNT[s0] >= 5:
        flush_mask = s0
    elif _POPCOUNT[s1] >= 5:
        flush_mask = s1
    elif _POPCOUNT[s2] >= 5:
        flush_mask = s2
    elif _POPCOUNT[s3] >= 5:
        flush_mask = s3

    if flush_mask:
        sf = _BIT_STRAIGHT[flush_mask]
        if sf:
            return (8 << 20) | sf

    # Bit-parallel multiplicity masks
    m1 = s0 | s1 | s2 | s3
    m2 = (s0 & s1) | (s0 & s2) | (s0 & s3) | (s1 & s2) | (s1 & s3) | (s2 & s3)
    m3 = (s0 & s1 & s2) | (s0 & s1 & s3) | (s0 & s2 & s3) | (s1 & s2 & s3)
    m4 = s0 & s1 & s2 & s3

    if m4:
        q = _HIGH_BIT[m4]
        kicker = _HIGH_BIT[m1 ^ m4]
        return (7 << 20) | (q << 4) | kicker

    if m3:
        t = _HIGH_BIT[m3]
        rem_p = m2 ^ (1 << t)
        if rem_p:
            p = _HIGH_BIT[rem_p]
            return (6 << 20) | (t << 4) | p

    if flush_mask:
        return (5 << 20) | _TOP5_SCORE[flush_mask]

    st = _BIT_STRAIGHT[m1]
    if st:
        return (4 << 20) | st

    if m3:
        t = _HIGH_BIT[m3]
        kickers = _TOP2_SCORE[m1 ^ (1 << t)]
        return (3 << 20) | (t << 8) | kickers

    if m2:
        p1 = _HIGH_BIT[m2]
        rem_m2 = m2 ^ (1 << p1)
        if rem_m2:
            p2 = _HIGH_BIT[rem_m2]
            kicker = _HIGH_BIT[m1 ^ (1 << p1) ^ (1 << p2)]
            return (2 << 20) | (p1 << 8) | (p2 << 4) | kicker
        kickers = _TOP3_SCORE[m1 ^ (1 << p1)]
        return (1 << 20) | (p1 << 12) | kickers

    return _TOP5_SCORE[m1]


def holdem_preflop_strength(c1: int, c2: int) -> float:
    """Fast analytical preflop hand strength proxy in [0, 1] (Chen/Sklansky calibrated)."""
    r1, s1 = c1 >> 2, c1 & 3
    r2, s2 = c2 >> 2, c2 & 3
    hi, lo = (r1, r2) if r1 >= r2 else (r2, r1)
    suited = 1.0 if s1 == s2 else 0.0
    if hi == lo:
        # Pocket pairs: 22 ~ 0.50, AA ~ 0.85
        return 0.50 + 0.35 * (hi / 12.0)
    gap = hi - lo
    base = 0.28 + 0.24 * (hi / 12.0) + 0.14 * (lo / 12.0) + 0.045 * suited
    if gap <= 3:
        base += 0.025 * (4 - gap) / 3.0
    elif gap >= 5:
        base -= 0.02
    return float(np.clip(base, 0.25, 0.86))


def holdem_mc_equity(
    hole: Sequence[int],
    board: Sequence[int],
    rng: np.random.Generator,
    n_samples: int = 40,
) -> float:
    """Fast Monte Carlo winning equity against a random opponent hand."""
    if len(board) == 0:
        return holdem_preflop_strength(hole[0], hole[1])
    known = set(hole) | set(board)
    deck = [c for c in range(52) if c not in known]
    need_board = 5 - len(board)
    wins = 0.0
    h0, h1 = hole[0], hole[1]
    b_list = list(board)
    n_deck = len(deck)
    for _ in range(n_samples):
        idx = rng.choice(n_deck, size=need_board + 2, replace=False)
        opp0 = deck[idx[0]]
        opp1 = deck[idx[1]]
        if need_board > 0:
            full_b = b_list + [deck[idx[2 + k]] for k in range(need_board)]
        else:
            full_b = b_list
        my_score = evaluate_holdem((h0, h1, *full_b))
        opp_score = evaluate_holdem((opp0, opp1, *full_b))
        if my_score > opp_score:
            wins += 1.0
        elif my_score == opp_score:
            wins += 0.5
    return wins / n_samples


# ---------------------------------------------------------------------------
# 2. Hong Kong Show Hand (28-card: 8,9,T,J,Q,K,A x 4 suits; ♠>♥>♣>♦)
#    card in 0..27 -> rank = card // 4 (0=8, 1=9, 2=T, 3=J, 4=Q, 5=K, 6=A)
#                     suit = card % 4  (0=♦, 1=♣, 2=♥, 3=♠)
#    Combinatorial 28-card order: SF(8) > Quads(7) > Flush(6) > FullHouse(5)
#                                 > Straight(4) > Trips(3) > TwoPair(2) > Pair(1) > High(0)
# ---------------------------------------------------------------------------
RANK_STR_28 = "89TJQKA"


def card28_to_str(card: int) -> str:
    return f"{RANK_STR_28[card >> 2]}{SUIT_STR[card & 3]}"


def _showhand_straight_info(ranks_sorted_desc: List[int]) -> int:
    """Return straight high rank (4=Q-hi, 5=K-hi, 6=A-hi, 3=A-8-9-T-J low straight), else 0."""
    unique = set(ranks_sorted_desc)
    if len(unique) != 5:
        return 0
    if ranks_sorted_desc == [6, 5, 4, 3, 2]:
        return 6
    if ranks_sorted_desc == [5, 4, 3, 2, 1]:
        return 5
    if ranks_sorted_desc == [4, 3, 2, 1, 0]:
        return 4
    if ranks_sorted_desc == [6, 3, 2, 1, 0]:  # A-8-9-10-J lowest straight in 28-card Show Hand
        return 3
    return 0


def evaluate_showhand_5(cards: Sequence[int]) -> Tuple[int, ...]:
    """Evaluate a complete 5-card HK Show Hand (28-card deck).

    Strict total order (no ties possible because every card is unique and suit breaks ties).
    """
    # Sort descending by (rank, suit)
    parsed = sorted(((c >> 2, c & 3) for c in cards), reverse=True)
    ranks = [r for r, _ in parsed]
    suits = [s for _, s in parsed]
    is_flush = len(set(suits)) == 1
    st_hi = _showhand_straight_info(ranks)

    if is_flush and st_hi:
        # Tie-breaker: straight height, then suit of the flush
        return (8, st_hi, suits[0])

    # Count ranks
    counts = {}
    max_suit = {}
    for r, s in parsed:
        counts[r] = counts.get(r, 0) + 1
        if r not in max_suit or s > max_suit[r]:
            max_suit[r] = s
    # Sort groups by (count desc, rank desc)
    groups = sorted(counts.items(), key=lambda x: (x[1], x[0]), reverse=True)

    if groups[0][1] == 4:
        return (7, groups[0][0], groups[1][0], max_suit[groups[1][0]])

    # Authentic 28-card HK Show Hand: Flush (72 combos) > Full House (1008 combos)
    if is_flush:
        return (6, ranks[0], ranks[1], ranks[2], ranks[3], ranks[4], suits[0])

    if groups[0][1] == 3 and groups[1][1] == 2:
        return (5, groups[0][0], groups[1][0], max_suit[groups[0][0]])

    if st_hi:
        # Tie-break straight by suit of highest card in the straight
        top_card_suit = parsed[0][1] if st_hi != 3 else max_suit[3]
        return (4, st_hi, top_card_suit)

    if groups[0][1] == 3:
        return (3, groups[0][0], groups[1][0], groups[2][0], max_suit[groups[0][0]])

    if groups[0][1] == 2 and groups[1][1] == 2:
        return (2, groups[0][0], groups[1][0], groups[2][0], max_suit[groups[0][0]])

    if groups[0][1] == 2:
        return (
            1,
            groups[0][0],
            groups[1][0],
            groups[2][0],
            groups[3][0],
            max_suit[groups[0][0]],
        )

    return (0, ranks[0], ranks[1], ranks[2], ranks[3], ranks[4], suits[0])


def evaluate_showhand_partial(cards: Sequence[int]) -> Tuple[int, ...]:
    """Evaluate 1, 2, 3, or 4 visible upcards in HK Show Hand to decide who speaks first.

    Strict total order (no ties possible).
    """
    n = len(cards)
    if n == 5:
        return evaluate_showhand_5(cards)
    parsed = sorted(((c >> 2, c & 3) for c in cards), reverse=True)
    counts = {}
    max_suit = {}
    for r, s in parsed:
        counts[r] = counts.get(r, 0) + 1
        if r not in max_suit or s > max_suit[r]:
            max_suit[r] = s
    groups = sorted(counts.items(), key=lambda x: (x[1], x[0]), reverse=True)

    if groups[0][1] == 4:
        return (7, groups[0][0])
    if groups[0][1] == 3:
        rem = [g[0] for g in groups[1:]]
        return (3, groups[0][0], *rem, max_suit[groups[0][0]])
    if len(groups) >= 2 and groups[0][1] == 2 and groups[1][1] == 2:
        return (2, groups[0][0], groups[1][0], max_suit[groups[0][0]])
    if groups[0][1] == 2:
        rem = [g[0] for g in groups[1:]]
        return (1, groups[0][0], *rem, max_suit[groups[0][0]])
    ranks = [r for r, _ in parsed]
    return (0, *ranks, parsed[0][1])


# ---------------------------------------------------------------------------
# 3. Zha Jin Hua (52-card, 3 cards per player)
#    Category: 5=豹子, 4=同花顺, 3=金花, 2=顺子, 1=对子, 0=散牌
#    Special rule: unsuited 2-3-5 beats 豹子!
# ---------------------------------------------------------------------------
def evaluate_zjh_hand(cards: Sequence[int]) -> Tuple[int, int, int, int, bool]:
    """Return (category, r1, r2, r3, is_special_235) for a 3-card Zha Jin Hua hand."""
    r = sorted((c >> 2 for c in cards), reverse=True)
    suits = {c & 3 for c in cards}
    is_flush = len(suits) == 1

    # Trips (豹子)
    if r[0] == r[1] == r[2]:
        return (5, r[0], r[1], r[2], False)

    # Straight check: AKQ=(12,11,10) highest ... 432=(2,1,0) > A23=(12,1,0) lowest
    is_straight = False
    st_key = (r[0], r[1], r[2])
    if r[0] - r[1] == 1 and r[1] - r[2] == 1:
        is_straight = True
    elif r == [12, 1, 0]:  # A-2-3 lowest straight
        is_straight = True
        st_key = (1, 0, -1)

    if is_flush and is_straight:
        return (4, st_key[0], st_key[1], st_key[2], False)
    if is_flush:
        return (3, r[0], r[1], r[2], False)
    if is_straight:
        return (2, st_key[0], st_key[1], st_key[2], False)

    # Pair (对子)
    if r[0] == r[1]:
        return (1, r[0], r[2], 0, False)
    if r[1] == r[2]:
        return (1, r[1], r[0], 0, False)

    # High card (散牌), check unsuited 2-3-5 (ranks 3=5, 1=3, 0=2)
    is_235 = (not is_flush) and (r == [3, 1, 0])
    return (0, r[0], r[1], r[2], is_235)


def compare_zjh_hands(c1: Sequence[int], c2: Sequence[int], enable_235: bool = True) -> int:
    """Compare two 3-card Zha Jin Hua hands.

    Returns +1 if c1 > c2, -1 if c1 < c2, 0 if tie.
    """
    e1 = evaluate_zjh_hand(c1)
    e2 = evaluate_zjh_hand(c2)
    if enable_235:
        if e1[4] and e2[0] == 5:
            return 1
        if e2[4] and e1[0] == 5:
            return -1
    k1 = e1[:4]
    k2 = e2[:4]
    if k1 > k2:
        return 1
    if k1 < k2:
        return -1
    return 0


def zjh_hand_percentile(cards: Sequence[int]) -> float:
    """Fast calibrated hand strength percentile in [0, 1] for 3-card ZJH."""
    cat, r1, r2, r3, is_235 = evaluate_zjh_hand(cards)
    # Exact combinatorial cumulative probabilities in 52-card 3-card deck (22,100 hands):
    # High card: 74.39%, Pair: 16.94%, Straight: 3.26%, Flush: 4.96%, SF: 0.22%, Trips: 0.24%
    if cat == 0:
        return 0.7439 * ((r1 * 144 + r2 * 12 + r3) / (12 * 144 + 11 * 12 + 10))
    if cat == 1:
        return 0.7439 + 0.1694 * ((r1 * 13 + r2) / (12 * 13 + 11))
    if cat == 2:
        return 0.9133 + 0.0326 * ((r1 - 1) / 11.0)
    if cat == 3:
        return 0.9459 + 0.0496 * ((r1 * 144 + r2 * 12 + r3) / (12 * 144 + 11 * 12 + 10))
    if cat == 4:
        return 0.9955 + 0.0022 * ((r1 - 1) / 11.0)
    return 0.9977 + 0.0023 * (r1 / 12.0)


# ---------------------------------------------------------------------------
# 4. Banker Niu Niu (52-card, no jokers)
#    Face rank: A=1, 2=2, ..., 10=10, J=11, Q=12, K=13
#    Pip value: min(face_rank, 10)
#    Hand rank: 11=五花牛(5x), 10=牛牛(3x), 7..9=牛七~九(2x), 0..6=无牛~牛六(1x)
# ---------------------------------------------------------------------------
_NIU_TRIPLES = (
    (0, 1, 2), (0, 1, 3), (0, 1, 4), (0, 2, 3), (0, 2, 4),
    (0, 3, 4), (1, 2, 3), (1, 2, 4), (1, 3, 4), (2, 3, 4),
)


def niuniu_face_rank(card52: int) -> int:
    r = card52 >> 2
    return 1 if r == 12 else r + 2


def niuniu_pip(card52: int) -> int:
    fr = niuniu_face_rank(card52)
    return 10 if fr >= 10 else fr


def niuniu_multiplier(niu_rank: int) -> int:
    if niu_rank == 11:  # 五花牛
        return 5
    if niu_rank == 10:  # 牛牛
        return 3
    if niu_rank >= 7:   # 牛七 ~ 牛九
        return 2
    return 1            # 无牛 ~ 牛六


def evaluate_niuniu_5(cards: Sequence[int]) -> Tuple[int, int, int, int]:
    """Evaluate 5 cards under standard Banker Niu Niu rules.

    Returns (niu_rank, max_face_rank, max_card_suit, multiplier).
    Comparing tuple[:3] gives strict total order (no ties possible).
    """
    faces = [niuniu_face_rank(c) for c in cards]
    suits = [c & 3 for c in cards]
    pips = [10 if f >= 10 else f for f in faces]

    # Largest single card for tie-break: (face_rank, suit)
    best_card = max(zip(faces, suits))

    # Check 五花牛 (all 5 cards in J, Q, K -> face_rank >= 11)
    if all(f >= 11 for f in faces):
        return (11, best_card[0], best_card[1], 5)

    total_pip = sum(pips)
    best_niu = 0
    for i, j, k in _NIU_TRIPLES:
        if (pips[i] + pips[j] + pips[k]) % 10 == 0:
            rem = (total_pip - pips[i] - pips[j] - pips[k]) % 10
            val = 10 if rem == 0 else rem
            if val > best_niu:
                best_niu = val

    return (best_niu, best_card[0], best_card[1], niuniu_multiplier(best_niu))


def niuniu_4card_stats(cards4: Sequence[int]) -> Tuple[float, float, float, float, float, float]:
    """Compute exact 5th-card conditional distribution over the 48 unseen cards.

    Returns:
      (p_no_niu, p_niu_1_6, p_niu_7_9, p_niuniu, p_wuhuaniu, expected_mult)
    """
    known = set(cards4)
    c_no = c_1_6 = c_7_9 = c_10 = c_11 = 0
    total_mult = 0.0
    c4_list = list(cards4)
    for c5 in range(52):
        if c5 in known:
            continue
        niu_rank, _, _, mult = evaluate_niuniu_5((*c4_list, c5))
        total_mult += mult
        if niu_rank == 0:
            c_no += 1
        elif niu_rank <= 6:
            c_1_6 += 1
        elif niu_rank <= 9:
            c_7_9 += 1
        elif niu_rank == 10:
            c_10 += 1
        else:
            c_11 += 1
    inv = 1.0 / 48.0
    return (c_no * inv, c_1_6 * inv, c_7_9 * inv, c_10 * inv, c_11 * inv, total_mult * inv)
