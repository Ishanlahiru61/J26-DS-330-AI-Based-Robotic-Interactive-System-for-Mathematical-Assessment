"""Finite V3 mathematical pools, canonical identities and V1.4 wording."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass

from .questions import Question


COMMUTATIVE = {"ADDITION", "MULTIPLICATION"}


@dataclass(frozen=True)
class QuestionSpec:
    game_type: str
    tier: str
    values: tuple[int | str, ...]
    answer: int
    difficulty: tuple[int, ...]

    @property
    def identity(self) -> tuple:
        g, v = self.game_type, self.values
        if g == "COUNTING": return (g, int(v[0]))
        if g == "COMPARISON": return (g, min(int(v[0]), int(v[1])), max(int(v[0]), int(v[1])))
        if g == "ORDERING": return (g, int(v[0]), int(v[1]))
        if g == "PLACE_VALUE": return (g, int(v[0]), str(v[1]))
        if g in COMMUTATIVE: return (g, min(int(v[0]), int(v[1])), max(int(v[0]), int(v[1])))
        return (g, int(v[0]), int(v[1]))

    @property
    def identity_key(self) -> str:
        return json.dumps(self.identity, separators=(",", ":"))

    def to_question(self) -> Question:
        g, v = self.game_type, self.values
        if g == "COUNTING":
            n = int(v[0]); prompt = f"Place {n} cube." if n == 1 else f"Place {n} cubes."; cubes = (n,); action = f"Present numbered cube {n}"
        elif g == "COMPARISON":
            a, b = map(int, v); prompt = f"Which is bigger, {a} or {b}?"; cubes = (a, b); action = f"Present numbered cubes {a} and {b}"
        elif g == "ORDERING":
            start, step = map(int, v); end = start + 2 * step
            prompt = (f"What comes between {start} and {end}?" if step == 1 else f"Count by twos. What comes between {start} and {end}?")
            cubes = (start, end); action = f"Present sequence endpoints {start} and {end}"
        elif g == "PLACE_VALUE":
            number, place = int(v[0]), str(v[1]); prompt = f"How many {place} in {number}?"; cubes = (number // 10, number % 10); action = f"Place digits for {number} in Tens and Ones zones"
        elif g == "ADDITION":
            a, b = map(int, v); prompt = f"Add {a} + {b}."; cubes = (a, b); action = f"Present addends {a} and {b}"
        elif g == "SUBTRACTION":
            a, b = map(int, v); prompt = f"Subtract {a} − {b}."; cubes = (a, b); action = f"Present minuend {a} and subtrahend {b}"
        elif g == "MULTIPLICATION":
            a, b = map(int, v); prompt = f"Multiply {a} × {b}."; cubes = (a, b); action = f"Present factors {a} and {b}"
        else:
            dividend, divisor = map(int, v); prompt = f"Divide {dividend} ÷ {divisor}."; cubes = (dividend, divisor); action = f"Present dividend {dividend} and divisor {divisor}"
        metadata = {"canonical_identity": list(self.identity), "difficulty": list(self.difficulty), "zones": ["left", "right"][:len(cubes)]}
        return Question(str(uuid.uuid4()), g, self.tier, prompt, cubes, self.answer, action, metadata)


def _spec(game: str, tier: str, values: tuple, answer: int, difficulty: tuple[int, ...]) -> QuestionSpec:
    return QuestionSpec(game, tier, values, answer, difficulty)


def pools_for_grade(grade: int) -> dict[tuple[str, str], list[QuestionSpec]]:
    """Return deterministic pools. Tier does not participate in identity."""
    pools: dict[tuple[str, str], list[QuestionSpec]] = {}
    pools[("COUNTING", "Tier A")] = [_spec("COUNTING", "Tier A", (n,), n, (n,)) for n in range(1, 6)]
    pools[("COUNTING", "Tier B")] = [_spec("COUNTING", "Tier B", (n,), n, (n,)) for n in range(6, 10)]
    pools[("COMPARISON", "Tier A")] = [_spec("COMPARISON", "Tier A", (a, b), b, (-abs(b-a), b)) for a in range(1, 6) for b in range(a+2, 6)]
    pools[("COMPARISON", "Tier B")] = [_spec("COMPARISON", "Tier B", (a, a+1), a+1, (-1, a+1)) for a in range(1, 9)]
    pools[("ORDERING", "Tier A")] = [_spec("ORDERING", "Tier A", (s, 1), s+1, (s,)) for s in range(1, 8)]
    pools[("ORDERING", "Tier B")] = [_spec("ORDERING", "Tier B", (s, 2), s+2, (s,)) for s in range(1, 6)]
    pv_a = [_spec("PLACE_VALUE", "Tier A", (10*t+o, "tens"), t, (t, o, 0)) for t in range(1, 6) for o in range(1, 10)]
    pv_b = [_spec("PLACE_VALUE", "Tier B", (10*t+o, place), t if place == "tens" else o, (t if place == "tens" else o, t, o)) for t in range(1, 10) for o in range(1, 10) for place in ("tens", "ones")]
    pools[("PLACE_VALUE", "Tier A")], pools[("PLACE_VALUE", "Tier B")] = pv_a, pv_b
    add_a_max = 6 if grade == 1 else 10
    add_a = [_spec("ADDITION", "Tier A", (a, b), a+b, (a+b, max(a,b), min(a,b))) for a in range(1, 6) for b in range(a, 6) if a+b <= add_a_max]
    add_b = [_spec("ADDITION", "Tier B", (a, b), a+b, (a+b, max(a,b), min(a,b))) for a in range(1, 10) for b in range(a, 10) if 11 <= a+b <= 18]
    pools[("ADDITION", "Tier A")], pools[("ADDITION", "Tier B")] = add_a, add_b
    pools[("SUBTRACTION", "Tier A")] = [_spec("SUBTRACTION", "Tier A", (a, b), a-b, (a, b)) for a in range(2, 7) for b in range(1, a)]
    pools[("SUBTRACTION", "Tier B")] = [_spec("SUBTRACTION", "Tier B", (a, b), a-b, (a, b)) for a in range(7, 10) for b in range(1, a)]
    pools[("MULTIPLICATION", "Tier A")] = [_spec("MULTIPLICATION", "Tier A", (2, b), 2*b, (2*b, b)) for b in range(1, 6)]
    pools[("MULTIPLICATION", "Tier B")] = [_spec("MULTIPLICATION", "Tier B", (a, b), a*b, (a*b, max(a,b), min(a,b))) for a in range(2, 6) for b in range(a, 6) if (a,b) != (2,2)]
    pools[("DIVISION", "Tier A")] = [_spec("DIVISION", "Tier A", (2*q, 2), q, (2*q, 2)) for q in range(1, 5)]
    pools[("DIVISION", "Tier B")] = [_spec("DIVISION", "Tier B", (d*q, d), q, (d*q, d)) for d in (3,4) for q in range(1, 9//d + 1)]
    return pools


def spec_by_identity(grade: int, identity: tuple) -> QuestionSpec:
    for specs in pools_for_grade(grade).values():
        for spec in specs:
            if spec.identity == identity:
                return spec
    raise KeyError(identity)


def pool_audit() -> list[dict]:
    rows = []
    pools = pools_for_grade(5)
    for game in ("COUNTING","COMPARISON","ORDERING","PLACE_VALUE","ADDITION","SUBTRACTION","MULTIPLICATION","DIVISION"):
        a, b = pools[(game,"Tier A")], pools[(game,"Tier B")]
        ai, bi = {s.identity for s in a}, {s.identity for s in b}
        rows.append({"game_type":game,"tier_a":len(ai),"tier_b":len(bi),"overlap":len(ai & bi),"combined":len(ai | bi)})
    return rows
