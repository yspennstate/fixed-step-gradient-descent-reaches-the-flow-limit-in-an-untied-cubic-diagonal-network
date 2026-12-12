"""Exact algebra, TeX structure checks, and deterministic descent smoke tests."""

from fractions import Fraction as Q
from math import hypot
from pathlib import Path
import re
from resource import getrusage, RUSAGE_SELF

COLUMNS = ((Q(1), Q(1, 2)), (Q(1, 2), Q(1)),
           (Q(7, 10), Q(1, 10)), (Q(0), Q(7, 10)))
Y = (Q(1), Q(0))


def dot(u, v):
    return sum(x * y for x, y in zip(u, v))


def projection_residual(column):
    coefficient = dot(column, Y) / dot(column, column)
    return tuple(target - coefficient * value for target, value in zip(Y, column))


def interpolate(first, second):
    a, b = first
    c, d = second
    determinant = a * d - b * c
    assert determinant != 0
    return d / determinant, -b / determinant


def exact_checks():
    first = projection_residual(COLUMNS[0])
    third = projection_residual(COLUMNS[2])
    assert first == (Q(1, 5), Q(-2, 5))
    assert third == (Q(1, 50), Q(-7, 50))
    initial_slopes = tuple(dot(v, Y) for v in COLUMNS)
    middle_slopes = tuple(dot(v, first) for v in COLUMNS)
    final_slopes = tuple(dot(v, third) for v in COLUMNS)
    assert initial_slopes == (Q(1), Q(1, 2), Q(7, 10), Q(0))
    assert middle_slopes == (Q(0), Q(-3, 10), Q(1, 10), Q(-7, 25))
    assert final_slopes == (Q(-1, 20), Q(-13, 100), Q(0), Q(-49, 500))

    # Normalize the positive capacity to 1.
    middle_time = (1 - initial_slopes[2]) / middle_slopes[2]
    assert middle_time == 3
    after_middle = tuple(a + middle_time * b for a, b in zip(initial_slopes, middle_slopes))
    assert after_middle == (Q(1), Q(-2, 5), Q(1), Q(-21, 25))
    upper_ratio = Q(35, 16)
    assert Q(4) / (3 * Q(31, 10) ** 2) < Q(19, 51) ** 2
    assert (1 + Q(19, 51)) / (1 - Q(19, 51)) == upper_ratio

    def arrival(index, rho):
        return (-rho - after_middle[index]) / final_slopes[index]

    assert arrival(3, upper_ratio) == arrival(1, upper_ratio) == Q(55, 4)
    assert 0 < arrival(3, Q(1)) < arrival(1, Q(1))
    assert arrival(1, Q(3)) < arrival(3, Q(3))
    assert Q(3, 50) * 14 < 1
    assert interpolate(COLUMNS[0], COLUMNS[2]) == (Q(-2, 5), Q(2))
    endpoint = interpolate(COLUMNS[2], COLUMNS[3])
    alternative = interpolate(COLUMNS[1], COLUMNS[2])
    assert endpoint == (Q(10, 7), Q(-10, 49))
    assert alternative == (Q(-2, 13), Q(20, 13))
    cost_34 = endpoint[0] - upper_ratio * endpoint[1]
    cost_23 = alternative[1] - upper_ratio * alternative[0]
    assert cost_34 == cost_23 == Q(15, 8)
    assert -alternative[0] < -endpoint[1]
    for ratio in (Q(1), Q(3, 2), upper_ratio):
        dual = (Q(10, 7) + Q(10, 49) * ratio, -Q(10, 7) * ratio)
        correlations = tuple(dot(v, dual) for v in COLUMNS)
        assert correlations[2:] == (Q(1), -ratio)
        assert -ratio < correlations[0] < 1
        assert -ratio <= correlations[1] < 1
        assert (correlations[1] == -ratio) == (ratio == upper_ratio)

    for d in (Q(-1), Q(-1, 9), Q(0), Q(1, 9), Q(1)):
        a, b, c = Q(3), Q(2), Q(1)
        ap, bp, cp = a + d*b*c, b + d*a*c, c + d*a*b
        k = a*b*c
        mobility = a*a*b*b + a*a*c*c + b*b*c*c + d*k*(a*a+b*b+c*c) + d*d*k*k
        assert ap*ap - cp*cp == (a*a - c*c) * (1 - d*d*b*b)
        assert bp*bp - cp*cp == (b*b - c*c) * (1 - d*d*a*a)
        assert ap*bp*cp - k == d * mobility
    assert (3 - 2)**2 - (1 - 6)**2 == -24
    assert all(column[1] > 0 for column in COLUMNS)
    print("Exact checks passed: projections, three plateaus, last tie 55/4, equal cost 15/8,")
    print("dual strictness, positive-tied obstruction, gap reversal, and product identities.")


def structural_checks():
    text = Path(__file__).with_name("fixed-step-gradient-descent-reaches-the-flow-limit-in-an-untied-cubic-diagonal-network.tex").read_text()
    stack = []
    for action, environment in re.findall(r"\\(begin|end)\{([^{}]+)\}", text):
        if action == "begin":
            stack.append(environment)
        else:
            assert stack and stack.pop() == environment, environment
    assert not stack
    depth = 0
    for token in re.findall(r"(?<!\\)[{}]", text):
        depth += 1 if token == "{" else -1
        assert depth >= 0
    assert depth == 0
    for opening, closing in ((r"\(", r"\)"), (r"\[", r"\]")):
        assert text.count(opening) == text.count(closing)
    labels = re.findall(r"\\label\{([^{}]+)\}", text)
    assert len(labels) == len(set(labels))
    assert set(re.findall(r"\\(?:eqref|ref)\{([^{}]+)\}", text)) <= set(labels)
    keys = set(re.findall(r"\\bibitem\{([^{}]+)\}", text))
    cited = {key.strip() for group in re.findall(r"\\cite(?:\[[^\]]*\])?\{([^{}]+)\}", text) for key in group.split(",")}
    assert cited == keys
    tags = re.findall(r"\\tag\{([^{}]+)\}", text)
    assert len(tags) == len(set(tags))
    assert all(ord(character) >= 32 or character in "\t\n" for character in text)
    print("TeX structural checks passed: environments, grouping, math delimiters,")
    print("equation labels, tags and citation keys.")


def simulate(scale, step):
    blocks = [(3 * scale, 2 * scale, scale)] * 4
    limit = int(12 / (scale * step))
    cutoff = 0.2
    hits = {}
    for iteration in range(limit + 1):
        predictor = [a * b * c for a, b, c in blocks]
        k1, k2, k3, k4 = predictor
        r1 = 1 - (k1 + 0.5*k2 + 0.7*k3)
        r2 = -(0.5*k1 + k2 + 0.1*k3 + 0.7*k4)
        residual = hypot(r1, r2)
        for index, (_, _, c) in enumerate(blocks, start=1):
            if abs(c) >= cutoff and index not in hits:
                hits[index] = (1 if c > 0 else -1, scale * step * iteration)
        if residual <= 1e-11:
            break
        drives = (r1 + 0.5*r2, 0.5*r1 + r2, 0.7*r1 + 0.1*r2, 0.7*r2)
        blocks = [(a + step*g*b*c, b + step*g*a*c, c + step*g*a*b)
                  for (a, b, c), g in zip(blocks, drives)]
    else:
        raise AssertionError("finite-time residual target not reached")
    assert [(i, sign) for i, (sign, _) in hits.items()] == [(1, 1), (3, 1), (4, -1)]
    assert max(abs(k1), abs(k2), abs(k3 - 10/7), abs(k4 + 10/49)) < 1e-3
    print(f"s={scale:g} eta={step:g} n={iteration} cap={limit} ||r||={residual:.3g}")
    print("  cutoff (feature, sign, scaled time):",
          [(i, sign, round(time, 7)) for i, (sign, time) in hits.items()])
    print("  predictor:", [float(f"{value:.10g}") for value in predictor])


if __name__ == "__main__":
    print("Command: python3 verify.py")
    print("Seed: none, deterministic; 4 features, 3 factors per feature, 2 responses.")
    print("Smoke tests: cutoff |c| >= 0.2 and residual tolerance 1e-11.")
    print("Memory estimate before run: <128 MiB, no rollout arrays retained.")
    exact_checks()
    structural_checks()
    for scale, step in ((0.003, 0.04), (0.001, 0.04), (0.001, 0.02)):
        simulate(scale, step)
    print(f"Peak resident memory: {getrusage(RUSAGE_SELF).ru_maxrss} KiB.")
    print("Exit code: 0.")
