"""Exact arithmetic checks for the untied cubic diagonal network example."""
from fractions import Fraction as Q
from itertools import combinations, product
from math import prod


def dot(left, right):
    assert len(left) == len(right)
    return sum(a * b for a, b in zip(left, right))


def update(block, d):
    a, b, c = block
    return a + d * b * c, b + d * a * c, c + d * a * b


def flip(block):
    a, b, c = block
    return -a, -b, c


v = ((1, Q(1, 2)), (Q(1, 2), 1), (Q(7, 10), Q(1, 10)), (0, Q(7, 10)))
y = (1, 0)
mu1, mu3 = (dot(v[j], y) / dot(v[j], v[j]) for j in (0, 2))
residuals = [y]
for j, mu in ((0, mu1), (2, mu3)):
    residuals.append(tuple(y[i] - mu * v[j][i] for i in range(2)))
slopes = tuple(tuple(dot(column, r) for column in v) for r in residuals)
assert (mu1, mu3) == (Q(4, 5), Q(7, 5))
assert residuals == [y, (Q(1, 5), -Q(2, 5)), (Q(1, 50), -Q(7, 50))]
assert slopes == (
    (1, Q(1, 2), Q(7, 10), 0),
    (0, -Q(3, 10), Q(1, 10), -Q(7, 25)),
    (-Q(1, 20), -Q(13, 100), 0, -Q(49, 500)),
)
assert tuple(Q(-2, 5) * v[0][i] + 2 * v[2][i] for i in range(2)) == y
assert tuple(Q(10, 7) * v[2][i] - Q(10, 49) * v[3][i] for i in range(2)) == y
minors = tuple(a * d - b * c for (a, b), (c, d) in combinations(v, 2))
assert all(minors) and minors[-1] == Q(49, 100)
print("Projection coefficients:", mu1, mu3)
for row in slopes:
    print("Correlation row:", *row)
print("Restricted fits on {1,3} and {3,4}: (-2/5, 2) and (10/7, -10/49).")
print("Column minors:", *minors)

# Normalize P to one. The affine comparator is exact on the interval
# because its sign and slope are checked at the endpoints.
rho_max = Q(35, 16)
assert Q(400, 3 * 31**2) < Q(19, 51)**2
assert (1 + Q(19, 51)) / (1 - Q(19, 51)) == rho_max
assert tuple(slopes[0][j] for j in (1, 2, 3)) == (Q(1, 2), Q(7, 10), 0)
assert tuple(slopes[0][j] + 3 * slopes[1][j] for j in (1, 2, 3)) == (
    -Q(2, 5), 1, -Q(21, 25)
)


def hits(rho):
    return Q(100, 13) * (rho - Q(2, 5)), Q(500, 49) * (rho - Q(21, 25))


for rho, ordering in ((1, True), (rho_max, False), (Q(9, 4), False)):
    l2, l4 = hits(rho)
    assert 0 < l4 and 0 < l2 and (l4 < l2) == ordering
assert hits(rho_max) == (Q(55, 4), Q(55, 4))
assert Q(55, 4) < 14
assert 14 * Q(3, 50) == Q(21, 25) < 1
print("Clock ordering and tie at M/P = 35/16 checked.")

# The two equalities and both inactive-coordinate slacks are affine in
# M/P. Nonnegative endpoint slacks with at least one strict endpoint
# give strict slacks throughout the open interval.
endpoint_slacks = []
for rho in (1, rho_max):
    p = (Q(10, 7) + Q(10, 49) * rho, -Q(10, 7) * rho)
    correlations = tuple(dot(column, p) for column in v)
    assert correlations[2:] == (1, -rho)
    endpoint_slacks.append(tuple(slack for g in correlations[:2] for slack in (g + rho, 1 - g)))
assert all(min(left, right) >= 0 and max(left, right) > 0
           for left, right in zip(*endpoint_slacks))
assert endpoint_slacks[-1][2] == 0
print("Flow dual certificate checked, including the vanishing slack at the tie.")

grid = (Q(-2), Q(-1), Q(0), Q(1), Q(2))
steps = (Q(-1, 8), Q(0), Q(1, 8))
for block in product(grid, repeat=3):
    a, b, c = block
    k = prod(block)
    m = a*a*b*b + a*a*c*c + b*b*c*c
    for d in steps:
        ap, bp, cp = updated = update(block, d)
        assert ap*ap - cp*cp == (a*a - c*c) * (1 - d*d*b*b)
        assert bp*bp - cp*cp == (b*b - c*c) * (1 - d*d*a*a)
        assert prod(updated) - k == d * (m + d*k*dot(block, block) + d*d*k*k)
        assert update(flip(block), d) == flip(updated)
assert update((3, 2, 1), Q(-3, 2))[0] == 0
assert update((3, 2, 1), Q(-2))[0] < 0
assert update((1, 1, 1), Q(-1, 8))[2] > 0
assert dot(v[1], v[2]) > 0
print("Update and symmetry checked on 125 blocks at 3 scalar steps.")
print("Large-step a+ at d = -3/2 and -2:", *(update((3, 2, 1), d)[0] for d in (Q(-3, 2), Q(-2))))
print("The small tied-block step preserves its positive sign.")
