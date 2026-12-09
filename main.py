"""0/1 Knapsack Blitz -- exact solver.

Reads one batch from /input/<id>.in (the only file in /input) and writes
one answer per case to /output/<id>.out. Python 3.13, standard library only,
no network, fully deterministic.

Method per case (n = usable items, i.e. weight <= W and value > 0):
  * if every usable item fits, the answer is the sum of their values;
  * else the cheapest exact method the case's bounds allow:
      - DP over capacities when n * W <= 2,000,000,
      - DP over values when n * total_value <= 2,000,000,
      - meet in the middle when n <= 30.
Every case meets at least one of those bounds, so one method always applies.
The DPs run as list comprehensions over a slice of the previous row, which
keeps the 0/1 constraint (each item used at most once) and is much faster
than an explicit inner loop.
"""

import bisect
import os

CAP = 2_000_000


def dp_capacity(items, W):
    """Max value with capacity W; items is a list of (weight, value)."""
    dp = [0] * (W + 1)
    for w, v in items:
        # dp_new[c] = max(dp[c], dp[c - w] + v); the comprehension reads the
        # old row only, then the slice assignment replaces it at once.
        dp[w:] = [a if a >= b + v else b + v for a, b in zip(dp[w:], dp)]
    return dp[W]


def dp_value(items, W, total_v):
    """Max value with capacity W, via min-weight-per-value DP."""
    inf = W + 1  # any weight above W means "unreachable"
    dp = [inf] * (total_v + 1)
    dp[0] = 0
    for w, v in items:
        dp[v:] = [a if a <= b + w else b + w for a, b in zip(dp[v:], dp)]
    reached = [value for value, weight in enumerate(dp) if weight <= W]
    return reached[-1] if reached else 0


def meet_in_middle(items, W):
    """Exact meet in the middle for n <= 30."""
    half = len(items) // 2
    left = items[:half]
    right = items[half:]

    def subsets(part):
        sums = [(0, 0)]
        for w, v in part:
            sums += [(sw + w, sv + v) for sw, sv in sums]
        return sums

    right_sums = [(w, v) for w, v in subsets(right) if w <= W]
    right_sums.sort()
    # Keep, per weight, only the best value seen so far: weights rise and
    # values rise with them, so a binary search finds the best right half
    # for any remaining capacity.
    weights = []
    values = []
    best = -1
    for w, v in right_sums:
        if v > best:
            weights.append(w)
            values.append(v)
            best = v
    ans = 0
    for w, v in subsets(left):
        if w > W:
            continue
        i = bisect.bisect_right(weights, W - w) - 1
        if i >= 0 and v + values[i] > ans:
            ans = v + values[i]
    return ans


def solve_one(items, W):
    """Exact max value for one case; items is a list of (weight, value)."""
    usable = [(w, v) for w, v in items if w <= W and v > 0]
    if not usable:
        return 0
    total_w = 0
    total_v = 0
    for w, v in usable:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v
    n = len(usable)
    cost_cap = n * W
    cost_val = n * total_v
    if cost_cap <= CAP and cost_cap <= cost_val:
        return dp_capacity(usable, W)
    if cost_val <= CAP:
        return dp_value(usable, W, total_v)
    if n <= 30:
        return meet_in_middle(usable, W)
    # Unreachable under the stated bounds; fall back to the cheaper DP
    # rather than fail.
    return dp_capacity(usable, W) if cost_cap <= cost_val else dp_value(usable, W, total_v)


def main():
    in_dir = os.environ.get("KNAPSACK_INPUT_DIR", "/input")
    out_dir = os.environ.get("KNAPSACK_OUTPUT_DIR", "/output")
    names = [name for name in os.listdir(in_dir) if name.endswith(".in")]
    in_path = os.path.join(in_dir, names[0])
    out_path = os.path.join(out_dir, names[0][:-3] + ".out")
    data = list(map(int, open(in_path, "rb").read().split()))
    pos = 0
    t = data[pos]
    pos += 1
    answers = []
    for _ in range(t):
        n = data[pos]
        w_cap = data[pos + 1]
        pos += 2
        items = []
        for _ in range(n):
            items.append((data[pos], data[pos + 1]))
            pos += 2
        answers.append(solve_one(items, w_cap))
    os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w") as f:
        f.write("\n".join(map(str, answers)) + "\n")


if __name__ == "__main__":
    main()
