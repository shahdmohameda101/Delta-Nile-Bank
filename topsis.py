"""TOPSIS (Technique for Order Preference by Similarity to Ideal Solution)
- terminal version.

Works with RAW data (cost in M EGP, time in months, ratings 1-10, ...):
  1. Each criterion is marked as benefit (higher is better) or cost (lower is better).
  2. Normalize: r = x / sqrt(sum of squares of the column).
  3. Weights are normalized to sum 1, then v = weight x r.
  4. Dream A+ (best value of each column) and nightmare A- (worst value).
  5. S+ = distance to the dream, S- = distance to the nightmare.
  6. C = S- / (S+ + S-); the highest C is the best choice.

NumPy does the calculations and Pandas holds the tables.
The logic (topsis / find_best / explain) is separate from the
input and printing code, so it can be reused by another interface.

Install:  pip install pandas numpy
"""

import math

import numpy as np
import pandas as pd

BENEFIT = "benefit"
COST = "cost"
RESERVED = ("TOTAL", "Rank")


# ---------------- Core logic (no input/print here) ----------------

def validate_inputs(criteria, options, weights, types, values):
    """Raises ValueError with a clear message if the input is not usable.
    Pass weights=None to skip the weights checks (used by normalize)."""
    if len(options) < 2:
        raise ValueError("At least two options are required.")
    if len(criteria) < 2:
        raise ValueError("At least two criteria are required.")
    if len(set(criteria)) != len(criteria) or len(set(options)) != len(options):
        raise ValueError("Criteria names and option names must be unique.")
    if any(not str(n).strip() for n in list(criteria) + list(options)):
        raise ValueError("Names cannot be empty.")
    if any(c in RESERVED for c in criteria):
        raise ValueError("'TOTAL' and 'Rank' are reserved names.")
    if len(types) != len(criteria):
        raise ValueError("Types must match the number of criteria.")
    if any(t not in (BENEFIT, COST) for t in types):
        raise ValueError("Each type must be 'benefit' or 'cost'.")

    if weights is not None:
        if len(weights) != len(criteria):
            raise ValueError("Weights must match the number of criteria.")
        try:
            w = np.array(weights, dtype=float)
        except (TypeError, ValueError):
            raise ValueError("Weights must be numbers.")
        if not np.all(np.isfinite(w)) or (w < 0).any() or w.sum() <= 0:
            raise ValueError("Weights must be non-negative numbers with a total above 0.")

    try:
        v = np.array(values, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("Every option needs a valid number for every criterion.")
    if v.shape != (len(options), len(criteria)) or not np.isfinite(v).all():
        raise ValueError("Every option needs a valid number for every criterion.")


def topsis(criteria, options, weights, types, values):
    """
    criteria: list of criteria names
    options:  list of options (alternatives) names
    weights:  list of weights, one per criterion (any scale, e.g. 25 or 0.25)
    types:    list of "benefit" / "cost", one per criterion
    values:   raw values; one row per option, one value per criterion

    Returns a dict with one pandas object per step (matrix, divisors, normalized,
    weights, weighted, ideal, result). "result" has S+, S-, C and Rank.
    """
    validate_inputs(criteria, options, weights, types, values)
    x = np.array(values, dtype=float)
    w = np.array(weights, dtype=float)
    w = w / w.sum()                                   # weights now sum to 1
    is_benefit = np.array([t == BENEFIT for t in types])

    # Step 2: Normalize
    divisors = np.sqrt((x ** 2).sum(axis=0))
    divisors[divisors == 0] = 1                       # all-zero column -> no division by zero
    r = x / divisors

    # Step 3: Weight
    v = r * w

    # Step 4: Dream (A+) and nightmare (A-)
    ideal = np.where(is_benefit, v.max(axis=0), v.min(axis=0))
    anti = np.where(is_benefit, v.min(axis=0), v.max(axis=0))

    # Step 5: Distances
    s_plus = np.sqrt(((v - ideal) ** 2).sum(axis=1))
    s_minus = np.sqrt(((v - anti) ** 2).sum(axis=1))

    # Step 6: Closeness
    total = s_plus + s_minus
    total[total == 0] = 1                             # all options equal -> C = 0
    c = s_minus / total

    result = pd.DataFrame({"S+": s_plus, "S-": s_minus, "C": c}, index=options)
    result["Rank"] = result["C"].round(10).rank(ascending=False, method="min").astype(int)

    return {
        "matrix": pd.DataFrame(x, index=options, columns=criteria),
        "divisors": pd.Series(divisors, index=criteria),
        "normalized": pd.DataFrame(r, index=options, columns=criteria),
        "weights": pd.Series(w, index=criteria),
        "weighted": pd.DataFrame(v, index=options, columns=criteria),
        "ideal": pd.DataFrame([ideal, anti], index=["A+ (dream)", "A- (nightmare)"],
                              columns=criteria),
        "result": result,
    }


def find_best(result):
    """Returns (best_C, list_of_best_option_names). Handles ties."""
    best_c = result["C"].max()
    winners = result.index[np.isclose(result["C"], best_c)].tolist()
    return best_c, winners


def explain(res):
    """
    Returns a list of sentences explaining the recommended decision.
    res: result of topsis().
    """
    result, weighted, ideal = res["result"], res["weighted"], res["ideal"]
    best_c, winners = find_best(result)
    if len(winners) > 1:
        return [f"There is a tie between {' and '.join(winners)} "
                f"(C = {best_c:.3f}), so other factors should decide."]

    winner = winners[0]
    s_plus, s_minus = result.loc[winner, "S+"], result.loc[winner, "S-"]
    lines = [f"{winner} has the highest closeness C = S- / (S+ + S-) = {best_c:.3f} "
             f"(S+ = {s_plus:.4f}, S- = {s_minus:.4f})."]

    best_on = [c for c in weighted.columns
               if np.isclose(weighted.loc[winner, c], ideal.loc["A+ (dream)", c])]
    worst_on = [c for c in weighted.columns
                if np.isclose(weighted.loc[winner, c], ideal.loc["A- (nightmare)", c])]
    if best_on:
        lines.append(f"It has the best value on: {', '.join(best_on)}.")
    if worst_on:
        lines.append(f"It has the worst value on: {', '.join(worst_on)}, "
                     f"but its other criteria make up for it.")

    # biggest weakness = criterion where it is farthest from the dream A+
    gap = (weighted.loc[winner] - ideal.loc["A+ (dream)"]).abs()
    if gap.max() > 1e-12:
        lines.append(f"Its biggest weakness is {gap.idxmax()}, "
                     f"where it is farthest from the dream value.")

    ordered = result["C"].sort_values(ascending=False)
    runner = ordered.index[1]
    lines.append(f"It leads the runner-up, {runner}, by {ordered.iloc[0] - ordered.iloc[1]:.4f}.")
    return lines


def run_topsis(criteria, options, weights, types, values):
    """One call for the interface: validates, calculates and explains."""
    res = topsis(criteria, options, weights, types, values)
    res["best"] = find_best(res["result"])
    res["explanation"] = explain(res)
    return res


# ---------------- Input helpers ----------------

def read_number(prompt, min_value=None, max_value=None, as_int=False):
    while True:
        text = input(prompt).strip()
        try:
            value = int(text) if as_int else float(text)
        except ValueError:
            print("  ! Please enter a valid number.")
            continue
        if not math.isfinite(value):
            print("  ! Please enter a valid number.")
            continue
        if min_value is not None and value < min_value:
            print(f"  ! The value must be at least {min_value}.")
            continue
        if max_value is not None and value > max_value:
            print(f"  ! The value must be at most {max_value}.")
            continue
        if not as_int and value == int(value):
            value = int(value)
        return value


def read_name(prompt, default, used):
    """Reads a name; empty -> default; duplicates are rejected."""
    while True:
        text = input(prompt).strip() or default
        if text in used:
            print(f"  ! '{text}' is already used. Please choose a different name.")
            continue
        if text in RESERVED:
            print(f"  ! '{text}' is a reserved name. Please choose a different name.")
            continue
        return text


def read_type(prompt):
    while True:
        text = input(prompt).strip().lower()
        if text in ("b", "benefit"):
            return BENEFIT
        if text in ("c", "cost"):
            return COST
        print("  ! Please type b (benefit) or c (cost).")


# ---------------- Output ----------------

def show(title, table, decimals=4):
    print(f"\n{title}")
    print(table.to_string(float_format=lambda x: f"{x:.{decimals}f}"))


def print_steps(types, res):
    info = pd.DataFrame({"Type": types, "Normalized weight": res["weights"].values},
                        index=res["weights"].index)
    show("Step 1: Criteria and raw data (decision matrix)", info, 3)
    show("", res["matrix"], 2)
    show("Step 2a: Divider of each column = sqrt(sum of squares)",
         res["divisors"].to_frame("Divider"), 3)
    show("Step 2b: Normalized matrix  r = x / divider", res["normalized"], 3)
    show("Step 3: Weighted matrix  v = weight x r", res["weighted"], 4)
    show("Step 4: Dream (A+) and nightmare (A-)", res["ideal"], 4)
    show("Step 5 & 6: Distances S+, S- and closeness C", res["result"], 4)


def print_ranking(result):
    show("Ranking of Alternatives:", result[["C", "Rank"]].sort_values("Rank"), 3)


def print_answer(res):
    print()
    for i, line in enumerate(explain(res)):
        print(("Answer: " if i == 0 else "  ") + line)


def print_explanation():
    print("\nHow it works:")
    print("  1. Mark each criterion as benefit (higher is better) or cost (lower is better).")
    print("  2. Normalize each column: divide by the square root of its sum of squares.")
    print("  3. Normalize the weights to sum 1 and multiply them by the normalized values.")
    print("  4. Dream A+ = best value of each column; nightmare A- = worst value.")
    print("  5. S+ = distance to the dream; S- = distance to the nightmare.")
    print("  6. C = S- / (S+ + S-). The highest C is the best choice.")


# ---------------- Main ----------------

def main():
    print("=== TOPSIS (Similarity to the Ideal Solution) ===\n")

    n_criteria = read_number("Number of criteria: ", min_value=2, as_int=True)
    n_options = read_number("Number of options: ", min_value=2, as_int=True)

    print("\n-- Criteria: name, weight, type --")
    while True:
        criteria, weights, types = [], [], []
        for j in range(n_criteria):
            criteria.append(read_name(f"Name of criterion {j + 1}: ", f"Criterion {j + 1}", criteria))
            weights.append(read_number(f"  Weight of '{criteria[j]}': ", min_value=0))
            types.append(read_type(f"  Type of '{criteria[j]}' (b = benefit / higher is better, "
                                   f"c = cost / lower is better): "))
        if sum(weights) > 0:
            break
        print("  ! All weights are zero. Please enter the criteria again.\n")

    print("\n-- Options names --")
    options = []
    for i in range(n_options):
        options.append(read_name(f"Name of option {i + 1}: ", f"Option {i + 1}", options))

    print("\n-- Values (raw data, e.g. cost in M EGP, time in months) --")
    values = []
    for i in range(n_options):
        values.append([read_number(f"Value of {options[i]} on '{criteria[j]}': ")
                       for j in range(n_criteria)])

    res = run_topsis(criteria, options, weights, types, values)
    print_steps(types, res)
    print_ranking(res["result"])
    print_answer(res)
    print_explanation()


if __name__ == "__main__":
    main()
