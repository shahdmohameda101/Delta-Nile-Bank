"""Decision Matrix (Weighted Scoring Model) - terminal version + reusable functions.

Works with RAW data (cost in M EGP, time in months, ratings 1-10, ...):
  1. Each criterion is marked as benefit (higher is better) or cost (lower is better).
  2. Every column is normalized to 0-1 (min-max), so different units can be added.
  3. Weights are normalized so that they sum to 1.
  4. Total = sum(normalized value x normalized weight); highest total wins.

NumPy does the calculations and Pandas holds the tables.

For an interface (e.g. Streamlit) call ONE function:
    out = run_decision_matrix(criteria, options, weights, types, values)
It validates the input and returns a dict with:
    "norm"        normalized matrix (DataFrame, 0-1, 1 = best)
    "weights"     normalized weights (Series, sum = 1)
    "result"      weighted matrix + TOTAL + Rank (DataFrame)
    "best"        (best_total, [names of the best option(s)])
    "explanation" list of sentences explaining the recommendation
Invalid input raises ValueError with a clear message.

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


def normalize(criteria, options, types, values):
    """
    Min-max normalization of the raw values matrix.
      benefit: (x - min) / (max - min)
      cost:    (max - x) / (max - min)
    A criterion where all options are equal gets 1 for everyone
    (it does not separate the options).
    Returns a DataFrame (rows = options, columns = criteria) with values in 0..1.
    """
    validate_inputs(criteria, options, None, types, values)
    v = np.array(values, dtype=float)
    mins = v.min(axis=0)
    ranges = v.max(axis=0) - mins
    const = ranges == 0              # columns where every value is equal
    ranges[const] = 1                # avoid dividing by zero
    norm = (v - mins) / ranges       # benefit formula for every column
    for j, t in enumerate(types):
        if t == COST:
            norm[:, j] = 1 - norm[:, j]
    norm[:, const] = 1.0             # equal in a criterion = same score for all
    return pd.DataFrame(norm, index=options, columns=criteria)


def calculate(criteria, options, weights, types, values):
    """
    criteria: list of criteria names
    options:  list of options (alternatives) names
    weights:  list of weights, one per criterion (any scale, e.g. 25 or 0.25)
    types:    list of "benefit" / "cost", one per criterion
    values:   raw values; one row per option, one value per criterion

    Returns a DataFrame: rows = options, columns = criteria
    (each cell = normalized value x normalized weight), plus TOTAL and Rank.
    TOTAL keeps full precision; round only when displaying.
    """
    validate_inputs(criteria, options, weights, types, values)
    norm = normalize(criteria, options, types, values)
    w = np.array(weights, dtype=float)
    w = w / w.sum()                                  # weights now sum to 1
    weighted = norm.values * w

    df = pd.DataFrame(weighted, index=options, columns=criteria)
    df["TOTAL"] = weighted.sum(axis=1)
    df["Rank"] = df["TOTAL"].round(10).rank(ascending=False, method="min").astype(int)
    return df


def find_best(df):
    """Returns (best_total, list_of_best_option_names). Handles ties."""
    best_total = df["TOTAL"].max()
    winners = df.index[np.isclose(df["TOTAL"], best_total)].tolist()
    return best_total, winners


def explain(df, norm, weights):
    """
    Returns a list of sentences explaining the recommended decision.
    df: result of calculate();  norm: result of normalize();  weights: raw weights.
    """
    best_total, winners = find_best(df)
    if len(winners) > 1:
        return [f"There is a tie between {' and '.join(winners)} "
                f"(total {best_total:.4f}), so other factors should decide."]

    winner = winners[0]
    criteria = list(norm.columns)
    w = pd.Series(np.array(weights, dtype=float) / np.sum(weights), index=criteria)

    contrib = df.loc[winner, criteria].sort_values(ascending=False)
    lines = [f"{winner} has the highest weighted total ({best_total:.4f}).",
             f"Its strongest contributions come from: {', '.join(contrib.index[:2])}."]

    # weakest = the criterion where it loses the most weighted score
    shortfall = (1 - norm.loc[winner, criteria]) * w
    if shortfall.max() > 1e-12:
        weakest = shortfall.idxmax()
        lines.append(f"Its biggest weakness is {weakest} "
                     f"(normalized score {norm.loc[winner, weakest]:.2f}, "
                     f"weight {w[weakest] * 100:.0f}%), where it loses the most weighted score.")
    else:
        lines.append("It is the best option on every criterion.")

    ordered = df["TOTAL"].sort_values(ascending=False)
    lines.append(f"It leads the runner-up, {ordered.index[1]}, "
                 f"by {ordered.iloc[0] - ordered.iloc[1]:.4f}.")
    return lines


def run_decision_matrix(criteria, options, weights, types, values):
    """One call for the interface: validates, calculates and explains."""
    validate_inputs(criteria, options, weights, types, values)
    norm = normalize(criteria, options, types, values)
    w = np.array(weights, dtype=float)
    w = pd.Series(w / w.sum(), index=criteria)
    result = calculate(criteria, options, weights, types, values)
    return {
        "norm": norm,
        "weights": w,
        "result": result,
        "best": find_best(result),
        "explanation": explain(result, norm, weights),
    }


# ---------------- Terminal input helpers ----------------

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
    """Reads a name; empty -> default; duplicates and reserved names are rejected."""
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


# ---------------- Terminal output ----------------

def show(title, df):
    print(f"\n{title}")
    print(df.to_string())


def print_explanation():
    print("\nHow it works:")
    print("  1. Normalize each column to 0-1 (cost: lower is better, benefit: higher is better).")
    print("  2. Normalize the weights so they sum to 1.")
    print("  3. Multiply each normalized value by its weight and add them to get TOTAL.")
    print("  4. Rank the options: the highest TOTAL is the best choice.")


# ---------------- Main (terminal only) ----------------

def main():
    print("=== Decision Matrix (Weighted Scoring Model) ===\n")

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

    out = run_decision_matrix(criteria, options, weights, types, values)
    result = out["result"]

    show("Criteria:", pd.DataFrame(
        {"Type": types, "Weight": weights, "Normalized weight": out["weights"].round(4)},
        index=criteria))
    show("Raw data:", pd.DataFrame(values, index=options, columns=criteria))
    show("Normalized matrix (0-1, 1 = best):", out["norm"].round(3))
    show("Weighted matrix (normalized value x normalized weight):", result.round(4))
    show("Ranking of Alternatives:",
         result[["TOTAL", "Rank"]].sort_values("Rank").round(4))

    print()
    for i, line in enumerate(out["explanation"]):
        print(("Answer: " if i == 0 else "  ") + line)
    print_explanation()


if __name__ == "__main__":
    main()