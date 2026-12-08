"""Decision Matrix (Weighted Scoring Model) - terminal version.

Uses NumPy for the calculations and Pandas for the results table.
The logic (calculate / find_best) is separate from input and printing,
so it can be reused later by the Streamlit interface.

Install:  pip install pandas numpy
"""

import numpy as np
import pandas as pd


# ---------------- Core logic (no input/print here) ----------------

def calculate(criteria, options, weights, scores):
    """
    criteria: list of criteria names
    options:  list of options (alternatives) names
    weights:  list of weights, one per criterion
    scores:   list of rows, one per option; each row has one score per criterion

    Returns a pandas DataFrame: rows = options, columns = criteria
    (each cell = score x weight), plus TOTAL and Rank columns.
    """
    w = np.array(weights, dtype=float)
    s = np.array(scores, dtype=float)

    weighted = s * w                 # score x weight for every cell
    totals = weighted.sum(axis=1)    # sum of each row

    df = pd.DataFrame(weighted, index=options, columns=criteria)
    df["TOTAL"] = totals
    df["Rank"] = df["TOTAL"].rank(ascending=False, method="min").astype(int)
    return df


def find_best(df):
    """Returns (best_total, list_of_best_option_names). Handles ties."""
    best_total = df["TOTAL"].max()
    winners = df.index[df["TOTAL"] == best_total].tolist()
    return best_total, winners


# ---------------- Input helpers ----------------

def read_number(prompt, min_value=None, max_value=None, as_int=False):
    while True:
        text = input(prompt).strip()
        try:
            value = int(text) if as_int else float(text)
        except ValueError:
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


def read_name(prompt, default):
    text = input(prompt).strip()
    return text if text else default


def fmt(x):
    return str(int(x)) if float(x) == int(x) else f"{x:g}"


# ---------------- Output ----------------

def print_table(criteria, options, weights, scores, df):
    """Prints the solution table in the form  score x weight = result."""
    name_w = max(len("Weights"), *(len(o) for o in options))
    col_w = []
    for j, c in enumerate(criteria):
        cells = [c, fmt(weights[j])]
        for i in range(len(options)):
            cells.append(f"{fmt(scores[i][j])}x{fmt(weights[j])} = {fmt(df.iloc[i, j])}")
        col_w.append(max(len(x) for x in cells))
    total_w = max(len("TOTAL"), *(len(fmt(t)) for t in df["TOTAL"]))

    def line(first, cells, total):
        parts = [first.ljust(name_w)]
        parts += [cell.center(col_w[j]) for j, cell in enumerate(cells)]
        parts.append(total.center(total_w))
        return " | ".join(parts)

    header = line("Option", criteria, "TOTAL")
    sep = "-" * len(header)
    print()
    print(sep)
    print(header)
    print(sep)
    print(line("Weights", [fmt(w) for w in weights], ""))
    print(sep)
    for i, opt in enumerate(options):
        cells = [
            f"{fmt(scores[i][j])}x{fmt(weights[j])} = {fmt(df.iloc[i, j])}"
            for j in range(len(criteria))
        ]
        print(line(opt, cells, fmt(df["TOTAL"].iloc[i])))
    print(sep)


def print_ranking(df):
    ranking = df[["TOTAL", "Rank"]].sort_values("Rank")
    print("\nRanking of Alternatives:")
    print(ranking.to_string())


def print_answer(df):
    best_total, winners = find_best(df)
    print()
    if len(winners) == 1:
        print(f"Answer: Choose {winners[0]}, "
              f"because it has the highest weighted total ({fmt(best_total)}).")
    else:
        names = " and ".join(winners)
        print(f"Answer: There is a tie between {names}, "
              f"each with the highest weighted total ({fmt(best_total)}).")


def print_explanation():
    print("\nHow it works:")
    print("  1. Multiply each score by the weight of its criterion.")
    print("  2. Add the results of each option to get its TOTAL.")
    print("  3. Rank the options: the highest TOTAL is the best choice.")


# ---------------- Main ----------------

def main():
    print("=== Decision Matrix (Weighted Scoring Model) ===\n")

    n_criteria = read_number("Number of criteria: ", min_value=1, as_int=True)
    n_options = read_number("Number of options: ", min_value=2, as_int=True)

    print("\n-- Criteria names and weights --")
    criteria, weights = [], []
    for j in range(n_criteria):
        criteria.append(read_name(f"Name of criterion {j + 1}: ", f"Criterion {j + 1}"))
        weights.append(read_number(f"  Weight of '{criteria[j]}': ", min_value=0))

    print("\n-- Options names --")
    options = []
    for i in range(n_options):
        options.append(read_name(f"Name of option {i + 1}: ", f"Option {i + 1}"))

    min_score = read_number("\nMinimum score on your scale (e.g. 1): ")
    max_score = read_number("Maximum score on your scale (e.g. 5): ", min_value=min_score)

    print("\n-- Scores --")
    scores = []
    for i in range(n_options):
        row = []
        for j in range(n_criteria):
            row.append(
                read_number(
                    f"Score of {options[i]} on '{criteria[j]}': ",
                    min_value=min_score,
                    max_value=max_score,
                )
            )
        scores.append(row)

    df = calculate(criteria, options, weights, scores)
    print_table(criteria, options, weights, scores, df)
    print_ranking(df)
    print_answer(df)
    print_explanation()


if __name__ == "__main__":
    main()