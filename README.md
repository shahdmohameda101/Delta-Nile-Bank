# Alignex — Decision Support System

A general-purpose, web-based Decision Support System (DSS) that helps an organization choose between competing alternatives using two multi-criteria decision-making techniques: the **Weighted Decision Matrix** and **TOPSIS**. Enter your own alternatives, criteria, weights and data for any decision, and the system ranks the options, compares both methods side by side, and explains the recommendation in plain language.

The app ships with a ready-made demonstration case (a bank selecting a Core Banking platform), but nothing in it is specific to that case: any decision with alternatives and measurable criteria can be entered and solved.

**Live demo:** https://delta-nile-bank-brmmsp4t44dnzxtwwl7zrn.streamlit.app/

> Course project — Decision Support Systems, 2026–2027.

---

## Demonstration Case: Core Banking Platform Selection

The built-in example (loaded with *Load Example*) is a vendor-selection problem solved with both techniques. **Delta Nile Bank** is a mid-size private bank in Egypt with 45 branches and about 600,000 customers. Its legacy core system supports neither mobile banking nor instant payments, and it limits growth. The bank must select **one new Core Banking platform** and commit to it for **five years**.

Four vendors are evaluated against six criteria:

| Criterion | Type | Weight | Why it matters |
|---|---|---|---|
| Security | Benefit | 25% | The bank is responsible for customers' money and data |
| Cost (M EGP) | Cost | 20% | Limited budget |
| Scalability | Benefit | 15% | Must support digital growth |
| Risk | Cost | 15% | Failed implementations are expensive |
| Expected Profit (M EGP/yr) | Benefit | 15% | Return on the investment |
| Implementation Time (months) | Cost | 10% | A delay of a couple of months is tolerable |

> The company, vendor names and figures are fictional and used for demonstration only. Use *Start Blank* to enter a different decision.

## Features

- **Guided four-step workflow:** Problem Definition → Choose Methods → Data Input → Results & Recommendation.
- **Fully dynamic:** add, remove or rename alternatives and criteria, change weights and raw values, and every result recalculates from scratch. Nothing is hard-coded.
- **Two techniques on the same problem**, so the result can be cross-checked rather than taken from a single method.
- **Handles disagreement:** when the two methods recommend different options, the app says so and explains why.
- **Transparent calculations:** normalized weights, normalized matrices, ideal solutions, distances and rankings are all available in a "Detailed Calculations" panel.
- **Plain-language explanation** of each recommendation (strongest contributions, biggest weakness, margin over the runner-up).
- **Interactive charts** (Plotly): overall score comparison and per-criterion contributions.
- **Input validation** with clear error messages: at least two alternatives and two criteria, unique non-empty names, non-negative weights with a positive total, and numeric values only.
- **Load Example / Start Blank** to demo instantly or start a new decision from scratch.

## Decision Techniques

### 1. Weighted Decision Matrix
1. Mark each criterion as *benefit* (higher is better) or *cost* (lower is better).
2. Normalize every column to 0–1 with min-max scaling, so different units can be combined.
3. Normalize the weights so they sum to 1.
4. `TOTAL = Σ (normalized value × normalized weight)`. The highest total wins.

### 2. TOPSIS
1. Vector-normalize each column: `r = x / √(Σx²)`.
2. Apply the normalized weights: `v = w × r`.
3. Determine the ideal best solution **A⁺** and ideal worst solution **A⁻** for each criterion.
4. Compute the Euclidean distances **S⁺** (to A⁺) and **S⁻** (to A⁻).
5. Closeness `C = S⁻ / (S⁺ + S⁻)`. The highest C wins.

### Why use both?
The Decision Matrix is a linear model: a strong score on heavily weighted criteria can offset a weakness elsewhere. TOPSIS measures geometric distance from the ideal, so a severe weakness on one criterion is penalized more. When both methods agree, the recommendation is robust. When they disagree, the options are close and the decision-maker should look at the trade-offs, which the app surfaces.

## Sample Results (demonstration case)

| Rank | Decision Matrix (TOTAL) | TOPSIS (C) |
|---|---|---|
| 1 | CloudBank 360 — 0.6419 | CloudBank 360 — 0.5692 |
| 2 | Global Bank Suite — 0.5200 | LocalSoft — 0.5408 |
| 3 | RegionalCore — 0.4791 | RegionalCore — 0.5130 |
| 4 | LocalSoft — 0.4500 | Global Bank Suite — 0.4428 |

Both methods recommend **CloudBank 360**. They differ on the rest of the order: Global Bank Suite is the strongest on security and profit but also the most expensive, slowest and riskiest, which the Decision Matrix offsets and TOPSIS penalizes.

## Tech Stack

- **Python 3**
- **Streamlit:** web interface and state management
- **Pandas & NumPy:** data handling and calculations
- **Plotly:** interactive charts

## Project Structure

```
├── app.py              # Streamlit interface (4-step workflow, charts, explanations)
├── decision_matrix.py  # Weighted Decision Matrix: validation, calculation, explanation
├── topsis.py           # TOPSIS: validation, calculation, explanation
├── requirements.txt    # Dependencies
└── README.md
```

The calculation modules contain no interface code. Each exposes a single entry point (`run_decision_matrix(...)` and `run_topsis(...)`) that validates the input and returns the result tables, the best option(s) and an explanation. Both modules also run on their own in the terminal (`python decision_matrix.py`, `python topsis.py`).

## Run Locally

```bash
git clone <repository-url>
cd <repository-folder>
python -m venv venv
venv\Scripts\activate        # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

`requirements.txt`:
```
streamlit
pandas
numpy
plotly
```

## How to Use

1. **Problem Definition:** describe the decision and list at least two alternatives (or click *Load Example*).
2. **Choose Methods:** select Decision Matrix, TOPSIS, or both (recommended).
3. **Data Input:** define criteria (type and weight), then enter the raw value of each alternative on each criterion.
4. **Results & Recommendation:** review the recommended alternative, rankings, charts, explanations and detailed calculations.

## Limitations

- Weights are subjective inputs; results are only as good as the weights and data provided.
- Min-max normalization is sensitive to extreme values.
- No sensitivity analysis or uncertainty modeling yet.
- The tool supports a decision; it does not replace expert judgment.

## Possible Extensions

- Sensitivity analysis on the weights.
- Additional techniques (AHP, decision trees, simulation).
- Export of results to PDF or Excel.

## Team

- Salma Tarek Mohy Eldin
- Roaa Amin Ibrahim
- Shahd Mohamed Ali
- Mariam Mohamed Abdelrazek
- Rwan Harby Radwan
- Nereen Mahmoud Ahmed

* Alexandria University / Faculty of Business [MIS Department]  — [Course name: Decision Support System], 2026–2027.*
