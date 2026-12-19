import streamlit as st
import numpy as np
import pandas as pd
from decision_matrix import run_decision_matrix
from topsis import run_topsis
from ahp import build_matrix, run_ahp
import plotly.graph_objects as go

# Saaty scale options for AHP pairwise comparisons
SAATY_OPTIONS = [9, 7, 5, 3, 1, 1 / 3, 1 / 5, 1 / 7, 1 / 9]
SAATY_WORDS = {9: "extremely", 7: "very strongly", 5: "strongly", 3: "moderately"}
WEIGHT_MODES = ["Enter manually", "Derive with AHP"]


def saaty_label(v, a, b):
    """Readable label for a Saaty value comparing criterion a against criterion b."""
    if v == 1:
        return "Equally important"
    if v > 1:
        return f"{a} is {SAATY_WORDS[round(v)]} more important"
    return f"{b} is {SAATY_WORDS[round(1 / v)]} more important"


st.set_page_config(
    page_title="Alignex — Decision Support System",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load fonts and apply index_v3.html elevated card & sidebar styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=Manrope:wght@600;700;800&display=swap');

html, body, p, label, input, textarea, .stMarkdown {
    font-family: 'IBM Plex Sans', sans-serif;
}
[data-testid="stAppViewContainer"] {
    background-color: #F2F5FA;
}
h1, h2, h3 {
    font-family: 'Manrope', sans-serif !important;
    color: #0B2545;
}

/* Hide anchor link icon next to headings */
[data-testid="stHeaderActionElements"] {
    display: none !important;
}

/* Elevated white cards with top accent bar and soft shadow */
[class*="st-key-card_"] {
    background-color: #FFFFFF !important;
    border: 1.5px solid #D0DCF0 !important;
    border-top: 4px solid #1F4FD1 !important;
    border-radius: 16px !important;
    padding: 22px 26px !important;
    box-shadow: 0 8px 24px rgba(11, 37, 69, 0.08) !important;
    margin-bottom: 18px !important;
}

/* Clear accent bar on card subheaders */
[class*="st-key-card_"] h3,
[class*="st-key-card_"] h2 {
    font-size: 21px !important;
    font-weight: 800 !important;
    color: #0B2545 !important;
    border-left: 4px solid #1F4FD1;
    padding-left: 12px;
    margin-bottom: 12px !important;
}

/* Sidebar styling: spacious, readable navigation */
[data-testid="stSidebar"] {
    background-color: #0B2545;
}
[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] > label {
    font-size: 13px !important;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    color: #9BB0CE !important;
    margin-bottom: 8px !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {
    gap: 8px;
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label {
    background-color: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 10px;
    padding: 10px 14px !important;
    font-size: 15px !important;
    font-weight: 500 !important;
    transition: background-color 0.2s ease;
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:hover {
    background-color: rgba(255, 255, 255, 0.12);
}

/* Step hero banner */
.step-hero {
    background-color: #0B2545;
    color: #FFFFFF;
    padding: 24px 30px;
    border-radius: 16px;
    margin-bottom: 22px;
    box-shadow: 0 8px 24px rgba(11, 37, 69, 0.12);
}
.step-badge {
    display: inline-block;
    background-color: #52B596;
    color: #06281E;
    font-family: 'Manrope', sans-serif;
    font-weight: 700;
    font-size: 13px;
    padding: 4px 12px;
    border-radius: 99px;
    margin-bottom: 10px;
}
.step-hero h1 {
    color: #FFFFFF !important;
    margin: 0 0 6px 0;
    font-size: 28px;
}
.step-hero p {
    color: #BCC9DE;
    margin: 0;
    font-size: 15px;
}
</style>
""", unsafe_allow_html=True)

# Helper functions to load example or start blank
def load_example():
    st.session_state.company = "Delta Nile Bank"
    st.session_state.decision_title = "Choose a new Core Banking platform"
    st.session_state.problem_desc = (
        "5-year commitment. The platform must support mobile banking, "
        "instant payments, and growth across 45 branches and 600,000+ customers."
    )
    st.session_state.alternatives = pd.DataFrame([
        {"Alternative Name": "Global Bank Suite", "Description": "Enterprise platform with strong security"},
        {"Alternative Name": "RegionalCore",      "Description": "Balanced regional system"},
        {"Alternative Name": "CloudBank 360",     "Description": "Cloud-native for fast digital growth"},
        {"Alternative Name": "LocalSoft",         "Description": "Budget-friendly local vendor"},
    ])
    st.session_state.alternatives_input = st.session_state.alternatives.copy()
    st.session_state.pop("alts_editor", None)

def start_blank():
    st.session_state.company = ""
    st.session_state.decision_title = ""
    st.session_state.problem_desc = ""
    st.session_state.alternatives = pd.DataFrame([
        {"Alternative Name": "", "Description": ""},
        {"Alternative Name": "", "Description": ""},
    ])
    st.session_state.alternatives_input = st.session_state.alternatives.copy()
    st.session_state.pop("alts_editor", None)

# Initialize session state defaults
if "step" not in st.session_state:
    st.session_state.step = 1
    load_example()
if "selected_methods" not in st.session_state:
    st.session_state.selected_methods = {"Decision Matrix": True, "TOPSIS": True}

if "criteria" not in st.session_state:
    st.session_state.criteria = pd.DataFrame([
        {"Criterion": "Security",                   "Type": "benefit", "Unit": "score 1-10", "Weight (%)": 25.0},
        {"Criterion": "Cost",                       "Type": "cost",    "Unit": "M EGP",      "Weight (%)": 20.0},
        {"Criterion": "Scalability",                "Type": "benefit", "Unit": "score 1-10", "Weight (%)": 15.0},
        {"Criterion": "Risk",                       "Type": "cost",    "Unit": "score 1-10", "Weight (%)": 15.0},
        {"Criterion": "Expected Profit",            "Type": "benefit", "Unit": "M EGP/yr",   "Weight (%)": 15.0},
        {"Criterion": "Implementation Time",        "Type": "cost",    "Unit": "months",     "Weight (%)": 10.0},
    ])
if "matrix_values" not in st.session_state:
    st.session_state.matrix_values = {
        "Global Bank Suite": {"Security": 9.0, "Cost": 320.0, "Scalability": 9.0,  "Risk": 6.0, "Expected Profit": 140.0, "Implementation Time": 18.0},
        "RegionalCore":      {"Security": 7.0, "Cost": 210.0, "Scalability": 7.0,  "Risk": 4.0, "Expected Profit": 95.0,  "Implementation Time": 12.0},
        "CloudBank 360":     {"Security": 8.0, "Cost": 260.0, "Scalability": 10.0, "Risk": 5.0, "Expected Profit": 130.0, "Implementation Time": 10.0},
        "LocalSoft":         {"Security": 6.0, "Cost": 140.0, "Scalability": 5.0,  "Risk": 3.0, "Expected Profit": 70.0,  "Implementation Time": 8.0},
    }
if "results" not in st.session_state:
    st.session_state.results = None
if "results_ahp" not in st.session_state:
    st.session_state.results_ahp = None
if "ahp_result" not in st.session_state:
    st.session_state.ahp_result = None
if "ahp_pairs" not in st.session_state:
    st.session_state.ahp_pairs = {}          # remembers AHP comparisons between visits to Step 3
if "weights_used" not in st.session_state:
    st.session_state.weights_used = None
if "weight_mode_saved" not in st.session_state:
    st.session_state.weight_mode_saved = WEIGHT_MODES[0]

# ==========================================
# Sidebar: Alignex + Navigation + Summary
# ==========================================
with st.sidebar:
    st.markdown("""
    <div style="display:flex; align-items:center; gap:12px; background:rgba(255,255,255,0.07); border:1px solid rgba(255,255,255,0.16); border-radius:14px; padding:14px 16px; margin-bottom:18px;">
        <div style="width:42px; height:42px; border-radius:11px; background:linear-gradient(135deg, #1F4FD1, #52B596); display:flex; align-items:center; justify-content:center; font-family:'Manrope',sans-serif; font-weight:800; font-size:20px; flex-shrink:0;">
            A
        </div>
        <div>
            <div style="font-family:'Manrope',sans-serif; font-weight:800; font-size:22px; line-height:1.1; letter-spacing:0.4px;">Alignex</div>
            <div style="font-size:12px; opacity:0.78; margin-top:3px;">Decision Support System</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    steps_labels = [
        "01. Problem Definition",
        "02. Choose Methods",
        "03. Data Input",
        "04. Results & Recommendation"
    ]
    selected_step = st.radio(
        "Decision workflow",
        steps_labels,
        index=st.session_state.step - 1
    )
    st.session_state.step = steps_labels.index(selected_step) + 1

    st.write("")
    sidebar_summary = st.empty()

# ==========================================
# Step 01: Problem Definition
# ==========================================
# Sync editor inputs only when outside the active editing step
if st.session_state.step != 1 and "alternatives" in st.session_state:
    st.session_state.alternatives_input = st.session_state.alternatives.copy()
if st.session_state.step != 3:
    if "criteria" in st.session_state:
        st.session_state.criteria_input = st.session_state.criteria.copy()
    st.session_state.pop("matrix_input", None)
if st.session_state.step == 1:
    st.markdown("""
    <div class="step-hero">
        <span class="step-badge">Step 01 of 04</span>
        <h1>Problem Definition</h1>
        <p>Describe the business decision you need to make and list the options you are choosing between.</p>
    </div>
    """, unsafe_allow_html=True)

    b1, b2, _ = st.columns([1.2, 1.2, 4])
    with b1:
        st.button("Load Example", on_click=load_example, use_container_width=True)
    with b2:
        st.button("Start Blank", on_click=start_blank, use_container_width=True)

    with st.container(border=True, key="card_problem"):
        st.subheader("Problem Details")
        c1, c2 = st.columns(2)
        st.session_state.company = c1.text_input(
            "Company / Organization Name",
            value=st.session_state.company,
            placeholder="e.g. Delta Nile Bank"
        )
        st.session_state.decision_title = c2.text_input(
            "Decision Title",
            value=st.session_state.decision_title,
            placeholder="e.g. Choose a new Core Banking platform"
        )
        st.session_state.problem_desc = st.text_area(
            "Problem Description",
            value=st.session_state.problem_desc,
            height=90,
            placeholder="Briefly describe the situation and constraints..."
        )

    with st.container(border=True, key="card_alts"):
        st.subheader(f"Alternatives ({len(st.session_state.alternatives)})")
        st.caption("Add, edit, or remove rows below (at least 2 alternatives required).")
        if "alternatives_input" not in st.session_state:
            st.session_state.alternatives_input = st.session_state.alternatives.copy()

        st.session_state.alternatives = st.data_editor(
            st.session_state.alternatives_input,
            key="alts_editor",
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True
        )

    _, col_next = st.columns([4, 1.3])
    with col_next:
        if st.button("Continue to Choose Methods", type="primary", use_container_width=True):
            valid_alts = st.session_state.alternatives["Alternative Name"].fillna("").str.strip()
            valid_alts = valid_alts[valid_alts != ""]
            if len(valid_alts) < 2:
                st.error("Please enter at least 2 alternatives before continuing.")
            else:
                st.session_state.step = 2
                st.rerun()

# ==========================================
# Step 02: Choose Methods
# ==========================================
elif st.session_state.step == 2:
    st.markdown("""
    <div class="step-hero">
        <span class="step-badge">Step 02 of 04</span>
        <h1>Choose Methods</h1>
        <p>Pick the decision method, or both, that will evaluate your alternatives. You will only be asked for the data your selection needs.</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:
        with st.container(border=True, key="card_dm"):
            st.caption("Method 01")
            st.subheader("Decision Matrix")
            st.session_state.selected_methods["Decision Matrix"] = st.checkbox(
                "Include Decision Matrix",
                value=st.session_state.selected_methods["Decision Matrix"]
            )
            st.write("Scores each alternative as the weighted sum of its normalized criterion values. Transparent and easy to explain.")
            st.markdown("**How it works:**")
            st.markdown(
                "1. Normalize each criterion (0–1 Min-Max)\n"
                "2. Normalize weights to sum to 1\n"
                "3. Multiply normalized values by weights\n"
                "4. Sum into TOTAL and rank from highest to lowest"
            )
            st.caption("Output: Weighted TOTAL score (0 – 1, higher is better)")

    with c2:
        with st.container(border=True, key="card_topsis"):
            st.caption("Method 02")
            st.subheader("TOPSIS")
            st.session_state.selected_methods["TOPSIS"] = st.checkbox(
                "Include TOPSIS",
                value=st.session_state.selected_methods["TOPSIS"]
            )
            st.write("Ranks alternatives by how close they are to an ideal best option and how far from an ideal worst option.")
            st.markdown("**How it works:**")
            st.markdown(
                "1. Vector-normalize the decision matrix\n"
                "2. Apply the normalized criteria weights\n"
                "3. Identify ideal best (A+) and ideal worst (A-)\n"
                "4. Compute closeness C = S- / (S+ + S-)"
            )
            st.caption("Output: Closeness coefficient C (0 – 1, higher is better)")

    st.info("Criteria weights can be entered manually or derived with AHP (pairwise comparisons) in Step 03.")

    active_count = sum(st.session_state.selected_methods.values())
    if active_count == 1:
        st.warning("We recommend selecting both methods so Alignex can cross-check the result.")
    elif active_count == 0:
        st.error("Please select at least one method to continue.")

    col_back, _, col_next = st.columns([1, 3, 1.4])
    with col_back:
        if st.button("Back", use_container_width=True):
            st.session_state.step = 1
            st.rerun()
    with col_next:
        if st.button("Continue to Data Input", type="primary", use_container_width=True, disabled=(active_count == 0)):
            st.session_state.step = 3
            st.rerun()

# ==========================================
# Step 03: Data Input & Run Analysis
# ==========================================
elif st.session_state.step == 3:
    st.session_state.results = None
    st.session_state.results_ahp = None
    st.markdown("""
    <div class="step-hero">
        <span class="step-badge">Step 03 of 04</span>
        <h1>Data Input</h1>
        <p>Define your criteria, set weights, and enter the raw values for each alternative.</p>
    </div>
    """, unsafe_allow_html=True)

    # Criteria & Weights Table
    with st.container(border=True, key="card_criteria"):
        st.subheader("Decision Criteria & Weights")
        st.caption("Benefit = higher is better. Cost = lower is better.")
        if "criteria_input" not in st.session_state:
            st.session_state.criteria_input = st.session_state.criteria.copy()

        st.session_state.criteria = st.data_editor(
            st.session_state.criteria_input,
            key="criteria_editor",
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            column_config={
                "Criterion": st.column_config.TextColumn("Criterion", required=True),
                "Type": st.column_config.SelectboxColumn("Type", options=["benefit", "cost"], required=True),
                "Unit": st.column_config.TextColumn("Unit"),
                "Weight (%)": st.column_config.NumberColumn("Weight (%)", min_value=0.0, max_value=100.0, step=1.0),
            }
        )

        crit_df = st.session_state.criteria.copy()
        crit_df["Criterion"] = crit_df["Criterion"].fillna("").astype(str).str.strip()
        crit_df = crit_df[crit_df["Criterion"] != ""].reset_index(drop=True)

        # Weight source: manual entry or AHP
        weight_mode = st.radio(
            "How do you want to set the weights?",
            WEIGHT_MODES,
            index=WEIGHT_MODES.index(st.session_state.weight_mode_saved),
            horizontal=True,
        )
        st.session_state.weight_mode_saved = weight_mode
        st.session_state.ahp_result = None

        if weight_mode == "Enter manually":
            total_w = float(pd.to_numeric(crit_df["Weight (%)"], errors="coerce").fillna(0).sum())
            st.progress(min(total_w / 100.0, 1.0))
            if abs(total_w - 100.0) < 1e-6:
                st.success(f"Total weight: {total_w:g}% (Balanced)")
            elif total_w > 0:
                st.warning(f"Total weight: {total_w:g}% (Will be scaled automatically to 100%)")
            else:
                st.error("Total weight must be greater than 0%.")
        else:
            ahp_names = crit_df["Criterion"].tolist()
            if len(ahp_names) < 2 or len(set(ahp_names)) != len(ahp_names) or len(ahp_names) > 10:
                st.warning("AHP needs between 2 and 10 criteria with unique names.")
            else:
                st.caption(
                    "For each pair, choose which criterion matters more to the decision and by how much. "
                    "The Weight (%) column above is ignored in AHP mode."
                )
                upper = {}
                n_pairs = len(ahp_names) * (len(ahp_names) - 1) // 2
                with st.expander(f"Pairwise comparisons ({n_pairs})", expanded=True):
                    for i in range(len(ahp_names)):
                        for j in range(i + 1, len(ahp_names)):
                            a, b = ahp_names[i], ahp_names[j]
                            saved = st.session_state.ahp_pairs.get((a, b), 1)
                            if saved not in SAATY_OPTIONS:
                                saved = 1
                            choice = st.select_slider(
                                f"{a}  vs  {b}",
                                options=SAATY_OPTIONS,
                                value=saved,
                                format_func=lambda v, a=a, b=b: saaty_label(v, a, b),
                                key=f"ahp_{a}__{b}",
                            )
                            st.session_state.ahp_pairs[(a, b)] = choice
                            upper[(i, j)] = choice
                ahp = run_ahp(ahp_names, build_matrix(len(ahp_names), upper))
                st.session_state.ahp_result = ahp

                st.markdown("**Derived weights**")
                st.dataframe(
                    (ahp["weights"] * 100).round(1).to_frame("Weight (%)"),
                    use_container_width=True
                )
                if ahp["consistent"]:
                    st.success(f"Consistency ratio = {ahp['CR']:.3f} (acceptable, below 0.10)")
                else:
                    st.warning(
                        f"Consistency ratio = {ahp['CR']:.3f} (above 0.10). "
                        "Your comparisons contradict each other; please revise them."
                    )

    # Build Dynamic Decision Matrix from Alternatives + Criteria
    alt_names = [
        str(x).strip()
        for x in st.session_state.alternatives["Alternative Name"].fillna("").tolist()
        if str(x).strip()
    ]
    crit_names = crit_df["Criterion"].tolist()

    with st.container(border=True, key="card_matrix"):
        st.subheader("Decision Matrix Table")
        st.caption("Enter raw numeric values (e.g., cost in M EGP, time in months, scores 1-10).")

        if len(alt_names) < 2 or len(crit_names) < 2:
            st.warning("Please enter at least 2 alternatives (Step 01) and 2 criteria above.")
            matrix_df = pd.DataFrame()
        else:
            expected_cols = ["Alternative"] + crit_names
            if (
                "matrix_input" not in st.session_state
                or list(st.session_state.matrix_input.columns) != expected_cols
                or list(st.session_state.matrix_input["Alternative"]) != alt_names
            ):
                rows = []
                for alt in alt_names:
                    row = {"Alternative": alt}
                    saved_row = st.session_state.matrix_values.get(alt, {})
                    for c in crit_names:
                        row[c] = float(saved_row.get(c, 0.0))
                    rows.append(row)
                st.session_state.matrix_input = pd.DataFrame(rows)
                st.session_state.pop("matrix_editor", None)

            matrix_df = st.data_editor(
                st.session_state.matrix_input,
                key="matrix_editor",
                use_container_width=True,
                hide_index=True,
                disabled=["Alternative"]
            )

            # Save edited values back to session state
            for _, r in matrix_df.iterrows():
                alt = r["Alternative"]
                st.session_state.matrix_values[alt] = {c: float(r[c]) for c in crit_names}

        if not matrix_df.empty:
            num_cols = [c for c in matrix_df.columns if c != "Alternative"]
            zero_rows = matrix_df.loc[(matrix_df[num_cols] == 0).all(axis=1), "Alternative"].tolist()
            zero_cols = [c for c in num_cols if (matrix_df[c] == 0).all()]
            if zero_rows:
                st.warning(f"All values are 0 for alternative(s): {', '.join(zero_rows)}.")
            if zero_cols:
                st.warning(f"All values are 0 for criterion/criteria: {', '.join(zero_cols)}.")

    # Navigation & Calculate Button
    col_back, _, col_calc = st.columns([1, 2.5, 1.5])
    with col_back:
        if st.button("Back", use_container_width=True):
            st.session_state.step = 2
            st.rerun()
    with col_calc:
        if st.button("Calculate Results", type="primary", use_container_width=True, disabled=matrix_df.empty):
            try:
                using_ahp = st.session_state.weight_mode_saved == "Derive with AHP"
                ahp_res = st.session_state.get("ahp_result")
                if using_ahp:
                    if ahp_res is None:
                        raise ValueError("AHP needs between 2 and 10 criteria with unique names.")
                    weights_list = (ahp_res["weights"].loc[crit_names] * 100).tolist()
                else:
                    weights_list = pd.to_numeric(crit_df["Weight (%)"], errors="coerce").fillna(0).tolist()

                types_list = crit_df["Type"].fillna("benefit").tolist()
                values_list = matrix_df[crit_names].astype(float).values.tolist()

                res_bundle = {}
                if st.session_state.selected_methods.get("Decision Matrix"):
                    res_bundle["dm"] = run_decision_matrix(crit_names, alt_names, weights_list, types_list, values_list)
                if st.session_state.selected_methods.get("TOPSIS"):
                    res_bundle["topsis"] = run_topsis(crit_names, alt_names, weights_list, types_list, values_list)

                # Safety check: both methods must have received exactly the same weights
                if "dm" in res_bundle and "topsis" in res_bundle:
                    if not np.allclose(res_bundle["dm"]["weights"].values,
                                       res_bundle["topsis"]["weights"].values):
                        raise ValueError("The two methods received different weights.")

                w_norm = np.array(weights_list, dtype=float)
                w_norm = w_norm / w_norm.sum()
                st.session_state.weights_used = pd.DataFrame(
                    {"Type": types_list, "Weight (%)": w_norm * 100}, index=crit_names
                )
                st.session_state.weights_source = "AHP" if using_ahp else "Manual"

                st.session_state.results = res_bundle
                st.session_state.results_ahp = ahp_res if using_ahp else None
                st.session_state.step = 4
                st.rerun()
            except Exception as e:
                st.error(f"Input error: {e}")

# ==========================================
# Step 04: Results & Recommendation
# ==========================================
elif st.session_state.step == 4:
    st.markdown("""
    <div class="step-hero">
        <span class="step-badge">Step 04 of 04</span>
        <h1>Results &amp; Recommendation</h1>
        <p>Compare rankings across your selected methods and review the recommended decision.</p>
    </div>
    """, unsafe_allow_html=True)

    results = st.session_state.get("results") or {}
    dm = results.get("Decision Matrix") or results.get("decision_matrix") or results.get("dm")
    tp = results.get("TOPSIS") or results.get("topsis")

    if not dm and not tp:
        st.info("No results calculated yet. Please complete Step 03 and click Calculate Results.")
        if st.button("Go to Data Input", type="primary"):
            st.session_state.step = 3
            st.rerun()
    else:

        # Weights source note
        if st.session_state.get("results_ahp"):
            ahp_cr = st.session_state.results_ahp["CR"]
            st.caption(f"Criteria weights were derived with AHP (consistency ratio = {ahp_cr:.3f}).")
        else:
            st.caption("Criteria weights were entered manually.")

        # Hero recommendation card
        if dm and tp:
            dm_score, dm_winners = dm["best"]
            tp_score, tp_winners = tp["best"]
            if set(dm_winners) == set(tp_winners):
                winner_text = ", ".join(dm_winners)
                st.markdown(f"""
                <div style="background-color:#E5F6EF; border:1.5px solid #088766; border-radius:16px; padding:24px 28px; margin-bottom:20px; box-shadow:0 8px 24px rgba(8,135,102,0.10);">
                    <div style="color:#088766; font-weight:800; font-size:16px; text-transform:uppercase; letter-spacing:0.8px;">Recommended Alternative</div>
                    <h2 style="color:#0B2545; font-size:32px; font-weight:800; margin:8px 0 10px 0;">{winner_text}</h2>
                    <p style="color:#14213A; font-size:15.5px; margin:0;">
                        Both <strong>Decision Matrix</strong> (Total: {dm_score:.4f}) and <strong>TOPSIS</strong> (Closeness C: {tp_score:.4f}) agree on the top choice.
                    </p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div style="background-color:#FFF8EB; border:1.5px solid #955806; border-radius:16px; padding:24px 28px; margin-bottom:20px; box-shadow:0 8px 24px rgba(149,88,6,0.08);">
                    <div style="color:#955806; font-weight:800; font-size:16px; text-transform:uppercase; letter-spacing:0.8px;">Methods Recommend Different Top Options</div>
                    <h2 style="color:#0B2545; font-size:28px; font-weight:800; margin:8px 0 10px 0;">DM: {", ".join(dm_winners)} &nbsp;|&nbsp; TOPSIS: {", ".join(tp_winners)}</h2>
                    <p style="color:#14213A; font-size:15.5px; margin:0;">
                        Decision Matrix (Total: {dm_score:.4f}) and TOPSIS (Closeness C: {tp_score:.4f}) differ because linear Min-Max scoring and Euclidean distance to ideal solutions weigh trade-offs differently.
                    </p>
                </div>
                """, unsafe_allow_html=True)
        elif dm:
            dm_score, dm_winners = dm["best"]
            st.markdown(f"""
            <div style="background-color:#E5F6EF; border:1.5px solid #088766; border-radius:16px; padding:24px 28px; margin-bottom:20px; box-shadow:0 8px 24px rgba(8,135,102,0.10);">
                <div style="color:#088766; font-weight:800; font-size:16px; text-transform:uppercase; letter-spacing:0.8px;">Recommended Alternative (Decision Matrix)</div>
                <h2 style="color:#0B2545; font-size:32px; font-weight:800; margin:8px 0 10px 0;">{", ".join(dm_winners)}</h2>
                <p style="color:#14213A; font-size:15.5px; margin:0;">Highest weighted total score: <strong>{dm_score:.4f}</strong></p>
            </div>
            """, unsafe_allow_html=True)
        elif tp:
            tp_score, tp_winners = tp["best"]
            st.markdown(f"""
            <div style="background-color:#E5F6EF; border:1.5px solid #088766; border-radius:16px; padding:24px 28px; margin-bottom:20px; box-shadow:0 8px 24px rgba(8,135,102,0.10);">
                <div style="color:#088766; font-weight:800; font-size:16px; text-transform:uppercase; letter-spacing:0.8px;">Recommended Alternative (TOPSIS)</div>
                <h2 style="color:#0B2545; font-size:32px; font-weight:800; margin:8px 0 10px 0;">{", ".join(tp_winners)}</h2>
                <p style="color:#14213A; font-size:15.5px; margin:0;">Highest closeness coefficient (C): <strong>{tp_score:.4f}</strong></p>
            </div>
            """, unsafe_allow_html=True)

        # Final ranking summary tables (one per selected method)
        with st.container(border=True, key="card_ranking"):
            st.subheader("Final Ranking Summary")
            if dm and tp:
                r_col1, r_col2 = st.columns(2)
            elif dm:
                r_col1 = st.container()
                r_col2 = None
            else:
                r_col1 = None
                r_col2 = st.container()

            if dm:
                with r_col1:
                    st.markdown("**Decision Matrix Ranking**")
                    dm_table = pd.DataFrame({
                        "Rank": dm["result"]["Rank"].astype(int),
                        "Alternative": dm["result"].index,
                        "Total Score": dm["result"]["TOTAL"].round(4)
                    }).sort_values("Rank")
                    st.dataframe(dm_table, use_container_width=True, hide_index=True)

            if tp:
                with r_col2:
                    st.markdown("**TOPSIS Ranking**")
                    tp_table = pd.DataFrame({
                        "Rank": tp["result"]["Rank"].astype(int),
                        "Alternative": tp["result"].index,
                        "Closeness (C)": tp["result"]["C"].round(4)
                    }).sort_values("Rank")
                    st.dataframe(tp_table, use_container_width=True, hide_index=True)

        # Weights actually used (identical for every selected method)
        wu = st.session_state.get("weights_used")
        if wu is not None:
            with st.container(border=True, key="card_weights"):
                st.subheader("Criteria Weights Used")
                st.caption(
                    f"Source: {st.session_state.get('weights_source', 'Manual')}. "
                    "One set of weights is calculated once and applied to every selected method."
                )
                wt = wu.copy()
                wt.index.name = "Criterion"
                wt["Weight (%)"] = wt["Weight (%)"].round(2)
                if dm:
                    wt["Decision Matrix (%)"] = (dm["weights"] * 100).round(2)
                if tp:
                    wt["TOPSIS (%)"] = (tp["weights"] * 100).round(2)
                st.dataframe(wt, use_container_width=True)

        # Score comparison and criteria contribution charts
        with st.container(border=True, key="card_charts"):
            st.subheader("Visual Comparison")
            c_left, c_right = st.columns(2)

            with c_left:
                fig_compare = go.Figure()
                if dm:
                    fig_compare.add_trace(go.Bar(
                        name="Decision Matrix (TOTAL)",
                        x=dm["result"].index.tolist(),
                        y=dm["result"]["TOTAL"].round(4).tolist(),
                        marker_color="#1F4FD1"
                    ))
                if tp:
                    fig_compare.add_trace(go.Bar(
                        name="TOPSIS (C)",
                        x=tp["result"].index.tolist(),
                        y=tp["result"]["C"].round(4).tolist(),
                        marker_color="#088766"
                    ))
                fig_compare.update_layout(
                    title="Overall Score Comparison",
                    barmode="group",
                    yaxis_title="Score (0 to 1)",
                    plot_bgcolor="#FFFFFF",
                    paper_bgcolor="#FFFFFF",
                    height=400,
                    margin=dict(t=50, b=80, l=20, r=20),
                    legend=dict(orientation="h", yanchor="top", y=-0.2, xanchor="center", x=0.5)
                )
                st.plotly_chart(fig_compare, use_container_width=True)

            with c_right:
                contrib_df = (
                    dm["result"].drop(columns=["TOTAL", "Rank"])
                    if dm
                    else tp["weighted"]
                )
                chart_title = (
                    "Criteria Contributions (Decision Matrix)"
                    if dm
                    else "Weighted Normalized Scores (TOPSIS)"
                )
                fig_contrib = go.Figure()
                for col in contrib_df.columns:
                    fig_contrib.add_trace(go.Bar(
                        name=col,
                        x=contrib_df.index.tolist(),
                        y=contrib_df[col].round(4).tolist()
                    ))
                fig_contrib.update_layout(
                    title=chart_title,
                    barmode="stack",
                    yaxis_title="Weighted Score",
                    plot_bgcolor="#FFFFFF",
                    paper_bgcolor="#FFFFFF",
                    height=420,
                    margin=dict(t=50, b=110, l=20, r=20),
                    legend=dict(orientation="h", yanchor="top", y=-0.2, xanchor="center", x=0.5)
                )
                st.plotly_chart(fig_contrib, use_container_width=True)

        # Plain-language explanation cards
        with st.container(border=True, key="card_explanation"):
            st.subheader("Decision Explanation")
            if dm and tp:
                ex_c1, ex_c2 = st.columns(2)
            elif dm:
                ex_c1 = st.container()
                ex_c2 = None
            else:
                ex_c1 = None
                ex_c2 = st.container()

            if dm:
                with ex_c1:
                    items_html = "".join(f"<li style='margin-bottom:6px;'>{line}</li>" for line in dm["explanation"])
                    st.markdown(f"""
                    <div style="background-color:#F6F9FF; border-left:4px solid #1F4FD1; border-radius:10px; padding:16px 20px;">
                        <div style="font-family:'Manrope',sans-serif; font-weight:700; font-size:16px; color:#1F4FD1; margin-bottom:10px;">Decision Matrix</div>
                        <ul style="margin:0; padding-left:18px; color:#14213A; font-size:14.5px; line-height:1.6;">{items_html}</ul>
                    </div>
                    """, unsafe_allow_html=True)

            if tp:
                with ex_c2:
                    items_html = "".join(f"<li style='margin-bottom:6px;'>{line}</li>" for line in tp["explanation"])
                    st.markdown(f"""
                    <div style="background-color:#F2FBF7; border-left:4px solid #088766; border-radius:10px; padding:16px 20px;">
                        <div style="font-family:'Manrope',sans-serif; font-weight:700; font-size:16px; color:#088766; margin-bottom:10px;">TOPSIS</div>
                        <ul style="margin:0; padding-left:18px; color:#14213A; font-size:14.5px; line-height:1.6;">{items_html}</ul>
                    </div>
                    """, unsafe_allow_html=True)

        # Detailed step-by-step calculation tables
        with st.expander("Detailed Calculations"):
            ahp_res = st.session_state.get("results_ahp")
            if ahp_res:
                st.markdown("**AHP — Pairwise Comparison Matrix**")
                st.dataframe(ahp_res["matrix"].round(3), use_container_width=True)
                st.markdown("**AHP — Derived Weights**")
                st.dataframe(ahp_res["weights"].round(4).to_frame(name="Weight"), use_container_width=True)
                st.caption(
                    f"λmax = {ahp_res['lambda_max']:.3f}, CI = {ahp_res['CI']:.3f}, "
                    f"CR = {ahp_res['CR']:.3f} "
                    f"({'consistent' if ahp_res['consistent'] else 'inconsistent'})"
                )
            if dm:
                st.markdown("**Decision Matrix — Normalized Weights**")
                st.dataframe(dm["weights"].round(4).to_frame(name="Weight"), use_container_width=True)
                st.markdown("**Decision Matrix — Normalized Values (Min-Max 0 to 1)**")
                st.dataframe(dm["norm"].round(4), use_container_width=True)
                st.markdown("**Decision Matrix — Weighted Scores, Total & Rank**")
                st.dataframe(dm["result"].round(4), use_container_width=True)
            if tp:
                st.markdown("**TOPSIS — Vector Divisors & Normalized Weights**")
                t_c1, t_c2 = st.columns(2)
                with t_c1:
                    st.dataframe(tp["divisors"].round(4).to_frame(name="Divisor"), use_container_width=True)
                with t_c2:
                    st.dataframe(tp["weights"].round(4).to_frame(name="Weight"), use_container_width=True)
                st.markdown("**TOPSIS — Normalized Matrix**")
                st.dataframe(tp["normalized"].round(4), use_container_width=True)
                st.markdown("**TOPSIS — Weighted Normalized Matrix**")
                st.dataframe(tp["weighted"].round(4), use_container_width=True)
                st.markdown("**TOPSIS — Ideal Solutions (A+ and A-)**")
                st.dataframe(tp["ideal"].round(4), use_container_width=True)
                st.markdown("**TOPSIS — Distances (S+, S-), Closeness (C) & Rank**")
                st.dataframe(tp["result"].round(4), use_container_width=True)

        # Navigation buttons
        b_back, _, b_home = st.columns([1.4, 3.2, 1.4])
        with b_back:
            if st.button("Edit Data & Recalculate", use_container_width=True):
                st.session_state.step = 3
                st.rerun()
        with b_home:
            if st.button("Back to Problem", use_container_width=True):
                st.session_state.step = 1
                st.rerun()

# Render live sidebar summary after all step inputs update session state
with sidebar_summary.container():
    st.markdown("**Decision Summary**")
    active_methods = [m for m, on in st.session_state.selected_methods.items() if on]
    valid_alt_count = int(
        (st.session_state.alternatives["Alternative Name"].fillna("").astype(str).str.strip() != "").sum()
    )
    st.caption(f"Company: {st.session_state.company or '—'}")
    st.caption(f"Alternatives: {valid_alt_count}")
    st.caption(f"Methods: {' + '.join(active_methods) if active_methods else '—'}")
    st.caption(f"Weights: {'AHP' if st.session_state.weight_mode_saved == 'Derive with AHP' else 'Manual'}")