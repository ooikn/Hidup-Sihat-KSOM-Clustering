import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from pathlib import Path

st.set_page_config(page_title="HidupSihat Member Segmentation", page_icon="🏃", layout="wide")

GROUPS = {
    0: {"label": "High-Spending Frequent Trainers",
        "traits": "High monthly spend, high workout frequency",
        "programme": "Premium Personal Training Programme",
        "desc": "Members who train most often (about 4.6 days a week) and spend the most (about RM212 a month)."},
    1: {"label": "Inactive Low-Step Members with Good Diet",
        "traits": "Low average steps, low workout frequency, high diet quality",
        "programme": "Beginner Fitness and Physical Activity Programme",
        "desc": "Lean members with a good diet who exercise little (about 1.7 days a week) and take the fewest steps (about 5,500)."},
    2: {"label": "Busy Stressed Low-Gym Members",
        "traits": "Low workout frequency, high stress level, high average steps",
        "programme": "Stress Management and Sleep Improvement Programme",
        "desc": "The largest group: highly stressed (about 6.7) with many daily steps (about 9,000) but few gym workouts (about 1.4 days a week)."},
    3: {"label": "Young Lean Members with Poor Diet",
        "traits": "Low diet quality, low average steps, low BMI, low age",
        "programme": "Nutrition and Healthy Eating Programme",
        "desc": "Younger, lean members with the weakest diet quality (about 2.5) and fairly low daily steps."},
    4: {"label": "Older High-BMI Short-Sleeping Budget Members",
        "traits": "High BMI, high age, low monthly spend, low sleep hours",
        "programme": "Weight Management and Guided Exercise Programme",
        "desc": "Older members with the highest BMI (about 29), the least sleep (about 5.8 hours) and the lowest spend (about RM101), who still train about 4 days a week."},
    5: {"label": "Well-Rested Active Budget Members",
        "traits": "High workout frequency, high sleep hours, low monthly spend",
        "programme": "Balanced Lifestyle and Wellness Programme",
        "desc": "Active members (about 4.4 workout days a week) who sleep the most (about 7.7 hours) and spend little (about RM113)."},
}
PROFILES = pd.DataFrame(
    [[67, 37.30, 27.31, 4.64, 8598, 211.75, 4.19, 6.31, 5.88],
     [111, 45.28, 24.05, 1.69, 5555, 172.45, 4.55, 6.92, 6.38],
     [125, 36.47, 26.69, 1.44, 9001, 152.77, 6.65, 6.36, 4.22],
     [70, 34.01, 23.85, 3.70, 6054, 138.27, 3.91, 6.18, 2.54],
     [60, 49.92, 29.36, 3.95, 8195, 100.72, 3.73, 5.78, 5.98],
     [67, 41.16, 27.28, 4.42, 8195, 112.69, 5.21, 7.74, 5.31]],
    columns=["Size", "Age", "BMI", "Workout_Freq", "Avg_Steps", "Monthly_Spend", "Stress_Level", "Sleep_Hours", "Diet_Quality"])
PROFILES.index.name = "Group"

# Individual rules: members of one group are not identical, so personal values can add programmes
def extra_programmes(v):
    out = []
    if v["BMI"] >= 30:
        out.append("Weight Management and Guided Exercise Programme (BMI of 30 or more)")
    if v["Diet_Quality"] <= 3:
        out.append("Nutrition and Healthy Eating Programme (diet quality of 3 or less)")
    if v["Sleep_Hours"] < 6 or v["Stress_Level"] >= 8:
        out.append("Stress Management and Sleep Improvement Programme (short sleep or very high stress)")
    if v["Workout_Freq"] <= 1 and v["Avg_Steps"] < 5000:
        out.append("Beginner Fitness and Physical Activity Programme (very low activity)")
    return out

## Trained KSOM
@st.cache_resource
def load_model():
    m = np.load(Path(__file__).parent / "ksom_model.npz", allow_pickle=True)
    return {k: m[k] for k in m.files}

M = load_model()
FEATURES = [str(f) for f in M["features"]]

def predict(values):
    x = (np.array([values[f] for f in FEATURES], dtype=float) - M["mean"]) / M["scale"]   # same scaler as training
    dist = np.linalg.norm(M["weights"] - x, axis=2)                                        # distance to every neuron
    r, c = np.unravel_index(np.argmin(dist), dist.shape)                                   # best-matching unit
    return int(r), int(c), int(M["neuron_cluster"][r, c]), float(dist[r, c])


## Inputs (with example customers A to D from the assignment
DEFAULTS = {"Age": 35, "BMI": 25.0, "Workout_Freq": 3, "Avg_Steps": 7500, "Monthly_Spend": 150.0,
            "Stress_Level": 5, "Sleep_Hours": 6.5, "Diet_Quality": 5}
EXAMPLES = {
    "A": {"Age": 50, "BMI": 28.0, "Workout_Freq": 6, "Avg_Steps": 6638, "Monthly_Spend": 60.0, "Stress_Level": 3, "Sleep_Hours": 7.9, "Diet_Quality": 5},
    "B": {"Age": 28, "BMI": 34.1, "Workout_Freq": 7, "Avg_Steps": 2000, "Monthly_Spend": 87.0, "Stress_Level": 3, "Sleep_Hours": 7.0, "Diet_Quality": 6},
    "C": {"Age": 44, "BMI": 23.0, "Workout_Freq": 5, "Avg_Steps": 8000, "Monthly_Spend": 300.0, "Stress_Level": 5, "Sleep_Hours": 8.0, "Diet_Quality": 3},
    "D": {"Age": 25, "BMI": 21.0, "Workout_Freq": 7, "Avg_Steps": 10000, "Monthly_Spend": 200.0, "Stress_Level": 7, "Sleep_Hours": 6.0, "Diet_Quality": 4},
}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(f"in_{k}", v)

def load_example():
    ex = st.session_state["example"]
    if ex in EXAMPLES:
        for k, v in EXAMPLES[ex].items():
            st.session_state[f"in_{k}"] = v

st.title("HidupSihat Malaysia: Member Group Prediction and Programme Recommendation")
st.caption("A Kohonen Self-Organising Map (11 x 11 neurons, learning rate 0.1, 500 epochs) groups members into 6 lifestyle groups. "
           "Enter a member's lifestyle details to see their group and the recommended programme(s).")

with st.sidebar:
    st.header("Try an example")
    st.selectbox("Load a customer from the assignment", ["(none)", "A", "B", "C", "D"], key="example", on_change=load_example)
    st.caption("Customer D's workout frequency of 8 days a week is not possible, so it is entered as 7.")
    st.divider()
    st.caption("Groups come from the trained map. A distance warning is shown when a member looks unusual compared with the 500 members used for training.")

c1, c2, c3, c4 = st.columns(4)
c1.number_input("Age (years)", 18, 70, key="in_Age")
c2.number_input("BMI", 10.0, 50.0, step=0.1, key="in_BMI")
c3.number_input("Workout frequency (days/week)", 0, 7, key="in_Workout_Freq")
c4.number_input("Average daily steps", 0, 30000, step=100, key="in_Avg_Steps")
c5, c6, c7, c8 = st.columns(4)
c5.number_input("Monthly spend (RM)", 0.0, 1000.0, step=5.0, key="in_Monthly_Spend")
c6.slider("Stress level (1-10)", 1, 10, key="in_Stress_Level")
c7.number_input("Sleep (hours per night)", 3.0, 12.0, step=0.1, key="in_Sleep_Hours")
c8.slider("Diet quality (1-10)", 1, 10, key="in_Diet_Quality")

if st.button("Predict group and recommend programme", type="primary"):
    vals = {f: st.session_state[f"in_{f}"] for f in FEATURES}
    r, c, g, dist = predict(vals)
    info = GROUPS[g]
    p75, p95 = float(M["dist_p75"]), float(M["dist_p95"])

    left, right = st.columns([3, 2])
    with left:
        st.subheader(f"Group {g}: {info['label']}")
        st.write(f"**Group characteristics:** {info['traits']}")
        st.write(info["desc"])
        st.markdown("**Recommended programme(s)**")
        st.success(f"Primary programme: {info['programme']}")
        for e in extra_programmes(vals):
            st.info(f"Also consider: {e}")

        st.markdown("**How well does this member fit the map?**")
        st.write(f"Distance to the best-matching neuron: **{dist:.2f}** (typical member about 1.5; 95% of the training members are below {p95:.2f}).")
        if dist > p95:
            st.warning("This member's profile is unusual compared with the training data, so the group assignment has low confidence. Treat the recommendation as a starting point.")
        elif dist > p75:
            st.info("This profile is reasonably close to the training data, so the assignment is fairly reliable.")
        else:
            st.success("This profile is typical of the training data, so the assignment is reliable.")

        out = [f"{f} = {vals[f]:g} (training range {M['feat_min'][i]:g} to {M['feat_max'][i]:g})"
               for i, f in enumerate(FEATURES) if not (M["feat_min"][i] <= vals[f] <= M["feat_max"][i])]
        if out:
            st.warning("Inputs outside the range seen in training: " + "; ".join(out))

        comp = pd.DataFrame({"This member": pd.Series(vals), f"Group {g} average": PROFILES.loc[g, FEATURES]}).round(2)
        st.markdown("**This member compared with the group average**")
        st.dataframe(comp)
    with right:
        fig, ax = plt.subplots(figsize=(4.6, 4.6))
        ax.pcolor(M["neuron_cluster"].T, cmap="tab10", vmin=0, vmax=9, alpha=0.75)
        for x in range(M["neuron_cluster"].shape[0]):
            for y in range(M["neuron_cluster"].shape[1]):
                ax.text(x + 0.5, y + 0.5, int(M["neuron_cluster"][x, y]), ha="center", va="center", fontsize=6, alpha=0.6)
        ax.plot(r + 0.5, c + 0.5, marker="*", color="black", markersize=22, markeredgecolor="white")
        ax.set_title("KSOM cluster map (star = this member)")
        ax.set_xticks([]); ax.set_yticks([])
        st.pyplot(fig)

with st.expander("About the six groups"):
    for k, v in GROUPS.items():
        st.markdown(f"**Group {k}: {v['label']}** ({int(PROFILES.loc[k, 'Size'])} members). {v['desc']} Programme: {v['programme']}.")
    st.dataframe(PROFILES)
