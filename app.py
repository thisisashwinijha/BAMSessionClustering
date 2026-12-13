import json
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="How many customer types should we serve?", layout="wide")
st.title("How many customer types should we serve?")
st.caption("Business First ML  |  Wholesale customer segmentation case  |  Hierarchical clustering (Ward) on 440 real clients")

m = json.load(open("model.json"))
CATS = m["categories"]

# ---- The settings a user can change
st.sidebar.header("Your settings")
k = st.sidebar.slider("Number of service tiers", 2, 8, 4)
cost = st.sidebar.number_input("Cost of running one tier (m.u. a year)", 0, 200_000, 40_000, step=5_000)
uplift = st.sidebar.slider("Uplift from a perfectly fitted service (%)", 0.0, 10.0, 5.0, step=0.5) / 100

cut = m["cuts"][str(k)]
names = [cut["names"][str(t)] for t in range(1, k + 1)]

# ---- Model results for this number of tiers
st.subheader("Model results")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Fit (share of client differences captured)", f"{cut['fit']:.0%}")
c2.metric("Silhouette (higher is clearer)", f"{cut['silhouette']:.2f}")
c3.metric("Smallest tier", f"{min(cut['sizes'])} clients")
c4.metric("Borderline clients", f"{cut['borderline']} of {m['clients']}")

table = pd.DataFrame(cut["median_spend"], columns=CATS)
table.insert(0, "Clients", cut["sizes"])
table.insert(1, "HoReCa share", [f"{s:.0%}" for s in cut["horeca_share"]])
table.index = names
st.write("Median annual spend of a client in each tier (m.u.)")
st.dataframe(table)
st.bar_chart(pd.DataFrame(cut["median_spend"], columns=CATS, index=names).T)

# ---- Business outcome: value of tailoring against the cost of tiers
st.subheader("Business outcome")
rows = []
for kk in range(2, 9):
    fit = m["cuts"][str(kk)]["fit"]
    value = uplift * m["total_spend"] * fit
    rows.append({"Tiers": kk, "Value from tailoring": value, "Cost of tiers": kk * cost, "Net value": value - kk * cost})
econ = pd.DataFrame(rows).set_index("Tiers")
best = int(econ["Net value"].idxmax())
b1, b2, b3 = st.columns(3)
b1.metric("Net value at your number of tiers", f"{econ.loc[k, 'Net value']:,.0f} m.u.")
b2.metric("Best number of tiers under your assumptions", best)
b3.metric("Gap to the best choice", f"{econ.loc[best, 'Net value'] - econ.loc[k, 'Net value']:,.0f} m.u.")
st.line_chart(econ[["Value from tailoring", "Cost of tiers", "Net value"]])
st.write("Across: number of tiers. Value from tailoring = uplift x total spend x fit. These are planning assumptions, not measured results.")

# ---- Place a new client in a tier
st.subheader("Place a new client")
cols = st.columns(len(CATS))
defaults = [12000, 3600, 4800, 1500, 800, 1000]
new = [cols[i].number_input(CATS[i].replace("_", " "), 0, 500_000, defaults[i], step=500) for i in range(len(CATS))]
z = (np.log1p(np.array(new, dtype=float)) - np.array(m["log_mean"])) / np.array(m["log_scale"])
dist = np.linalg.norm(np.array(cut["centres"]) - z, axis=1)
order = np.argsort(dist)
st.success(f"Nearest tier: {names[order[0]]}")
if dist[order[0]] / dist[order[1]] > 0.85:
    st.warning(f"Borderline: almost as close to {names[order[1]]}. Ask an account manager to review this client.")
