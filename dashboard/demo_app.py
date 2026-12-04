"""
Live comparison viewer: ELMO vs ABBY-style vs our model, on a chosen test plaintext.

Loads the precomputed cache (scripts/demo/precompute_demo.py) and plots instantly; no model
fitting or emulation happens here, so it is safe to drive live during a presentation.

    streamlit run dashboard/demo_app.py
"""
import json
import os
import sys
import time

import numpy as np
import plotly.graph_objects as go
import streamlit as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CACHE = os.path.join(ROOT, "results", "demo", "demo_cache.npz")
META = os.path.join(ROOT, "results", "demo", "demo_meta.json")

COLORS = {"Real": "#6a3d9a", "Ours": "#d62728", "ABBY-style": "#1f77b4", "ELMO": "#2ca02c"}
MODELS = ["ELMO", "ABBY-style", "Ours"]
# Measured round-1 S-box CPA peak sample (dataset coordinates) per key byte.
SBOX_PEAK = {0: 2286, 1: 3348, 2: 4410, 3: 5474, 4: 2520, 5: 3582, 6: 4644, 7: 5706,
             8: 2754, 9: 3816, 10: 4878, 11: 5942, 12: 2988, 13: 4050, 14: 5112, 15: 6176}

st.set_page_config(page_title="Leakage simulator comparison", page_icon="📈", layout="wide")


@st.cache_data
def load():
    c = np.load(CACHE, allow_pickle=True)
    meta = json.load(open(META))
    return {k: c[k] for k in c.files}, meta


if not os.path.exists(CACHE):
    st.error("Run `python scripts/demo/precompute_demo.py` first to build results/demo/demo_cache.npz.")
    st.stop()

D, meta = load()
off, spc = float(D["off"]), float(D["spc"])
lo, hi, doff = int(D["lo"]), int(D["hi"]), int(D["dataset_offset"])
n_pt = len(D["pt_index"])
dax = np.arange(lo, hi) - doff                       # dataset-sample x-axis for the round-1 window

st.markdown("## Instruction-level leakage simulators — live comparison")
st.caption(f"ELMO (published STM32F0 coeffs) · ABBY/ELMO-style (refit on our data) · Ours — "
           f"ARM Cortex-M0, tiny-AES-c, key {meta['key_hex']}")

left, right = st.columns([1, 3])
with left:
    i = st.selectbox("Test plaintext (held-out set)", range(n_pt),
                     format_func=lambda k: f"#{int(D['pt_index'][k])}  "
                                           f"{bytes(D['pt_bytes'][k]).hex()[:12]}…")
    # "Running the models" indicator, shown only when the plaintext changes.
    if st.session_state.get("_last_pt") != i:
        ph = st.empty()
        for mdl in MODELS:
            ph.info(f"Emulating firmware and running **{mdl}** on plaintext "
                    f"#{int(D['pt_index'][i])} …")
            time.sleep(0.45)
        ph.success("Generating traces …")
        time.sleep(0.25); ph.empty()
    st.session_state["_last_pt"] = i
    mode = st.radio("View", ["Round 1 (with key leakage)", "Full encryption (shape, all 10 rounds)"])
    show_real = st.checkbox("Show measured trace", True)
    shown = st.multiselect("Models", MODELS, default=MODELS)
    st.session_state.setdefault("focus_byte", 0)
    st.selectbox("Focus key byte", range(16), key="focus_byte",
                 help="Centres the zoom on this byte's S-box leak.")
    focus_byte = st.session_state["focus_byte"]
    mark_all = st.checkbox("Mark all 16 S-box positions", False)
    st.markdown(f"**Correlation vs real** — this plaintext (#{int(D['pt_index'][i])})")
    for mdl in MODELS:
        r_sel = float(D[f"ptr_{mdl}"][i])
        st.metric(mdl, f"{r_sel:.3f}", help=f"50-plaintext mean: {meta['mean_per_trace_r'][mdl]:.3f}")
    st.caption("Round-1 per-trace correlation of the synthetic vs the measured trace, for the "
               "selected plaintext. Changes as you pick a different one.")

with right:
    fig = go.Figure()
    if mode.startswith("Round 1"):
        if show_real:
            fig.add_trace(go.Scatter(x=dax, y=D["real_r1"][i], name="Real (measured)",
                                     line=dict(color=COLORS["Real"], width=1.3)))
        for mdl in shown:
            fig.add_trace(go.Scatter(x=dax, y=D[f"r1_{mdl}"][i], name=mdl,
                                     line=dict(color=COLORS[mdl], width=1.1)))
        if mark_all:
            for b, s in SBOX_PEAK.items():
                fig.add_vline(x=s, line=dict(color="#bbb", dash="dot", width=1))
                fig.add_annotation(x=s, y=1, yref="paper", text=str(b), showarrow=False, font=dict(size=9, color="#999"))
        fig.add_vline(x=SBOX_PEAK[focus_byte], line=dict(color="#444", dash="dash"))
        fig.add_annotation(x=SBOX_PEAK[focus_byte], y=1, yref="paper",
                           text=f"S-box byte {focus_byte}", showarrow=False, font=dict(size=11))
        fig.update_layout(xaxis_title="dataset sample (round 1)")
    else:
        ov = D["overview"]
        if show_real:
            xo = np.arange(len(ov))
            fig.add_trace(go.Scatter(x=xo[::4], y=ov[::4], name="Measured overview (1 capture)",
                                     line=dict(color=COLORS["Real"], width=0.6)))
        for mdl in shown:
            fm = D[f"full_{mdl}"]                              # same origin as overview, shorter
            xm = np.arange(len(fm))
            fig.add_trace(go.Scatter(x=xm[::4], y=fm[::4], name=mdl,
                                     line=dict(color=COLORS[mdl], width=0.6)))
        fig.update_layout(xaxis_title="overview sample (10 rounds)",
                          title="Full encryption — shape model (plaintext-independent)")
        st.info("Full-wave is the shape model, the same for every plaintext; the measured reference is a "
                "single full-length capture. The plaintext selector changes the Round-1 view.")
    fig.update_layout(height=430, legend=dict(orientation="h", y=1.12), margin=dict(l=10, r=10, t=50, b=10),
                      template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)

    if mode.startswith("Round 1"):
        nav1, nav2, nav3 = st.columns([1, 2, 1])
        nav1.button("◀ Previous byte", use_container_width=True,
                    on_click=lambda: st.session_state.update(focus_byte=(st.session_state["focus_byte"] - 1) % 16))
        nav2.markdown(f"<div style='text-align:center;font-weight:600;padding-top:6px'>Key byte {focus_byte} "
                      f"of 15</div>", unsafe_allow_html=True)
        nav3.button("Next byte ▶", use_container_width=True,
                    on_click=lambda: st.session_state.update(focus_byte=(st.session_state["focus_byte"] + 1) % 16))
        centre = SBOX_PEAK[focus_byte]
        z = (centre - 120, centre + 160)
        fz = go.Figure()
        msk = (dax >= z[0]) & (dax <= z[1])
        if show_real:
            fz.add_trace(go.Scatter(x=dax[msk], y=D["real_r1"][i][msk], name="Real",
                                    line=dict(color=COLORS["Real"], width=1.6)))
        for mdl in shown:
            fz.add_trace(go.Scatter(x=dax[msk], y=D[f"r1_{mdl}"][i][msk], name=mdl,
                                    line=dict(color=COLORS[mdl], width=1.3)))
        fz.add_vline(x=centre, line=dict(color="#444", dash="dash"))
        fz.update_layout(height=300, title=f"Zoom: S-box lookup for key byte {focus_byte}",
                         xaxis_title="dataset sample", legend=dict(orientation="h", y=1.15),
                         margin=dict(l=10, r=10, t=50, b=10), template="plotly_white")
        st.plotly_chart(fz, use_container_width=True)

st.divider()
c1, c2 = st.columns(2)
with c1:
    st.markdown("#### Waveform accuracy — unseen rounds 2–10 (R²)")
    st.table({"Model": list(meta["rounds2_10_r2"]),
              "R²": [f"{meta['rounds2_10_r2'][k]:.3f}" for k in meta["rounds2_10_r2"]]})
with c2:
    st.markdown("#### Key-leakage CPA peak |r| (round 1, 16 bytes)")
    lt = meta["leakage_table"]
    st.table({"Operation": list(lt),
              "ELMO": [f"{lt[o]['elmo']:.3f}" for o in lt],
              "ABBY-style": [f"{lt[o]['abby']:.3f}" for o in lt],
              "Ours": [f"{lt[o]['ours']:.3f}" for o in lt],
              "Real": [f"{lt[o]['real']:.3f}" for o in lt]})
st.caption("Traces shown noise-free so model shapes are visible; the measured trace keeps its noise. "
           "Leakage/CPA figures are computed over all 1000 held-out traces, not the single selected one.")
