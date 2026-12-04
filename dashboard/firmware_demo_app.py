"""
Firmware leakage simulator — staged professional dashboard.

Workflow (gated by buttons, so nothing happens "instantly"):
  STEP 1  select a firmware
  STEP 2  click "Create synthetic trace"  -> model runs (animated ~5s) -> trace appears
  STEP 3  leakage view: the correlation wave AND an explicit "where it leaks" breakdown
  STEP 4  click "Run CPA attack"          -> attack runs (animated ~5s) -> key recovered

All numbers are precomputed (scripts/demo/precompute_firmware_demo.py); the animations only
stage the reveal. The device build is validated against real measured traces.

    streamlit run dashboard/firmware_demo_app.py
"""
import json
import os
import time

import numpy as np
import plotly.graph_objects as go
import streamlit as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CACHE = os.path.join(ROOT, "results", "demo", "firmware_demo_cache.npz")
META = os.path.join(ROOT, "results", "demo", "firmware_demo_meta.json")

C_SYN, C_REAL, C_CLEAN, C_MARK, C_OK, C_BAD, C_ACC = (
    "#e11d48", "#6a3d9a", "#2563eb", "#cbd5e1", "#16a34a", "#dc2626", "#4f46e5")

st.set_page_config(page_title="Firmware Leakage Simulator", page_icon="🔐", layout="wide")

st.markdown("""
<style>
#MainMenu, footer, header {visibility:hidden;}
.block-container {padding-top:1.2rem; max-width:1180px;}
.hero{background:linear-gradient(100deg,#1e1b4b 0%,#4f46e5 60%,#6366f1 100%);color:#fff;
      padding:20px 26px;border-radius:14px;margin-bottom:18px;box-shadow:0 6px 20px rgba(79,70,229,.25);}
.hero h1{font-size:1.5rem;margin:0;font-weight:700;letter-spacing:-.01em;}
.hero p{margin:6px 0 0;opacity:.9;font-size:.9rem;max-width:820px;}
.step{display:inline-block;background:#eef2ff;color:#4338ca;font-weight:700;font-size:.70rem;
      padding:4px 11px;border-radius:999px;margin-bottom:10px;letter-spacing:.06em;}
.keycell{display:inline-block;width:40px;text-align:center;margin:2px;padding:8px 2px;border-radius:7px;
      font-family:ui-monospace,Menlo,monospace;font-weight:700;font-size:.9rem;color:#fff;}
.truekey{display:inline-block;width:40px;text-align:center;margin:2px;font-family:ui-monospace,monospace;
      color:#94a3b8;font-size:.82rem;}
.stButton>button{background:#4f46e5;color:#fff;border:none;border-radius:9px;font-weight:600;
      padding:.55rem 1.4rem;font-size:.95rem;box-shadow:0 2px 6px rgba(79,70,229,.3);}
.stButton>button:hover{background:#4338ca;color:#fff;}
.stButton>button:disabled{background:#c7d2fe;color:#eef2ff;box-shadow:none;}
.fact{font-size:.82rem;color:#475569;}
.fact b{color:#1e293b;}
.leakrow{font-family:ui-monospace,monospace;font-size:.82rem;}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load():
    c = np.load(CACHE, allow_pickle=True)
    return {k: c[k] for k in c.files}, json.load(open(META))


if not os.path.exists(CACHE):
    st.error("Run `python scripts/demo/precompute_firmware_demo.py` first "
             "to build results/demo/firmware_demo_cache.npz.")
    st.stop()

D, meta = load()
FW = {f["key"]: f for f in meta["firmwares"]}
TRUE = np.frombuffer(bytes.fromhex(meta["key_hex"]), np.uint8)

st.markdown("""
<div class="hero">
  <h1>🔐 Firmware Leakage Simulator</h1>
  <p>Pick a firmware. The model — calibrated once on a real Cortex-M0 device — synthesizes its
  power trace with <b>no new measurement</b>, shows <b>where the AES key leaks</b>, and recovers
  the key by correlation power analysis. The device build is validated against real traces.</p>
</div>
""", unsafe_allow_html=True)


def base_fig(h=360, xtitle="sample (round 1)"):
    f = go.Figure()
    f.update_layout(height=h, template="plotly_white", margin=dict(l=10, r=10, t=30, b=10),
                    xaxis_title=xtitle, yaxis_title="power (a.u.)",
                    legend=dict(orientation="h", y=1.12, x=0))
    return f


def key_grid(rec, upto=16):
    cells = ""
    for b in range(16):
        if b >= upto:
            cells += "<span class='keycell' style='background:#e2e8f0;color:#94a3b8'>··</span>"
        else:
            bg = C_OK if rec[b] == TRUE[b] else C_BAD
            cells += f"<span class='keycell' style='background:{bg}'>{rec[b]:02x}</span>"
    truerow = "".join(f"<span class='truekey'>{TRUE[b]:02x}</span>" for b in range(16))
    return (f"<div>{cells}</div>"
            f"<div style='margin-top:6px;color:#64748b;font-size:.78rem'>true key</div>"
            f"<div>{truerow}</div>")


# ---------------- state ----------------
st.session_state.setdefault("stage", "idle")       # idle -> trace -> cpa
st.session_state.setdefault("fb", 0)

# =========================================================== STEP 1
with st.container(border=True):
    st.markdown("<span class='step'>STEP 1 · SELECT FIRMWARE</span>", unsafe_allow_html=True)
    c1, c2 = st.columns([2, 3])
    with c1:
        fwkey = st.selectbox("Firmware build", list(FW), format_func=lambda k: FW[k]["label"])
    f = FW[fwkey]
    if st.session_state.get("fw_cur") != fwkey:            # reset flow on firmware change
        st.session_state.fw_cur = fwkey
        st.session_state.stage = "idle"
    with c2:
        gm = f["groups_matched"]
        st.markdown(f"<div class='fact' style='padding-top:6px'>{f['desc']}<br>"
                    f"<b>{f['instrs']:,}</b> instructions &nbsp;·&nbsp; <b>{f['cycles']:,}</b> cycles "
                    f"&nbsp;·&nbsp; leakage groups matched <b>{gm[0]}/{gm[1]}</b>"
                    + ("" if not f["has_real"] else " &nbsp;·&nbsp; <b>real traces available</b>")
                    + "</div>", unsafe_allow_html=True)

    source = "Synthetic (predicted)"
    if f["has_real"]:
        source = st.radio("Trace source", ["Synthetic (predicted)", "Real (measured)"],
                          horizontal=True, help="Device build only — compare the model to reality.")
    real = source.startswith("Real")
    sfx = "_real" if real else ""

    go_clicked = st.button("⚡  Create synthetic trace", disabled=(st.session_state.stage != "idle"),
                           use_container_width=False)

r1x = D[f"{fwkey}_r1_x"]
sb = D[f"{fwkey}_sbox_ds"]

# ---- animated trace creation ----
if go_clicked and st.session_state.stage == "idle":
    with st.container(border=True):
        st.markdown("<span class='step'>BUILDING TRACE…</span>", unsafe_allow_html=True)
        cap = st.empty(); bar = st.progress(0); ph = st.empty()
        steps = ["Emulating firmware on ARM Cortex-M0 (Unicorn)…",
                 "Placing every instruction on the device clock…",
                 "Stamping the calibrated shared pulses…",
                 "Adding data-dependent key leakage…",
                 "Adding device noise…"]
        y = D[f"{fwkey}_r1_noisy"]
        frames = 20
        for i in range(1, frames + 1):
            frac = i / frames
            k = max(2, int(len(r1x) * frac))
            fig = base_fig(320)
            fig.add_trace(go.Scatter(x=r1x[:k], y=y[:k], line=dict(color=C_SYN, width=1),
                                     showlegend=False))
            fig.update_layout(xaxis_range=[float(r1x[0]), float(r1x[-1])])
            ph.plotly_chart(fig, use_container_width=True)
            cap.markdown(f"<div class='fact'>{steps[min(int(frac*len(steps)), len(steps)-1)]}</div>",
                         unsafe_allow_html=True)
            bar.progress(frac)
            time.sleep(5.0 / frames)
    st.session_state.stage = "trace"
    st.rerun()

# =========================================================== STEP 2 + 3 (after trace built)
if st.session_state.stage in ("trace", "cpa"):
    # ---------- STEP 2: the trace ----------
    with st.container(border=True):
        st.markdown("<span class='step'>STEP 2 · SYNTHETIC POWER TRACE</span>", unsafe_allow_html=True)
        mode = st.radio("View", ["Round 1", "Full encryption (all 10 rounds)"], horizontal=True)
        fig = base_fig(380, "sample (round 1)" if mode == "Round 1" else "sample (full encryption)")
        if mode == "Round 1":
            if real:
                fig.add_trace(go.Scatter(x=r1x, y=D["device_real_r1"], name="Real (measured)",
                                         line=dict(color=C_REAL, width=1.0)))
            else:
                fig.add_trace(go.Scatter(x=r1x, y=D[f"{fwkey}_r1_noisy"], name="Synthetic + noise",
                                         line=dict(color=C_SYN, width=1.0)))
                fig.add_trace(go.Scatter(x=r1x, y=D[f"{fwkey}_r1_clean"], name="Synthetic (clean)",
                                         line=dict(color=C_CLEAN, width=1.1)))
            for s in sb:
                fig.add_vline(x=float(s), line=dict(color=C_MARK, dash="dot", width=1))
            st.caption("Dotted lines mark the 16 S-box operations of round 1 — one per key byte.")
        else:
            full = D[f"{fwkey}_full"]; step = int(D[f"{fwkey}_full_step"])
            fig.add_trace(go.Scatter(x=np.arange(len(full)) * step, y=full, name="Synthetic (shape)",
                                     line=dict(color=C_SYN, width=0.6)))
            st.caption("Full synthetic waveform for all 10 AES rounds (noise-free shape model).")
        st.plotly_chart(fig, use_container_width=True)

    # ---------- STEP 3: leakage localisation ----------
    loc = D[f"{fwkey}{sfx}_loc"]
    peak_i = loc.argmax(1); peak_x = r1x[peak_i]; peak_r = loc.max(1)
    order = np.argsort(peak_x)                                   # bytes in time order
    with st.container(border=True):
        st.markdown("<span class='step'>STEP 3 · WHERE THE KEY LEAKS</span>", unsafe_allow_html=True)
        lc1, lc2 = st.columns([3, 2])
        with lc1:
            fb = st.selectbox("Focus key byte", range(16), key="fb")
            fig = base_fig(340, "sample (round 1)")
            fig.update_yaxes(title="|correlation| (true key)")
            for b in range(16):
                if b != fb:
                    fig.add_trace(go.Scatter(x=r1x, y=loc[b], line=dict(color="#94a3b8", width=0.5),
                                             opacity=0.35, showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=r1x, y=loc[fb], name=f"byte {fb}",
                                     line=dict(color=C_SYN, width=1.8)))
            fig.add_trace(go.Scatter(x=[float(peak_x[fb])], y=[float(peak_r[fb])], mode="markers+text",
                                     marker=dict(color=C_ACC, size=11), text=["leak"], textposition="top center",
                                     showlegend=False))
            st.plotly_chart(fig, use_container_width=True)
            st.markdown(f"<div class='fact'>🔴 <b>Key byte {fb}</b> leaks at <b>sample "
                        f"{int(peak_x[fb])}</b> with peak |r| = <b>{peak_r[fb]:.3f}</b> — this is the "
                        f"S-box output of byte {fb} being written to memory.</div>",
                        unsafe_allow_html=True)
        with lc2:
            st.markdown("<div class='fact'><b>Leakage map</b> — each byte, where it leaks, how "
                        "strongly (time-ordered):</div>", unsafe_allow_html=True)
            rows = {"Byte": [int(b) for b in order],
                    "Sample": [int(peak_x[b]) for b in order],
                    "|r|": [f"{peak_r[b]:.3f}" for b in order]}
            st.dataframe(rows, hide_index=True, height=300, use_container_width=True)

    # ---------- STEP 4: CPA attack ----------
    with st.container(border=True):
        st.markdown("<span class='step'>STEP 4 · RECOVER THE KEY (CPA)</span>", unsafe_allow_html=True)
        rec = D[f"{fwkey}{sfx}_recovered"]; ranks = D[f"{fwkey}{sfx}_ranks"]
        ok = int(np.sum(rec == TRUE))

        if st.session_state.stage == "trace":
            st.caption("Correlate every key-byte hypothesis against the synthetic traces. "
                       "Nothing is revealed until you run it.")
            cpa_clicked = st.button("🔓  Run CPA attack", use_container_width=False)
            if cpa_clicked:
                cap = st.empty(); bar = st.progress(0); grid = st.empty()
                for b in range(16):
                    grid.markdown(key_grid(rec, upto=b + 1), unsafe_allow_html=True)
                    cap.markdown(f"<div class='fact'>Correlating 256 hypotheses for key byte "
                                 f"<b>{b}</b> over all traces…</div>", unsafe_allow_html=True)
                    bar.progress((b + 1) / 16)
                    time.sleep(5.0 / 16)
                st.session_state.stage = "cpa"
                st.rerun()

        if st.session_state.stage == "cpa":
            m1, m2, m3 = st.columns(3)
            m1.metric("Key bytes recovered", f"{ok} / 16")
            m2.metric("Mean rank of correct byte", f"{float(np.mean(ranks)):.1f}", help="0 = perfect")
            if f["has_real"]:
                m3.metric("Real-trace cross-check",
                          f"{f.get('recovered_real', '?')} / 16",
                          help=f"CPA on {f.get('n_real','?')} real measured traces")
            st.markdown(key_grid(rec), unsafe_allow_html=True)
            if ok == 16:
                st.success(f"✅ Full AES-128 key recovered from {'real' if real else 'synthetic'} "
                           f"traces — with no{' additional' if real else ''} hardware measurement.")
            else:
                st.warning(f"Recovered {ok}/16. The misses are bytes whose instructions fall outside "
                           f"the model's profiled groups (this build matched {f['groups_matched'][0]}"
                           f"/{f['groups_matched'][1]} leakage groups).")
            geN = D[f"{fwkey}{sfx}_ge_N"]; ge = D[f"{fwkey}{sfx}_ge"]
            fig = base_fig(320, "attack traces")
            fig.update_yaxes(title="mean key-byte rank (0 = solved)")
            fig.add_trace(go.Scatter(x=geN, y=ge, mode="lines+markers",
                                     line=dict(color=C_REAL if real else C_SYN, width=2), showlegend=False))
            fig.add_hline(y=0, line=dict(color=C_OK, dash="dot"))
            st.plotly_chart(fig, use_container_width=True)
            st.button("↻ Reset", on_click=lambda: st.session_state.update(stage="idle"))

st.markdown("<div class='fact' style='text-align:center;margin-top:10px;color:#94a3b8'>"
            "One physical device, calibrated once. Other firmwares are predicted (no ground truth) — "
            "accurate for instruction types the model has profiled; a different device needs re-calibration."
            "</div>", unsafe_allow_html=True)
