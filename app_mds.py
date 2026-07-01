"""
app_mds.py — Streamlit UI for single-dataset MDS fitting.
Converts a choice .mat file → coordinate .mat file.

Run from inside rs-software:
    cd ~/Downloads/rs-software
    streamlit run ../app_mds.py
"""

import sys
import os
import tempfile
import numpy as np
import plotly.graph_objects as go
from scipy.io import savemat
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rs-software')
                if 'rs-software' not in os.getcwd() else '.')

from src.rs_py.utils.util import load_choices
from src.rs_py.utils.config import CONFIG
import src.rs_py.model.fit_geometric_models as rs

# ---------------------------------------------------------------------------
# Analysis backend
# ---------------------------------------------------------------------------

def run_mds(responses, repeats, stim_list, dim, max_iterations, log_every=0, label=""):
    args = {
        'num_stimuli':    len(stim_list),
        'sigma':          CONFIG['inputs']['model_fit']['sigma'],
        'noise_st_dev':   CONFIG['inputs']['model_fit']['sigma'],
        'tolerance':      CONFIG['inputs']['model_fit']['tolerance'],
        'max_iterations': max_iterations,
        'learning_rate':  CONFIG['inputs']['model_fit']['learning_rate'],
        'minimization':   CONFIG['inputs']['model_fit']['minimization'],
        'n_dim':          dim,
        'log_every':      log_every,
        'label':          label,
    }
    coords, ll, residuals = rs.points_of_best_fit(responses, repeats, args)
    return coords, ll, residuals


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------

st.set_page_config(page_title="MDS Fitting", layout="wide")

st.sidebar.title("MDS Fitting")
st.sidebar.markdown("Convert a choice file into MDS coordinates.")
st.sidebar.markdown("---")

# --- file input ---
st.sidebar.subheader("Input")
input_mode = st.sidebar.radio("Input method", ["Upload file", "Enter file path"], horizontal=True)

if input_mode == "Upload file":
    uploaded = st.sidebar.file_uploader("Choice file (.mat)", type="mat")
    path_direct = None
else:
    uploaded = None
    path_direct = st.sidebar.text_input("Path to choice file", placeholder="/path/to/choices.mat")

st.sidebar.markdown("---")

# --- settings ---
st.sidebar.subheader("Settings")
dim = st.sidebar.slider("Dimensions", 1, 10, 2)
max_iterations = st.sidebar.slider("Max iterations", 100, 5000, 500, step=100)
print_every = st.sidebar.slider("Print LL every N iterations (0 = off)", 0, 500, 0, step=50)

st.sidebar.markdown("---")
run_btn = st.sidebar.button("Run MDS", type="primary", use_container_width=True)

# --- main area ---
st.title("MDS Fitting: Choice → Coordinates")

# check ready
if input_mode == "Upload file":
    ready = uploaded is not None
else:
    ready = bool(path_direct) and os.path.exists(path_direct)

if not ready:
    if input_mode == "Enter file path" and path_direct and not os.path.exists(path_direct):
        st.error(f"File not found: {path_direct}")
    else:
        st.info("Upload a .mat choice file or enter its path to get started.")
    st.stop()

if not run_btn:
    if input_mode == "Upload file":
        name = uploaded.name.replace('_suniyya.mat', '').replace('.mat', '')
    else:
        name = os.path.basename(path_direct).replace('_suniyya.mat', '').replace('.mat', '')
    st.markdown(f"**File:** {name}")
    st.markdown(f"Ready: **{dim}D**, **{max_iterations} max iterations**")
    st.stop()

# --- resolve path ---
if input_mode == "Upload file":
    with tempfile.NamedTemporaryFile(suffix='.mat', delete=False) as tmp:
        tmp.write(uploaded.read())
        filepath = tmp.name
    name = uploaded.name.replace('_suniyya.mat', '').replace('.mat', '')
else:
    filepath = path_direct
    name = os.path.basename(path_direct).replace('_suniyya.mat', '').replace('.mat', '')

st.subheader(name)
st.caption(f"{dim}D · {max_iterations} max iterations")

# --- load ---
with st.spinner("Loading file..."):
    responses, repeats, metadata, stim_list = load_choices(filepath)
total_triads = sum(repeats.values())
st.success(f"Loaded: {len(stim_list)} stimuli, {total_triads} total trials")

# --- run MDS ---
st.markdown("#### Fitting MDS...")
with st.spinner(f"Running {dim}D MDS..."):
    coords, ll, residuals = run_mds(
        responses, repeats, stim_list, dim, max_iterations,
        log_every=print_every if print_every > 0 else 0,
        label=name
    )

final_ll = -ll / total_triads
st.metric("Final LL (per triad)", f"{final_ll:.4f}")

# --- convergence plot ---
if residuals:
    st.markdown("#### Convergence")
    itrs, lls = zip(*residuals)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(itrs),
        y=[-l / total_triads for l in lls],
        mode='lines+markers',
        marker=dict(size=4),
        name=name
    ))
    fig.update_layout(
        xaxis_title="Iteration",
        yaxis_title="LL per triad",
        height=350,
        margin=dict(t=20, b=40)
    )
    st.plotly_chart(fig, use_container_width=True)

# --- coordinates table ---
st.markdown("#### Coordinates")
import pandas as pd
coord_df = pd.DataFrame(
    coords,
    index=stim_list,
    columns=[f"dim{i+1}" for i in range(dim)]
)
st.dataframe(coord_df, use_container_width=True)

# --- download ---
st.markdown("#### Download")
out_filename = f"{name}_{dim}d_coords.mat"
out_dict = {
    'coordinates': coords,
    'stim_list': np.array(stim_list, dtype=object),
    'final_ll': final_ll,
    'n_dim': dim,
    'max_iterations': max_iterations,
}
with tempfile.NamedTemporaryFile(suffix='.mat', delete=False) as tmp_out:
    savemat(tmp_out.name, out_dict)
    tmp_out.seek(0)
    with open(tmp_out.name, 'rb') as f:
        mat_bytes = f.read()

st.download_button(
    label=f"Download {out_filename}",
    data=mat_bytes,
    file_name=out_filename,
    mime="application/octet-stream"
)
