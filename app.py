"""
app.py — Streamlit UI for surrogate MDS analysis.

Run from inside rs-software:
    cd ~/Downloads/rs-software
    streamlit run ../app.py
"""

import sys
import os
import tempfile
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from scipy.linalg import orthogonal_procrustes
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rs-software')
                if 'rs-software' not in os.getcwd() else '.')

from src.rs_py.utils.util import load_choices
from src.rs_py.utils.config import CONFIG
import src.rs_py.model.fit_geometric_models as rs


# ---------------------------------------------------------------------------
# core functions (same logic as rs_surrogate.py)
# ---------------------------------------------------------------------------

def load_mat(path):
    try:
        responses, repeats, metadata, stim_list = load_choices(path)
    except (KeyError, TypeError) as e:
        st.error(
            "Could not load this file. Make sure you are uploading a **choices** file "
            "(e.g. `bgca3pt_choices_SN_sess01_10.mat`), not a coordinates file. "
            f"Details: {e}"
        )
        st.stop()
    return responses, repeats, stim_list


def run_mds(responses, repeats, stim_list, dim, max_iterations, log_every=0):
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
    }
    coords, ll, residuals = rs.points_of_best_fit(responses, repeats, args)
    return coords, ll, residuals


def align_to_shared_stimuli(coords1, stims1, coords2, stims2):
    shared = [s for s in stims1 if s in set(stims2)]
    if len(shared) == 0:
        raise ValueError("No shared stimuli between the two datasets.")
    idx1 = [list(stims1).index(s) for s in shared]
    idx2 = [list(stims2).index(s) for s in shared]
    return coords1[idx1], coords2[idx2], shared


def compute_disparity(coords1, coords2, stims1=None, stims2=None):
    if stims1 is not None and stims2 is not None:
        coords1, coords2, shared = align_to_shared_stimuli(coords1, stims1, coords2, stims2)
        if len(shared) < len(stims1) or len(shared) < len(stims2):
            st.info(f"Note: {len(shared)} shared stimuli found. Procrustes computed on shared stimuli only.")
    c1 = coords1 - coords1.mean(axis=0)
    c2 = coords2 - coords2.mean(axis=0)
    R, _ = orthogonal_procrustes(c1, c2)
    c2_aligned = c2 @ R.T
    return np.linalg.norm(c1 - c2_aligned, 'fro') / np.linalg.norm(c2, 'fro') ** 2


def pool_observations(resp1, rep1, resp2, rep2):
    observations = []
    for key, count in resp1.items():
        total = rep1[key]
        observations.extend([(key, 1)] * count)
        observations.extend([(key, 0)] * (total - count))
    for key, count in resp2.items():
        total = rep2[key]
        observations.extend([(key, 1)] * count)
        observations.extend([(key, 0)] * (total - count))
    return observations


def resample_dataset(observations, resp1, rep1, method='with_replacement'):
    pool = {}
    for key, outcome in observations:
        if key not in pool:
            pool[key] = []
        pool[key].append(outcome)

    surrogate_responses = {}
    surrogate_repeats = {}

    if method == 'without_replacement_paired':
        leftover = {k: list(v) for k, v in pool.items()}

    for key in resp1:
        n_trials = rep1[key]
        outcomes = pool.get(key, [])

        if method == 'with_replacement':
            if len(outcomes) > 0:
                draws = np.random.choice(outcomes, size=n_trials, replace=True)
            else:
                draws = np.random.randint(0, 2, size=n_trials)

        elif method == 'without_replacement':
            if len(outcomes) >= n_trials:
                idx = np.random.choice(len(outcomes), size=n_trials, replace=False)
                draws = np.array(outcomes)[idx]
            else:
                draws = np.random.randint(0, 2, size=n_trials)

        elif method == 'without_replacement_paired':
            avail = leftover.get(key, [])
            if len(avail) >= n_trials:
                idx = np.random.choice(len(avail), size=n_trials, replace=False)
                draws = np.array(avail)[idx]
                leftover[key] = [avail[i] for i in range(len(avail)) if i not in idx]
            else:
                draws = np.random.randint(0, 2, size=n_trials)

        surrogate_responses[key] = int(np.array(draws).sum())
        surrogate_repeats[key] = n_trials

    return surrogate_responses, surrogate_repeats


def resample_paired_b(resp2, rep2, leftover):
    surrogate_responses = {}
    surrogate_repeats = {}
    for key in resp2:
        n_trials = rep2[key]
        avail = leftover.get(key, [])
        if len(avail) >= n_trials:
            draws = avail[:n_trials]
        else:
            draws = list(avail) + list(np.random.randint(0, 2, size=n_trials - len(avail)))
        surrogate_responses[key] = int(sum(draws))
        surrogate_repeats[key] = n_trials
    return surrogate_responses, surrogate_repeats


# ---------------------------------------------------------------------------
# Streamlit app
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Surrogate MDS", layout="wide")

st.sidebar.title("Surrogate MDS")
st.sidebar.markdown("---")

# --- file input ---
st.sidebar.subheader("Datasets")
input_mode = st.sidebar.radio("Input method", ["Upload files", "Enter file paths"], horizontal=True)

if input_mode == "Upload files":
    file1 = st.sidebar.file_uploader("Dataset 1 (.mat)", type="mat", key="f1")
    file2 = st.sidebar.file_uploader("Dataset 2 (.mat)", type="mat", key="f2")
    path1_direct = None
    path2_direct = None
else:
    file1 = None
    file2 = None
    path1_direct = st.sidebar.text_input("Path to dataset 1", placeholder="/path/to/file1.mat")
    path2_direct = st.sidebar.text_input("Path to dataset 2", placeholder="/path/to/file2.mat")

st.sidebar.markdown("---")

# --- settings ---
st.sidebar.subheader("Settings")
dim = st.sidebar.slider("Dimensions", 1, 10, 2)
n_surrogates = st.sidebar.slider("Number of surrogates (0 = prelim)", 0, 200, 30)
max_iterations = st.sidebar.slider("Max iterations", 100, 5000, 500, step=100)
print_every = st.sidebar.slider("Print convergence table every N iters (0 = off)", 0, 500, 0, step=50)
resample_method = st.sidebar.selectbox(
    "Resampling method",
    ["with_replacement", "without_replacement", "without_replacement_paired"],
    format_func=lambda x: {
        "with_replacement": "With replacement (default)",
        "without_replacement": "Without replacement",
        "without_replacement_paired": "Without replacement, paired",
    }[x]
)

st.sidebar.markdown("---")
run_btn = st.sidebar.button("Run analysis", type="primary", use_container_width=True)

# --- main area ---
st.title("Surrogate MDS Analysis")

# check inputs ready
if input_mode == "Upload files":
    ready = file1 is not None and file2 is not None
else:
    ready = bool(path1_direct) and bool(path2_direct) and os.path.exists(path1_direct) and os.path.exists(path2_direct)

if not ready:
    if input_mode == "Upload files":
        st.info("Upload two .mat files in the sidebar to get started.")
    else:
        if path1_direct and not os.path.exists(path1_direct):
            st.error(f"File not found: {path1_direct}")
        elif path2_direct and not os.path.exists(path2_direct):
            st.error(f"File not found: {path2_direct}")
        else:
            st.info("Enter paths to two .mat files in the sidebar to get started.")
    st.stop()

if not run_btn:
    if input_mode == "Upload files":
        n1 = file1.name.replace('_suniyya.mat', '').replace('.mat', '')
        n2 = file2.name.replace('_suniyya.mat', '').replace('.mat', '')
    else:
        n1 = os.path.basename(path1_direct).replace('_suniyya.mat', '').replace('.mat', '')
        n2 = os.path.basename(path2_direct).replace('_suniyya.mat', '').replace('.mat', '')
    st.markdown(f"**Dataset 1:** {n1}")
    st.markdown(f"**Dataset 2:** {n2}")
    st.markdown(f"Ready to run: **{dim}D**, **{n_surrogates} surrogates**, **{max_iterations} max iterations**")
    st.stop()

# --- resolve paths ---
if input_mode == "Upload files":
    with tempfile.NamedTemporaryFile(suffix='.mat', delete=False) as tmp1:
        tmp1.write(file1.read())
        path1 = tmp1.name
    with tempfile.NamedTemporaryFile(suffix='.mat', delete=False) as tmp2:
        tmp2.write(file2.read())
        path2 = tmp2.name
    name1 = file1.name.replace('_suniyya.mat', '').replace('.mat', '')
    name2 = file2.name.replace('_suniyya.mat', '').replace('.mat', '')
else:
    path1 = path1_direct
    path2 = path2_direct
    name1 = os.path.basename(path1).replace('_suniyya.mat', '').replace('.mat', '')
    name2 = os.path.basename(path2).replace('_suniyya.mat', '').replace('.mat', '')

st.subheader(f"{name1}  vs  {name2}")
st.caption(f"{dim}D · {n_surrogates} surrogates · {max_iterations} max iterations · {resample_method.replace('_', ' ')}")

# load files
with st.spinner("Loading files..."):
    resp1, rep1, stims1 = load_mat(path1)
    resp2, rep2, stims2 = load_mat(path2)

total_triads1 = sum(rep1.values())
total_triads2 = sum(rep2.values())

# real data MDS
st.markdown("#### Real data MDS")
prog = st.progress(0, text="Fitting real data...")

with st.spinner(f"Running {dim}D MDS on dataset 1..."):
    real_coords1, real_ll1, residuals1 = run_mds(resp1, rep1, stims1, dim, max_iterations, log_every=1)
prog.progress(50, text="Dataset 1 done...")

with st.spinner(f"Running {dim}D MDS on dataset 2..."):
    real_coords2, real_ll2, residuals2 = run_mds(resp2, rep2, stims2, dim, max_iterations, log_every=1)
prog.progress(100, text="Real data done.")

real_disparity = compute_disparity(real_coords1, real_coords2, stims1, stims2)
final_ll1 = -real_ll1 / total_triads1
final_ll2 = -real_ll2 / total_triads2

col1, col2, col3 = st.columns(3)
col1.metric(f"{name1} LL", f"{final_ll1:.4f}")
col2.metric(f"{name2} LL", f"{final_ll2:.4f}")
col3.metric("Real disparity", f"{real_disparity:.4f}")

# convergence plot
if residuals1 or residuals2:
    st.markdown("#### Convergence")
    fig_conv = go.Figure()
    if residuals1:
        itrs1, lls1 = zip(*residuals1)
        fig_conv.add_trace(go.Scatter(
            x=list(itrs1), y=[-l / total_triads1 for l in lls1],
            mode='lines+markers', name=name1, marker=dict(size=4)
        ))
    if residuals2:
        itrs2, lls2 = zip(*residuals2)
        fig_conv.add_trace(go.Scatter(
            x=list(itrs2), y=[-l / total_triads2 for l in lls2],
            mode='lines+markers', name=name2, marker=dict(size=4)
        ))
    fig_conv.update_layout(
        xaxis_title="Iteration", yaxis_title="LL per triad",
        height=350, margin=dict(l=40, r=20, t=20, b=40)
    )
    st.plotly_chart(fig_conv, use_container_width=True)

# prelim mode — stop here
if n_surrogates == 0:
    st.success("Prelim run complete. Check the convergence plot above to decide how many iterations you need, then rerun with surrogates.")
    os.unlink(path1)
    os.unlink(path2)
    st.stop()

# --- surrogates ---
st.markdown("#### Surrogate runs")

import multiprocessing as mp

observations = pool_observations(resp1, rep1, resp2, rep2)

def _run_one_surrogate(args):
    seed, s_resp1, s_rep1, s_resp2, s_rep2, stims1, stims2, dim, max_iterations = args
    coords1, ll1, _ = run_mds(s_resp1, s_rep1, stims1, dim, max_iterations)
    coords2, ll2, _ = run_mds(s_resp2, s_rep2, stims2, dim, max_iterations)
    disp = compute_disparity(coords1, coords2, stims1, stims2)
    ll_a = -ll1 / sum(s_rep1.values())
    ll_b = -ll2 / sum(s_rep2.values())
    return disp, ll_a, ll_b

# build all surrogate pairs first
jobs = []
for seed in range(n_surrogates):
    np.random.seed(seed)
    if resample_method == 'without_replacement_paired':
        pool_tmp = {}
        for key, outcome in observations:
            pool_tmp.setdefault(key, []).append(outcome)
        s_resp1, s_rep1 = resample_dataset(observations, resp1, rep1, resample_method)
        s_resp2, s_rep2 = resample_paired_b(resp2, rep2, pool_tmp)
    else:
        s_resp1, s_rep1 = resample_dataset(observations, resp1, rep1, resample_method)
        s_resp2, s_rep2 = resample_dataset(observations, resp2, rep2, resample_method)
    jobs.append((seed, s_resp1, s_rep1, s_resp2, s_rep2, stims1, stims2, dim, max_iterations))

try:
    with st.spinner(f"Running {n_surrogates} surrogates in parallel..."):
        with mp.Pool(processes=mp.cpu_count()) as pool:
            results = pool.map(_run_one_surrogate, jobs)
except Exception:
    st.warning("Parallel processing unavailable — running sequentially.")
    results = []
    bar = st.progress(0)
    for i, job in enumerate(jobs):
        results.append(_run_one_surrogate(job))
        bar.progress((i + 1) / len(jobs))

surrogate_disparities = np.array([r[0] for r in results])
surrogate_lls = [(r[1], r[2]) for r in results]

# LL table
import pandas as pd
tbl = {
    "Surrogate": list(range(1, n_surrogates + 1)),
    f"LL ({name1})": [f"{r[0]:.4f}" for r in surrogate_lls],
    f"LL ({name2})": [f"{r[1]:.4f}" for r in surrogate_lls],
}
st.dataframe(pd.DataFrame(tbl), use_container_width=True, hide_index=True)
p_value = float(np.mean(surrogate_disparities >= real_disparity))

# --- results ---
st.markdown("#### Results")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Real disparity", f"{real_disparity:.4f}")
m2.metric("Surrogate mean", f"{surrogate_disparities.mean():.4f}")
m3.metric("Surrogate std", f"{surrogate_disparities.std():.4f}")
m4.metric("p-value", f"{p_value:.4f}")

if p_value < 0.05:
    st.success(f"Statistically significant at p = 0.05 (p = {p_value:.4f})")
else:
    st.warning(f"Not statistically significant at p = 0.05 (p = {p_value:.4f})")

# distribution plot
fig_dist = go.Figure()
fig_dist.add_trace(go.Histogram(
    x=surrogate_disparities.tolist(), name="Surrogates",
    marker_color="#378ADD", opacity=0.75,
    nbinsx=20
))
fig_dist.add_vline(
    x=float(real_disparity), line_color="#E24B4A", line_dash="dash",
    annotation_text=f"Real: {real_disparity:.4f}", annotation_position="top right"
)
fig_dist.update_layout(
    xaxis_title="Procrustes disparity", yaxis_title="Count",
    height=300, margin=dict(l=40, r=20, t=20, b=40),
    showlegend=False
)
st.plotly_chart(fig_dist, use_container_width=True)

# full LL table
st.markdown("#### All surrogate LLs")
full_tbl = {
    "Surrogate": list(range(1, n_surrogates + 1)),
    f"LL ({name1})": [f"{r[0]:.4f}" for r in surrogate_lls],
    f"LL ({name2})": [f"{r[1]:.4f}" for r in surrogate_lls],
    "Disparity": [f"{d:.4f}" for d in surrogate_disparities],
}
st.dataframe(full_tbl, use_container_width=True, hide_index=True)

os.unlink(path1)
os.unlink(path2)
