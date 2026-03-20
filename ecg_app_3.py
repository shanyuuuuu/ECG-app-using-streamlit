"""
ECG Signal Processing Dashboard
Supports:
  • Synthetic test signal
  • Upload PhysioNet .dat + .hea files
  • Fetch any PhysioNet record live by ID (e.g. mitdb/100)

Install deps:
    pip install streamlit wfdb numpy scipy matplotlib

Run:
    streamlit run ecg_app.py
"""

import io
import tempfile
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import butter, iirnotch, filtfilt, freqz, find_peaks
import streamlit as st

# wfdb is optional – caught gracefully if not installed
try:
    import wfdb
    WFDB_AVAILABLE = True
except ImportError:
    WFDB_AVAILABLE = False

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="ECG Signal Processor",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CSS  – dark clinical theme
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
    background-color: #0d1117;
    color: #e6edf3;
}
[data-testid="stSidebar"] {
    background-color: #161b22;
    border-right: 1px solid #21262d;
}
[data-testid="stSidebar"] .stMarkdown h3 {
    color: #58a6ff;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.78rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-top: 1.4rem;
    padding-bottom: 0.3rem;
    border-bottom: 1px solid #21262d;
}
[data-testid="stSlider"] label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.75rem;
    color: #8b949e;
    letter-spacing: 0.05em;
}
[data-testid="stMetric"] {
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 8px;
    padding: 1rem 1.2rem;
}
[data-testid="stMetric"] label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    color: #8b949e;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
[data-testid="stMetric"] [data-testid="stMetricValue"] {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.55rem;
    color: #58a6ff;
    font-weight: 600;
}
[data-testid="stTabs"] [role="tab"] {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.78rem;
    letter-spacing: 0.06em;
    color: #8b949e;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    color: #58a6ff;
    border-bottom: 2px solid #58a6ff;
}
.ecg-header { display:flex; align-items:baseline; gap:0.8rem; margin-bottom:0.2rem; }
.ecg-header h1 {
    font-family:'IBM Plex Mono',monospace; font-size:1.6rem; font-weight:600;
    color:#e6edf3; margin:0; letter-spacing:-0.02em;
}
.badge {
    font-family:'IBM Plex Mono',monospace; font-size:0.65rem; color:#3fb950;
    background:#0f2d17; border:1px solid #238636; border-radius:4px;
    padding:2px 8px; letter-spacing:0.08em; text-transform:uppercase; font-weight:600;
}
.source-badge {
    font-family:'IBM Plex Mono',monospace; font-size:0.65rem; color:#d29922;
    background:#272115; border:1px solid #9e6a03; border-radius:4px;
    padding:2px 8px; letter-spacing:0.08em; text-transform:uppercase; font-weight:600;
}
.sub-header {
    font-family:'IBM Plex Sans',sans-serif; font-size:0.85rem; color:#8b949e;
    margin-bottom:1.6rem; font-weight:300;
}
.divider { border:none; border-top:1px solid #21262d; margin:1rem 0; }
.stButton > button {
    width:100%;
    background:linear-gradient(135deg,#1f6feb,#388bfd);
    color:white; border:none; border-radius:6px;
    font-family:'IBM Plex Mono',monospace; font-size:0.82rem; font-weight:600;
    letter-spacing:0.05em; padding:0.65rem 1rem; margin-top:0.5rem;
}
.stButton > button:hover { opacity:0.88; }
h3 {
    font-family:'IBM Plex Mono',monospace; font-size:0.82rem;
    letter-spacing:0.1em; text-transform:uppercase;
    color:#58a6ff; margin-top:1.5rem; margin-bottom:0.6rem;
}
.signal-info {
    background:#161b22; border:1px solid #21262d; border-radius:8px;
    padding:0.8rem 1rem; font-family:'IBM Plex Mono',monospace;
    font-size:0.75rem; color:#8b949e; margin-bottom:1rem;
}
.signal-info span { color:#e6edf3; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Matplotlib dark style
# ─────────────────────────────────────────────────────────────────────────────

plt.rcParams.update({
    "figure.facecolor":  "#0d1117",
    "axes.facecolor":    "#161b22",
    "axes.edgecolor":    "#30363d",
    "axes.labelcolor":   "#8b949e",
    "axes.titlecolor":   "#e6edf3",
    "xtick.color":       "#8b949e",
    "ytick.color":       "#8b949e",
    "grid.color":        "#21262d",
    "grid.linewidth":    0.8,
    "text.color":        "#e6edf3",
    "legend.facecolor":  "#161b22",
    "legend.edgecolor":  "#30363d",
    "legend.fontsize":   7.5,
    "font.family":       "monospace",
    "axes.titlesize":    9,
    "axes.labelsize":    8,
})

COLORS = {
    "raw":    "#58a6ff",
    "clean":  "#f0883e",
    "norm":   "#58a6ff",
    "bp":     "#bc8cff",
    "sq":     "#3fb950",
    "thresh": "#6e7681",
    "rpeak":  "#f85149",
    "reject": "#d29922",
}

# ─────────────────────────────────────────────────────────────────────────────
# DSP functions  (identical to notebook)
# ─────────────────────────────────────────────────────────────────────────────

def highpass_filter(data, cutoff=0.5, fs=360, order=4):
    nyq = fs / 2.0
    b, a = butter(order, cutoff / nyq, btype="high", analog=False)
    return filtfilt(b, a, data), b, a

def lowpass_filter(data, cutoff=40.0, fs=360, order=4):
    nyq = fs / 2.0
    b, a = butter(order, cutoff / nyq, btype="low", analog=False)
    return filtfilt(b, a, data), b, a

def notch_filter(data, notch_freq=50.0, quality_factor=30.0, fs=360):
    nyq = fs / 2.0
    b, a = iirnotch(notch_freq / nyq, quality_factor)
    return filtfilt(b, a, data), b, a

def bandpass_filter(data, low=5.0, high=15.0, fs=360, order=4):
    nyq = fs / 2.0
    b, a = butter(order, [low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, data)

def normalize(x):
    return (x - np.mean(x)) / (np.std(x) + 1e-8)

def post_filter_peaks(peaks, signal, fs, refractory_s=0.20, amp_ratio=0.30):
    if len(peaks) == 0:
        return peaks
    amps  = signal[peaks]
    peaks = peaks[amps >= amp_ratio * np.median(amps)]
    min_gap  = int(refractory_s * fs)
    accepted = []
    skip     = set()
    for i, pk in enumerate(peaks):
        if i in skip:
            continue
        accepted.append(pk)
        for j in range(i + 1, len(peaks)):
            if peaks[j] - pk < min_gap:
                if signal[peaks[j]] > signal[accepted[-1]]:
                    accepted[-1] = peaks[j]
                skip.add(j)
            else:
                break
    return np.array(accepted, dtype=int)

def snap_to_max(peaks, bp_signal, win=10):
    refined = []
    for p in peaks:
        lo = max(0, p - win)
        hi = min(len(bp_signal), p + win)
        refined.append(lo + np.argmax(bp_signal[lo:hi]))
    return np.array(refined, dtype=int)

# ─────────────────────────────────────────────────────────────────────────────
# Signal sources
# ─────────────────────────────────────────────────────────────────────────────

def generate_synthetic(fs, duration, heart_rate, noise_bw, noise_50hz, noise_drift):
    """Gaussian QRS synthetic ECG with additive noise."""
    t = np.linspace(0, duration, int(fs * duration), endpoint=False)

    def make_qrs(width=0.03):
        t_q = np.linspace(-0.1, 0.1, int(fs * 0.2), endpoint=False)
        return np.exp(-0.5 * (t_q / width) ** 2)

    ecg  = np.zeros_like(t)
    qrs  = make_qrs()
    half = len(qrs) // 2
    rr   = 60.0 / heart_rate
    beat_times = np.arange(rr * 0.5, duration, rr)

    for bt in beat_times:
        idx = int(bt * fs)
        lo  = max(0, idx - half)
        hi  = min(len(ecg), idx + half)
        ecg[lo:hi] += qrs[half - (idx - lo): half + (hi - idx)]

    ecg += noise_drift * np.sin(2 * np.pi * 0.30 * t)
    ecg += noise_bw    * np.random.randn(len(t))
    ecg += noise_50hz  * np.sin(2 * np.pi * 50.0 * t)
    ecg += (noise_drift * 0.4) * np.sin(2 * np.pi * 0.05 * t)

    true_peaks = [int(bt * fs) for bt in beat_times if bt * fs < len(t)]
    return t, ecg, true_peaks, fs


def load_wfdb_record(record, channel=0, max_seconds=30):
    """Load a wfdb.Record and return (t, signal, fs, channel_name)."""
    fs  = record.fs
    sig = record.p_signal[:, channel].astype(float)
    sig = sig[: int(max_seconds * fs)]
    sig = np.where(np.isnan(sig), 0.0, sig)
    n   = len(sig)
    t   = np.linspace(0, n / fs, n, endpoint=False)
    name = (record.sig_name[channel]
            if record.sig_name else f"ch{channel}")
    return t, sig, fs, name


def extract_r_peaks_from_annotation(ann, max_samples, beat_symbol="N"):
    """
    Extract R-peak sample indices from a wfdb Annotation object.

    PhysioNet annotation symbols:
      Normal beat types : N, L, R, B, A, a, J, S, V, r, F, e, j, n, E, /, f, Q
      Non-beat types    : everything else (rhythm labels, noise markers, etc.)

    We accept ALL beat-type symbols, not just 'N', because real recordings
    contain PVCs (V), bundle-branch blocks (L/R), etc. — all have a true QRS.
    """
    BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ")
    peaks = [s for s, sym in zip(ann.sample, ann.symbol)
             if sym in BEAT_SYMBOLS and s < max_samples]
    return sorted(peaks)


def load_from_uploaded_files(dat_file, hea_file, atr_file=None,
                             channel=0, max_seconds=30):
    """
    Write uploaded bytes to a temp dir, then read with wfdb.
    If atr_file is provided, also read annotations and return R-peak indices.
    Returns (t, signal, fs, channel_name, true_peaks_or_empty_list)
    """
    with tempfile.TemporaryDirectory() as tmp:
        record_name = os.path.splitext(hea_file.name)[0]
        with open(os.path.join(tmp, hea_file.name), "wb") as f:
            f.write(hea_file.read())
        with open(os.path.join(tmp, dat_file.name), "wb") as f:
            f.write(dat_file.read())

        record = wfdb.rdrecord(os.path.join(tmp, record_name))
        t, sig, fs, ch_name = load_wfdb_record(
            record, channel=channel, max_seconds=max_seconds
        )
        max_samples = len(sig)

        true_peaks = []
        if atr_file is not None:
            # Write .atr file — extension must match exactly
            atr_ext  = atr_file.name.split(".")[-1]   # e.g. "atr"
            atr_path = os.path.join(tmp, f"{record_name}.{atr_ext}")
            with open(atr_path, "wb") as f:
                f.write(atr_file.read())
            try:
                ann = wfdb.rdann(os.path.join(tmp, record_name), atr_ext)
                true_peaks = extract_r_peaks_from_annotation(ann, max_samples)
            except Exception as e:
                st.warning(f"Could not read annotation file: {e}")

    return t, sig, fs, ch_name, true_peaks


def fetch_physionet_record(record_id, channel=0, max_seconds=30,
                           load_annotations=False):
    """
    Download a record (and optionally its annotations) from PhysioNet.

    record_id must be in the form  "database/record"  e.g. "mitdb/207".
    wfdb.rdrecord expects the record name (e.g. "207") and the database
    passed separately as pn_dir (e.g. "mitdb").

    Returns (t, signal, fs, channel_name, true_peaks_or_empty_list)
    """
    # Split "mitdb/207" -> pn_dir="mitdb", record_name="207"
    if "/" in record_id:
        pn_dir, record_name = record_id.rsplit("/", 1)
    else:
        pn_dir, record_name = "", record_id

    record = wfdb.rdrecord(record_name, pn_dir=pn_dir)
    t, sig, fs, ch_name = load_wfdb_record(
        record, channel=channel, max_seconds=max_seconds
    )
    max_samples = len(sig)

    true_peaks = []
    if load_annotations:
        # Try common annotation extensions in order
        for ext in ("atr", "qrs", "ann"):
            try:
                ann = wfdb.rdann(record_name, ext, pn_dir=pn_dir)
                true_peaks = extract_r_peaks_from_annotation(ann, max_samples)
                break          # stop at the first one that works
            except Exception:
                continue

    return t, sig, fs, ch_name, true_peaks

# ─────────────────────────────────────────────────────────────────────────────
# Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_pipeline(t, ecg, fs, hp_cutoff, lp_cutoff, notch_freq, notch_q,
                 bp_low, bp_high, height_pct, min_dist_ms,
                 refractory_ms, amp_ratio, snap_win):

    ecg_hp, b_hp, a_hp = highpass_filter(ecg, cutoff=hp_cutoff, fs=fs, order=4)
    ecg_nt, b_nt, a_nt = notch_filter(ecg_hp, notch_freq=notch_freq,
                                       quality_factor=notch_q, fs=fs)
    ecg_cl, b_lp, a_lp = lowpass_filter(ecg_nt, cutoff=lp_cutoff, fs=fs, order=4)

    ecg_norm = normalize(ecg_cl)
    ecg_bp   = bandpass_filter(ecg_norm, low=bp_low, high=bp_high, fs=fs)
    ecg_sq   = ecg_bp ** 2

    min_height   = (height_pct / 100.0) * np.max(ecg_sq)
    min_distance = int((min_dist_ms / 1000.0) * fs)
    candidates, _ = find_peaks(ecg_sq, height=min_height, distance=min_distance)

    r_peaks = post_filter_peaks(candidates, ecg_sq, fs,
                                refractory_s=refractory_ms / 1000.0,
                                amp_ratio=amp_ratio)
    r_peaks = snap_to_max(r_peaks, ecg_bp, win=snap_win)

    return dict(
        ecg_hp=ecg_hp, ecg_cl=ecg_cl, ecg_norm=ecg_norm,
        ecg_bp=ecg_bp, ecg_sq=ecg_sq,
        candidates=candidates, r_peaks=r_peaks,
        min_height=min_height,
        coeffs={"HPF": (b_hp, a_hp), "Notch": (b_nt, a_nt), "LPF": (b_lp, a_lp)},
    )


def compute_metrics(r_peaks, true_peaks, fs, tol_ms=45):
    tol = int((tol_ms / 1000.0) * fs)
    tp  = sum(1 for tp_idx in true_peaks
              if any(abs(r - tp_idx) <= tol for r in r_peaks))
    fp  = len(r_peaks) - tp
    fn  = len(true_peaks) - tp
    sen = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1  = 2 * sen * ppv / (sen + ppv) if (sen + ppv) > 0 else 0.0
    rr_ms = np.diff(r_peaks) / fs * 1000 if len(r_peaks) > 1 else None
    hr    = 60 / (np.mean(rr_ms) / 1000) if rr_ms is not None else None
    return dict(tp=tp, fp=fp, fn=fn, sen=sen, ppv=ppv, f1=f1,
                rr_ms=rr_ms, hr=hr,
                n_true=len(true_peaks), n_det=len(r_peaks))

# ─────────────────────────────────────────────────────────────────────────────
# Plot helpers
# ─────────────────────────────────────────────────────────────────────────────

def fig_to_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    plt.close(fig)
    return buf


def plot_pipeline(t, ecg, res):
    fig, axes = plt.subplots(5, 1, figsize=(13, 11), sharex=True)
    fig.subplots_adjust(hspace=0.38, top=0.94)
    fig.suptitle("R-Peak Detection Pipeline", fontsize=11, fontweight="bold",
                 color="#e6edf3", x=0.02, ha="left")

    axes[0].plot(t, ecg, color=COLORS["raw"], lw=0.6, label="Raw ECG")
    axes[0].set_title("Stage 0  |  Raw ECG")
    axes[0].set_ylabel("Amp")
    axes[0].legend(loc="upper right")

    axes[1].plot(t, res["ecg_cl"], color=COLORS["clean"], lw=0.6,
                 label="HPF -> Notch -> LPF")
    axes[1].set_title("Stage 1  |  Pre-cleaned")
    axes[1].set_ylabel("Amp")
    axes[1].legend(loc="upper right")

    axes[2].plot(t, res["ecg_norm"], color=COLORS["norm"], lw=0.6)
    axes[2].set_title("Stage 2  |  Normalized  (zero-mean, unit-variance)")
    axes[2].set_ylabel("Amp")

    axes[3].plot(t, res["ecg_bp"], color=COLORS["bp"], lw=0.6)
    if len(res["r_peaks"]):
        axes[3].scatter(t[res["r_peaks"]], res["ecg_bp"][res["r_peaks"]],
                        color=COLORS["rpeak"], zorder=5, s=50, marker="^",
                        label="R-peaks")
    axes[3].set_title("Stage 3  |  Band-pass 5-15 Hz + snapped R-peaks")
    axes[3].set_ylabel("Amp")
    axes[3].legend(loc="upper right")

    axes[4].plot(t, res["ecg_sq"], color=COLORS["sq"], lw=0.6, label="Squared")
    axes[4].axhline(res["min_height"], color=COLORS["thresh"], ls="--", lw=1.1,
                    label=f"Threshold ({res['min_height']:.4f})")
    if len(res["r_peaks"]):
        axes[4].scatter(t[res["r_peaks"]], res["ecg_sq"][res["r_peaks"]],
                        color=COLORS["rpeak"], zorder=5, s=55, marker="^",
                        label="Accepted")
    rejected = np.setdiff1d(res["candidates"], res["r_peaks"])
    if len(rejected):
        axes[4].scatter(t[rejected], res["ecg_sq"][rejected],
                        color=COLORS["reject"], zorder=4, s=30, marker="x",
                        label="Rejected")
    axes[4].set_title("Stages 4-6  |  Squared, threshold, post-filter")
    axes[4].set_ylabel("Amp")
    axes[4].set_xlabel("Time (s)")
    axes[4].legend(loc="upper right")

    for ax in axes:
        ax.grid(True, lw=0.5, alpha=0.6)

    return fig_to_bytes(fig)


def plot_freq_response(res, fs):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.subplots_adjust(wspace=0.38, top=0.88)
    fig.suptitle("Filter Frequency Responses", fontsize=10,
                 fontweight="bold", color="#e6edf3")

    for ax, (key, col, title) in zip(axes, [
        ("HPF",   COLORS["clean"], "High-Pass Filter"),
        ("Notch", COLORS["rpeak"], "Notch Filter"),
        ("LPF",   COLORS["sq"],    "Low-Pass Filter"),
    ]):
        b, a = res["coeffs"][key]
        w, h = freqz(b, a, worN=8192, fs=fs)
        ax.plot(w, 20 * np.log10(np.abs(h) + 1e-10), color=col, lw=1.4)
        ax.axhline(-3, color=COLORS["thresh"], ls=":", lw=1, label="-3 dB")
        ax.set_title(title)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Magnitude (dB)")
        ax.set_ylim(-80, 5)
        ax.grid(True, lw=0.5, alpha=0.6)
        ax.legend()

    return fig_to_bytes(fig)


def plot_rpeaks_only(t, ecg, res):
    fig, ax = plt.subplots(figsize=(13, 3.5))
    ax.plot(t, ecg, color=COLORS["raw"], lw=0.6, alpha=0.55, label="Raw ECG")
    if len(res["r_peaks"]):
        ax.scatter(t[res["r_peaks"]], ecg[res["r_peaks"]],
                   color=COLORS["rpeak"], zorder=5, s=70, marker="^",
                   label=f"R-peaks  (n={len(res['r_peaks'])})")
        for rp in res["r_peaks"]:
            ax.axvline(t[rp], color=COLORS["rpeak"], lw=0.4, alpha=0.2)
    ax.set_title("Detected R-peaks on Raw ECG")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.legend(loc="upper right")
    ax.grid(True, lw=0.5, alpha=0.6)
    fig.tight_layout()
    return fig_to_bytes(fig)


def plot_rr_intervals(res, fs):
    if res["r_peaks"] is None or len(res["r_peaks"]) < 2:
        return None
    rr       = np.diff(res["r_peaks"]) / fs * 1000
    beat_idx = np.arange(1, len(rr) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 3.5))
    axes[0].bar(beat_idx, rr, color=COLORS["bp"], alpha=0.85, width=0.6)
    axes[0].axhline(np.mean(rr), color=COLORS["rpeak"], ls="--", lw=1.2,
                    label=f"Mean {np.mean(rr):.1f} ms")
    axes[0].set_title("RR Intervals (ms)")
    axes[0].set_xlabel("Beat #")
    axes[0].set_ylabel("RR (ms)")
    axes[0].legend()
    axes[0].grid(True, lw=0.5, alpha=0.6)

    axes[1].hist(rr, bins=max(4, len(rr) // 2), color=COLORS["bp"],
                 alpha=0.85, edgecolor="#0d1117")
    axes[1].axvline(np.mean(rr), color=COLORS["rpeak"], ls="--", lw=1.2,
                    label=f"Mean {np.mean(rr):.1f} ms")
    axes[1].set_title("RR Interval Distribution")
    axes[1].set_xlabel("RR (ms)")
    axes[1].set_ylabel("Count")
    axes[1].legend()
    axes[1].grid(True, lw=0.5, alpha=0.6)

    fig.tight_layout()
    return fig_to_bytes(fig)

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div style="margin-bottom:1.2rem">
        <span style="font-family:'IBM Plex Mono',monospace;font-size:1.1rem;
                     color:#58a6ff;font-weight:600;">🫀 ECG Processor</span><br>
        <span style="font-size:0.72rem;color:#6e7681;
                     font-family:'IBM Plex Mono',monospace;">Signal Processing Dashboard</span>
    </div>
    """, unsafe_allow_html=True)

    # ── Signal source ──────────────────────────────────────────────────────
    st.markdown("### Signal Source")
    source = st.radio(
        "Choose input",
        ["Synthetic (test)", "Upload PhysioNet files", "Fetch by Record ID"],
        label_visibility="collapsed",
    )

    # State placeholders
    t = ecg = true_peaks = None
    fs = 360
    sig_label    = "Synthetic"
    signal_ready = False

    # ── Synthetic controls (only when that source is selected) ─────────────
    if source == "Synthetic (test)":
        st.markdown("### Signal")
        fs          = st.selectbox("Sampling rate (Hz)", [250, 360, 500, 1000], index=1)
        duration    = st.slider("Duration (s)",     4,   30,   6,  1)
        heart_rate  = st.slider("Heart rate (bpm)", 40,  150,  75, 1)

        st.markdown("### Noise Levels")
        noise_bw    = st.slider("Broadband EMG",    0.0, 0.8, 0.20, 0.05)
        noise_50hz  = st.slider("50 Hz power-line", 0.0, 0.8, 0.25, 0.05)
        noise_drift = st.slider("Baseline wander",  0.0, 0.8, 0.40, 0.05)

        signal_ready = True

    # ── Upload PhysioNet files ─────────────────────────────────────────────
    elif source == "Upload PhysioNet files":
        if not WFDB_AVAILABLE:
            st.error("wfdb not installed.\n\npip install wfdb")
        else:
            st.markdown("### Upload Files")
            st.caption(
                "Upload the matching .hea and .dat files for one record.  "
                "Optionally upload the .atr annotation file to enable "
                "TP/FP/FN metrics (works with any annotated database, e.g. mitdb)."
            )
            hea_file = st.file_uploader("Header file (.hea)", type=["hea"])
            dat_file = st.file_uploader("Data file   (.dat)", type=["dat"])
            atr_file = st.file_uploader(
                "Annotation file (.atr) — optional",
                type=["atr", "qrs", "ann"],
            )
            max_sec  = st.slider("Max segment (s)", 5, 60, 30, 5)

            if hea_file and dat_file:
                # Pre-read header to list channels
                try:
                    with tempfile.TemporaryDirectory() as tmp:
                        rn = os.path.splitext(hea_file.name)[0]
                        hea_file.seek(0); dat_file.seek(0)
                        with open(os.path.join(tmp, hea_file.name), "wb") as f:
                            f.write(hea_file.read())
                        with open(os.path.join(tmp, dat_file.name), "wb") as f:
                            f.write(dat_file.read())
                        _rec     = wfdb.rdrecord(os.path.join(tmp, rn))
                        n_ch     = _rec.n_sig
                        ch_names = _rec.sig_name or [f"ch{i}" for i in range(n_ch)]
                except Exception:
                    n_ch     = 1
                    ch_names = ["ch0"]

                channel = st.selectbox(
                    "Channel",
                    options=list(range(n_ch)),
                    format_func=lambda i: f"{i}  ({ch_names[i]})",
                )

                if st.button("Load Files"):
                    try:
                        hea_file.seek(0); dat_file.seek(0)
                        if atr_file:
                            atr_file.seek(0)
                        t, ecg, fs, ch_name, true_peaks = load_from_uploaded_files(
                            dat_file, hea_file,
                            atr_file=atr_file,
                            channel=channel, max_seconds=max_sec,
                        )
                        ann_info = (f"  +  {len(true_peaks)} annotated beats"
                                    if true_peaks else "")
                        sig_label = f"{hea_file.name}  ch:{ch_name}"
                        st.session_state.update({
                            "t": t, "ecg": ecg, "fs": fs,
                            "true_peaks": true_peaks,
                            "sig_label":  sig_label,
                            "source":     "real",
                            "results":    None,
                        })
                        signal_ready = True
                        st.success(
                            f"Loaded  {len(ecg)/fs:.1f} s  @  {fs} Hz{ann_info}"
                        )
                    except Exception as e:
                        st.error(f"Load error: {e}")

    # ── Fetch by Record ID ─────────────────────────────────────────────────
    else:
        if not WFDB_AVAILABLE:
            st.error("wfdb not installed.\n\npip install wfdb")
        else:
            st.markdown("### PhysioNet Record ID")
            st.caption(
                "Format:  database/record\n"
                "Examples: mitdb/100  nstdb/118e00  edb/e0103  afdb/04015"
            )
            record_id = st.text_input("Record ID", value="mitdb/100")
            max_sec   = st.slider("Max segment (s)", 5, 60, 30, 5)
            load_ann  = st.checkbox(
                "Load annotations (TP/FP/FN metrics)",
                value=True,
                help=(
                    "Fetches the .atr annotation file alongside the signal. "
                    "Works for databases that have beat annotations "
                    "(mitdb, nstdb, edb, afdb, etc.). "
                    "Uncheck for databases without annotations."
                ),
            )

            channel = st.number_input(
                "Channel index", min_value=0, max_value=15, value=0, step=1,
                help="0 = first channel (MLII for mitdb)"
            )

            if st.button("Fetch from PhysioNet"):
                with st.spinner(f"Downloading {record_id} ..."):
                    try:
                        t, ecg, fs, ch_name, true_peaks = fetch_physionet_record(
                            record_id,
                            channel=int(channel),
                            max_seconds=max_sec,
                            load_annotations=load_ann,
                        )
                        ann_info  = (f"  +  {len(true_peaks)} annotated beats"
                                     if true_peaks else "")
                        sig_label = f"{record_id}  ch:{ch_name}"
                        st.session_state.update({
                            "t": t, "ecg": ecg, "fs": fs,
                            "true_peaks": true_peaks,
                            "sig_label":  sig_label,
                            "source":     "real",
                            "results":    None,
                        })
                        signal_ready = True
                        st.success(
                            f"Loaded  {len(ecg)/fs:.1f} s  @  {fs} Hz{ann_info}"
                        )
                    except Exception as e:
                        st.error(f"Fetch error: {e}")

    # ── Pipeline tuning (always visible) ──────────────────────────────────
    st.markdown("### Stage 1 — Pre-clean")
    hp_cutoff     = st.slider("HPF cutoff (Hz)",      0.1, 2.0, 0.5,  0.1)
    lp_cutoff     = st.slider("LPF cutoff (Hz)",      20,  100, 40,   1)
    notch_freq    = st.slider("Notch freq (Hz)",      40,  60,  50,   1)
    notch_q       = st.slider("Notch Q factor",       5,   60,  30,   1)

    st.markdown("### Stage 3 — QRS Enhancement")
    bp_low        = st.slider("Band-pass low (Hz)",   1,   10,  5,    1)
    bp_high       = st.slider("Band-pass high (Hz)",  10,  30,  15,   1)

    st.markdown("### Stage 5 — Detection")
    height_pct    = st.slider("Min peak height (%)",  10,  90,  50,   5)
    min_dist_ms   = st.slider("Min distance (ms)",    100, 400, 250,  10)

    st.markdown("### Stage 6 — Post-filter")
    refractory_ms = st.slider("Refractory (ms)",      100, 300, 200,  10)
    amp_ratio     = st.slider("Amplitude ratio",      0.1, 0.6, 0.3,  0.05)
    snap_win      = st.slider("Snap window (samples)", 3,  25,  10,   1)

    run_btn = st.button("Run Pipeline")

# ─────────────────────────────────────────────────────────────────────────────
# Restore real-signal state across reruns
# ─────────────────────────────────────────────────────────────────────────────

if st.session_state.get("source") == "real":
    t          = st.session_state["t"]
    ecg        = st.session_state["ecg"]
    fs         = st.session_state["fs"]
    true_peaks = st.session_state["true_peaks"]
    sig_label  = st.session_state["sig_label"]
    signal_ready = True

# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────

badge_class = "badge" if source == "Synthetic (test)" else "source-badge"
st.markdown(f"""
<div class="ecg-header">
    <h1>ECG Signal Processor</h1>
    <span class="{badge_class}">{sig_label}</span>
</div>
<div class="sub-header">
    HPF &nbsp;&#8594;&nbsp; Notch &nbsp;&#8594;&nbsp; LPF &nbsp;&#8594;&nbsp;
    Normalise &nbsp;&#8594;&nbsp; Band-pass &nbsp;&#8594;&nbsp;
    Square &nbsp;&#8594;&nbsp; Peak detect &nbsp;&#8594;&nbsp; Post-filter &nbsp;&#8594;&nbsp; Snap
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Guard: nothing loaded yet for real sources
# ─────────────────────────────────────────────────────────────────────────────

if not signal_ready:
    st.info("Choose a signal source in the sidebar, then load or fetch the signal.")
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# Generate synthetic signal when that mode is active
# ─────────────────────────────────────────────────────────────────────────────

if source == "Synthetic (test)":
    if "results" not in st.session_state or run_btn:
        np.random.seed(42)
        t, ecg, true_peaks, fs = generate_synthetic(
            fs=fs, duration=duration, heart_rate=heart_rate,
            noise_bw=noise_bw, noise_50hz=noise_50hz, noise_drift=noise_drift,
        )
        # clear any previously loaded real signal
        st.session_state.pop("source", None)

# ─────────────────────────────────────────────────────────────────────────────
# Run pipeline  (auto on first load for synthetic; on button press otherwise)
# ─────────────────────────────────────────────────────────────────────────────

should_run = (
    run_btn
    or st.session_state.get("results") is None
    or source == "Synthetic (test)"
)

if should_run and t is not None:
    with st.spinner("Running pipeline..."):
        res     = run_pipeline(
            t, ecg, fs,
            hp_cutoff=hp_cutoff, lp_cutoff=lp_cutoff,
            notch_freq=notch_freq, notch_q=notch_q,
            bp_low=bp_low, bp_high=bp_high,
            height_pct=height_pct, min_dist_ms=min_dist_ms,
            refractory_ms=refractory_ms, amp_ratio=amp_ratio,
            snap_win=snap_win,
        )
        metrics = compute_metrics(res["r_peaks"], true_peaks, fs)
        st.session_state["results"]  = res
        st.session_state["metrics"]  = metrics
        st.session_state["t_plot"]   = t
        st.session_state["ecg_plot"] = ecg
        st.session_state["fs_plot"]  = fs

res      = st.session_state.get("results")
metrics  = st.session_state.get("metrics")
t_plot   = st.session_state.get("t_plot",   t)
ecg_plot = st.session_state.get("ecg_plot", ecg)
fs_plot  = st.session_state.get("fs_plot",  fs)

if res is None or metrics is None:
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# Signal info bar
# ─────────────────────────────────────────────────────────────────────────────

dur_s  = len(ecg_plot) / fs_plot
hr_val = f"{metrics['hr']:.1f}" if metrics["hr"] else "—"
rr_val = (f"{np.mean(metrics['rr_ms']):.0f} ms"
          if metrics["rr_ms"] is not None else "—")

st.markdown(f"""
<div class="signal-info">
    Duration: <span>{dur_s:.1f} s</span> &nbsp;|&nbsp;
    Fs: <span>{fs_plot} Hz</span> &nbsp;|&nbsp;
    Samples: <span>{len(ecg_plot):,}</span> &nbsp;|&nbsp;
    Detected beats: <span>{metrics['n_det']}</span> &nbsp;|&nbsp;
    Mean RR: <span>{rr_val}</span>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Metric cards
# ─────────────────────────────────────────────────────────────────────────────

cols   = st.columns(7)
has_gt = bool(true_peaks)  # True only for synthetic (ground truth known)
labels = [
    ("True Beats",  str(metrics["n_true"]) if has_gt else "—"),
    ("Detected",    str(metrics["n_det"])),
    ("TP/FP/FN",    f"{metrics['tp']}/{metrics['fp']}/{metrics['fn']}"
                    if has_gt else "N/A"),
    ("Sensitivity", f"{metrics['sen']*100:.1f}%" if has_gt else "N/A"),
    ("Precision",   f"{metrics['ppv']*100:.1f}%" if has_gt else "N/A"),
    ("F1-Score",    f"{metrics['f1']*100:.1f}%"  if has_gt else "N/A"),
    ("HR estimate", f"{hr_val} bpm"),
]
for col, (label, val) in zip(cols, labels):
    col.metric(label, val)

if not has_gt:
    st.caption(
        "TP / Sensitivity / Precision / F1 require ground-truth annotations. "
        "For uploaded files, add the .atr file. "
        "For fetched records, enable **Load annotations** in the sidebar."
    )

st.markdown("<hr class='divider'>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────────────────────────────────────

tab1, tab2, tab3, tab4 = st.tabs([
    "🔬 Pipeline",
    "📈 R-Peak View",
    "〰️ RR Intervals",
    "📊 Frequency Response",
])

with tab1:
    st.markdown("### Full 5-stage processing pipeline")
    st.image(plot_pipeline(t_plot, ecg_plot, res), use_container_width=True)

with tab2:
    st.markdown("### Detected R-peaks overlaid on raw ECG")
    st.image(plot_rpeaks_only(t_plot, ecg_plot, res), use_container_width=True)
    if len(res["r_peaks"]) > 0:
        st.markdown("### R-peak timestamps")
        peak_times = t_plot[res["r_peaks"]]
        n_show = min(8, len(peak_times))
        pcols  = st.columns(n_show)
        for i, (col, pt) in enumerate(zip(pcols, peak_times[:n_show])):
            col.metric(f"Beat {i+1}", f"{pt:.3f} s")
        if len(peak_times) > 8:
            st.caption(f"... and {len(peak_times) - 8} more beats")

with tab3:
    st.markdown("### Beat-to-beat RR intervals")
    rr_buf = plot_rr_intervals(res, fs_plot)
    if rr_buf:
        st.image(rr_buf, use_container_width=True)
        rr_ms = metrics["rr_ms"]
        cc1, cc2, cc3 = st.columns(3)
        cc1.metric("Mean RR",  f"{np.mean(rr_ms):.1f} ms")
        cc2.metric("Std RR",   f"{np.std(rr_ms):.1f} ms")
        cc3.metric("HR range",
                   f"{60000/np.max(rr_ms):.0f} – {60000/np.min(rr_ms):.0f} bpm")
    else:
        st.info("Need at least 2 detected peaks to compute RR intervals.")

with tab4:
    st.markdown("### Frequency response of each filter stage")
    st.image(plot_freq_response(res, fs_plot), use_container_width=True)
