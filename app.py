"""
Wind Tunnel Data Explorer — Streamlit App
FYP: Low-Speed Wind Tunnel Aerodynamics
"""

import io
import re
import sqlite3
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap

# ── Constants ─────────────────────────────────────────────────────────────────
WING_INCIDENCE    = 2.0        # wing geometric incidence relative to body [deg]
UPWASH_CORR       = 0.77       # upwash correction [deg]
CHORD             = 0.245      # mean aerodynamic chord [m]
WING_SPAN         = 1.500      # span [m]
S_REF             = WING_SPAN * CHORD
_K_TUNNEL         = 0.9321
P_ATM             = 101_325.0  # [Pa]
_DAY_TEMP         = {1: 23.5, 2: 24.5, 3: 27.5, 4: 26.5, 5: 27.5}  # °C
_T_FALLBACK       = 23.5
TAP_XC            = [0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.35, 0.55]
TAP_COLS          = [f"tap_{i:02d}" for i in range(1, 11)]
_AXES             = ["Fx", "Fy", "Fz", "Tx", "Ty", "Tz"]
_XFLR5_AOA_OFFSET = WING_INCIDENCE + 2.0 * UPWASH_CORR   # = 3.54°
_B_SCANIVALVE_V   = 0.005      # V — standard uncertainty per Scanivalve reading

# ── Colormaps ─────────────────────────────────────────────────────────────────
_CMAP_SEQ = LinearSegmentedColormap.from_list(
    "cb_seq_wt", ["#1A3A6E", "#2971B1", "#886A92", "#C05328", "#7A1A1A"], N=256)
_CMAP_DIV = LinearSegmentedColormap.from_list(
    "cb_div_wt", ["#2C5F8A", "#4FA3D4", "#8A7F96", "#D06040", "#8A2020"], N=256)
for _cm in (_CMAP_SEQ, _CMAP_DIV):
    try:
        mpl.colormaps.register(_cm)
    except Exception:
        pass

mpl.rcParams.update({
    "font.family":       "serif",
    "font.serif":        ["Times New Roman", "DejaVu Serif", "serif"],
    "mathtext.fontset":  "stix",
    "axes.titlesize":    12,
    "axes.labelsize":    11,
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
    "legend.fontsize":   8.5,
    "legend.framealpha": 0.88,
    "legend.edgecolor":  "0.6",
    "legend.fancybox":   False,
    "figure.dpi":        120,
})

_MARKERS    = ["o", "s", "^", "v", "D", "p", "h", "P", "X", "*"]
_LINESTYLES = ["-", "--", "-.", ":"]

# ── Configuration display names ───────────────────────────────────────────────
_CONFIG_DISPLAY = {
    "Baseline":           "Baseline 2",
    "BaselineTaps":       "Baseline 1",
    "BaselineTapsRe":     "Baseline 3",
    "BaselineCombined":   "Baseline",
    "Fences":             "Wing fence — 25% semi-span",
    "Fences2":            "Wing fence — 45% semi-span",
    "GurneyFlaps0.1c":    "Gurney flap — 1%c",
    "GurneyFlaps0.2c":    "Gurney flap — 2%c",
    "TripStrip60Taps":    "LE roughness — 60-grit",
    "TripStrip60Asc":     "LE roughness — 60-grit (ascending)",
    "TripStrip60Desc":    "LE roughness — 60-grit (descending)",
    "TripStrip100Taps":   "LE roughness — 100-grit",
    "TripStrip100TapsRe": "LE roughness — 100-grit (Re sweep)",
    "TripStrip150TapsRe": "LE roughness — 150-grit",
    "VGsTapsRe":          "SBVG Strip",
    "TLEFull":            "Tubercle LE",
    "Strakes":            "Junction Strakes",
}

def _disp(cfg: str) -> str:
    return _CONFIG_DISPLAY.get(cfg, cfg)

# ── File paths ────────────────────────────────────────────────────────────────
_HERE     = Path(__file__).parent
DB_PATH   = _HERE / "data" / "load_cell_data.db"
XFLR5_DIR = _HERE / "data" / "xflr5"

_XFLR5_FORCES_RE   = re.compile(
    r"^XLFR5_(.+?)_(\d+(?:\.\d+)?)_Forces$", re.IGNORECASE)
_XFLR5_PRESSURE_RE = re.compile(
    r"^XLFR5_(.+?)_(\d+(?:\.\d+)?)_(-?\d+(?:\.\d+)?)deg_pressure$", re.IGNORECASE)


# ═══════════════════════════════════════════════════════════════════════════════
# Physics helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _air_properties(T_celsius: float) -> tuple:
    T = T_celsius + 273.15
    mu_ref, T_ref, S_suth = 1.716e-5, 273.15, 110.4
    mu  = mu_ref * (T / T_ref) ** 1.5 * (T_ref + S_suth) / (T + S_suth)
    rho = P_ATM / (287.058 * T)
    return rho, mu, mu / rho


def _volt_to_pa(v: float) -> float:
    return (0.331 * v + 0.15) * 100.0


def _compute_q_j(ambient_v: float) -> float:
    return _volt_to_pa(ambient_v) / _K_TUNNEL


def _tap_cp(tap_v: float, q_j: float) -> float:
    return _volt_to_pa(tap_v) / q_j if q_j > 0 else float("nan")


def _tap_u_cp(cp: float, q_j: float) -> float:
    if q_j <= 0 or not np.isfinite(cp):
        return float("nan")
    b = (33.1 * _B_SCANIVALVE_V / q_j) * np.sqrt(1.0 + (cp / _K_TUNNEL) ** 2)
    return 2.0 * b


# ═══════════════════════════════════════════════════════════════════════════════
# Data loading  (cached — only recomputed when inputs change)
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_data
def load_aero_data() -> pd.DataFrame:
    conn = sqlite3.connect(DB_PATH)
    raw = pd.read_sql_query(
        """SELECT day, configuration,
                  tunnel_airspeed AS V,
                  angle_of_attack AS aoa,
                  Fx_mean, Fy_mean, Fz_mean,
                  Tx_mean, Ty_mean, Tz_mean
           FROM measurements
           ORDER BY configuration, V, aoa""",
        conn,
    )
    conn.close()
    return _compute_coefficients(raw)


@st.cache_data
def load_pressure_data() -> pd.DataFrame:
    conn = sqlite3.connect(DB_PATH)
    try:
        df = pd.read_sql_query(
            """SELECT day, configuration,
                      tunnel_airspeed AS V,
                      angle_of_attack AS aoa,
                      ambient_voltage,
                      tap_01, tap_02, tap_03, tap_04, tap_05,
                      tap_06, tap_07, tap_08, tap_09, tap_10
               FROM pressure_taps
               ORDER BY configuration, V, aoa""",
            conn,
        )
    except Exception:
        df = pd.DataFrame()
    conn.close()
    return df


@st.cache_data
def load_xflr5_forces() -> pd.DataFrame:
    if not XFLR5_DIR.exists():
        return pd.DataFrame()
    rows = []
    for csv_path in sorted(XFLR5_DIR.glob("*.csv")):
        m = _XFLR5_FORCES_RE.match(csv_path.stem)
        if not m:
            continue
        config, airspeed = m.group(1), float(m.group(2))
        try:
            with open(csv_path, encoding="utf-8-sig") as fh:
                lines = fh.readlines()
            hi = next((i for i, ln in enumerate(lines)
                       if ln.strip().lower().startswith("alpha")), None)
            if hi is None:
                continue
            hdr = [c.strip() for c in lines[hi].strip().split(",")]
            for ln in lines[hi + 1:]:
                s = ln.strip()
                if not s:
                    continue
                vals = [tok.strip() for tok in s.split(",")]
                rec = {hdr[j]: vals[j] for j in range(min(len(hdr), len(vals)))}
                try:
                    alpha = float(rec["alpha"])
                    CL    = float(rec["CL"])
                    CD    = float(rec["CD"])
                    CM    = float(rec.get("Cm", rec.get("CM", "nan")))
                except (KeyError, ValueError):
                    continue
                rows.append({
                    "configuration": config,
                    "V":             airspeed,
                    "alpha_xflr5":   alpha,
                    "CL": CL, "CD": CD, "CM": CM,
                    "LD": CL / CD if CD > 0 else np.nan,
                })
        except Exception:
            continue
    return pd.DataFrame(rows) if rows else pd.DataFrame()


@st.cache_data
def load_xflr5_pressure() -> pd.DataFrame:
    if not XFLR5_DIR.exists():
        return pd.DataFrame()
    rows = []
    for csv_path in sorted(XFLR5_DIR.glob("*.csv")):
        m = _XFLR5_PRESSURE_RE.match(csv_path.stem)
        if not m:
            continue
        config, airspeed, alpha = m.group(1), float(m.group(2)), float(m.group(3))
        try:
            with open(csv_path, encoding="utf-8-sig") as fh:
                lines = fh.readlines()
            top_data: list = []
            in_top = False
            for ln in lines:
                s = ln.strip()
                if s == "Top Side":
                    in_top = True
                    continue
                if not in_top:
                    continue
                if s.startswith("x,"):
                    continue
                if not s:
                    break
                parts = [p.strip() for p in s.split(",")]
                if len(parts) >= 3:
                    try:
                        top_data.append((float(parts[0]), float(parts[2])))
                    except ValueError:
                        pass
            if not top_data:
                continue
            min_i = min(range(len(top_data)), key=lambda i: top_data[i][0])
            for xc, uv in top_data[min_i:]:
                if xc > 1.0:
                    break
                rows.append({
                    "configuration": config,
                    "V":             airspeed,
                    "alpha_xflr5":   alpha,
                    "xc": xc,
                    "cp": 1.0 - uv ** 2,
                })
        except Exception:
            continue
    return pd.DataFrame(rows) if rows else pd.DataFrame()


# ═══════════════════════════════════════════════════════════════════════════════
# Coefficient computation
# ═══════════════════════════════════════════════════════════════════════════════

def _compute_coefficients(df: pd.DataFrame) -> pd.DataFrame:
    tare = df[df["V"] == 0.0].copy()
    aero = df[df["V"] > 0.0].copy()

    tare_exact = tare.rename(
        columns={f"{ax}_mean": f"{ax}_tare" for ax in _AXES}
    )[["configuration", "aoa"] + [f"{ax}_tare" for ax in _AXES]]

    merged   = aero.merge(tare_exact, on=["configuration", "aoa"], how="left")
    tare_cols = [f"{ax}_tare" for ax in _AXES]
    no_tare  = merged[tare_cols].isna().all(axis=1)

    if no_tare.any():
        fallback = (
            tare.groupby("aoa")[[f"{ax}_mean" for ax in _AXES]]
            .mean()
            .rename(columns={f"{ax}_mean": f"{ax}_tare" for ax in _AXES})
            .reset_index()
        )
        for _, fb in fallback.iterrows():
            mask = no_tare & (merged["aoa"] == fb["aoa"])
            for col in tare_cols:
                merged.loc[mask, col] = fb[col]

    still_missing = merged[tare_cols].isna().all(axis=1)
    merged = merged[~still_missing].copy()

    for ax in _AXES:
        merged[f"{ax}_aero"] = merged[f"{ax}_mean"] - merged[f"{ax}_tare"]

    merged["T_c"] = merged["day"].map(_DAY_TEMP).fillna(_T_FALLBACK)
    air_cache = {t: _air_properties(t) for t in merged["T_c"].unique()}
    merged["rho"] = merged["T_c"].apply(lambda t: air_cache[t][0])
    merged["nu"]  = merged["T_c"].apply(lambda t: air_cache[t][2])
    merged["q"]   = 0.5 * merged["rho"] * merged["V"] ** 2
    merged["Re"]  = (merged["V"] * CHORD / merged["nu"]).round(0).astype(int)

    merged["aoa_eff"]  = merged["aoa"] - UPWASH_CORR
    merged["wing_aoa"] = merged["aoa_eff"] + WING_INCIDENCE + 2.0 * UPWASH_CORR

    alpha = np.deg2rad(merged["aoa_eff"])
    FN    = merged["Fz_aero"]
    FA    = -merged["Fx_aero"]
    qS    = merged["q"] * S_REF

    merged["CL"] = (FN * np.cos(alpha) - FA * np.sin(alpha)) / qS
    merged["CD"] = (FN * np.sin(alpha) + FA * np.cos(alpha)) / qS
    merged["CM"] = merged["Ty_aero"] / (qS * CHORD)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        merged["LD"] = np.where(merged["CD"] > 0,
                                merged["CL"] / merged["CD"], np.nan)
    return merged


# ═══════════════════════════════════════════════════════════════════════════════
# Plot helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _gradient_styles(n: int, cmap=None) -> list:
    if cmap is None:
        cmap = _CMAP_SEQ
    if isinstance(cmap, str):
        cmap = mpl.colormaps.get_cmap(cmap)
    colors = [cmap(i / max(n - 1, 1)) for i in range(n)]
    nm = len(_MARKERS)
    return [(colors[i], _MARKERS[i % nm], _LINESTYLES[(i // nm) % len(_LINESTYLES)])
            for i in range(n)]


def _lighten(color, f: float = 0.55):
    r, g, b, a = mpl.colors.to_rgba(color)
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f, a)


def _xflr5_cfgs_for(exp_config: str, xf: pd.DataFrame) -> list:
    if xf.empty:
        return []
    return [xc for xc in xf["configuration"].unique()
            if exp_config.lower().startswith(xc.lower())]


def _legend(ax, n: int, **kw):
    ncol = max(1, min(4, (n + 11) // 12 + 1))
    ax.legend(loc="best", ncol=ncol, **kw)


def _fig_bytes(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
    buf.seek(0)
    return buf.read()


# ═══════════════════════════════════════════════════════════════════════════════
# Plot functions  (each returns a Figure)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_pressure(config: str, v: float, aoa_vals: list,
                  pres_df: pd.DataFrame,
                  xf_pres: pd.DataFrame,
                  show_err: bool) -> plt.Figure | None:
    sub = pres_df[
        (pres_df["configuration"] == config) &
        (pres_df["V"] == v) &
        (pres_df["aoa"].isin(aoa_vals))
    ]
    if sub.empty:
        return None

    sorted_aoas = sorted(aoa_vals)
    styles = _gradient_styles(len(sorted_aoas), _CMAP_DIV)
    fig, ax = plt.subplots(figsize=(7, 5))

    for (color, marker, ls), aoa in zip(styles, sorted_aoas):
        row = sub[sub["aoa"] == aoa]
        if row.empty:
            continue
        r   = row.iloc[0]
        q_j = _compute_q_j(float(r["ambient_voltage"]))
        cps = [_tap_cp(float(r[c]), q_j) for c in TAP_COLS]
        yerr = [_tap_u_cp(cp, q_j) for cp in cps] if show_err else None
        wing_aoa = aoa + WING_INCIDENCE + UPWASH_CORR
        ax.errorbar(TAP_XC, cps, yerr=yerr,
                    color=color, marker=marker, linestyle=ls,
                    linewidth=1.2, markersize=5, capsize=3,
                    label=f"Wing AoA = {wing_aoa:+.1f}°", zorder=3)

    # XFLR5 Cp overlay
    n_xf = 0
    if not xf_pres.empty:
        target_ints = {round(a + WING_INCIDENCE + UPWASH_CORR) for a in sorted_aoas}
        exp_tgts = [(a - UPWASH_CORR + _XFLR5_AOA_OFFSET, col)
                    for a, (col, _, __) in zip(sorted_aoas, styles)]
        drawn: set = set()
        for xc in _xflr5_cfgs_for(config, xf_pres):
            xs = xf_pres[xf_pres["configuration"] == xc]
            xv = xs["V"].unique()
            nv = xv[np.argmin(np.abs(xv - v))]
            if abs(nv - v) >= 1.5:
                continue
            xs = xs[xs["V"] == nv]
            for alpha in sorted(xs["alpha_xflr5"].unique()):
                if round(alpha) not in target_ints:
                    continue
                best_d, best_c = 999.0, "0.6"
                for et, c in exp_tgts:
                    d = abs(et - alpha)
                    if d < best_d:
                        best_d, best_c = d, c
                curve = xs[xs["alpha_xflr5"] == alpha].sort_values("xc")
                lbl = f"XFLR5 ($\\alpha={alpha:.1f}°$)"
                is_new = lbl not in drawn
                drawn.add(lbl)
                ax.plot(curve["xc"], curve["cp"],
                        color=_lighten(best_c), linestyle="--",
                        linewidth=1.0, label=lbl if is_new else "_", zorder=2)
                n_xf += int(is_new)

    ax.axhline(0, color="0.35", linewidth=0.6, linestyle=":")
    ax.invert_yaxis()
    ax.set_xlabel(r"$x/c$")
    ax.set_ylabel(r"$C_p$")
    ax.set_title(f"Pressure Distribution — {_disp(config)}  ($V={v:.0f}$ m/s)")
    _legend(ax, len(sorted_aoas) + n_xf)
    fig.tight_layout()
    return fig


def plot_aero(config: str, ycol: str, ylabel: str,
              aero_df: pd.DataFrame,
              xf_forces: pd.DataFrame,
              show_xflr5: bool) -> plt.Figure | None:
    sub = aero_df[aero_df["configuration"] == config]
    if sub.empty or ycol not in sub.columns:
        return None

    v_vals = sorted(sub["V"].unique())
    styles = _gradient_styles(len(v_vals))
    fig, ax = plt.subplots(figsize=(7, 5))

    for (color, marker, ls), v in zip(styles, v_vals):
        sv = sub[sub["V"] == v].sort_values("wing_aoa")
        if sv.empty:
            continue
        y = sv["LD"] if ycol == "LD" else sv[ycol]
        ax.plot(sv["wing_aoa"], y,
                color=color, marker=marker, linestyle=ls,
                linewidth=1.2, markersize=5,
                label=f"$V={v:.0f}$ m/s", zorder=3)

    n_xf = 0
    if show_xflr5 and not xf_forces.empty:
        col = "LD" if ycol == "LD" else ycol
        xl, yl_ax = ax.get_xlim(), ax.get_ylim()
        drawn: set = set()
        for xc in _xflr5_cfgs_for(config, xf_forces):
            xs = xf_forces[xf_forces["configuration"] == xc]
            xs = xs[xs["V"].apply(lambda vx: any(abs(vx - ev) < 1.5 for ev in v_vals))]
            if xs.empty or col not in xs.columns:
                continue
            for vx in sorted(xs["V"].unique()):
                sv = xs[xs["V"] == vx].sort_values("alpha_xflr5")
                lbl = f"XFLR5 ($V={vx:.0f}$ m/s)"
                if lbl in drawn:
                    continue
                drawn.add(lbl)
                base_color = _gradient_styles(len(v_vals))[
                    min(range(len(v_vals)),
                        key=lambda i: abs(v_vals[i] - vx))
                ][0]
                ax.plot(sv["alpha_xflr5"], sv[col],
                        color=_lighten(base_color), linestyle="--",
                        linewidth=1.2, label=lbl, zorder=2)
                n_xf += 1
        ax.set_xlim(xl); ax.set_ylim(yl_ax)

    if ycol in ("CL", "CM", "LD"):
        ax.axhline(0, color="0.35", linewidth=0.6, linestyle=":")
    if ycol == "CL":
        ax.axvline(0, color="0.35", linewidth=0.6, linestyle=":")
    ax.set_xlabel("Wing AoA (deg)")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} — {_disp(config)}")
    _legend(ax, len(v_vals) + n_xf)
    fig.tight_layout()
    return fig


def plot_polar(config: str, aero_df: pd.DataFrame,
               xf_forces: pd.DataFrame, show_xflr5: bool) -> plt.Figure | None:
    sub = aero_df[aero_df["configuration"] == config]
    if sub.empty:
        return None

    v_vals = sorted(sub["V"].unique())
    styles = _gradient_styles(len(v_vals))
    fig, ax = plt.subplots(figsize=(6.5, 5))

    aoa_col = "wing_aoa" if "wing_aoa" in sub.columns else "aoa_eff"
    for (color, marker, ls), v in zip(styles, v_vals):
        sv = sub[sub["V"] == v].sort_values(aoa_col)
        if sv.empty:
            continue
        ax.plot(sv["CD"], sv["CL"],
                color=color, marker=marker, linestyle=ls,
                linewidth=1.2, markersize=5,
                label=f"$V={v:.0f}$ m/s", zorder=3)
        for _, row in sv.iloc[[0, -1]].iterrows():
            ax.annotate(f"{row[aoa_col]:.1f}°",
                        xy=(row["CD"], row["CL"]),
                        xytext=(3, 2), textcoords="offset points",
                        fontsize=5.5, color=color, alpha=0.8)

    n_xf = 0
    if show_xflr5 and not xf_forces.empty:
        xl, yl_ax = ax.get_xlim(), ax.get_ylim()
        for xc in _xflr5_cfgs_for(config, xf_forces):
            xs = xf_forces[xf_forces["configuration"] == xc]
            xs = xs[xs["V"].apply(lambda vx: any(abs(vx - ev) < 1.5 for ev in v_vals))]
            if xs.empty or "CD" not in xs.columns:
                continue
            for vx in sorted(xs["V"].unique()):
                sv = xs[xs["V"] == vx].sort_values("alpha_xflr5")
                base_color = _gradient_styles(len(v_vals))[
                    min(range(len(v_vals)),
                        key=lambda i: abs(v_vals[i] - vx))
                ][0]
                ax.plot(sv["CD"], sv["CL"],
                        color=_lighten(base_color), linestyle="--",
                        linewidth=1.2, label=f"XFLR5 ($V={vx:.0f}$ m/s)", zorder=2)
                n_xf += 1
        ax.set_xlim(xl); ax.set_ylim(yl_ax)

    ax.set_xlabel(r"$C_D$")
    ax.set_ylabel(r"$C_L$")
    ax.set_title(f"Drag Polar — {_disp(config)}")
    _legend(ax, len(v_vals) + n_xf)
    fig.tight_layout()
    return fig


def plot_comparison(configs: list, ycol: str, ylabel: str,
                    aero_df: pd.DataFrame) -> plt.Figure | None:
    df = aero_df[aero_df["configuration"].isin(configs)]
    if df.empty or ycol not in df.columns:
        return None

    cfg_colors = {c: _CMAP_SEQ(i / max(len(configs) - 1, 1))
                  for i, c in enumerate(configs)}
    v_vals = sorted(df["V"].unique())
    v_ls   = {v: _LINESTYLES[i % len(_LINESTYLES)] for i, v in enumerate(v_vals)}
    v_mk   = {v: _MARKERS[i % len(_MARKERS)]       for i, v in enumerate(v_vals)}

    fig, ax = plt.subplots(figsize=(9, 5))
    n = 0
    for cfg in configs:
        for v in v_vals:
            sv = df[(df["configuration"] == cfg) & (df["V"] == v)].sort_values("wing_aoa")
            if sv.empty:
                continue
            y = sv["LD"] if ycol == "LD" else sv[ycol]
            ax.plot(sv["wing_aoa"], y,
                    color=cfg_colors[cfg], marker=v_mk[v], linestyle=v_ls[v],
                    linewidth=1.2, markersize=5,
                    label=f"{_disp(cfg)}  ($V={v:.0f}$ m/s)", zorder=3)
            n += 1

    if ycol in ("CL", "CM", "LD"):
        ax.axhline(0, color="0.35", linewidth=0.6, linestyle=":")
    if ycol == "CL":
        ax.axvline(0, color="0.35", linewidth=0.6, linestyle=":")
    ax.set_xlabel("Wing AoA (deg)")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} — Configuration Comparison")
    _legend(ax, n, title="Configuration  /  Velocity")
    fig.tight_layout()
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# Streamlit app
# ═══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Wind Tunnel Explorer",
    layout="wide",
)

st.title("Wind Tunnel Data Explorer")
st.caption("FYP — Low-Speed Wind Tunnel Aerodynamics  ·  6-component balance + Scanivalve")

# Load all data once
try:
    aero_df  = load_aero_data()
    pres_df  = load_pressure_data()
    xf_f     = load_xflr5_forces()
    xf_p     = load_xflr5_pressure()
except FileNotFoundError as e:
    st.error(f"Database not found: {e}\n\nPlace `load_cell_data.db` in the `data/` folder.")
    st.stop()

all_configs  = sorted(aero_df["configuration"].unique())
pres_configs = sorted(pres_df["configuration"].unique()) if not pres_df.empty else []
has_xflr5    = not xf_f.empty or not xf_p.empty

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Controls")

    PLOT_TYPES = [
        "Pressure distribution",
        "Lift curve  (CL)",
        "Drag curve  (CD)",
        "Moment curve  (CM)",
        "L/D curve",
        "Drag polar  (CL vs CD)",
        "Configuration comparison",
    ]
    plot_type = st.radio("Plot type", PLOT_TYPES)

    st.divider()
    show_xflr5 = st.checkbox("XFLR5 overlay", value=True, disabled=not has_xflr5)
    show_err   = st.checkbox("Show error bars", value=True)

    st.divider()

    # ── Configuration comparison ──────────────────────────────────────────────
    if plot_type == "Configuration comparison":
        disp_all = [_disp(c) for c in all_configs]
        sel_disp = st.multiselect("Configurations", disp_all,
                                  default=disp_all[:3])
        sel_cfgs = [c for c in all_configs if _disp(c) in sel_disp]
        cmp_metric = st.selectbox("Metric",
                                  ["Lift curve (CL)", "Drag curve (CD)",
                                   "Moment curve (CM)", "L/D curve"])
        _ycol_map = {"Lift curve (CL)": ("CL", r"$C_L$"),
                     "Drag curve (CD)": ("CD", r"$C_D$"),
                     "Moment curve (CM)": ("CM", r"$C_M$"),
                     "L/D curve": ("LD", r"$L/D$")}
        cmp_ycol, cmp_ylabel = _ycol_map[cmp_metric]

    # ── Pressure distribution ─────────────────────────────────────────────────
    elif plot_type == "Pressure distribution":
        if not pres_configs:
            st.warning("No pressure-tap data found.")
        else:
            disp_pres = [_disp(c) for c in pres_configs]
            sel_p_disp = st.selectbox("Configuration", disp_pres)
            sel_p_cfg  = next(c for c in pres_configs if _disp(c) == sel_p_disp)

            v_opts = sorted(pres_df[pres_df["configuration"] == sel_p_cfg]["V"].unique())
            sel_v  = st.selectbox("Velocity (m/s)", [f"{v:.0f}" for v in v_opts])
            sel_vf = float(sel_v)

            aoa_opts  = sorted(pres_df[
                (pres_df["configuration"] == sel_p_cfg) &
                (pres_df["V"] == sel_vf)
            ]["aoa"].unique())
            wing_labels = [
                f"{a + WING_INCIDENCE + UPWASH_CORR:+.2f}°  (body {a:+.1f}°)"
                for a in aoa_opts
            ]
            sel_w_lbl = st.multiselect(
                "Wing AoAs", wing_labels,
                default=wing_labels[-min(6, len(wing_labels)):]
            )
            sel_aoas = [aoa_opts[wing_labels.index(l)] for l in sel_w_lbl]

    # ── Per-config aero curves ────────────────────────────────────────────────
    else:
        disp_all = [_disp(c) for c in all_configs]
        sel_disp = st.selectbox("Configuration", disp_all)
        sel_cfg  = next(c for c in all_configs if _disp(c) == sel_disp)


# ── Main panel ────────────────────────────────────────────────────────────────

if plot_type == "Configuration comparison":
    if not sel_cfgs:
        st.info("Select at least one configuration in the sidebar.")
    else:
        fig = plot_comparison(sel_cfgs, cmp_ycol, cmp_ylabel, aero_df)
        if fig:
            st.pyplot(fig, use_container_width=False)
            st.download_button("⬇ Download PNG", _fig_bytes(fig),
                               "comparison.png", "image/png")
        else:
            st.warning("No data for the selected configurations.")

elif plot_type == "Pressure distribution":
    if pres_configs and sel_aoas:
        fig = plot_pressure(sel_p_cfg, sel_vf, sel_aoas, pres_df,
                            xf_p if show_xflr5 else pd.DataFrame(),
                            show_err)
        if fig:
            st.pyplot(fig, use_container_width=False)
            st.download_button("⬇ Download PNG", _fig_bytes(fig),
                               f"cp_{sel_p_cfg}_V{int(sel_vf)}.png", "image/png")
        else:
            st.warning("No pressure data for the selected filters.")
    elif pres_configs:
        st.info("Select at least one wing AoA.")

elif plot_type == "Drag polar  (CL vs CD)":
    fig = plot_polar(sel_cfg, aero_df,
                     xf_f if show_xflr5 else pd.DataFrame(), show_xflr5)
    if fig:
        st.pyplot(fig, use_container_width=False)
        st.download_button("⬇ Download PNG", _fig_bytes(fig),
                           f"polar_{sel_cfg}.png", "image/png")
    else:
        st.warning("No data for the selected configuration.")

else:
    _aero_map = {
        "Lift curve  (CL)":    ("CL",  r"$C_L$"),
        "Drag curve  (CD)":    ("CD",  r"$C_D$"),
        "Moment curve  (CM)":  ("CM",  r"$C_M$"),
        "L/D curve":           ("LD",  r"$L/D$"),
    }
    ycol, ylabel = _aero_map[plot_type]
    fig = plot_aero(sel_cfg, ycol, ylabel, aero_df,
                    xf_f if show_xflr5 else pd.DataFrame(), show_xflr5)
    if fig:
        st.pyplot(fig, use_container_width=False)
        slug = plot_type.split("(")[0].strip().lower().replace(" ", "_")
        st.download_button("⬇ Download PNG", _fig_bytes(fig),
                           f"{slug}_{sel_cfg}.png", "image/png")
    else:
        st.warning("No data for the selected configuration.")
