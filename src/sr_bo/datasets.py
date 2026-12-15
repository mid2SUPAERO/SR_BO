"""Unified offline benchmark dataset loaders for SR_BO Kernel Cooking experiments."""

from __future__ import annotations

import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"


@dataclass
class TimeSeriesCase:
    """Container for a 1D forecasting or extrapolation benchmark."""

    name: str
    title: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    x_label: str
    y_label: str
    log_transform: bool = False
    known_periods: tuple[float, ...] = ()
    default_trend: str = "linear"
    notes: str = ""


def load_mauna_loa(
    train_frac: float = 0.8, data_dir: Path = DATA_DIR
) -> TimeSeriesCase:
    """Mauna Loa monthly atmospheric CO2 (1958-2002, 521 points)."""
    df = pd.read_csv(data_dir / "mauna_loa_co2.csv")
    X = df["year_decimal"].to_numpy(dtype=float).reshape(-1, 1)
    y = df["co2_ppm"].to_numpy(dtype=float)
    n_tr = int(len(y) * train_frac)
    return TimeSeriesCase(
        name="mauna_loa",
        title="Mauna Loa Monthly CO2 (1958–2002)",
        X_train=X[:n_tr],
        y_train=y[:n_tr],
        X_test=X[n_tr:],
        y_test=y[n_tr:],
        x_label="Year",
        y_label="CO2 concentration (ppm)",
        log_transform=False,
        known_periods=(1.0,),
        default_trend="quadratic",
        notes="Rasmussen & Williams (2006) §5.4.3 / AeroBest 2025 benchmark.",
    )


def load_airline_traffic(
    n_train: int = 96,
    log_transform: bool = True,
    data_dir: Path = DATA_DIR,
) -> TimeSeriesCase:
    """Box-Jenkins / TSDL monthly international airline passenger traffic (1949-1960)."""
    df = pd.read_csv(data_dir / "airline_traffic.csv")
    X = df["year_decimal"].to_numpy(dtype=float).reshape(-1, 1)
    y = df["passengers"].to_numpy(dtype=float)
    return TimeSeriesCase(
        name="traffic",
        title="Airline Passenger Traffic (1949–1960, TSDL)",
        X_train=X[:n_train],
        y_train=y[:n_train],
        X_test=X[n_train:],
        y_test=y[n_train:],
        x_label="Year",
        y_label="Monthly passengers (thousands)",
        log_transform=log_transform,
        known_periods=(1.0,),
        default_trend="linear",
        notes="Box-Jenkins Series G / TSDL AirPassengers / AeroBest 2025.",
    )


def load_damped_flutter(
    mode: str = "damped",
    data_dir: Path = DATA_DIR,
) -> TimeSeriesCase:
    """Analytical aeroelastic flutter benchmarks: 'damped' (e^-0.35t sin) or 'growth' (e^+0.4t sin)."""
    if mode not in ("damped", "growth"):
        raise ValueError(f"mode must be 'damped' or 'growth', got {mode!r}")
    df = pd.read_csv(data_dir / "damped_flutter.csv")
    tr = df[df["split"] == "train"]
    te = df[df["split"] == "test"]
    col_obs = "y_damped_obs" if mode == "damped" else "y_growth_obs"
    col_clean = "y_damped_clean" if mode == "damped" else "y_growth_clean"
    title = (
        "Analytical Damped Flutter: exp(-0.35 t) sin(2pi t)"
        if mode == "damped"
        else "Analytical Growing Flutter: exp(+0.40 t) sin(2pi t)"
    )
    return TimeSeriesCase(
        name=f"damped_flutter_{mode}",
        title=title,
        X_train=tr["t"].to_numpy(dtype=float).reshape(-1, 1),
        y_train=tr[col_obs].to_numpy(dtype=float),
        X_test=te["t"].to_numpy(dtype=float).reshape(-1, 1),
        y_test=te[col_clean].to_numpy(dtype=float),
        x_label="Time t (s)",
        y_label="Modal displacement y(t)",
        log_transform=False,
        known_periods=(1.0,),
        default_trend="constant",
        notes="Non-stationary exponential envelope x periodic oscillation (sr_bo_tutorial2).",
    )


def load_hale_gust(
    node: str = "wingtip",
    episode: int = 0,
    train_frac: float = 0.65,
    stride: int = 4,
    data_dir: Path = DATA_DIR,
) -> TimeSeriesCase:
    """Real aeroelastic HALE wing displacement under gust perturbation (AIAA 2023-2570)."""
    col_map = {
        "inboard": "disp_node1_inboard",
        "midspan": "disp_node4_midspan",
        "wingtip": "disp_node8_wingtip",
    }
    if node not in col_map:
        raise ValueError(f"node must be one of {list(col_map)}, got {node!r}")
    df = pd.read_csv(data_dir / "hale_gust_response.csv")
    if episode is not None:
        df = df[df["episode"] == episode].reset_index(drop=True)
    # Normalize step index relative to episode start
    t_full = (df["step"].to_numpy(dtype=float) - float(df["step"].iloc[0])) / 100.0
    y_full = df[col_map[node]].to_numpy(dtype=float)

    n_split = int(len(t_full) * train_frac)
    tr_idx = np.arange(0, n_split, stride)
    te_idx = np.arange(n_split, len(t_full), max(1, stride // 2))
    return TimeSeriesCase(
        name=f"hale_{node}_ep{episode}",
        title=f"HALE Aeroelastic Gust Response ({node}, episode {episode})",
        X_train=t_full[tr_idx].reshape(-1, 1),
        y_train=y_full[tr_idx],
        X_test=t_full[te_idx].reshape(-1, 1),
        y_test=y_full[te_idx],
        x_label="Normalized gust time (step / 100)",
        y_label=f"Vertical wing displacement ({node})",
        log_transform=False,
        known_periods=(),
        default_trend="constant",
        notes="Extracted from HALE_50_2st2m_unitloads_tr.pickle (mcolombo1980/GNNDataset).",
    )


def load_hale_ringdown(
    node: str = "wingtip",
    episode: int = 0,
    start_step: int = 230,
    train_frac: float = 0.48,
    stride: int = 3,
    data_dir: Path = DATA_DIR,
) -> TimeSeriesCase:
    """Post-gust aeroelastic damped-flutter ringdown of the HALE wing (Episode 0, steps 230-523)."""
    col_map = {
        "inboard": "disp_node1_inboard",
        "midspan": "disp_node4_midspan",
        "wingtip": "disp_node8_wingtip",
    }
    df = pd.read_csv(data_dir / "hale_gust_response.csv")
    df = df[df["episode"] == episode].reset_index(drop=True)
    df = df.iloc[start_step:].reset_index(drop=True)
    t_full = (df["step"].to_numpy(dtype=float) - float(df["step"].iloc[0])) / 100.0
    y_full = df[col_map[node]].to_numpy(dtype=float)

    n_split = int(len(t_full) * train_frac)
    tr_idx = np.arange(0, n_split, stride)
    te_idx = np.arange(n_split, len(t_full), max(1, stride // 2))
    return TimeSeriesCase(
        name=f"hale_ringdown_{node}",
        title=f"HALE Post-Gust Damped Flutter Ringdown ({node}, ep {episode})",
        X_train=t_full[tr_idx].reshape(-1, 1),
        y_train=y_full[tr_idx],
        X_test=t_full[te_idx].reshape(-1, 1),
        y_test=y_full[te_idx],
        x_label="Post-gust time (step / 100)",
        y_label=f"Vertical wing displacement ({node})",
        log_transform=False,
        known_periods=(),
        default_trend="constant",
        notes="Post-gust damped aeroelastic oscillation from HALE_50_2st2m_unitloads_tr.pickle.",
    )


def load_sinc(data_dir: Path = DATA_DIR) -> TimeSeriesCase:
    """Cardinal sine validation case from AeroBest 2025 (Gonel, Saves & Morlier)."""
    df = pd.read_csv(data_dir / "sinc_1d.csv")
    tr = df[df["split"] == "train"]
    te = df[df["split"] == "test"]
    return TimeSeriesCase(
        name="sinc",
        title="Cardinal Sine sinc(x) (AeroBest 2025)",
        X_train=tr["x"].to_numpy(dtype=float).reshape(-1, 1),
        y_train=tr["y"].to_numpy(dtype=float),
        X_test=te["x"].to_numpy(dtype=float).reshape(-1, 1),
        y_test=te["y"].to_numpy(dtype=float),
        x_label="x",
        y_label="sinc(x)",
        log_transform=False,
        known_periods=(2.0,),
        default_trend="constant",
        notes="Analytic damped oscillation benchmark (Eq. 19 of Gonel et al., AeroBest 2025).",
    )


def load_tsdl_csv(
    csv_path: str | Path,
    train_frac: float = 0.8,
    log_transform: bool = False,
    name: str | None = None,
) -> TimeSeriesCase:
    """Load any 2-column (t, y) CSV exported from FinYang/tsdl (Time Series Data Library)."""
    p = Path(csv_path)
    df = pd.read_csv(p)
    X = df.iloc[:, 0].to_numpy(dtype=float).reshape(-1, 1)
    y = df.iloc[:, 1].to_numpy(dtype=float)
    n_tr = int(len(y) * train_frac)
    return TimeSeriesCase(
        name=name or p.stem,
        title=f"TSDL Series: {name or p.stem}",
        X_train=X[:n_tr],
        y_train=y[:n_tr],
        X_test=X[n_tr:],
        y_test=y[n_tr:],
        x_label=str(df.columns[0]),
        y_label=str(df.columns[1]),
        log_transform=log_transform,
        notes=f"Loaded from {p.name} (TSDL format).",
    )


def fetch_noaa_mauna_loa(dest: Path = DATA_DIR / "mauna_loa_co2_noaa.csv") -> Path:
    """Optional online fetcher for up-to-date NOAA monthly Mauna Loa CO2 (1958–present)."""
    url = "https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_mm_mlo.csv"
    with urllib.request.urlopen(url, timeout=20) as resp:
        raw = resp.read().decode("utf-8")
    rows = []
    for line in raw.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split(",")
        if parts[0].strip().isdigit():
            dec_date = float(parts[2])
            avg = float(parts[3])
            if avg > 0:
                rows.append((dec_date, avg))
    df = pd.DataFrame(rows, columns=["year_decimal", "co2_ppm"])
    df.to_csv(dest, index=False)
    return dest


_REGISTRY: dict[str, Callable[[], TimeSeriesCase]] = {
    "mauna_loa": load_mauna_loa,
    "traffic": load_airline_traffic,
    "airline_traffic": load_airline_traffic,
    "damped_flutter": lambda: load_damped_flutter("damped"),
    "damped_flutter_damped": lambda: load_damped_flutter("damped"),
    "damped_flutter_growth": lambda: load_damped_flutter("growth"),
    "hale_gust": lambda: load_hale_gust("wingtip", episode=0),
    "hale_inboard": lambda: load_hale_gust("inboard", episode=0),
    "hale_ringdown": lambda: load_hale_ringdown("wingtip", episode=0),
    "sinc": load_sinc,
}


def list_datasets() -> list[str]:
    """Return canonical dataset names."""
    return [
        "mauna_loa",
        "traffic",
        "damped_flutter_damped",
        "damped_flutter_growth",
        "hale_gust",
        "hale_ringdown",
        "sinc",
    ]


def load_dataset(name: str) -> TimeSeriesCase:
    """Load a registered benchmark case by canonical name."""
    key = name.strip().lower()
    if key not in _REGISTRY:
        raise KeyError(f"Unknown dataset {name!r}. Available: {list(_REGISTRY)}")
    return _REGISTRY[key]()
