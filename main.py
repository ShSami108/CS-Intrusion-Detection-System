"""
main.py
=======
End-to-end single-file pipeline for the CIC-IoT-2023 intrusion-detection study.

Pipeline stages
---------------
  0. config + setup (seed, dirs, device)
  1. load + preprocess
  2. EDA figures
  3. feature selection (RF / RFE / MI vote)
  4. imbalance experiments (original / SMOTE)
       -> for each, train all five tree learners + the PROPOSED four-member
          soft-voting ensemble (RF/ET/XGB/LGBM; CatBoost trained but excluded
          from the vote), evaluate, record best F1
  4c. ensemble ablation: compare the proposed vote against the full five and
      other committees from cached probabilities (no retraining); the
      comparison committees appear as Vote_* rows in the results table
  5. on the winning imbalance strategy, train the deep models (CNN1D/BiLSTM)
  6. unified evaluation tables + figures
  7. explainability (SHAP for trees + averaged-SHAP ensemble XAI with a
     cross-member agreement report + deep models; targeted LIME on the
     ensemble's rare-class hits and misclassifications)
  8. statistical significance testing (McNemar)
  9. persist the best ML and DL models

Run:  python main.py
"""

from __future__ import annotations

import glob
import json
import logging
import math
import os
import random
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import wraps
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import warnings
import torch.nn as nn
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import RFE, mutual_info_classif
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    matthews_corrcoef, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

sns.set_theme(style="whitegrid", context="paper")

TREE_MODELS = {"RandomForest", "ExtraTrees", "XGBoost", "LightGBM",
               "CatBoost"}

# PROPOSED soft-voting ensemble: four tree learners — two bagging (RF, ET) and
# two boosting (XGB, LGBM) — chosen for complementary bagging/boosting
# diversity. CatBoost is deliberately excluded — the ablation (Step 4c) shows
# it does not significantly improve the vote — but it is still TRAINED and
# reported as an individual model and as a comparison committee.
ENSEMBLE_MEMBERS = ("RandomForest", "ExtraTrees", "XGBoost", "LightGBM")
ENSEMBLE_NAME = "SoftVoting_Ensemble"

# All five trained tree learners. The ensemble ablation forms comparison
# committees from this pool (e.g. the full five including CatBoost, the
# boosting-only and 3-member subsets) to justify the proposed four-member choice.
ABLATION_POOL = ("RandomForest", "ExtraTrees", "XGBoost", "LightGBM",
                 "CatBoost")

# Fixed serial order for every comparison table and figure. Papers read
# better when rows/bars keep one stable order across all artifacts instead of
# re-sorting by score per table. Models not listed here are appended after
# the listed ones.
MODEL_ORDER = [
    "RandomForest", "XGBoost", "LightGBM", "ExtraTrees", "CatBoost",
    ENSEMBLE_NAME, "CNN1D", "BiLSTM",
]


def model_order_rank(name: str) -> float:
    try:
        return float(MODEL_ORDER.index(name))
    except ValueError:
        # Ablation comparison committees (Vote_*) sort right after the proposed
        # ensemble; anything else is appended at the end.
        if name.startswith("Vote_"):
            return MODEL_ORDER.index(ENSEMBLE_NAME) + 0.5
        return float(len(MODEL_ORDER))


# ============================================================================ #
# STEP 0A: CONFIG
# Single source of truth for every tunable knob — paths, seeds, hyper-params.
# ============================================================================ #

SEED: int = 42


def on_kaggle() -> bool:
    return os.path.isdir("/kaggle") or "KAGGLE_KERNEL_RUN_TYPE" in os.environ


def _default_local_data_dir() -> str:
    """Pick the first CIC-IoT-2023 folder that exists on this machine."""
    candidates = [
        os.path.expanduser("~/Downloads/wataiData"),
        os.path.expanduser("~/Downloads/wataiData/csv/CICIoT2023"),
        "/kaggle/input/datasets/madhavmalhotra/unb-cic-iot-dataset",
    ]
    for c in candidates:
        if os.path.isdir(c):
            return c
    return candidates[0]


DEFAULT_DATA_DIR = os.environ.get(
    "IOT_DATA_DIR",
    "/kaggle/input/unb-cic-iot-dataset" if on_kaggle() else _default_local_data_dir(),
)

try:
    PROJECT_ROOT = Path(__file__).resolve().parent
except NameError:
    # __file__ is undefined in Jupyter/Kaggle notebooks; fall back to cwd.
    PROJECT_ROOT = Path.cwd()
DEFAULT_OUTPUT_DIR = (
    Path("/kaggle/working/outputs") if on_kaggle() else PROJECT_ROOT / "outputs"
)

# CIC-IoT-2023 has 34 fine-grained classes that roll up into 8 attack categories.
ATTACK_GROUPS: Dict[str, List[str]] = {
    "DDoS": [
        "DDoS-RSTFINFlood", "DDoS-PSHACK_Flood", "DDoS-SYN_Flood",
        "DDoS-UDP_Flood", "DDoS-TCP_Flood", "DDoS-ICMP_Flood",
        "DDoS-SynonymousIP_Flood", "DDoS-ACK_Fragmentation",
        "DDoS-UDP_Fragmentation", "DDoS-ICMP_Fragmentation",
        "DDoS-SlowLoris", "DDoS-HTTP_Flood",
    ],
    "DoS": ["DoS-UDP_Flood", "DoS-TCP_Flood", "DoS-SYN_Flood", "DoS-HTTP_Flood"],
    "Mirai": ["Mirai-greeth_flood", "Mirai-greip_flood", "Mirai-udpplain"],
    "Recon": [
        "Recon-PingSweep", "Recon-OSScan", "Recon-PortScan",
        "Recon-HostDiscovery", "VulnerabilityScan",
    ],
    "Spoofing": ["DNS_Spoofing", "MITM-ArpSpoofing"],
    "Web": [
        "BrowserHijacking", "Backdoor_Malware", "XSS",
        "Uploading_Attack", "SqlInjection", "CommandInjection",
    ],
    "BruteForce": ["DictionaryBruteForce"],
    "Benign": ["BenignTraffic"],
}

FINE_TO_CATEGORY: Dict[str, str] = {
    fine: cat for cat, fines in ATTACK_GROUPS.items() for fine in fines
}


@dataclass
class Config:
    # ---- data ----
    data_dir: str = DEFAULT_DATA_DIR
    label_column: str = "label"
    label_mode: str = "category"           # "binary" | "category" | "fine"
    sample_fraction: Optional[float] = None      # per-file fraction (fallback)
    target_sample_rows: Optional[int] = 2_000_000  # even draw across all CSVs
    max_files: Optional[int] = None
    val_size: float = 0.15                        # 70 / 15 / 15 train/val/test
    test_size: float = 0.15
    downcast: bool = True
    test_cap: Optional[int] = 150_000

    # ---- feature selection ----
    n_features: int = 25
    rfe_step: float = 0.10
    fs_subsample: int = 100_000

    # ---- EDA ----
    eda_subsample: int = 100_000

    # ---- class imbalance ----
    cap_per_class_train: Optional[int] = 25_000
    smote_k_neighbors: int = 5
    # Keep EVERY row of the rarest attack categories when sampling the CSVs.
    # An even 2M-row draw leaves BruteForce ~560 and Web ~1060 rows in TOTAL,
    # which is what bounds macro-F1; retaining them fully adds only ~37k real
    # rows while multiplying their training support ~15x. No synthesis — all
    # retained rows are genuine traffic (document in the paper's methodology).
    rare_keep_all: bool = True
    rare_categories: Tuple[str, ...] = ("BruteForce", "Web")

    # ---- classical models ----
    use_gpu_for_trees: bool = True

    # ---- deep learning ----
    # Hyperparameters follow the reference literature: AdamW + weighted CE +
    # SE attention (Real-Time Edge CNN-BiLSTM, ICTBIG 2025) and class-weighted
    # Adam-family training on CICIoT2023 (1D CNN + SE base paper, ICISCN 2026).
    dl_epochs: int = 60                    # ceiling; early stopping decides
    dl_batch_size: int = 1024
    dl_learning_rate: float = 1e-3
    dl_weight_decay: float = 1e-4          # AdamW decoupled weight decay
    dl_early_stop_patience: int = 10       # epochs without val-F1 improvement
    dl_lr_patience: int = 3                # ReduceLROnPlateau patience (val F1)
    dl_grad_clip: float = 1.0              # max grad norm (stabilizes the BiLSTM)
    dl_class_weight_power: float = 0.5     # sqrt-dampened class weights
    dl_max_train_rows: Optional[int] = None  # None = DL trains on ALL train rows
    use_amp: bool = True
    deterministic: bool = True

    # ---- hyperparameter search (validation macro-F1; test set never touched) ----
    tune_ml: bool = True               # grid-search the classical models
    tune_dl: bool = True               # grid-search the deep models
    tune_train_rows: int = 100_000     # stratified train subsample for ML search
    tune_val_rows: int = 75_000        # stratified val subsample for scoring
    dl_tune_epochs: int = 12           # short budget per DL candidate; 12 epochs
                                       # damp one-off val collapses that made the
                                       # 8-epoch search noisy (lr picked by luck)
    dl_tune_rows: int = 100_000        # stratified train subsample for DL search

    # ---- explainability ----
    shap_sample: int = 500
    shap_dependence_top_k: int = 3  # dependence plots for the top-k features
    lime_num_samples: int = 5
    lime_num_features: int = 10
    shap_dl_background: int = 100   # background rows for DL GradientExplainer
    shap_dl_sample: int = 200       # test rows explained for the DL SHAP plots

    # ---- misc ----
    n_jobs: int = -1
    figure_dpi: int = 300
    seed: int = SEED

    output_dir: Path = field(default_factory=lambda: DEFAULT_OUTPUT_DIR)
    figure_dir: Path = field(init=False)
    model_dir: Path = field(init=False)
    table_dir: Path = field(init=False)

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        self.figure_dir = self.output_dir / "figures"
        self.model_dir = self.output_dir / "models"
        self.table_dir = self.output_dir / "tables"

    def make_dirs(self) -> None:
        for d in (self.output_dir, self.figure_dir, self.model_dir, self.table_dir):
            Path(d).mkdir(parents=True, exist_ok=True)


CONFIG = Config()


# ============================================================================ #
# STEP 0B: UTILS
# Logging, seeding, device selection, timing helpers, and small IO utilities.
# ============================================================================ #

def get_logger(name: str = "iot_ids") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        import sys
        handler = logging.StreamHandler(sys.stdout)   # stdout → white bg in Kaggle
        fmt = logging.Formatter(
            "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


LOG = get_logger()


def set_seed(seed: int = 42) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    LOG.info("Random seed set to %d", seed)


def get_device():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOG.info("Using device: %s", device)
    return device


@contextmanager
def timer(label: str) -> Iterator[None]:
    start = time.perf_counter()
    LOG.info("[start] %s", label)
    try:
        yield
    finally:
        LOG.info("[done ] %s (%.2fs)", label, time.perf_counter() - start)


def timed(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        with timer(func.__name__):
            return func(*args, **kwargs)
    return wrapper


def class_counts(y: np.ndarray, class_names: List[str]) -> pd.Series:
    """Per-class row counts as a named Series (all classes, zero-filled)."""
    counts = pd.Series(y).value_counts().reindex(
        range(len(class_names)), fill_value=0)
    counts.index = list(class_names)
    return counts


def stratified_subsample(X, y, max_total, seed: int = 42):
    if max_total is None or len(X) <= max_total:
        return X, y
    X_s, _, y_s, _ = train_test_split(
        X, y, train_size=int(max_total), stratify=y, random_state=seed
    )
    LOG.info("Stratified subsample: %d -> %d rows", len(X), len(X_s))
    return X_s, y_s


def _show_inline(fig) -> None:
    """Display a matplotlib figure inline in a Jupyter / Kaggle notebook.

    Figures are closed right after saving, so the notebook backend never sees
    them at cell-end. Explicitly calling IPython display is the only reliable
    way to render them inline.  Silently skips if IPython is unavailable
    (e.g. when running as a plain script).
    """
    try:
        from IPython.display import display as _ipy_display
        _ipy_display(fig)
    except Exception:
        pass


def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def _default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=_default)
    LOG.info("Saved JSON -> %s", path)


# ============================================================================ #
# STEP 1: PREPROCESSING
# Load CSVs, deduplicate, clean NaN/inf, map labels, encode, scale, split.
# ============================================================================ #

@dataclass
class DataBundle:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: List[str]
    class_names: List[str]
    scaler: StandardScaler
    label_encoder: LabelEncoder
    X_val: Optional[np.ndarray] = None
    y_val: Optional[np.ndarray] = None

    @property
    def n_classes(self) -> int:
        return len(self.class_names)

    @property
    def n_features(self) -> int:
        return len(self.feature_names)


def _find_csvs(data_dir: str, max_files: Optional[int]) -> List[str]:
    def _scan(root: str) -> List[str]:
        found: List[str] = []
        for pat in [str(Path(root) / "*.csv"), str(Path(root) / "**" / "*.csv")]:
            found.extend(glob.glob(pat, recursive=True))
        return sorted(set(found))

    files = _scan(data_dir)
    if not files and Path("/kaggle/input").is_dir():
        LOG.warning("No CSVs under %r; scanning /kaggle/input ...", data_dir)
        files = _scan("/kaggle/input")
    if not files:
        raise FileNotFoundError(
            f"No CSV files found under {data_dir!r}. Check the dataset path."
        )

    # Restrict to the CIC-IoT-2023 flow CSVs when present, so a broad fallback
    # scan (or other attached Kaggle datasets) can't mix in unrelated CSVs with
    # a different schema (e.g. example/supplementary files).
    ciciot = [f for f in files if "ciciot2023" in f.lower() or "cic-iot" in f.lower()]
    if ciciot and len(ciciot) != len(files):
        LOG.info("Filtered %d -> %d CIC-IoT-2023 CSV file(s).", len(files), len(ciciot))
        files = ciciot

    if max_files is not None:
        files = files[:max_files]
    LOG.info("Found %d CSV file(s).", len(files))
    return files


@timed
def load_data(cfg: Config = CONFIG) -> pd.DataFrame:
    files = _find_csvs(cfg.data_dir, cfg.max_files)

    # Even draw: divide the global row budget equally across all CSV part files
    # so the ~2M-row sample is spread uniformly over the whole dataset rather
    # than concentrated in the first few files.
    per_file_rows = None
    if cfg.target_sample_rows is not None and files:
        per_file_rows = max(1, math.ceil(cfg.target_sample_rows / len(files)))
        LOG.info("Even sampling: ~%d rows/file x %d files -> target ~%d rows",
                 per_file_rows, len(files), cfg.target_sample_rows)

    frames: List[pd.DataFrame] = []
    ref_cols: Optional[set] = None   # column set of the first file (schema anchor)
    label_col: Optional[str] = None
    n_rare_kept = 0
    for fp in tqdm(files, desc="Loading CSVs"):
        df = pd.read_csv(fp, low_memory=False)

        # Schema guard: pd.concat aligns by column name and silently NaN-fills
        # any mismatch, which would later poison imputation/scaling. Fail loudly
        # instead if a file's columns differ from the first file's.
        if ref_cols is None:
            ref_cols = set(df.columns)
        elif set(df.columns) != ref_cols:
            missing = ref_cols - set(df.columns)
            extra = set(df.columns) - ref_cols
            raise ValueError(
                f"Schema mismatch in {os.path.basename(fp)}: "
                f"missing={sorted(missing)} extra={sorted(extra)}. "
                "All CSVs must share the same columns before concatenation."
            )

        if label_col is None:
            label_col = _detect_label_column(df, cfg.label_column)

        if per_file_rows is not None:
            if cfg.rare_keep_all and label_col in df.columns:
                # Rare-category rows bypass the even draw entirely; only the
                # remaining (majority) rows are subsampled to the file budget.
                cats = (df[label_col].astype(str).str.strip()
                        .map(FINE_TO_CATEGORY))
                rare_mask = cats.isin(cfg.rare_categories).to_numpy()
                rare_df = df[rare_mask]
                rest = df[~rare_mask]
                if len(rest) > per_file_rows:
                    rest = rest.sample(n=per_file_rows, random_state=cfg.seed)
                n_rare_kept += len(rare_df)
                df = pd.concat([rest, rare_df], ignore_index=True)
            elif len(df) > per_file_rows:
                df = df.sample(n=per_file_rows, random_state=cfg.seed)
        elif cfg.sample_fraction is not None and 0 < cfg.sample_fraction < 1:
            df = df.sample(frac=cfg.sample_fraction, random_state=cfg.seed)
        if cfg.downcast:
            float_cols = df.select_dtypes(include=["float64"]).columns
            int_cols = df.select_dtypes(include=["int64"]).columns
            df[float_cols] = df[float_cols].astype("float32")
            df[int_cols] = df[int_cols].astype("int32")
        frames.append(df)
    data = pd.concat(frames, ignore_index=True)
    if n_rare_kept:
        LOG.info("Rare-class retention: kept ALL %d rows of categories %s.",
                 n_rare_kept, list(cfg.rare_categories))
    LOG.info("Loaded dataframe: %d rows x %d cols", *data.shape)
    return data


def _detect_label_column(df: pd.DataFrame, preferred: str) -> str:
    for c in [preferred, "label", "Label", "class", "Class", "Attack", "type"]:
        if c in df.columns:
            return c
    LOG.warning("No known label column found; using last column %r", df.columns[-1])
    return df.columns[-1]


def _remap_labels(series: pd.Series, mode: str) -> pd.Series:
    s = series.astype(str).str.strip()
    if mode == "fine":
        return s
    if mode == "category":
        return s.map(lambda x: FINE_TO_CATEGORY.get(x, x))
    if mode == "binary":
        return s.map(lambda x: "Benign" if x == "BenignTraffic" else "Attack")
    raise ValueError(f"Unknown label_mode: {mode!r}")


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    LOG.info("Removed %d duplicate rows (%d -> %d).", before - len(df), before, len(df))
    return df


def handle_missing(df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    n_missing = int(df[feature_cols].isna().sum().sum())
    if n_missing:
        medians = df[feature_cols].median(numeric_only=True)
        df[feature_cols] = df[feature_cols].fillna(medians)
        LOG.info("Imputed %d missing/inf values with column medians.", n_missing)
    return df


@timed
def preprocess(df: pd.DataFrame, cfg: Config = CONFIG) -> DataBundle:
    from pandas.api.types import is_numeric_dtype

    label_col = _detect_label_column(df, cfg.label_column)
    df[label_col] = _remap_labels(df[label_col], cfg.label_mode)
    feature_cols = [c for c in df.columns if c != label_col]

    df = remove_duplicates(df)

    num_cols = [c for c in feature_cols if is_numeric_dtype(df[c])]
    cat_cols = [c for c in feature_cols if c not in num_cols]
    LOG.info("Features: %d numeric, %d categorical.", len(num_cols), len(cat_cols))

    df = handle_missing(df, num_cols)

    for c in cat_cols:
        df[c] = df[c].astype(str).fillna("missing")
        df[c] = LabelEncoder().fit_transform(df[c])

    df = df.dropna(subset=[label_col]).reset_index(drop=True)

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df[label_col].astype(str))
    class_names = list(label_encoder.classes_)
    LOG.info("Target classes (%d): %s", len(class_names), class_names)

    X = df[feature_cols].astype(np.float32).values

    # Stratified 70/15/15 train / validation / test split (per the base paper).
    # Stage 1: hold out (val + test) fraction; Stage 2: split that into val/test.
    holdout = cfg.val_size + cfg.test_size
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=holdout, random_state=cfg.seed, stratify=y,
    )
    rel_test = cfg.test_size / holdout          # test share of the holdout
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=rel_test, random_state=cfg.seed, stratify=y_tmp,
    )

    # Fit the scaler on TRAIN only; apply to val and test to avoid leakage.
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    X_test, y_test = stratified_subsample(X_test, y_test, cfg.test_cap, cfg.seed)
    LOG.info("Split (70/15/15): train=%d, val=%d, test=%d",
             len(X_train), len(X_val), len(X_test))

    # Per-class composition of every split — logged for the run record and
    # saved as the paper's dataset table (tables/class_distribution.csv/.tex).
    dist = pd.DataFrame({
        "train": class_counts(y_train, class_names),
        "val": class_counts(y_val, class_names),
        "test": class_counts(y_test, class_names),
    })
    dist["total"] = dist.sum(axis=1)
    LOG.info("Per-class split distribution:\n%s", dist.to_string())
    cfg.make_dirs()
    dist.to_csv(cfg.table_dir / "class_distribution.csv")
    with open(cfg.table_dir / "class_distribution.tex", "w") as fh:
        fh.write(dist.to_latex(
            caption="Per-class sample counts in the train/validation/test splits.",
            label="tab:class_distribution"))

    return DataBundle(
        X_train=X_train, X_test=X_test, X_val=X_val,
        y_train=y_train, y_test=y_test, y_val=y_val,
        feature_names=feature_cols, class_names=class_names,
        scaler=scaler, label_encoder=label_encoder,
    )


def save_preprocessors(scaler, label_encoder, feature_names, cfg: Config = CONFIG) -> Path:
    cfg.make_dirs()
    path = cfg.model_dir / "preprocessors.joblib"
    joblib.dump({"scaler": scaler, "label_encoder": label_encoder,
                 "feature_names": feature_names}, path)
    LOG.info("Saved preprocessors -> %s", path)
    return path


# ============================================================================ #
# STEP 2: EDA
# Class distribution, attack/benign split, correlation heatmap, RF importance.
# ============================================================================ #

def _save_fig(fig: plt.Figure, name: str, cfg: Config) -> None:
    cfg.make_dirs()
    path = cfg.figure_dir / name
    fig.savefig(path, dpi=cfg.figure_dpi, bbox_inches="tight")
    _show_inline(fig)
    plt.close(fig)
    LOG.info("Saved figure -> %s", path)


@timed
def plot_class_distribution(data: DataBundle, cfg: Config = CONFIG) -> None:
    counts = pd.Series(data.y_train).value_counts().sort_index()
    labels = [data.class_names[i] for i in counts.index]
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(x=labels, y=counts.values, hue=labels, ax=ax,
                palette="viridis", legend=False)
    ax.set_title("Class Distribution (Training Set)")
    ax.set_xlabel("Class"); ax.set_ylabel("Count"); ax.set_yscale("log")
    ax.tick_params(axis="x", rotation=45)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
    _save_fig(fig, "class_distribution.png", cfg)


@timed
def plot_attack_distribution(data: DataBundle, cfg: Config = CONFIG) -> None:
    y = np.array([data.class_names[i] for i in data.y_train])
    binary = np.where(np.char.find(y.astype(str), "Benign") >= 0, "Benign", "Attack")
    counts = pd.Series(binary).value_counts()
    fig, ax = plt.subplots(figsize=(5, 5))
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index, ax=ax,
                palette="rocket", legend=False)
    ax.set_title("Attack vs. Benign Distribution")
    ax.set_xlabel("Traffic Type"); ax.set_ylabel("Count")
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom")
    _save_fig(fig, "attack_distribution.png", cfg)


@timed
def plot_correlation_heatmap(data: DataBundle, cfg: Config = CONFIG,
                             max_features: int = 30) -> None:
    feats = data.feature_names[:max_features]
    df = pd.DataFrame(data.X_train[:, :len(feats)], columns=feats)
    corr = df.corr()
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, cmap="coolwarm", center=0, square=True,
                cbar_kws={"shrink": 0.6}, ax=ax)
    ax.set_title("Feature Correlation Heatmap")
    _save_fig(fig, "correlation_heatmap.png", cfg)


@timed
def plot_feature_importance(data: DataBundle, cfg: Config = CONFIG,
                            top_k: int = 20) -> List[str]:
    rf = RandomForestClassifier(
        n_estimators=100, max_depth=15, n_jobs=cfg.n_jobs,
        random_state=cfg.seed, class_weight="balanced_subsample",
    )
    Xfit, yfit = stratified_subsample(
        data.X_train, data.y_train, cfg.eda_subsample, cfg.seed
    )
    rf.fit(Xfit, yfit)
    importances = pd.Series(rf.feature_importances_, index=data.feature_names)
    importances = importances.sort_values(ascending=False).head(top_k)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(x=importances.values, y=importances.index, hue=importances.index,
                ax=ax, palette="mako", legend=False)
    ax.set_title(f"Top {top_k} Feature Importances (Random Forest)")
    ax.set_xlabel("Importance"); ax.set_ylabel("Feature")
    _save_fig(fig, "feature_importance.png", cfg)
    return list(importances.index)


@timed
def run_eda(data: DataBundle, cfg: Config = CONFIG) -> None:
    plot_class_distribution(data, cfg)
    plot_attack_distribution(data, cfg)
    plot_correlation_heatmap(data, cfg)
    plot_feature_importance(data, cfg)


# ============================================================================ #
# STEP 3: FEATURE SELECTION
# Three methods (RF importance, RFE, Mutual Information) with majority-vote.
# ============================================================================ #

def _fs_subsample(X: np.ndarray, y: np.ndarray, n: int, seed: int
                  ) -> Tuple[np.ndarray, np.ndarray]:
    if len(X) <= n:
        return X, y
    idx = np.random.default_rng(seed).choice(len(X), size=n, replace=False)
    return X[idx], y[idx]


@timed
def rf_importance(data: DataBundle, cfg: Config) -> pd.Series:
    X, y = _fs_subsample(data.X_train, data.y_train, cfg.fs_subsample, cfg.seed)
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=20, n_jobs=cfg.n_jobs,
        random_state=cfg.seed, class_weight="balanced_subsample",
    )
    rf.fit(X, y)
    return pd.Series(rf.feature_importances_, index=data.feature_names)


@timed
def rfe_ranking(data: DataBundle, cfg: Config) -> pd.Series:
    X, y = _fs_subsample(data.X_train, data.y_train, cfg.fs_subsample, cfg.seed)
    estimator = RandomForestClassifier(
        n_estimators=50, max_depth=15, n_jobs=cfg.n_jobs, random_state=cfg.seed
    )
    rfe = RFE(estimator, n_features_to_select=cfg.n_features, step=cfg.rfe_step)
    rfe.fit(X, y)
    return pd.Series(1.0 / rfe.ranking_, index=data.feature_names)


@timed
def mutual_information(data: DataBundle, cfg: Config) -> pd.Series:
    X, y = _fs_subsample(data.X_train, data.y_train, cfg.fs_subsample, cfg.seed)
    mi = mutual_info_classif(X, y, random_state=cfg.seed)
    return pd.Series(mi, index=data.feature_names)


@timed
def select_features(
    data: DataBundle, cfg: Config = CONFIG
) -> Tuple[DataBundle, List[str], Dict[str, list]]:
    rf_s = rf_importance(data, cfg)
    rfe_s = rfe_ranking(data, cfg)
    mi_s = mutual_information(data, cfg)

    k = cfg.n_features
    top_rf = set(rf_s.sort_values(ascending=False).head(k).index)
    top_rfe = set(rfe_s.sort_values(ascending=False).head(k).index)
    top_mi = set(mi_s.sort_values(ascending=False).head(k).index)

    votes = Counter()
    for s in (top_rf, top_rfe, top_mi):
        votes.update(s)

    def norm_rank(series: pd.Series) -> pd.Series:
        return series.rank(ascending=False)

    mean_rank = (norm_rank(rf_s) + norm_rank(rfe_s) + norm_rank(mi_s)) / 3.0
    ranked = sorted(votes.keys(), key=lambda f: (-votes[f], mean_rank[f]))
    selected = ranked[:k]

    name_to_idx = {n: i for i, n in enumerate(data.feature_names)}
    idx = [name_to_idx[n] for n in selected]
    reduced = replace(
        data,
        X_train=data.X_train[:, idx],
        X_test=data.X_test[:, idx],
        X_val=data.X_val[:, idx] if data.X_val is not None else None,
        feature_names=selected,
    )

    report = {
        "rf_top": sorted(top_rf), "rfe_top": sorted(top_rfe),
        "mi_top": sorted(top_mi), "selected": selected,
        "votes": {f: votes[f] for f in selected},
    }
    save_json(report, cfg.table_dir / "feature_selection.json")
    LOG.info("Selected %d features: %s", len(selected), selected)
    return reduced, selected, report


# ============================================================================ #
# STEP 3B: CLASS CAPPING
# Undersample any over-represented class before the imbalance experiments.
# Bounds SMOTE memory given CIC-IoT-2023's DDoS-heavy distribution.
# ============================================================================ #

@timed
def cap_per_class(X, y, cap: int, seed: int = 42,
                  class_names: Optional[List[str]] = None):
    if cap is None:
        return X, y
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        if len(idx) > cap:
            idx = rng.choice(idx, size=cap, replace=False)
        keep.append(idx)
    keep = np.concatenate(keep)
    rng.shuffle(keep)
    LOG.info("Capped training set per class (<=%d): %d -> %d rows",
             cap, len(X), len(keep))
    if class_names is not None:
        cap_dist = pd.DataFrame({
            "before_cap": class_counts(y, class_names),
            "after_cap": class_counts(y[keep], class_names),
        })
        LOG.info("Per-class train counts around the cap:\n%s",
                 cap_dist.to_string())
    return X[keep], y[keep]


# ============================================================================ #
# STEP 4: IMBALANCE EXPERIMENTS
# Four strategies applied to the training set only; test set is never resampled.
# ============================================================================ #

# --- Strategy 1: Original (no resampling) ---
def resample_original(X, y, cfg: Config):
    return X, y


# --- Strategy 2: SMOTE oversampling ---
@timed
def resample_smote(X, y, cfg: Config):
    from imblearn.over_sampling import SMOTE

    min_count = pd.Series(y).value_counts().min()
    k = max(1, min(cfg.smote_k_neighbors, int(min_count) - 1))
    sm = SMOTE(random_state=cfg.seed, k_neighbors=k)
    Xr, yr = sm.fit_resample(X, y)
    LOG.info("SMOTE: %d -> %d rows", len(X), len(Xr))
    return Xr, yr


Resampler = Callable[[np.ndarray, np.ndarray, Config], Tuple[np.ndarray, np.ndarray]]

# Two imbalance strategies are compared: the original (untouched) training set
# and SMOTE oversampling. CTGAN was intentionally removed.
RESAMPLERS: Dict[str, Resampler] = {
    "original": resample_original,
    "smote": resample_smote,
}


def get_resampler(name: str) -> Resampler:
    if name not in RESAMPLERS:
        raise KeyError(f"Unknown resampler {name!r}. Options: {list(RESAMPLERS)}")
    return RESAMPLERS[name]


# ============================================================================ #
# STEP 4 (continued): CLASSICAL ML MODELS
# Ensemble members: Random Forest, Extra Trees, XGBoost, LightGBM, CatBoost.
# ============================================================================ #

def build_models(cfg: Config = CONFIG, n_classes: int = 2,
                 use_gpu: bool = False,
                 overrides: Optional[Dict[str, dict]] = None) -> Dict[str, object]:
    """Instantiate the classical models.

    `overrides` maps model name -> constructor kwargs (e.g. from the
    hyperparameter search) which are merged over the defaults.
    """
    import lightgbm as lgb
    import xgboost as xgb
    from catboost import CatBoostClassifier

    objective = "binary:logistic" if n_classes == 2 else "multi:softprob"
    xgb_device = "cuda" if use_gpu else "cpu"

    specs: Dict[str, Tuple[type, dict]] = {
        "RandomForest": (RandomForestClassifier, dict(
            n_estimators=200, max_depth=20, n_jobs=cfg.n_jobs,
            random_state=cfg.seed, class_weight="balanced_subsample",
        )),
        # Extremely randomized trees: fully random split thresholds decorrelate
        # its errors from RF's — the diversity that makes the soft vote gain.
        # class_weight="balanced" (not "balanced_subsample"): ExtraTrees does
        # not bootstrap by default, and per-subsample weights need bootstrap.
        "ExtraTrees": (ExtraTreesClassifier, dict(
            n_estimators=300, max_depth=None, n_jobs=cfg.n_jobs,
            random_state=cfg.seed, class_weight="balanced",
        )),
        "XGBoost": (xgb.XGBClassifier, dict(
            n_estimators=300, max_depth=8, learning_rate=0.1,
            subsample=0.9, colsample_bytree=0.9, objective=objective,
            tree_method="hist", device=xgb_device,
            random_state=cfg.seed, n_jobs=cfg.n_jobs,
            eval_metric="mlogloss", verbosity=0,
        )),
        "LightGBM": (lgb.LGBMClassifier, dict(
            n_estimators=300, max_depth=-1, num_leaves=64, learning_rate=0.1,
            subsample=0.9, colsample_bytree=0.9, random_state=cfg.seed,
            n_jobs=cfg.n_jobs, class_weight="balanced", verbosity=-1,
        )),
        # Ordered boosting + symmetric (oblivious) trees: different growth
        # policy from XGB (depth-wise) and LGBM (leaf-wise), and less prone to
        # overfitting the rare classes.
        "CatBoost": (CatBoostClassifier, dict(
            iterations=300, depth=8, learning_rate=0.1,
            loss_function="Logloss" if n_classes == 2 else "MultiClass",
            auto_class_weights="Balanced",
            task_type="GPU" if use_gpu else "CPU",
            random_seed=cfg.seed, verbose=0, allow_writing_files=False,
        )),
    }

    models: Dict[str, object] = {}
    for name, (cls_, kwargs) in specs.items():
        if overrides and name in overrides:
            kwargs = {**kwargs, **overrides[name]}
        models[name] = cls_(**kwargs)
    return models


def train_models(
    X_train: np.ndarray, y_train: np.ndarray,
    cfg: Config = CONFIG, n_classes: int = 2, use_gpu: bool = False,
    overrides: Optional[Dict[str, dict]] = None,
) -> Dict[str, object]:
    models = build_models(cfg, n_classes, use_gpu=use_gpu, overrides=overrides)
    fitted: Dict[str, object] = {}
    for name, model in tqdm(models.items(), desc="Training ML models"):
        # One model failing (e.g. a GPU/library issue) must not kill the whole
        # experiment: skip it, keep the rest, and let the soft vote proceed
        # with the members that trained.
        try:
            fit_kwargs = {}
            if name == "XGBoost":
                # XGBoost has no class_weight parameter; balanced sample
                # weights give it the same minority emphasis as the other
                # members (RF/ET/LGBM class_weight, CatBoost auto weights).
                fit_kwargs["sample_weight"] = compute_sample_weight(
                    "balanced", y_train)
            with timer(f"fit {name}"):
                model.fit(X_train, y_train, **fit_kwargs)
            fitted[name] = model
        except Exception as exc:
            LOG.error("Training %s failed (%s); excluded from this run.",
                      name, exc)
    return fitted


# ============================================================================ #
# STEP 4B: HYPERPARAMETER SEARCH (classical models)
# Small per-model grids scored by VALIDATION macro-F1 (test set never touched),
# following the validation-search methodology of BO-GP-style IDS tuning papers.
# ============================================================================ #

ML_GRIDS: Dict[str, List[dict]] = {
    "RandomForest": [{"n_estimators": n, "max_depth": d}
                     for n in (200, 300) for d in (20, None)],
    "ExtraTrees":   [{"n_estimators": n, "max_depth": d}
                     for n in (200, 300) for d in (20, None)],
    "XGBoost":      [{"max_depth": d, "learning_rate": lr}
                     for d in (6, 8) for lr in (0.1, 0.2)],
    "LightGBM":     [{"num_leaves": nl, "learning_rate": lr}
                     for nl in (64, 128) for lr in (0.05, 0.1)],
    "CatBoost":     [{"depth": d, "learning_rate": lr}
                     for d in (6, 8) for lr in (0.1, 0.2)],
}


def _flat_predict(model, X: np.ndarray) -> np.ndarray:
    """model.predict() flattened to a 1-D int array.

    CatBoost returns a (n, 1) column vector for multiclass; sklearn metrics
    need the flat (n,) shape every other library already produces.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="X does not have valid feature names",
            category=UserWarning,
        )
        y_pred = model.predict(X)
    return np.asarray(y_pred).reshape(-1).astype(np.int64, copy=False)


@timed
def tune_ml_hyperparams(
    X: np.ndarray, y: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
    cfg: Config = CONFIG, use_gpu: bool = False,
) -> Dict[str, dict]:
    """Grid-search each classical model on a train subsample; score on val F1.

    Returns {model_name: best_kwargs}; the full search table is saved to
    tables/hparam_search_ml.json for the paper/thesis.
    """
    X_s, y_s = stratified_subsample(X, y, cfg.tune_train_rows, cfg.seed)
    Xv, yv = stratified_subsample(X_val, y_val, cfg.tune_val_rows, cfg.seed)
    n_classes = len(np.unique(y))

    best: Dict[str, dict] = {}
    all_rows: Dict[str, list] = {}
    for name, grid in ML_GRIDS.items():
        rows = []
        for params in grid:
            try:
                model = build_models(cfg, n_classes, use_gpu,
                                     overrides={name: params})[name]
                fit_kw = ({"sample_weight": compute_sample_weight("balanced", y_s)}
                          if name == "XGBoost" else {})
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model.fit(X_s, y_s, **fit_kw)
                    f1 = f1_score(yv, _flat_predict(model, Xv),
                                  average="macro", zero_division=0)
            except Exception as exc:
                LOG.error("[tune %s] %s failed: %s", name, params, exc)
                continue
            rows.append({**params, "val_f1": round(float(f1), 4)})
            LOG.info("[tune %s] %s -> val F1=%.4f", name, params, f1)
        if not rows:
            LOG.error("[tune %s] all candidates failed; keeping defaults.", name)
            continue
        rows.sort(key=lambda r: -r["val_f1"])
        best[name] = {k: v for k, v in rows[0].items() if k != "val_f1"}
        all_rows[name] = rows
        LOG.info("[tune %s] best: %s (val F1=%.4f)",
                 name, best[name], rows[0]["val_f1"])

    save_json(all_rows, cfg.table_dir / "hparam_search_ml.json")
    save_json(best, cfg.table_dir / "hparam_best_ml.json")
    return best


# ============================================================================ #
# STEP 6 (prep): EVALUATION
# Compute accuracy, F1, MCC, ROC-AUC; produce confusion matrices and tables.
# ============================================================================ #

@dataclass
class EvalResult:
    name: str
    metrics: Dict[str, float]
    confusion: np.ndarray = field(repr=False)
    report: dict = field(repr=False)


def _safe_roc_auc(y_true, y_proba, n_classes) -> float:
    try:
        if n_classes == 2:
            return float(roc_auc_score(y_true, y_proba[:, 1]))
        return float(roc_auc_score(
            y_true, y_proba, multi_class="ovr", average="macro",
            labels=list(range(n_classes)),
        ))
    except Exception as exc:
        LOG.warning("ROC-AUC could not be computed: %s", exc)
        return float("nan")


def evaluate(
    name: str, y_true: np.ndarray, y_pred: np.ndarray,
    class_names: List[str], y_proba: Optional[np.ndarray] = None,
) -> EvalResult:
    n_classes = len(class_names)
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "roc_auc": _safe_roc_auc(y_true, y_proba, n_classes) if y_proba is not None else float("nan"),
    }
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    report = classification_report(
        y_true, y_pred, labels=list(range(n_classes)),
        target_names=class_names, zero_division=0, output_dict=True,
    )
    LOG.info("[%s] acc=%.4f f1=%.4f mcc=%.4f auc=%.4f",
             name, metrics["accuracy"], metrics["f1_macro"],
             metrics["mcc"], metrics["roc_auc"])
    return EvalResult(name=name, metrics=metrics, confusion=cm, report=report)


def plot_confusion_matrix(
    res: EvalResult, class_names: List[str], cfg: Config = CONFIG,
    normalize: bool = True, suffix: str = "",
) -> None:
    cfg.make_dirs()
    cm = res.confusion.astype(float)
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        out = np.zeros_like(cm)
        cm = np.divide(cm, row_sums, out=out, where=row_sums != 0)
    fig, ax = plt.subplots(figsize=(max(6, len(class_names)),
                                    max(5, len(class_names) * 0.8)))
    sns.heatmap(cm, annot=len(class_names) <= 12, fmt=".2f" if normalize else "d",
                cmap="Blues", xticklabels=class_names, yticklabels=class_names,
                ax=ax, cbar_kws={"shrink": 0.7})
    ax.set_title(f"Confusion Matrix — {res.name}")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.tick_params(axis="x", rotation=45)
    fname = f"confusion_{res.name}{suffix}.png"
    fig.savefig(cfg.figure_dir / fname, dpi=cfg.figure_dpi, bbox_inches="tight")
    _show_inline(fig)
    plt.close(fig)
    LOG.info("Saved figure -> %s", cfg.figure_dir / fname)


def results_table(results: List[EvalResult], cfg: Config = CONFIG,
                  filename: str = "model_comparison") -> pd.DataFrame:
    cfg.make_dirs()
    rows = [{"model": r.name, **r.metrics} for r in results]
    df = (pd.DataFrame(rows)
            .sort_values("model", key=lambda s: s.map(model_order_rank))
            .reset_index(drop=True))
    csv_path = cfg.table_dir / f"{filename}.csv"
    tex_path = cfg.table_dir / f"{filename}.tex"
    df.to_csv(csv_path, index=False)
    with open(tex_path, "w") as fh:
        fh.write(df.round(4).to_latex(
            index=False, escape=False,
            caption="Model performance comparison.", label=f"tab:{filename}",
        ))
    LOG.info("Saved results table -> %s (and .tex)", csv_path)
    return df


METRIC_LABELS = {
    "accuracy": "Accuracy", "precision_macro": "Macro-Precision",
    "recall_macro": "Macro-Recall", "f1_macro": "Macro-F1",
    "f1_weighted": "Weighted F1", "mcc": "MCC", "roc_auc": "ROC-AUC",
}


def plot_metric_bars(df: pd.DataFrame, cfg: Config = CONFIG,
                     metric: str = "f1_macro", filename: str = "metric_bars") -> None:
    pretty = METRIC_LABELS.get(metric, metric)
    fig, ax = plt.subplots(figsize=(9, 5))
    order = df.sort_values("model", key=lambda s: s.map(model_order_rank))
    sns.barplot(data=order, x="model", y=metric, hue="model", ax=ax,
                palette="crest", legend=False)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    ax.set_title(f"{pretty} by Model (Test Set)")
    ax.set_xlabel("Model"); ax.set_ylabel(pretty)
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", rotation=30)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
    fig.savefig(cfg.figure_dir / f"{filename}.png", dpi=cfg.figure_dpi,
                bbox_inches="tight")
    _show_inline(fig)
    plt.close(fig)
    LOG.info("Saved figure -> %s", cfg.figure_dir / f"{filename}.png")


# ============================================================================ #
# STEP 5: DEEP LEARNING MODELS
# 1-D CNN and BiLSTM with AMP, early stopping, class-weighted loss.
# ============================================================================ #

class SEBlock1D(nn.Module):
    """Squeeze-and-Excitation channel attention for 1-D feature maps.

    Squeeze: global-average-pool over the length axis -> per-channel descriptor.
    Excitation: two FC layers (bottleneck ratio `reduction`) + sigmoid -> a gate
    per channel. The feature map is then recalibrated channel-wise. This is the
    core idea borrowed from the base paper (1D CNN + SE attention), which
    reported a ~1.2% accuracy gain over a plain CNN.
    """

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, channels), nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _ = x.shape
        s = self.pool(x).view(b, c)      # squeeze  -> (B, C)
        s = self.fc(s).view(b, c, 1)     # excitation gates -> (B, C, 1)
        return x * s                     # channel-wise recalibration


class CNN1D(nn.Module):
    """1-D CNN with SE attention: (B, 1, F) -> conv+SE stack -> GAP -> FC."""

    def __init__(self, n_features: int, n_classes: int, dropout: float = 0.3):
        super().__init__()
        se64 = SEBlock1D(64)
        se128 = SEBlock1D(128)
        self.features = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64), nn.ReLU(),
            se64,                              # SE attention after block 2
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128), nn.ReLU(),    # deepest conv feature block
            se128,                             # SE attention after block 3
        )
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        return self.classifier(self.gap(self.features(x)))


class BiLSTMNet(nn.Module):
    """Bidirectional LSTM (BiLSTM) over features-as-timesteps: (B, F, 1) -> FC -> logits."""

    def __init__(self, n_features: int, n_classes: int, hidden: int = 128):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1, hidden_size=hidden, num_layers=2,
            batch_first=True, dropout=0.3, bidirectional=True,
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden * 2, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        out, _ = self.lstm(x)
        # Mean-pool over time. Taking out[:, -1, :] is wrong for a BiLSTM: at
        # the last position the backward direction has seen only ONE timestep,
        # so half the representation was nearly untrained. Pooling reads the
        # full sequence from both directions.
        return self.classifier(out.mean(dim=1))


@dataclass
class TrainResult:
    model: nn.Module
    history: dict


def _make_loaders(X, y, cfg: Config, X_val=None, y_val=None):
    # Prefer the dedicated 15% validation split; fall back to carving one out of
    # the training data if none was provided (keeps the function standalone).
    if X_val is None or y_val is None:
        X, X_val, y, y_val = train_test_split(
            X, y, test_size=0.15, random_state=cfg.seed, stratify=y
        )
    tr = TensorDataset(torch.tensor(X, dtype=torch.float32),
                       torch.tensor(y, dtype=torch.long))
    va = TensorDataset(torch.tensor(X_val, dtype=torch.float32),
                       torch.tensor(y_val, dtype=torch.long))
    return (DataLoader(tr, batch_size=cfg.dl_batch_size, shuffle=True),
            DataLoader(va, batch_size=cfg.dl_batch_size, shuffle=False))


def train_torch_model(
    model: nn.Module, X: np.ndarray, y: np.ndarray,
    n_classes: int, cfg: Config = CONFIG, name: str = "model",
    X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None,
) -> TrainResult:
    device = get_device()
    model = model.to(device)

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = not cfg.deterministic

    use_amp = bool(cfg.use_amp) and device.type == "cuda"
    try:
        from torch.amp import GradScaler, autocast
        scaler = GradScaler("cuda", enabled=use_amp)
        def amp_ctx():
            return autocast("cuda", enabled=use_amp)
    except (ImportError, TypeError):
        from torch.cuda.amp import GradScaler, autocast  # type: ignore
        scaler = GradScaler(enabled=use_amp)
        def amp_ctx():
            return autocast(enabled=use_amp)

    # Sqrt-dampened class weights: raw balanced weights on CIC-IoT-2023 reach
    # ~100x for BruteForce/Web, which destabilizes training (wildly oscillating
    # val loss). Raising them to `dl_class_weight_power` (0.5 = sqrt) keeps the
    # minority emphasis while bounding the dynamic range.
    class_counts = np.bincount(y, minlength=n_classes).astype(np.float32)
    raw_w = class_counts.sum() / (n_classes * np.clip(class_counts, 1, None))
    damp_w = raw_w ** cfg.dl_class_weight_power
    damp_w = damp_w / damp_w.mean()          # normalize around 1
    weights = torch.tensor(damp_w, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    # AdamW (decoupled weight decay) per the CNN-BiLSTM edge-IDS reference.
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=cfg.dl_learning_rate, weight_decay=cfg.dl_weight_decay
    )
    # Halve the LR when val macro-F1 plateaus; smooths the noisy val curve.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, mode="max", factor=0.5, patience=cfg.dl_lr_patience,
        min_lr=1e-5,
    )

    train_loader, val_loader = _make_loaders(X, y, cfg, X_val, y_val)
    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_f1": []}
    best_f1, best_state, patience = -1.0, None, 0

    for epoch in range(cfg.dl_epochs):
        model.train()
        running = 0.0
        for xb, yb in tqdm(train_loader, desc=f"{name} ep{epoch+1}/{cfg.dl_epochs}",
                            leave=False):
            xb, yb = xb.to(device), yb.to(device)
            optimiser.zero_grad()
            with amp_ctx():
                loss = criterion(model(xb), yb)
            scaler.scale(loss).backward()
            # Unscale before clipping so the norm is measured in true units.
            scaler.unscale_(optimiser)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.dl_grad_clip)
            scaler.step(optimiser); scaler.update()
            running += loss.item() * len(xb)
        train_loss = running / len(train_loader.dataset)

        model.eval()
        v_loss, correct, total = 0.0, 0, 0
        val_preds, val_true = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                v_loss += criterion(out, yb).item() * len(xb)
                pred = out.argmax(1)
                correct += (pred == yb).sum().item()
                total += len(xb)
                val_preds.append(pred.cpu().numpy())
                val_true.append(yb.cpu().numpy())
        v_loss /= len(val_loader.dataset)
        val_f1 = f1_score(np.concatenate(val_true), np.concatenate(val_preds),
                          average="macro", zero_division=0)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(v_loss)
        history["val_acc"].append(correct / total)
        history["val_f1"].append(val_f1)
        LOG.info("%s epoch %d: train=%.4f val=%.4f acc=%.4f f1=%.4f lr=%.1e",
                 name, epoch + 1, train_loss, v_loss, correct / total, val_f1,
                 optimiser.param_groups[0]["lr"])

        # Checkpoint + early stopping on val macro-F1 (the target metric):
        # robust to the epoch-to-epoch noise in the weighted val loss.
        scheduler.step(val_f1)
        if val_f1 > best_f1 + 1e-4:
            best_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= cfg.dl_early_stop_patience:
                LOG.info("%s: early stopping at epoch %d (best val F1=%.4f)",
                         name, epoch + 1, best_f1)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return TrainResult(model=model, history=history)


@torch.no_grad()
def predict_proba_torch(model: nn.Module, X: np.ndarray,
                        cfg: Config = CONFIG) -> np.ndarray:
    device = next(model.parameters()).device
    model.eval()
    loader = DataLoader(
        TensorDataset(torch.tensor(X, dtype=torch.float32)),
        batch_size=cfg.dl_batch_size, shuffle=False,
    )
    probs = []
    for (xb,) in loader:
        probs.append(torch.softmax(model(xb.to(device)), dim=1).cpu().numpy())
    return np.concatenate(probs, axis=0)


def build_dl_model(name: str, n_features: int, n_classes: int,
                   params: Optional[dict] = None) -> nn.Module:
    """Instantiate a deep model, applying any tuned architecture params."""
    params = params or {}
    if name == "CNN1D":
        return CNN1D(n_features, n_classes, dropout=params.get("dropout", 0.3))
    if name == "BiLSTM":
        return BiLSTMNet(n_features, n_classes, hidden=params.get("hidden", 128))
    raise KeyError(f"Unknown DL model {name!r}")


DL_MODEL_NAMES = ("CNN1D", "BiLSTM")

# Fast-iteration switches. Set both False to run only the ML models + ensemble
# ablation (skips CNN1D/BiLSTM training and all SHAP/LIME), which cuts a ~4-5h
# run to ~15-20 min. Flip either back to True to restore the full pipeline.
RUN_DL_MODELS = True    # train CNN1D / BiLSTM
RUN_XAI = True          # tree SHAP, ensemble SHAP + agreement report, all LIME

# 8 candidates per model: learning rate x class-weight strength x one
# architecture knob. Scored on VALIDATION macro-F1 with a short budget.
DL_GRIDS: Dict[str, List[dict]] = {
    "CNN1D": [{"lr": lr, "wpow": wp, "dropout": do}
              for lr in (3e-4, 1e-3) for wp in (0.5, 1.0) for do in (0.2, 0.4)],
    "BiLSTM":  [{"lr": lr, "wpow": wp, "hidden": h}
                for lr in (3e-4, 1e-3) for wp in (0.5, 1.0) for h in (128, 192)],
}


@timed
def tune_dl_hyperparams(
    name: str, X: np.ndarray, y: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
    n_features: int, n_classes: int, cfg: Config = CONFIG,
) -> dict:
    """Short-budget grid search for one deep model; returns the best params.

    Each candidate trains `dl_tune_epochs` epochs on a stratified subsample and
    is ranked by its best validation macro-F1. The winner is then retrained
    with the full budget by the caller. The whole table is saved to
    tables/hparam_search_<name>.json.
    """
    LOG.info("=== Hyperparameter search: %s (%d candidates, %d epochs each) ===",
             name, len(DL_GRIDS[name]), cfg.dl_tune_epochs)
    X_s, y_s = stratified_subsample(X, y, cfg.dl_tune_rows, cfg.seed)
    Xv, yv = stratified_subsample(X_val, y_val, cfg.tune_val_rows, cfg.seed)

    rows = []
    for params in DL_GRIDS[name]:
        trial_cfg = replace(
            cfg,
            dl_epochs=cfg.dl_tune_epochs,
            dl_learning_rate=params["lr"],
            dl_class_weight_power=params["wpow"],
            dl_early_stop_patience=cfg.dl_tune_epochs,  # no early stop in trials
        )
        model = build_dl_model(name, n_features, n_classes, params)
        tr = train_torch_model(model, X_s, y_s, n_classes, trial_cfg,
                               name=f"{name}-tune", X_val=Xv, y_val=yv)
        f1 = float(max(tr.history["val_f1"]))
        rows.append({**params, "val_f1": round(f1, 4)})
        LOG.info("[tune %s] %s -> val F1=%.4f", name, params, f1)
        del model, tr
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    rows.sort(key=lambda r: -r["val_f1"])
    save_json(rows, cfg.table_dir / f"hparam_search_{name}.json")
    best = rows[0]
    LOG.info("[tune %s] best: %s", name, best)
    return best


# ============================================================================ #
# STEP 7: EXPLAINABILITY
# SHAP (tree + deep-model attribution), LIME (local predictions).
# ============================================================================ #

def _render_shap_figures(
    shap_values, sample: np.ndarray, feature_names: List[str],
    class_names: List[str], cfg: Config, model_name: str,
) -> None:
    """Render the standard SHAP bar + beeswarm figures from raw SHAP output.

    Shared by the tree explainer (TreeExplainer) and the deep-model explainer
    (GradientExplainer). Handles every SHAP return shape: a per-class list, a
    3-D (n_samples, n_features, n_classes) ndarray, or a plain 2-D array.
    """
    import shap

    if isinstance(shap_values, list):
        sv_list = [np.asarray(s) for s in shap_values]
    elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        sv_list = [shap_values[:, :, c] for c in range(shap_values.shape[2])]
    else:  # binary / regression: already (n_samples, n_features)
        sv_list = [np.asarray(shap_values)]

    n_cls = len(sv_list)
    # Global mean|SHAP| per class -> pick the most-explained class for the beeswarm.
    per_class_importance = [np.abs(sv).mean() for sv in sv_list]
    focus = int(np.argmax(per_class_importance)) if n_cls > 1 else 0
    focus_name = class_names[focus] if focus < len(class_names) else f"class {focus}"

    # shap.summary_plot seeds the global RNG internally -> emits a NumPy
    # FutureWarning; silence it so the notebook log stays clean.
    def _summary(*args, **kwargs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=FutureWarning)
            shap.summary_plot(*args, show=False, max_display=20, **kwargs)

    # --- Figure 1: global feature-importance BAR plot ---------------------------
    # For multiclass, passing the list + plot_type="bar" gives the standard
    # stacked per-class mean|SHAP| importance bar chart.
    bar_arg = sv_list if n_cls > 1 else sv_list[0]
    bar_kwargs = dict(feature_names=feature_names, plot_type="bar")
    if n_cls > 1:
        bar_kwargs["class_names"] = class_names
    _summary(bar_arg, sample, **bar_kwargs)
    fig_bar = plt.gcf()
    fig_bar.suptitle(f"SHAP Feature Importance — {model_name}", y=1.02)
    bar_path = cfg.figure_dir / f"shap_{model_name}_bar.png"
    fig_bar.savefig(bar_path, dpi=cfg.figure_dpi, bbox_inches="tight")
    _show_inline(fig_bar)
    plt.close(fig_bar)
    LOG.info("Saved SHAP bar figure -> %s", bar_path)

    # --- Figure 2: BEESWARM summary for the focus class -------------------------
    # Signed SHAP values for one class -> proper beeswarm with a low/high
    # feature-value colour bar (the canonical SHAP summary figure).
    _summary(sv_list[focus], sample, feature_names=feature_names)
    fig_bee = plt.gcf()
    title = f"SHAP Summary (beeswarm) — {model_name}"
    if n_cls > 1:
        title += f" [class: {focus_name}]"
    fig_bee.suptitle(title, y=1.02)
    bee_path = cfg.figure_dir / f"shap_{model_name}_beeswarm.png"
    fig_bee.savefig(bee_path, dpi=cfg.figure_dpi, bbox_inches="tight")
    _show_inline(fig_bee)
    plt.close(fig_bee)
    LOG.info("Saved SHAP beeswarm figure -> %s", bee_path)

    # --- Figures 3..: DEPENDENCE plots for the top-k features (focus class) ----
    # Feature value (x) vs. SHAP value (y), coloured by the strongest
    # interacting feature ("auto"). This is the figure that lets the paper
    # argue direction claims like "high flow_duration pushes toward Recon"
    # instead of inferring them from beeswarm colour bands.
    try:
        import re as _re
        sv_focus = np.asarray(sv_list[focus])
        top_idx = np.argsort(np.abs(sv_focus).mean(axis=0))[::-1]
        top_idx = top_idx[: cfg.shap_dependence_top_k]
        for rank, fi in enumerate(top_idx, start=1):
            fname = feature_names[int(fi)]
            fig_dep, ax_dep = plt.subplots(figsize=(7, 5))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=FutureWarning)
                shap.dependence_plot(
                    int(fi), sv_focus, sample, feature_names=feature_names,
                    interaction_index="auto", ax=ax_dep, show=False,
                )
            dep_title = f"SHAP Dependence — {model_name}: {fname}"
            if n_cls > 1:
                dep_title += f" [class: {focus_name}]"
            ax_dep.set_title(dep_title, fontsize=11)
            safe = _re.sub(r"[^A-Za-z0-9_.-]+", "_", fname)
            _save_fig(fig_dep,
                      f"shap_{model_name}_dependence_{rank}_{safe}.png", cfg)
    except Exception as exc:
        LOG.error("SHAP dependence plots (%s) failed: %s", model_name, exc)


def explain_with_shap(
    model, X: np.ndarray, feature_names: List[str], class_names: List[str],
    cfg: Config = CONFIG, model_name: str = "tree_model",
) -> None:
    """SHAP for tree models via the exact TreeExplainer."""
    import shap

    cfg.make_dirs()
    rng = np.random.default_rng(cfg.seed)
    sample = X[rng.choice(len(X), size=min(cfg.shap_sample, len(X)), replace=False)]
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample)
    _render_shap_figures(shap_values, sample, feature_names, class_names,
                         cfg, model_name)


def _shap_class_list(shap_values, n_features: int, n_classes: int
                     ) -> List[np.ndarray]:
    """Normalize any SHAP output shape to a per-class list of (n, F) arrays.

    TreeExplainer output varies by library and SHAP version: a per-class list
    (LightGBM, older sklearn), a (n, F, C) ndarray (XGBoost, newer sklearn),
    or a (n, C, F) ndarray with an optional trailing bias column (CatBoost).
    The class axis is identified by size, so this stays correct across
    versions as long as n_features != n_classes.
    """
    if isinstance(shap_values, list):
        arrs = [np.asarray(s) for s in shap_values]
    else:
        arr = np.asarray(shap_values)
        if arr.ndim == 2:
            arrs = [arr]
        elif arr.ndim == 3:
            if arr.shape[2] == n_classes:                    # (n, F, C)
                arrs = [arr[:, :, c] for c in range(n_classes)]
            elif arr.shape[1] == n_classes:                  # (n, C, F[+bias])
                arrs = [arr[:, c, :] for c in range(n_classes)]
            else:
                raise ValueError(
                    f"Cannot locate the class axis in SHAP shape {arr.shape} "
                    f"(n_features={n_features}, n_classes={n_classes})."
                )
        else:
            raise ValueError(f"Unexpected SHAP ndim {arr.ndim}.")
    # Trim a trailing bias/expected-value column (CatBoost appends one).
    return [a[:, :n_features] for a in arrs]


@timed
def explain_ensemble_shap(
    models: Dict[str, object], X: np.ndarray,
    feature_names: List[str], class_names: List[str],
    cfg: Config = CONFIG, ensemble_name: str = ENSEMBLE_NAME,
) -> Dict[str, np.ndarray]:
    """SHAP for the soft-voting ensemble via averaged member attributions.

    Runs the exact TreeExplainer on every member over the SAME sample and
    averages the per-class SHAP arrays. Soft voting is a linear combination
    of the members and SHAP values are additive, so the member mean is a
    mathematically valid attribution for the ensemble's decisions. Renders
    the standard bar + beeswarm figures under the ensemble's name and returns
    each member's global importance vector (mean |SHAP| over samples and
    classes) for the cross-member agreement report.
    """
    import shap

    cfg.make_dirs()
    rng = np.random.default_rng(cfg.seed)
    sample = X[rng.choice(len(X), size=min(cfg.shap_sample, len(X)),
                          replace=False)]
    n_classes, n_features = len(class_names), len(feature_names)

    per_model: Dict[str, List[np.ndarray]] = {}
    for name, model in models.items():
        try:
            with timer(f"TreeExplainer[{name}]"):
                sv = shap.TreeExplainer(model).shap_values(sample)
            per_model[name] = _shap_class_list(sv, n_features, n_classes)
        except Exception as exc:
            LOG.error("SHAP failed for ensemble member %s: %s", name, exc)
    if not per_model:
        return {}

    # Average across the members that produced the modal number of class
    # arrays (guards against a member returning a collapsed binary shape).
    lengths = [len(v) for v in per_model.values()]
    target_len = Counter(lengths).most_common(1)[0][0]
    used = {k: v for k, v in per_model.items() if len(v) == target_len}
    skipped = sorted(set(per_model) - set(used))
    if skipped:
        LOG.warning("Ensemble SHAP average skips %s (class-shape mismatch).",
                    skipped)
    # Equal-weight average matches the soft vote, whose members contribute
    # equally, so the attribution explains the model actually being proposed.
    avg = [np.mean(np.stack([v[c] for v in used.values()]), axis=0)
           for c in range(target_len)]
    LOG.info("Ensemble SHAP: averaged %d members (%s) over %d samples.",
             len(used), " + ".join(used), len(sample))
    _render_shap_figures(avg if target_len > 1 else avg[0], sample,
                         feature_names, class_names, cfg, ensemble_name)

    return {
        name: np.mean([np.abs(sv).mean(axis=0) for sv in cls_list], axis=0)
        for name, cls_list in per_model.items()
    }


@timed
def shap_agreement_report(
    importances: Dict[str, np.ndarray], feature_names: List[str],
    cfg: Config = CONFIG, top_k: int = 10,
) -> Optional[pd.DataFrame]:
    """Cross-member SHAP agreement: do the five tree families explain alike?

    Produces the paper artifacts arguing the attributions are a property of
    the DATA rather than one model:
      tables/shap_top_features_by_model.csv/.tex  top-k features per member
      tables/shap_agreement_spearman.csv          rank-correlation matrix
      figures/shap_agreement_heatmap.png          annotated heatmap
      tables/shap_agreement_summary.json          mean pairwise Spearman rho
    """
    if len(importances) < 2:
        return None
    cfg.make_dirs()
    imp_df = pd.DataFrame(importances, index=feature_names)   # (F, models)

    top = {m: list(imp_df[m].sort_values(ascending=False).head(top_k).index)
           for m in imp_df.columns}
    top_df = pd.DataFrame(top, index=pd.RangeIndex(1, top_k + 1, name="rank"))
    top_df.to_csv(cfg.table_dir / "shap_top_features_by_model.csv")
    with open(cfg.table_dir / "shap_top_features_by_model.tex", "w") as fh:
        fh.write(top_df.to_latex(
            caption="Top SHAP features per ensemble member.",
            label="tab:shap_top_features"))

    rho = imp_df.corr(method="spearman")
    rho.to_csv(cfg.table_dir / "shap_agreement_spearman.csv")
    mean_rho = float(rho.values[np.triu_indices_from(rho.values, k=1)].mean())
    save_json({"mean_pairwise_spearman": round(mean_rho, 4)},
              cfg.table_dir / "shap_agreement_summary.json")

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(rho, annot=True, fmt=".3f", cmap="crest", vmin=0, vmax=1,
                square=True, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("SHAP Global-Importance Agreement (Spearman ρ)")
    ax.tick_params(axis="x", rotation=30)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
    _save_fig(fig, "shap_agreement_heatmap.png", cfg)
    LOG.info("Mean pairwise Spearman rho across members: %.4f", mean_rho)
    return rho


def pick_lime_indices(
    y_true: np.ndarray, y_pred: np.ndarray, n_classes: int,
    n_rare: int = 3, n_errors: int = 2, seed: int = 42,
) -> np.ndarray:
    """Choose LIME targets worth explaining instead of random rows.

    One correctly-classified sample from each of the rarest classes ("why did
    the ensemble catch this?") plus misclassified samples ("why did it miss
    this?") — the local explanations a reviewer actually wants to see.
    """
    rng = np.random.default_rng(seed)
    support = np.bincount(y_true, minlength=n_classes)
    idxs: List[int] = []
    for c in np.argsort(support):
        if len(idxs) >= n_rare:
            break
        hits = np.where((y_true == c) & (y_pred == c))[0]
        if len(hits):
            idxs.append(int(rng.choice(hits)))
    wrong = np.setdiff1d(np.where(y_true != y_pred)[0], np.array(idxs, int))
    if len(wrong):
        idxs.extend(int(i) for i in
                    rng.choice(wrong, size=min(n_errors, len(wrong)),
                               replace=False))
    return np.array(idxs, dtype=int)


def explain_dl_with_shap(
    model, X_background: np.ndarray, X_explain: np.ndarray,
    feature_names: List[str], class_names: List[str],
    cfg: Config = CONFIG, model_name: str = "dl_model",
) -> None:
    """SHAP for the PyTorch deep models (1D CNN, BiLSTM) via GradientExplainer.

    GradientExplainer (expected gradients) works on any differentiable model,
    unlike TreeExplainer. cuDNN is disabled during the computation so the BiLSTM's
    RNN backward pass is allowed in eval mode (cuDNN forbids RNN backward outside
    training and would otherwise raise). Produces the same bar + beeswarm figures
    as the tree explainer.
    """
    import shap

    cfg.make_dirs()
    device = next(model.parameters()).device
    model.eval()

    rng = np.random.default_rng(cfg.seed)
    bg_idx = rng.choice(len(X_background),
                        size=min(cfg.shap_dl_background, len(X_background)),
                        replace=False)
    ex_idx = rng.choice(len(X_explain),
                        size=min(cfg.shap_dl_sample, len(X_explain)),
                        replace=False)
    background = torch.tensor(X_background[bg_idx], dtype=torch.float32, device=device)
    sample_t = torch.tensor(X_explain[ex_idx], dtype=torch.float32, device=device)
    sample_np = X_explain[ex_idx]

    # cuDNN RNN backward is only legal in training mode; disable it so the BiLSTM
    # (and everything else) can be differentiated while the model stays in eval.
    with torch.backends.cudnn.flags(enabled=False):
        explainer = shap.GradientExplainer(model, background)
        shap_values = explainer.shap_values(sample_t)

    _render_shap_figures(shap_values, sample_np, feature_names, class_names,
                         cfg, model_name)


def explain_with_lime(
    model, X_train: np.ndarray, X_test: np.ndarray,
    feature_names: List[str], class_names: List[str],
    cfg: Config = CONFIG, model_name: str = "model",
    indices: Optional[np.ndarray] = None,
    y_true: Optional[np.ndarray] = None,
    y_pred: Optional[np.ndarray] = None,
) -> None:
    """LIME local explanations.

    By default explains random test rows; pass `indices` (e.g. from
    pick_lime_indices) to target rare-class hits and misclassifications, and
    `y_true`/`y_pred` to annotate each explanation's header with the outcome.

    Emits LIME's native three-panel view (prediction probabilities, per-feature
    contribution bars, and a feature/value table) as standalone HTML and renders
    it inline in the notebook, matching the show_in_notebook layout common in the
    IDS/XAI literature.
    """
    from lime.lime_tabular import LimeTabularExplainer

    cfg.make_dirs()
    explainer = LimeTabularExplainer(
        training_data=X_train, feature_names=feature_names,
        class_names=class_names, discretize_continuous=True,
        mode="classification", random_state=cfg.seed,
    )
    # Wrap predict_proba to silence the LightGBM sklearn feature-name warning
    # that fires when LIME passes numpy arrays to a model fitted with feature names.
    def _predict_proba_silent(X_arr):
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="X does not have valid feature names",
                category=UserWarning,
            )
            return model.predict_proba(X_arr)

    if indices is not None:
        idxs = np.asarray(indices, dtype=int)
    else:
        rng = np.random.default_rng(cfg.seed)
        idxs = rng.choice(len(X_test),
                          size=min(cfg.lime_num_samples, len(X_test)),
                          replace=False)
    for j, i in enumerate(idxs):
        exp = explainer.explain_instance(
            X_test[i], _predict_proba_silent,
            num_features=cfg.lime_num_features, top_labels=1,
        )
        outcome = ""
        if y_true is not None and y_pred is not None:
            outcome = (f" [true={class_names[int(y_true[i])]},"
                       f" pred={class_names[int(y_pred[i])]}]")
        # Save LIME's native three-panel explanation (prediction probabilities +
        # per-feature contribution bars + feature/value table) as standalone
        # HTML, and render it inline in the notebook so it can be screenshotted
        # into the paper. This is the show_in_notebook layout used across the
        # IDS/XAI literature; it replaces the earlier matplotlib bar chart.
        html_path = cfg.figure_dir / f"lime_{model_name}_{j}.html"
        exp.save_to_file(str(html_path), labels=exp.available_labels())
        try:
            from IPython.display import display as _ipy_display, HTML as _IPyHTML
            _ipy_display(_IPyHTML(
                f"<h4>LIME &mdash; {model_name} (instance {i}){outcome}</h4>"))
            exp.show_in_notebook(show_table=True, show_all=False)
        except Exception:
            pass
    LOG.info("Saved %d LIME HTML explanations for %s", len(idxs), model_name)


# ============================================================================ #
# STEP 8: STATISTICAL SIGNIFICANCE TESTING
# Pairwise McNemar tests between the top models on the shared test set.
# ============================================================================ #

def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    from statsmodels.stats.contingency_tables import mcnemar

    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    n00 = int(np.sum(~correct_a & ~correct_b))
    n01 = int(np.sum(~correct_a & correct_b))
    n10 = int(np.sum(correct_a & ~correct_b))
    n11 = int(np.sum(correct_a & correct_b))
    table = [[n11, n10], [n01, n00]]
    exact = (n01 + n10) < 25
    result = mcnemar(table, exact=exact, correction=True)
    return {
        "table": table,
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "exact": exact,
        "significant_0.05": bool(result.pvalue < 0.05),
    }


def pairwise_mcnemar(
    y_true: np.ndarray, predictions: Dict[str, np.ndarray],
    cfg: Config = CONFIG, top_k: int = 4, filename: str = "mcnemar_pairwise",
) -> pd.DataFrame:
    cfg.make_dirs()
    names = list(predictions.keys())[:top_k]
    pmat = pd.DataFrame(np.ones((len(names), len(names))), index=names, columns=names)
    detail = {}
    for a, b in combinations(names, 2):
        res = mcnemar_test(y_true, predictions[a], predictions[b])
        pmat.loc[a, b] = pmat.loc[b, a] = round(res["p_value"], 5)
        detail[f"{a}_vs_{b}"] = res
        LOG.info("McNemar %s vs %s: p=%.4g (%s)", a, b, res["p_value"],
                 "sig" if res["significant_0.05"] else "ns")
    save_json(detail, cfg.table_dir / f"{filename}.json")
    pmat.to_csv(cfg.table_dir / f"{filename}.csv")
    with open(cfg.table_dir / f"{filename}.tex", "w") as fh:
        fh.write(pmat.to_latex(
            caption="Pairwise McNemar test p-values.", label=f"tab:{filename}"))
    return pmat


# ============================================================================ #
# STEP 6B: RESULTS SUMMARY
# Per-model classification reports, comparison table, ROC curves, bar chart.
# ============================================================================ #

def print_classification_reports(all_results: List[EvalResult],
                                  class_names: List[str]) -> None:
    """Print accuracy + per-class precision/recall/F1 for every model."""
    print("\n" + "=" * 65)
    print("INDIVIDUAL MODEL RESULTS")
    print("=" * 65)
    for res in all_results:
        m = res.metrics
        print(f"\n{'─' * 55}")
        print(f"  {res.name}")
        print(f"{'─' * 55}")
        print(f"  Accuracy  : {m['accuracy']:.4f}")
        print(f"  F1-Macro  : {m['f1_macro']:.4f}")
        print(f"  F1-Wtd    : {m['f1_weighted']:.4f}")
        print(f"  MCC       : {m['mcc']:.4f}")
        print(f"  ROC-AUC   : {m['roc_auc']:.4f}")
        print()
        hdr = f"  {'Class':<20} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>10}"
        print(hdr)
        print("  " + "-" * 54)
        for cls in class_names:
            if cls in res.report:
                r = res.report[cls]
                print(f"  {cls:<20} {r['precision']:>10.4f} {r['recall']:>10.4f}"
                      f" {r['f1-score']:>10.4f} {int(r['support']):>10}")
        print("  " + "-" * 54)
        for avg in ("macro avg", "weighted avg"):
            if avg in res.report:
                r = res.report[avg]
                print(f"  {avg:<20} {r['precision']:>10.4f} {r['recall']:>10.4f}"
                      f" {r['f1-score']:>10.4f}")


def display_comparison_table(all_results: List[EvalResult],
                              cfg: Config = CONFIG) -> pd.DataFrame:
    """Build and display a tidy per-model metric comparison table."""
    rows = []
    for res in all_results:
        m = res.metrics
        rows.append({
            "Model":     res.name,
            "Accuracy":  round(m["accuracy"], 4),
            "Precision": round(m["precision_macro"], 4),
            "Recall":    round(m["recall_macro"], 4),
            "F1-Macro":  round(m["f1_macro"], 4),
            "F1-Wtd":    round(m["f1_weighted"], 4),
            "MCC":       round(m["mcc"], 4),
            "ROC-AUC":   round(m["roc_auc"], 4),
        })
    df = (pd.DataFrame(rows)
            .sort_values("Model", key=lambda s: s.map(model_order_rank))
            .reset_index(drop=True))

    print("\n" + "=" * 65)
    print("MODEL COMPARISON TABLE (Test Set)")
    print("=" * 65)
    try:
        from IPython.display import display as _ipy_display
        _ipy_display(df)
    except Exception:
        print(df.to_string(index=False))

    path = cfg.table_dir / "model_comparison_display.csv"
    df.to_csv(path, index=False)
    LOG.info("Saved comparison table -> %s", path)
    return df


def plot_model_comparison_bars(all_results: List[EvalResult],
                                cfg: Config = CONFIG) -> None:
    """Grouped bar chart: Accuracy, F1-Macro, MCC, ROC-AUC per model."""
    names   = [r.name for r in all_results]
    metrics = ["accuracy", "f1_macro", "mcc", "roc_auc"]
    labels  = ["Accuracy", "F1-Macro", "MCC", "ROC-AUC"]
    colors  = ["#4C72B0", "#55A868", "#C44E52", "#8172B2"]

    x     = np.arange(len(names))
    width = 0.20

    fig, ax = plt.subplots(figsize=(max(12, len(names) * 1.6), 6))
    for i, (metric, label, color) in enumerate(zip(metrics, labels, colors)):
        vals = [r.metrics.get(metric, float("nan")) for r in all_results]
        bars = ax.bar(x + i * width, vals, width, label=label,
                      color=color, alpha=0.85, edgecolor="white")
        for bar, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.005,
                        f"{v:.3f}", ha="center", va="bottom",
                        fontsize=7, rotation=90)

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(names, rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Performance Comparison (Test Set)",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1.18)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _save_fig(fig, "model_comparison_bars.png", cfg)


def plot_roc_curves(
    y_true: np.ndarray,
    probas: Dict[str, np.ndarray],
    class_names: List[str],
    cfg: Config = CONFIG,
) -> None:
    """One macro-averaged OvR ROC curve per model, all on one figure."""
    from sklearn.preprocessing import label_binarize
    from sklearn.metrics import roc_curve, auc as sk_auc

    n_classes = len(class_names)
    y_bin = label_binarize(y_true, classes=list(range(n_classes)))
    mean_fpr = np.linspace(0, 1, 300)

    colors = plt.cm.tab10(np.linspace(0, 1, max(len(probas), 1)))
    fig, ax = plt.subplots(figsize=(10, 7))

    for (name, y_proba), color in zip(probas.items(), colors):
        if y_proba is None:
            continue
        tpr_list = []
        for i in range(n_classes):
            if y_bin[:, i].sum() == 0:
                continue
            fpr_i, tpr_i, _ = roc_curve(y_bin[:, i], y_proba[:, i])
            tpr_list.append(np.interp(mean_fpr, fpr_i, tpr_i))
        if not tpr_list:
            continue
        mean_tpr = np.mean(tpr_list, axis=0)
        roc_auc_val = sk_auc(mean_fpr, mean_tpr)
        ax.plot(mean_fpr, mean_tpr, color=color, linewidth=2,
                label=f"{name}  (AUC = {roc_auc_val:.4f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5, label="Random")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC-AUC Curves — All Models (Macro OvR)",
                 fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save_fig(fig, "roc_auc_all_models.png", cfg)


def print_final_summary(
    all_results: List[EvalResult],
    best_strategy: str,
    selected_features: List[str],
    cfg: Config = CONFIG,
) -> None:
    best = max(all_results, key=lambda r: r.metrics["f1_macro"])
    print("\n" + "=" * 65)
    print("FINAL SUMMARY")
    print("=" * 65)
    print(f"  Models Evaluated    : {len(all_results)}")
    print(f"  Best Strategy       : {best_strategy}")
    print(f"  Features Selected   : {len(selected_features)}")
    print(f"  Best Model          : {best.name}")
    print(f"    Accuracy          : {best.metrics['accuracy']:.4f}")
    print(f"    F1-Macro          : {best.metrics['f1_macro']:.4f}")
    print(f"    Precision (macro) : {best.metrics['precision_macro']:.4f}")
    print(f"    Recall (macro)    : {best.metrics['recall_macro']:.4f}")
    print(f"    MCC               : {best.metrics['mcc']:.4f}")
    print(f"    ROC-AUC           : {best.metrics['roc_auc']:.4f}")
    print("=" * 65)
    print("  All outputs saved to:", cfg.output_dir)
    print("    Figures ->", cfg.figure_dir)
    print("    Tables  ->", cfg.table_dir)
    print("    Models  ->", cfg.model_dir)
    print("=" * 65)


# ============================================================================ #
# STEP 9: PERSISTENCE
# Save the best ML model (joblib) and DL models (torch) for later inference.
# ============================================================================ #

def save_ml_model(model, name: str, cfg: Config = CONFIG) -> Path:
    cfg.make_dirs()
    path = cfg.model_dir / f"best_ml_{name}.joblib"
    joblib.dump(model, path)
    LOG.info("Saved ML model -> %s", path)
    return path


def save_dl_model(model, name: str, meta: dict, cfg: Config = CONFIG) -> Path:
    cfg.make_dirs()
    path = cfg.model_dir / f"best_dl_{name}.pt"
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)
    LOG.info("Saved DL model -> %s", path)
    return path


# ============================================================================ #
# PIPELINE ORCHESTRATOR
# ============================================================================ #

class SoftVotingEnsemble:
    """Soft-voting ensemble over already-fitted members.

    Predicts by averaging the members' predicted class probabilities and
    taking the argmax. Because voting is a linear combination of the members,
    the mean of their SHAP values is a valid attribution for the ensemble
    (SHAP additivity). Exposes the sklearn predict/predict_proba interface so
    LIME, joblib persistence, and downstream inference treat it like any
    classifier.
    """

    def __init__(self, models: Dict[str, object]):
        self.models = dict(models)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="X does not have valid feature names",
                category=UserWarning,
            )
            stacked = np.stack([m.predict_proba(X)
                                for m in self.models.values()])
        return stacked.mean(axis=0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)


def soft_vote(
    probas: Dict[str, np.ndarray],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Soft-voting ensemble over ENSEMBLE_MEMBERS from cached probabilities.

    Averages the members' predicted probability matrices and argmaxes. Soft
    voting uses each member's full confidence (not just its top-1 vote), which
    beats hard voting when the members are well-calibrated tree ensembles.
    """
    members = [m for m in ENSEMBLE_MEMBERS if m in probas]
    if len(members) < 2:
        return None, None
    mean_proba = np.mean([probas[m] for m in members], axis=0)
    return mean_proba.argmax(axis=1), mean_proba


# ============================================================================ #
# STEP 4C: ENSEMBLE ABLATION
# The proposed ensemble (ENSEMBLE_MEMBERS = RF/ET/XGB/LGBM) is FIXED. This
# sweep forms the other committees from ABLATION_POOL (all five trees) —
# the full five including CatBoost, the boosting-only and top-3 subsets, etc. —
# and reports them beside the proposed ensemble so the member choice is
# justified. Every committee just averages the members' CACHED probabilities,
# so nothing is refitted.
# ============================================================================ #

MEMBER_ABBR = {"RandomForest": "RF", "ExtraTrees": "ET", "XGBoost": "XGB",
               "LightGBM": "LGBM", "CatBoost": "CB"}

# Comparison committees (subsets of ABLATION_POOL) shown beside the proposed
# four-member ensemble (RF+ET+XGB+LGBM), each with the question it answers.
ABLATION_FOCUS: Dict[frozenset, str] = {
    frozenset(("RandomForest", "XGBoost", "LightGBM")):
        "drop ExtraTrees: is the 2nd bagging learner needed?",
    frozenset(("RandomForest", "ExtraTrees", "XGBoost", "LightGBM", "CatBoost")):
        "add CatBoost: does a 3rd boosting learner help?",
    frozenset(("RandomForest", "XGBoost", "LightGBM", "CatBoost")):
        "swap ET for CB: is ExtraTrees' diversity worth more?",
    frozenset(("XGBoost", "LightGBM", "CatBoost")):
        "boosting only: does bagging diversity matter?",
}


def ensemble_ablation(exp: dict, data, cfg: Config = CONFIG,
                      min_size: int = 2) -> dict:
    """Compare the fixed proposed ensemble against alternative committees.

    The proposed ensemble (ENSEMBLE_MEMBERS) is not chosen here — it is fixed.
    This function averages the members' cached probabilities for each subset of
    ABLATION_POOL, records the focus committees as Vote_* rows in the unified
    comparison table, and writes the ablation tables/figure. Soft voting is a
    mean over already-computed probability matrices, so nothing is refitted.

    Side effects on `exp`:
      exp["ablation_results"]  EvalResults for the comparison committees
      exp["ablation_members"]  {Vote_* name -> member tuple}

    Writes:
      tables/ensemble_ablation.csv/.tex        proposed + focus committees
      tables/ensemble_ablation_full.csv/.tex   every subset swept
      tables/mcnemar_ensemble_ablation.*       proposed vs. each committee
      tables/ensemble_ablation_summary.json    machine-readable verdict
      figures/ensemble_ablation_bars.png       test macro-F1 per committee
    """
    cfg.make_dirs()
    probas_test = exp["probas"]
    probas_val = exp.get("probas_val", {})
    pool = [m for m in ABLATION_POOL if m in probas_test]
    proposed = tuple(m for m in ENSEMBLE_MEMBERS if m in probas_test)
    proposed_set = frozenset(proposed)
    if len(pool) <= min_size:
        LOG.warning("Ensemble ablation skipped: only %d pool members cached.",
                    len(pool))
        return exp

    has_val = bool(probas_val) and all(m in probas_val for m in pool)

    n_combos = sum(1 for r in range(min_size, len(pool) + 1)
                   for _ in combinations(pool, r))
    LOG.info("=== Ensemble ablation [%s]: %d committees over %s; proposed = %s "
             "(nothing refitted) ===", exp["strategy"], n_combos,
             " + ".join(MEMBER_ABBR.get(m, m) for m in pool),
             " + ".join(MEMBER_ABBR.get(m, m) for m in proposed))

    rows: List[dict] = []
    focus_preds: Dict[str, np.ndarray] = {}
    ablation_results: List[EvalResult] = []
    ablation_members: Dict[str, Tuple[str, ...]] = {}
    # The proposed ensemble's own predictions (already evaluated as
    # ENSEMBLE_NAME in run_classical_experiment) anchor the McNemar tests.
    if ENSEMBLE_NAME in exp["preds"]:
        focus_preds[ENSEMBLE_NAME] = exp["preds"][ENSEMBLE_NAME]

    for r in range(min_size, len(pool) + 1):
        for combo in combinations(pool, r):
            cs = frozenset(combo)
            is_proposed = cs == proposed_set
            tag = "+".join(MEMBER_ABBR.get(m, m) for m in combo)
            name = ENSEMBLE_NAME if is_proposed else f"Vote_{tag}"
            mean_test = np.mean([probas_test[m] for m in combo], axis=0)
            pred_test = mean_test.argmax(axis=1)
            res = evaluate(name, data.y_test, pred_test,
                           data.class_names, mean_test)

            val_f1 = float("nan")
            if has_val:
                mean_val = np.mean([probas_val[m] for m in combo], axis=0)
                val_f1 = float(f1_score(data.y_val, mean_val.argmax(axis=1),
                                        average="macro", zero_division=0))

            question = ABLATION_FOCUS.get(cs, "")
            note = "PROPOSED ensemble" if is_proposed else question
            rows.append({"committee": tag, "n_members": len(combo),
                         "val_f1_macro": val_f1, **res.metrics, "note": note})

            # Comparison committees (focus, not the proposed one) become Vote_*
            # rows in the unified table and feed the McNemar tests.
            if question and not is_proposed:
                ablation_results.append(res)
                ablation_members[name] = combo
                exp["preds"][name] = pred_test
                exp["probas"][name] = mean_test
                focus_preds[name] = pred_test

    df = (pd.DataFrame(rows)
            .sort_values(["f1_macro", "accuracy"], ascending=False)
            .reset_index(drop=True))
    df.insert(0, "rank", np.arange(1, len(df) + 1))

    prop_row = df[df["note"] == "PROPOSED ensemble"]
    prop_f1 = float(prop_row["f1_macro"].iloc[0]) if not prop_row.empty else float("nan")
    df["delta_test_f1_vs_proposed"] = (df["f1_macro"] - prop_f1).round(5)

    focus = df[df["note"] != ""].reset_index(drop=True)
    _save_ablation_table(df, "ensemble_ablation_full", cfg,
                         "Soft-voting ensemble ablation: every committee of at "
                         "least %d members from the five trained trees, ranked "
                         "by test macro-F1." % min_size)
    _save_ablation_table(focus, "ensemble_ablation", cfg,
                         "Soft-voting ensemble ablation: the proposed "
                         "four-member ensemble and the comparison committees.")

    cols = ["rank", "committee", "n_members", "val_f1_macro", "f1_macro",
            "delta_test_f1_vs_proposed", "accuracy", "mcc", "note"]
    LOG.info("Proposed vs. comparison committees:\n%s",
             focus[cols].round(4).to_string(index=False))

    if len(focus_preds) >= 2:
        # Put the proposed ensemble first so every pair includes it.
        ordered = {ENSEMBLE_NAME: focus_preds[ENSEMBLE_NAME]} if \
            ENSEMBLE_NAME in focus_preds else {}
        ordered.update({k: v for k, v in focus_preds.items()
                        if k != ENSEMBLE_NAME})
        pairwise_mcnemar(data.y_test, ordered, cfg, top_k=len(ordered),
                         filename="mcnemar_ensemble_ablation")

    _plot_ablation_bars(focus, cfg)

    exp["ablation_results"] = ablation_results
    exp["ablation_members"] = ablation_members

    save_json({
        "strategy": exp["strategy"],
        "proposed_ensemble": ENSEMBLE_NAME,
        "proposed_members": list(proposed),
        "proposed_test_f1": prop_f1,
        "pool": pool,
        "n_committees": int(len(df)),
        "committees": focus.drop(columns=["confusion"], errors="ignore")
                            .to_dict(orient="records"),
    }, cfg.table_dir / "ensemble_ablation_summary.json")

    _print_ablation_summary(focus, proposed, exp["strategy"])
    LOG.info("Proposed ensemble is FIXED: %s (%s). Explainability targets it.",
             ENSEMBLE_NAME, " + ".join(MEMBER_ABBR.get(m, m) for m in proposed))
    return exp


def _save_ablation_table(df: pd.DataFrame, name: str, cfg: Config,
                         caption: str) -> None:
    df.to_csv(cfg.table_dir / f"{name}.csv", index=False)
    with open(cfg.table_dir / f"{name}.tex", "w") as fh:
        fh.write(df.round(4).to_latex(index=False, escape=False,
                                      caption=caption, label=f"tab:{name}"))
    LOG.info("Saved ablation table -> %s (and .tex)",
             cfg.table_dir / f"{name}.csv")


def _plot_ablation_bars(focus: pd.DataFrame, cfg: Config) -> None:
    """Test macro-F1 per committee, largest committee first."""
    if focus.empty:
        return
    order = focus.sort_values(["n_members", "committee"], ascending=[False, True])
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#d1495b" if n == "PROPOSED ensemble" else "#2e8b8b"
              for n in order["note"]]
    ax.bar(order["committee"], order["f1_macro"], color=colors)
    for x, y in zip(order["committee"], order["f1_macro"]):
        ax.text(x, y, f"{y:.4f}", ha="center", va="bottom", fontsize=8)
    ax.set_title("Ensemble Ablation — Macro-F1 by Committee "
                 "(proposed in red, test set)")
    ax.set_xlabel("Committee"); ax.set_ylabel("Macro-F1")
    # The committees differ by ~0.002 macro-F1; a 0-1 axis would render them as
    # visually identical bars, so zoom to the range actually spanned.
    lo, hi = float(order["f1_macro"].min()), float(order["f1_macro"].max())
    pad = max((hi - lo) * 0.35, 0.002)
    ax.set_ylim(max(0.0, lo - pad), min(1.0, hi + pad))
    ax.tick_params(axis="x", rotation=20)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
    _save_fig(fig, "ensemble_ablation_bars.png", cfg)


def _print_ablation_summary(focus: pd.DataFrame, proposed: Tuple[str, ...],
                            strategy: str) -> None:
    print("\n" + "=" * 90)
    print(f"ENSEMBLE ABLATION — PROPOSED vs. COMPARISON COMMITTEES   "
          f"[strategy: {strategy}]")
    print("=" * 90)
    print("  Proposed ensemble (fixed): "
          + " + ".join(MEMBER_ABBR.get(m, m) for m in proposed))
    print()
    print(f"  {'Committee':<22}{'Test F1':>10}{'Accuracy':>11}"
          f"{'vs prop.':>10}  Note")
    print("  " + "-" * 84)
    for _, row in focus.iterrows():
        print(f"  {row['committee']:<22}{row['f1_macro']:>10.4f}"
              f"{row['accuracy']:>11.4f}{row['delta_test_f1_vs_proposed']:>+10.4f}"
              f"  {row['note']}")
    print("=" * 90 + "\n")


def run_classical_experiment(strategy: str, data, cfg, use_gpu: bool = False,
                             overrides: Optional[Dict[str, dict]] = None) -> dict:
    """Resample the training set with `strategy`, train + evaluate all ML models."""
    LOG.info("=== Imbalance experiment: %s ===", strategy)
    resampler = get_resampler(strategy)
    with timer(f"resample[{strategy}]"):
        Xr, yr = resampler(data.X_train, data.y_train, cfg)
    LOG.info("Per-class training counts [strategy=%s]:\n%s",
             strategy, class_counts(yr, data.class_names).to_string())

    models = train_models(Xr, yr, cfg, n_classes=data.n_classes, use_gpu=use_gpu,
                          overrides=overrides)
    results: List[EvalResult] = []
    preds:   Dict[str, np.ndarray] = {}
    probas:  Dict[str, np.ndarray] = {}
    probas_val: Dict[str, np.ndarray] = {}
    fitted:  Dict[str, object] = {}

    for name, model in models.items():
        y_pred = _flat_predict(model, data.X_test)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="X does not have valid feature names",
                category=UserWarning,
            )
            y_proba = model.predict_proba(data.X_test) if hasattr(model, "predict_proba") else None
            # Validation probabilities too, so the ablation can report each
            # committee's validation macro-F1 alongside its test metrics.
            y_proba_val = (model.predict_proba(data.X_val)
                           if hasattr(model, "predict_proba") else None)
        res = evaluate(name, data.y_test, y_pred, data.class_names, y_proba)
        results.append(res)
        preds[name] = y_pred
        if y_proba is not None:
            probas[name] = y_proba
        if y_proba_val is not None:
            probas_val[name] = y_proba_val
        fitted[name] = model

    # Proposed soft-voting ensemble over ENSEMBLE_MEMBERS (RF/ET/XGB/LGBM).
    ens_pred, ens_proba = soft_vote(probas)
    if ens_pred is not None:
        ens_members = [m for m in ENSEMBLE_MEMBERS if m in probas]
        LOG.info("Soft-voting ensemble (%s)", " + ".join(ens_members))
        res = evaluate(ENSEMBLE_NAME, data.y_test, ens_pred,
                       data.class_names, ens_proba)
        results.append(res)
        preds[ENSEMBLE_NAME] = ens_pred
        if ens_proba is not None:
            probas[ENSEMBLE_NAME] = ens_proba

    df = results_table(results, cfg, filename=f"ml_results_{strategy}")
    # Tables are saved in the fixed MODEL_ORDER, so the winner must be looked
    # up by score explicitly rather than taken from the first row.
    best_row = df.loc[df["f1_macro"].idxmax()]
    best_name = best_row["model"]
    best_f1 = float(best_row["f1_macro"])
    LOG.info("Strategy %s best model: %s (F1=%.4f)", strategy, best_name, best_f1)

    return {
        "strategy": strategy, "results": results, "table": df,
        "preds": preds, "probas": probas, "probas_val": probas_val,
        "fitted": fitted,
        "best_name": best_name, "best_f1": best_f1,
        "resampled": (Xr, yr),
    }


def main(cfg=CONFIG) -> None:
    # ---- Step 0: setup — seed, output dirs, GPU detection ------------------
    set_seed(cfg.seed)
    cfg.make_dirs()
    gpu_available = False
    try:
        device = get_device()
        gpu_available = device.type == "cuda"
    except Exception:
        LOG.warning("Torch device unavailable; DL stages will fail if reached.")
    use_gpu_trees = bool(cfg.use_gpu_for_trees) and gpu_available
    LOG.info("GPU available: %s | XGBoost on GPU: %s", gpu_available, use_gpu_trees)

    # ---- Step 1: load CSVs and run the full preprocessing pipeline ---------
    df = load_data(cfg)
    data = preprocess(df, cfg)
    save_preprocessors(data.scaler, data.label_encoder, data.feature_names, cfg)

    # ---- Step 2: exploratory data analysis — four publication figures ------
    run_eda(data, cfg)

    # ---- Step 3: feature selection — RF / RFE / MI majority vote -----------
    data, selected, _ = select_features(data, cfg)

    # ---- Step 3b: cap majority classes to bound SMOTE memory ---------------
    # Keep the full (uncapped) training set: the capping exists to bound the
    # classical-model/SMOTE cost, but the deep models train in mini-batches and
    # benefit from every real row.
    X_train_full, y_train_full = data.X_train, data.y_train
    if cfg.cap_per_class_train:
        Xc, yc = cap_per_class(data.X_train, data.y_train,
                               cfg.cap_per_class_train, cfg.seed,
                               class_names=data.class_names)
        data = replace(data, X_train=Xc, y_train=yc)

    # ---- Step 4a: hyperparameter search for the classical models -----------
    # Grid search on a training subsample, scored by VALIDATION macro-F1;
    # the tuned settings are then used in every imbalance experiment.
    ml_overrides: Dict[str, dict] = {}
    if cfg.tune_ml:
        try:
            ml_overrides = tune_ml_hyperparams(
                data.X_train, data.y_train, data.X_val, data.y_val,
                cfg, use_gpu=use_gpu_trees,
            )
        except Exception as exc:
            LOG.error("ML hyperparameter search failed (%s); using defaults.", exc)

    # ---- Step 4b: imbalance experiments — train all classical models -------
    experiments = {}
    for strategy in RESAMPLERS:
        try:
            experiments[strategy] = run_classical_experiment(
                strategy, data, cfg, use_gpu=use_gpu_trees,
                overrides=ml_overrides,
            )
        except Exception as exc:
            LOG.error("Experiment %s failed: %s", strategy, exc)

    if not experiments:
        raise RuntimeError("All imbalance experiments failed; check dependencies.")

    # Pick the winning imbalance strategy by best macro-F1.
    comp = pd.DataFrame([
        {"strategy": s, "best_model": e["best_name"], "best_f1": e["best_f1"]}
        for s, e in experiments.items()
    ]).sort_values("best_f1", ascending=False).reset_index(drop=True)
    comp.to_csv(cfg.table_dir / "imbalance_comparison.csv", index=False)
    LOG.info("Imbalance comparison:\n%s", comp.to_string(index=False))

    best_strategy = comp.iloc[0]["strategy"]
    best_exp = experiments[best_strategy]
    Xr, yr = best_exp["resampled"]

    # ---- Step 4c: ensemble ablation — compare the proposed four-member vote
    # against the full five and other committees (no retraining). Adds Vote_*
    # comparison rows to the unified table; the proposed ensemble is fixed.
    try:
        ensemble_ablation(best_exp, data, cfg)
    except Exception:
        LOG.exception("Ensemble ablation FAILED — continuing without it.")

    # ---- Step 5: train CNN1D and BiLSTM on the winning imbalance strategy ----
    # 'original' -> the FULL natural training set (class-weighted loss handles
    # imbalance, as in the 1D-CNN+SE base paper); 'smote' -> the resampled set.
    # Disabled via RUN_DL_MODELS for fast ML-only iteration; everything
    # downstream keys off `trained_dl`, which simply stays empty.
    if RUN_DL_MODELS:
        if best_strategy == "original":
            X_dl, y_dl = X_train_full, y_train_full
        else:
            X_dl, y_dl = Xr, yr
        X_dl, y_dl = stratified_subsample(X_dl, y_dl, cfg.dl_max_train_rows, cfg.seed)
        LOG.info("DL training set (%s): %d rows", best_strategy, len(X_dl))
        LOG.info("Per-class DL training counts:\n%s",
                 class_counts(y_dl, data.class_names).to_string())
    else:
        LOG.info("Deep models disabled (RUN_DL_MODELS=False): skipping "
                 "CNN1D/BiLSTM.")

    dl_results: List[EvalResult] = []
    trained_dl = {}
    for name in (DL_MODEL_NAMES if RUN_DL_MODELS else ()):
        try:
            # Step 5a: short-budget grid search (validation macro-F1) ...
            params: dict = {}
            run_cfg = cfg
            if cfg.tune_dl:
                params = tune_dl_hyperparams(
                    name, X_dl, y_dl, data.X_val, data.y_val,
                    data.n_features, data.n_classes, cfg,
                )
                run_cfg = replace(cfg,
                                  dl_learning_rate=params["lr"],
                                  dl_class_weight_power=params["wpow"])
            # Step 5b: ... then retrain the winning config with the full budget.
            model = build_dl_model(name, data.n_features, data.n_classes, params)
            tr = train_torch_model(model, X_dl, y_dl, data.n_classes, run_cfg,
                                   name=name, X_val=data.X_val, y_val=data.y_val)
            proba = predict_proba_torch(tr.model, data.X_test, cfg)
            y_pred = proba.argmax(axis=1)
            res = evaluate(name, data.y_test, y_pred, data.class_names, proba)
            dl_results.append(res)
            trained_dl[name] = tr.model
            best_exp["preds"][name] = y_pred
            best_exp["probas"][name] = proba
        except Exception as exc:
            LOG.error("DL model %s failed: %s", name, exc)

    # ---- Step 6: unified evaluation — tables, bar chart, confusion matrices -
    # Fixed serial order (MODEL_ORDER) for every table, report, and figure.
    all_results = sorted(best_exp["results"] + dl_results
                         + best_exp.get("ablation_results", []),
                         key=lambda r: model_order_rank(r.name))
    final_df = results_table(all_results, cfg, filename="final_model_comparison")
    plot_metric_bars(final_df, cfg, metric="f1_macro", filename="final_f1_bars")
    for res in all_results:
        plot_confusion_matrix(res, data.class_names, cfg)

    # ---- Step 6b: detailed results summary (like reference notebook) --------
    print_classification_reports(all_results, data.class_names)
    display_comparison_table(all_results, cfg)
    plot_model_comparison_bars(all_results, cfg)
    all_probas = {r.name: best_exp["probas"].get(r.name) for r in all_results}
    plot_roc_curves(data.y_test, all_probas, data.class_names, cfg)
    print_final_summary(all_results, best_strategy, selected, cfg)

    # ---- Step 7: explainability — SHAP (best tree + CNN/BiLSTM), LIME (tree) -
    # final_df keeps the fixed display order, so rank by F1 explicitly here.
    by_f1 = final_df.sort_values("f1_macro", ascending=False)
    if not RUN_XAI:
        LOG.info("Explainability disabled (RUN_XAI=False): skipping tree SHAP, "
                 "ensemble SHAP, the member-agreement report and all LIME.")
    best_tree = (next((n for n in by_f1["model"] if n in TREE_MODELS), None)
                 if RUN_XAI else None)
    if best_tree:
        tree_model = best_exp["fitted"][best_tree]
        try:
            explain_with_shap(tree_model, data.X_test, data.feature_names,
                              data.class_names, cfg, model_name=best_tree)
        except Exception as exc:
            LOG.error("SHAP (tree) failed: %s", exc)
        try:
            explain_with_lime(tree_model, Xr, data.X_test, data.feature_names,
                              data.class_names, cfg, model_name=best_tree)
        except Exception as exc:
            LOG.error("LIME failed: %s", exc)

    # ---- Step 7b: ensemble XAI — averaged SHAP, member agreement, targeted
    # LIME. Averaging the members' TreeExplainer values is a valid attribution
    # for the soft vote (SHAP additivity + linear combination); the agreement
    # report shows whether the five tree families rank features alike.
    ens_models = {m: best_exp["fitted"][m] for m in ENSEMBLE_MEMBERS
                  if m in best_exp["fitted"]}
    if RUN_XAI and len(ens_models) >= 2:
        try:
            member_imp = explain_ensemble_shap(
                ens_models, data.X_test, data.feature_names,
                data.class_names, cfg)
            shap_agreement_report(member_imp, data.feature_names, cfg)
        except Exception as exc:
            LOG.error("Ensemble SHAP failed: %s", exc)
        ens_pred_test = best_exp["preds"].get(ENSEMBLE_NAME)
        if ens_pred_test is not None:
            try:
                lime_idx = pick_lime_indices(
                    data.y_test, ens_pred_test, data.n_classes, seed=cfg.seed)
                explain_with_lime(
                    SoftVotingEnsemble(ens_models), Xr, data.X_test,
                    data.feature_names, data.class_names, cfg,
                    model_name=ENSEMBLE_NAME, indices=lime_idx,
                    y_true=data.y_test, y_pred=ens_pred_test)
            except Exception as exc:
                LOG.error("Ensemble LIME failed: %s", exc)

    # SHAP for the deep models (1D CNN and BiLSTM) via GradientExplainer.
    for dl_name, dl_model in trained_dl.items():
        try:
            explain_dl_with_shap(dl_model, data.X_train, data.X_test,
                                 data.feature_names, data.class_names,
                                 cfg, model_name=dl_name)
        except Exception as exc:
            LOG.error("SHAP (%s) failed: %s", dl_name, exc)

    # ---- Step 8: McNemar pairwise significance tests on the top 4 models ---
    top_models = list(by_f1["model"].head(4))
    preds_for_test = {m: best_exp["preds"][m] for m in top_models
                      if m in best_exp["preds"]}
    if len(preds_for_test) >= 2:
        pairwise_mcnemar(data.y_test, preds_for_test, cfg, top_k=4)

    # ---- Step 9: persist the models ----------------------------------------
    # Always persist the PROPOSED ensemble (the fixed four-member soft vote),
    # since it is the model the paper reports and the one Step 7b explained.
    proposed_members = {m: best_exp["fitted"][m] for m in ENSEMBLE_MEMBERS
                        if m in best_exp["fitted"]}
    if proposed_members:
        save_ml_model(SoftVotingEnsemble(proposed_members), ENSEMBLE_NAME, cfg)

    # Also persist whatever tops the table, if different (an individual model or
    # a comparison committee), for completeness.
    ablation_members = best_exp.get("ablation_members", {})
    best_overall = by_f1.iloc[0]["model"]
    if best_overall == ENSEMBLE_NAME:
        pass  # already saved above
    elif best_overall in best_exp["fitted"]:
        save_ml_model(best_exp["fitted"][best_overall], best_overall, cfg)
    elif best_overall in ablation_members:
        members = {m: best_exp["fitted"][m] for m in ablation_members[best_overall]
                   if m in best_exp["fitted"]}
        if members:
            save_ml_model(SoftVotingEnsemble(members), best_overall, cfg)
    # Only save the strategy-best separately when it differs from best_overall.
    if (best_exp["best_name"] != best_overall
            and best_exp["best_name"] in best_exp["fitted"]):
        save_ml_model(best_exp["fitted"][best_exp["best_name"]],
                      best_exp["best_name"], cfg)
    for name, model in trained_dl.items():
        save_dl_model(
            model, name,
            meta={"n_features": data.n_features, "n_classes": data.n_classes,
                  "class_names": data.class_names, "features": data.feature_names},
            cfg=cfg,
        )

    save_json(
        {
            "best_strategy": best_strategy,
            "best_overall_model": best_overall,
            "selected_features": selected,
            "final_metrics": final_df.to_dict(orient="records"),
        },
        cfg.table_dir / "run_summary.json",
    )
    LOG.info("Pipeline complete. Best: %s on %s strategy.", best_overall, best_strategy)


if __name__ == "__main__":
    main()