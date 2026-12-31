"""Baseline Random Forest binaire, évaluée sur le split V3."""

from __future__ import annotations

import gc
import json
import os
import tempfile
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.ensemble import RandomForestClassifier

from src.models import xgb as xgb_model
from src.models import xgb_v3
from src.utils.config import load_config


def load_rf_config(config_path: str | Path | None = None) -> dict[str, Any]:
    path = (
        Path(config_path)
        if config_path is not None
        else Path(__file__).resolve().parents[2] / "configs" / "rf.yaml"
    ).resolve()
    config = load_config(path)
    config["_project_root"] = path.parent.parent
    if config.get("data_variant") != "v3":
        raise ValueError("La configuration RF doit utiliser data_variant: v3.")
    return config


def _project_config(config: dict[str, Any]) -> dict[str, Any]:
    project = deepcopy(config)
    if project.get("data_variant") != "v3":
        raise ValueError("La configuration RF doit utiliser data_variant: v3.")
    return xgb_v3._v3_config(project)


def _estimator(config: dict[str, Any], seed: int) -> RandomForestClassifier:
    settings = config["model"]
    n_estimators = int(settings["n_estimators"])
    max_samples = float(settings["max_samples"])
    min_samples_leaf = int(settings["min_samples_leaf"])
    if n_estimators < 1:
        raise ValueError("model.n_estimators doit être positif.")
    if not 0 < max_samples <= 1:
        raise ValueError("model.max_samples doit appartenir à ]0, 1].")
    if min_samples_leaf < 1:
        raise ValueError("model.min_samples_leaf doit être positif.")
    if (
        settings["max_features"] != "sqrt"
        or settings["class_weight"] != "balanced_subsample"
        or settings["bootstrap"] is not True
        or int(settings["n_jobs"]) != -1
    ):
        raise ValueError(
            "La baseline impose sqrt, balanced_subsample, bootstrap et n_jobs=-1."
        )
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_features="sqrt",
        max_samples=max_samples,
        min_samples_leaf=min_samples_leaf,
        class_weight="balanced_subsample",
        bootstrap=True,
        n_jobs=-1,
        random_state=int(seed),
    )


def _fold_indexes(
    fold_ids: np.ndarray,
    purged: np.ndarray,
    fold: int,
) -> tuple[np.ndarray, np.ndarray]:
    if purged.ndim != 2 or purged.shape[0] != len(fold_ids):
        raise ValueError("Le masque de purge ne correspond pas aux plis.")
    if fold < 0 or fold >= purged.shape[1]:
        raise ValueError(f"Numéro de pli invalide : {fold}.")
    validation = np.flatnonzero(fold_ids == fold)
    training = np.flatnonzero((fold_ids != fold) & ~purged[:, fold])
    if not len(training) or not len(validation):
        raise ValueError(f"Le pli {fold} ne contient pas de train et validation.")
    if np.any(fold_ids[training] == fold) or np.any(purged[training, fold]):
        raise ValueError(f"Le pli {fold} contient une ligne interdite dans le train.")
    return training, validation


def _positive_probability(model: RandomForestClassifier, values: np.ndarray) -> np.ndarray:
    classes = np.asarray(model.classes_)
    positions = np.flatnonzero(classes == 1)
    if len(positions) != 1 or len(classes) != 2:
        raise ValueError("Le modèle doit produire les deux classes binaires.")
    return np.asarray(model.predict_proba(values)[:, int(positions[0])], dtype=np.float32)


def _model_memory_bytes(model: RandomForestClassifier) -> int:
    fields = (
        "children_left",
        "children_right",
        "feature",
        "threshold",
        "impurity",
        "n_node_samples",
        "weighted_n_node_samples",
        "value",
    )
    return sum(
        int(getattr(estimator.tree_, field).nbytes)
        for estimator in model.estimators_
        for field in fields
    )


def _seed_model_path(config: dict[str, Any], seed: int) -> Path:
    return xgb_model._configured_path(config, "model_dir") / (
        f"rf_bin_b0_seed{seed}_rf.joblib"
    )


def _seed_prediction_path(config: dict[str, Any], seed: int) -> Path:
    return xgb_model._configured_path(config, "prediction_dir") / (
        f"rf_bin_b0_seed{seed}_rf.parquet"
    )


def _oof_model_path(config: dict[str, Any], fold: int) -> Path:
    return xgb_model._configured_path(config, "model_dir") / (
        f"rf_bin_b0_oof_fold{fold}_rf.joblib"
    )


def _oof_prediction_path(config: dict[str, Any], fold: int) -> Path:
    return xgb_model._configured_path(config, "report_dir") / (
        f"oof_rf_fold{fold}_rf.parquet"
    )


def _threshold_path(config: dict[str, Any]) -> Path:
    return xgb_model._configured_path(config, "rf_threshold_file")


def _search_path(config: dict[str, Any]) -> Path:
    return xgb_model._configured_path(config, "search_csv")


def _search_model_path(
    config: dict[str, Any],
    max_samples: float,
    min_samples_leaf: int,
    fold: int,
) -> Path:
    return xgb_model._configured_path(config, "model_dir") / (
        f"rf_search_ms{int(max_samples * 100):02d}_leaf{min_samples_leaf}"
        f"_fold{fold}_rf.joblib"
    )


def _comparison_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    labels = np.asarray(labels, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    if len(labels) != len(scores) or not np.isfinite(scores).all():
        raise ValueError("Labels ou scores invalides pour la comparaison RF.")
    if not np.any(labels == 0) or not np.any(labels == 1):
        return {"pr_auc": float("nan"), "tpr_at_fpr_1pct": float("nan")}
    curve_fpr, curve_tpr, _ = roc_curve(labels, scores)
    allowed = np.flatnonzero(curve_fpr <= 0.01)
    tpr_at_fpr = float(curve_tpr[allowed[-1]])
    return {
        "pr_auc": float(average_precision_score(labels, scores)),
        "tpr_at_fpr_1pct": tpr_at_fpr,
    }


def _peak_working_set_bytes() -> int:
    try:
        import psutil

        process = psutil.Process(os.getpid())
        memory = process.memory_info()
        if hasattr(memory, "peak_wset"):
            return int(memory.peak_wset)
        if os.name != "nt":
            return int(memory.rss)
    except ImportError:
        pass
    if os.name != "nt":
        raise RuntimeError("La mesure du pic mémoire requiert psutil hors Windows.")
    import ctypes
    from ctypes import wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    handle = kernel32.GetCurrentProcess()
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(ProcessMemoryCounters),
        wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    success = psapi.GetProcessMemoryInfo(
        handle,
        ctypes.byref(counters),
        counters.cb,
    )
    if not success:
        raise ctypes.WinError(ctypes.get_last_error())
    return int(counters.PeakWorkingSetSize)


def _search_configurations(config: dict[str, Any]) -> list[dict[str, Any]]:
    configurations = config["search"]["configurations"]
    expected = [
        {"max_samples": 0.3, "min_samples_leaf": 5},
        {"max_samples": 0.5, "min_samples_leaf": 5},
        {"max_samples": 0.3, "min_samples_leaf": 1},
        {"max_samples": 0.5, "min_samples_leaf": 1},
    ]
    normalized = [
        {
            "max_samples": float(item["max_samples"]),
            "min_samples_leaf": int(item["min_samples_leaf"]),
        }
        for item in configurations
    ]
    if normalized != expected:
        raise ValueError("La grille RF doit contenir exactement les 4 configs approuvées.")
    return normalized


def _selection_from_search(
    config: dict[str, Any],
    results: pd.DataFrame,
) -> dict[str, Any]:
    expected_rows = len(_search_configurations(config)) * len(config["search"]["folds"])
    if len(results) != expected_rows:
        raise ValueError(f"La recherche RF doit contenir {expected_rows} résultats.")
    grouped = (
        results.groupby(["max_samples", "min_samples_leaf"], sort=False)
        .agg(mean_pr_auc=("pr_auc", "mean"))
        .reset_index()
    )
    if len(grouped) != 4 or grouped["mean_pr_auc"].isna().any():
        raise ValueError("La recherche RF ne couvre pas les quatre configs.")
    baseline = grouped.loc[
        grouped["max_samples"].eq(0.3)
        & grouped["min_samples_leaf"].eq(5),
        "mean_pr_auc",
    ]
    if len(baseline) != 1:
        raise ValueError("Config RF de référence (0,3 ; 5) absente.")
    best = grouped.sort_values("mean_pr_auc", ascending=False).iloc[0]
    margin = float(config["search"]["tie_margin"])
    if float(best["mean_pr_auc"] - baseline.iloc[0]) < margin:
        selected = {"max_samples": 0.3, "min_samples_leaf": 5}
        reason = "config de référence conservée : gain du meilleur inférieur à 0,004"
    else:
        selected = {
            "max_samples": float(best["max_samples"]),
            "min_samples_leaf": int(best["min_samples_leaf"]),
        }
        reason = "meilleure PR-AUC moyenne des plis 0–2"
    return {
        **selected,
        "mean_pr_auc": float(
            grouped.loc[
                grouped["max_samples"].eq(selected["max_samples"])
                & grouped["min_samples_leaf"].eq(selected["min_samples_leaf"]),
                "mean_pr_auc",
            ].iloc[0]
        ),
        "best_observed_mean_pr_auc": float(best["mean_pr_auc"]),
        "baseline_mean_pr_auc": float(baseline.iloc[0]),
        "tie_margin": margin,
        "selection_reason": reason,
    }


def _run_search(
    config: dict[str, Any],
    project: dict[str, Any],
    train: xgb_model.LoadedSplit,
) -> tuple[dict[str, Any], pd.DataFrame]:
    folds, purged = xgb_model._fold_data(train, project)
    model_dir = xgb_model._configured_path(project, "model_dir")
    model_dir.mkdir(parents=True, exist_ok=True)
    path = _search_path(project)
    path.parent.mkdir(parents=True, exist_ok=True)
    results = (
        pd.read_csv(path)
        if path.exists()
        else pd.DataFrame(
            columns=[
                "max_samples",
                "min_samples_leaf",
                "fold",
                "train_rows",
                "validation_rows",
                "pr_auc",
                "tpr_at_fpr_1pct",
                "fit_seconds",
                "model_memory_bytes",
                "model_compressed_bytes",
                "seed",
            ]
        )
    )
    keys = ["max_samples", "min_samples_leaf", "fold"]
    if not results.empty and results.duplicated(keys).any():
        raise ValueError(f"CSV de recherche RF contient des essais dupliqués : {path}.")
    approved_configs = _search_configurations(config)
    approved_folds = [int(fold) for fold in config["search"]["folds"]]
    unexpected = results.loc[
        ~results.apply(
            lambda row: any(
                row["max_samples"] == item["max_samples"]
                and row["min_samples_leaf"] == item["min_samples_leaf"]
                for item in approved_configs
            )
            and int(row["fold"]) in approved_folds,
            axis=1,
        )
    ]
    if not unexpected.empty:
        raise ValueError("Le CSV RF contient des configurations non approuvées.")

    completed = {
        (float(row.max_samples), int(row.min_samples_leaf), int(row.fold))
        for row in results.itertuples(index=False)
    }
    initial_memory = _peak_working_set_bytes()
    for settings in approved_configs:
        for fold in approved_folds:
            key = (
                settings["max_samples"],
                settings["min_samples_leaf"],
                fold,
            )
            if key in completed:
                print(f"Recherche RF {key} déjà terminée; reprise sans refit.")
                continue
            training_indexes, validation_indexes = _fold_indexes(folds, purged, fold)
            fit_config = deepcopy(config)
            fit_config["model"].update(settings)
            model, fit_seconds = _fit(
                fit_config,
                train.X[training_indexes],
                train.y_bin[training_indexes],
                42 + fold,
            )
            scores = _positive_probability(model, train.X[validation_indexes])
            metric_values = _comparison_metrics(
                train.y_bin[validation_indexes],
                scores,
            )
            model_memory_bytes = _model_memory_bytes(model)
            with tempfile.TemporaryDirectory(
                prefix="rf-search-", dir=model_dir
            ) as temporary:
                model_path = Path(temporary) / "candidate.joblib"
                joblib.dump(
                    model,
                    model_path,
                    compress=int(config["model"]["compression"]),
                )
                compressed_bytes = model_path.stat().st_size
            row = {
                **settings,
                "fold": fold,
                "train_rows": len(training_indexes),
                "validation_rows": len(validation_indexes),
                "pr_auc": metric_values["pr_auc"],
                "tpr_at_fpr_1pct": metric_values["tpr_at_fpr_1pct"],
                "fit_seconds": fit_seconds,
                "model_memory_bytes": model_memory_bytes,
                "model_compressed_bytes": compressed_bytes,
                "seed": 42 + fold,
            }
            results = pd.concat([results, pd.DataFrame([row])], ignore_index=True)
            results = results.sort_values(keys).reset_index(drop=True)
            results.to_csv(path, index=False, encoding="utf-8")
            completed.add(key)
            print(
                f"RF recherche {key}: PR-AUC={row['pr_auc']:.6f}, "
                f"fit={fit_seconds:.1f}s, modèle={compressed_bytes:,} octets."
            )
            del model, scores
            gc.collect()
    peak_bytes = max(initial_memory, _peak_working_set_bytes())
    selection = _selection_from_search(config, results)
    selection["peak_working_set_bytes_after_search"] = peak_bytes
    return selection, results


def _fit(
    config: dict[str, Any],
    values: np.ndarray,
    labels: np.ndarray,
    seed: int,
) -> tuple[RandomForestClassifier, float]:
    if len(values) != len(labels) or not len(labels):
        raise ValueError("Les données du fit RF sont vides ou désalignées.")
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Chaque fit RF doit contenir BENIGN et attaque.")
    model = _estimator(config, seed)
    started = time.perf_counter()
    model.fit(values, labels)
    return model, time.perf_counter() - started


def benchmark_fold_zero(
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Mesure un seul fit purgé; le modèle temporaire est supprimé à la sortie."""
    base = load_rf_config() if config is None else config
    project = _project_config(base)
    train = xgb_model.load_split("train", project)
    fold_ids, purged = xgb_model._fold_data(train, project)
    fold = int(base["benchmark"]["fold"])
    seed = int(base["benchmark"]["seed"])
    train_indexes, validation_indexes = _fold_indexes(fold_ids, purged, fold)
    model, fit_seconds = _fit(
        base,
        train.X[train_indexes],
        train.y_bin[train_indexes],
        seed,
    )
    memory_bytes = _model_memory_bytes(model)
    with tempfile.TemporaryDirectory(prefix="rf-benchmark-") as directory:
        model_path = Path(directory) / "rf_benchmark.joblib"
        joblib.dump(model, model_path, compress=int(base["model"]["compression"]))
        compressed_bytes = model_path.stat().st_size

    fold_train_sizes = [
        len(_fold_indexes(fold_ids, purged, index)[0])
        for index in range(purged.shape[1])
    ]
    train_rows = len(train.flow_ids)
    fit_scale = fit_seconds / len(train_indexes)
    estimated_oof_seconds = sum(size * fit_scale for size in fold_train_sizes)
    estimated_final_seconds = (
        len(base["seeds"]) * train_rows * fit_scale
    )
    result = {
        "fold": fold,
        "seed": seed,
        "fit_rows": len(train_indexes),
        "validation_rows": len(validation_indexes),
        "fold_train_rows": fold_train_sizes,
        "full_train_rows": train_rows,
        "fit_seconds": fit_seconds,
        "model_memory_bytes": memory_bytes,
        "model_compressed_bytes": compressed_bytes,
        "estimated_oof_fits_seconds": estimated_oof_seconds,
        "estimated_final_fits_seconds": estimated_final_seconds,
        "estimated_total_fit_seconds": (
            estimated_oof_seconds + estimated_final_seconds
        ),
        "time_estimate_method": "extrapolation linéaire selon le nombre de lignes",
    }
    del model, train
    gc.collect()
    return result


def _validate_oof_prediction(
    path: Path,
    expected_ids: np.ndarray,
    fold: int,
) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    if (
        frame["flow_id"].duplicated().any()
        or len(frame) != len(expected_ids)
        or set(frame["flow_id"]) != set(expected_ids)
        or not frame["fold"].eq(fold).all()
    ):
        raise ValueError(f"Prédictions hors-pli invalides : {path}.")
    return frame


def _build_oof(
    config: dict[str, Any],
    project: dict[str, Any],
    train: xgb_model.LoadedSplit,
) -> pd.DataFrame:
    fold_ids, purged = xgb_model._fold_data(train, project)
    model_dir = xgb_model._configured_path(project, "model_dir")
    report_dir = xgb_model._configured_path(project, "report_dir")
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    oof_frames = []
    for fold in range(int(config["cv_folds"])):
        training_indexes, validation_indexes = _fold_indexes(
            fold_ids, purged, fold
        )
        model_path = _oof_model_path(project, fold)
        prediction_path = _oof_prediction_path(project, fold)
        if prediction_path.exists():
            if not model_path.exists():
                raise FileNotFoundError(
                    f"Prédictions présentes sans modèle hors-pli : {prediction_path}."
                )
            frame = _validate_oof_prediction(
                prediction_path,
                train.flow_ids[validation_indexes],
                fold,
            )
            oof_frames.append(frame)
            print(f"RF pli {fold} déjà écrit; reprise sans refit.")
            continue

        if model_path.exists():
            model = joblib.load(model_path)
            fit_seconds = None
        else:
            model, fit_seconds = _fit(
                config,
                train.X[training_indexes],
                train.y_bin[training_indexes],
                42 + fold,
            )
            joblib.dump(
                model,
                model_path,
                compress=int(config["model"]["compression"]),
            )
        scores = _positive_probability(model, train.X[validation_indexes])
        frame = pd.DataFrame(
            {
                "flow_id": train.flow_ids[validation_indexes],
                "fold": np.full(len(validation_indexes), fold, dtype=np.int8),
                "y_true": train.y_bin[validation_indexes],
                "score": scores,
                "fit_seconds": np.full(
                    len(validation_indexes),
                    np.nan if fit_seconds is None else fit_seconds,
                    dtype=np.float32,
                ),
            }
        )
        if prediction_path.exists():
            raise FileExistsError(f"Refus d’écraser les prédictions : {prediction_path}.")
        frame.to_parquet(prediction_path, index=False)
        oof_frames.append(frame)
        del model, frame
        gc.collect()
    oof = pd.concat(oof_frames, ignore_index=True)
    expected = train.flow_ids
    if oof["flow_id"].duplicated().any() or set(oof["flow_id"]) != set(expected):
        raise ValueError("Les prédictions hors-pli ne couvrent pas le train exactement.")
    return oof


def _get_or_build_threshold(
    config: dict[str, Any],
    oof: pd.DataFrame,
) -> dict[str, Any]:
    path = _threshold_path(config)
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if (
            existing.get("model") != config["model"]
            or existing.get("target_fpr") != float(config["target_fpr"])
            or existing.get("oof_rows") != len(oof)
        ):
            raise ValueError(f"Le seuil RF existant ne correspond pas à la config : {path}.")
        return existing
    values = xgb_model._threshold_values(
        oof["y_true"].to_numpy(dtype=np.int8),
        oof["score"].to_numpy(dtype=np.float64),
        target_fpr=float(config["target_fpr"]),
    )
    result = {
        "variant": "b0",
        "data_variant": "v3",
        "model": config["model"],
        "target_fpr": float(config["target_fpr"]),
        "oof_rows": len(oof),
        **values,
        "scores_equal_to_threshold": int(
            np.count_nonzero(
                oof["score"].to_numpy(dtype=np.float64)
                == values["threshold_fpr_1pct"]
            )
        ),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refus d’écraser le seuil RF : {path}.")
    path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return result


def _validate_seed_prediction(
    path: Path,
    flow_ids: np.ndarray,
    seed: int,
) -> None:
    frame = pd.read_parquet(path, columns=["flow_id", "seed"])
    if (
        frame["flow_id"].duplicated().any()
        or len(frame) != len(flow_ids)
        or set(frame["flow_id"]) != set(flow_ids)
        or not frame["seed"].eq(seed).all()
    ):
        raise ValueError(f"Prédictions RF existantes invalides : {path}.")


_EVALUATIONS = (
    "labels d'origine",
    "v2 — Attempted comptés",
    "v2 — Attempted exclus",
)


def _evaluation_arrays(
    context: pd.DataFrame,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    attempted = context["attempted"].to_numpy(dtype=bool)
    return {
        _EVALUATIONS[0]: (
            context["label_bin"].to_numpy(dtype=np.int8),
            np.ones(len(context), dtype=bool),
        ),
        _EVALUATIONS[1]: (
            context["audit_counted"].to_numpy(dtype=np.int8),
            np.ones(len(context), dtype=bool),
        ),
        _EVALUATIONS[2]: (
            context["label_v2_bin"].to_numpy(dtype=np.int8),
            ~attempted,
        ),
    }


def _curve_tpr(labels: np.ndarray, scores: np.ndarray, max_fpr: float) -> float:
    if not np.any(labels == 0) or not np.any(labels == 1):
        return float("nan")
    fpr, tpr, _ = roc_curve(labels, scores)
    eligible = np.flatnonzero(fpr <= max_fpr)
    return float(tpr[eligible[-1]])


def _metric_row(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    if not len(labels) or len(labels) != len(scores):
        raise ValueError("Labels/scores vides ou désalignés en évaluation RF.")
    predicted = scores >= threshold
    negatives = int(np.count_nonzero(labels == 0))
    positives = int(np.count_nonzero(labels == 1))
    false_positives = int(np.count_nonzero(predicted & (labels == 0)))
    false_negatives = int(np.count_nonzero(~predicted & (labels == 1)))
    true_positives = positives - false_negatives
    return {
        "effectif": len(labels),
        "prevalence": positives / len(labels),
        "pr_auc": (
            float(average_precision_score(labels, scores))
            if negatives and positives
            else float("nan")
        ),
        "roc_auc": (
            float(roc_auc_score(labels, scores))
            if negatives and positives
            else float("nan")
        ),
        "tpr_at_fpr_0_1pct": _curve_tpr(labels, scores, 0.001),
        "tpr_at_fpr_1pct": _curve_tpr(labels, scores, 0.01),
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "tpr_at_threshold": true_positives / positives if positives else float("nan"),
        "fpr_at_threshold": (
            false_positives / negatives if negatives else float("nan")
        ),
        "benign_count": negatives,
        "attack_count": positives,
    }


def _aggregate(values: pd.DataFrame, column: str) -> tuple[float, float, float]:
    numeric = pd.to_numeric(values[column], errors="coerce").dropna()
    if numeric.empty:
        return float("nan"), float("nan"), float("nan")
    return (
        float(numeric.mean()),
        float(numeric.std(ddof=1)) if len(numeric) > 1 else 0.0,
        float(numeric.median()),
    )


def _format_stat(mean: float, std: float, median: float, digits: int = 4) -> str:
    if not np.isfinite(mean):
        return "n.d."
    return f"{mean:.{digits}f} ± {std:.{digits}f} / {median:.{digits}f}"


def _read_model_scores(path: Path, flow_ids: np.ndarray, seed: int) -> np.ndarray:
    frame = pd.read_parquet(path, columns=["flow_id", "score", "seed"])
    if (
        frame["flow_id"].duplicated().any()
        or len(frame) != len(flow_ids)
        or set(frame["flow_id"]) != set(flow_ids)
        or not frame["seed"].eq(seed).all()
    ):
        raise ValueError(f"Prédictions non alignées : {path}.")
    return frame.set_index("flow_id").loc[flow_ids, "score"].to_numpy(
        dtype=np.float32,
        copy=True,
    )


def _write_evaluation(
    config: dict[str, Any],
    search: pd.DataFrame,
    selection: dict[str, Any],
    threshold: dict[str, Any],
) -> tuple[Path, Path, Path, Path]:
    project = _project_config(config)
    report_dir = xgb_model._configured_path(project, "report_dir")
    report_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = xgb_model._configured_path(project, "rf_metrics_csv")
    recall_path = xgb_model._configured_path(project, "rf_recall_csv")
    comparison_path = xgb_model._configured_path(project, "comparison_csv")
    report_path = xgb_model._configured_path(project, "summary_report_rf")
    output_paths = (metrics_path, recall_path, comparison_path, report_path)
    if any(path.exists() for path in output_paths):
        raise FileExistsError(
            "Refus d’écraser des sorties d’évaluation RF existantes."
        )

    context = xgb_v3._evaluation_context(project, "v3")
    flow_ids = context["flow_id"].to_numpy()
    xgb_thresholds = json.loads(
        (
            xgb_model._configured_path(project, "xgb_v3_report_dir")
            / "thresholds_bin_v3_b0.json"
        ).read_text(encoding="utf-8")
    )
    xgb_threshold = float(xgb_thresholds["threshold_fpr_1pct"])
    rf_threshold = float(threshold["threshold_fpr_1pct"])
    rf_metrics: list[dict[str, Any]] = []
    rf_recalls: list[dict[str, Any]] = []
    comparison_metrics: list[dict[str, Any]] = []

    for model_name, model_threshold in (
        ("RF V3 b0", rf_threshold),
        ("XGBoost V3 b0", xgb_threshold),
    ):
        for seed in config["seeds"]:
            seed = int(seed)
            if model_name == "RF V3 b0":
                scores = _read_model_scores(
                    _seed_prediction_path(project, seed),
                    flow_ids,
                    seed,
                )
            else:
                scores = _read_model_scores(
                    xgb_model._configured_path(project, "xgb_v3_prediction_dir")
                    / f"xgb_bin_b0_seed{seed}_v3.parquet",
                    flow_ids,
                    seed,
                )
            evaluation_arrays = _evaluation_arrays(context)
            for evaluation, (labels, keep) in evaluation_arrays.items():
                values = _metric_row(labels[keep], scores[keep], model_threshold)
                audit_signal = (
                    context["audit_signaled"].to_numpy(dtype=bool)[keep]
                )
                fp_mask = (scores[keep] >= model_threshold) & (labels[keep] == 0)
                row = {
                    "model": model_name,
                    "evaluation": evaluation,
                    "seed": seed,
                    "threshold": model_threshold,
                    **values,
                    "fp_signaled": int(np.count_nonzero(fp_mask & audit_signal)),
                    "fp_signal_share": (
                        float(np.count_nonzero(fp_mask & audit_signal) / fp_mask.sum())
                        if np.any(fp_mask)
                        else 0.0
                    ),
                }
                comparison_metrics.append(row)
                if model_name == "RF V3 b0":
                    rf_metrics.append(row)
                    for group_type, group_values in (
                        ("v2_family", context["v2_family"].astype(str).to_numpy()),
                        ("label_orig_multi", context["label_multi"].astype(str).to_numpy()),
                    ):
                        for label in sorted(set(group_values[keep])):
                            group_mask = keep & (group_values == label)
                            positive_mask = group_mask & (labels == 1)
                            support = int(np.count_nonzero(positive_mask))
                            recall = (
                                float(np.mean(scores[positive_mask] >= model_threshold))
                                if support
                                else float("nan")
                            )
                            rf_recalls.append(
                                {
                                    "evaluation": evaluation,
                                    "seed": seed,
                                    "group_type": group_type,
                                    "group": label,
                                    "positive_support": support,
                                    "recall": recall,
                                }
                            )

    metrics_frame = pd.DataFrame(rf_metrics)
    recalls_frame = pd.DataFrame(rf_recalls)
    comparison_frame = pd.DataFrame(comparison_metrics)
    metrics_frame.to_csv(metrics_path, index=False, encoding="utf-8")
    recalls_frame.to_csv(recall_path, index=False, encoding="utf-8")
    comparison_frame.to_csv(comparison_path, index=False, encoding="utf-8")

    aggregate_rows = []
    for (model_name, evaluation), group in comparison_frame.groupby(
        ["model", "evaluation"], sort=False
    ):
        row: dict[str, Any] = {
            "model": model_name,
            "evaluation": evaluation,
            "false_positives_min": int(group["false_positives"].min()),
            "false_positives_max": int(group["false_positives"].max()),
        }
        for column in (
            "pr_auc",
            "roc_auc",
            "tpr_at_fpr_0_1pct",
            "tpr_at_fpr_1pct",
            "false_positives",
            "false_negatives",
            "tpr_at_threshold",
            "fpr_at_threshold",
            "fp_signal_share",
        ):
            mean, std, median = _aggregate(group, column)
            row[column + "_mean"] = mean
            row[column + "_std"] = std
            row[column + "_median"] = median
        aggregate_rows.append(row)
    aggregate = pd.DataFrame(aggregate_rows)

    lines = [
        "# Random Forest binaire — split V3",
        "",
        "- Labels d’origine, 69 features, folds V3 purgés; paramètres fixes après grille de quatre configurations.",
        f"- Configuration retenue : `max_samples={selection['max_samples']}`, "
        f"`min_samples_leaf={selection['min_samples_leaf']}`, 100 arbres, `max_features=sqrt`, "
        "`class_weight=balanced_subsample`.",
        f"- Sélection : {selection['selection_reason']}; PR-AUC moyenne plis 0–2 "
        f"{selection['mean_pr_auc']:.6f} (baseline (0,3 ; 5): "
        f"{selection['baseline_mean_pr_auc']:.6f}; meilleure observée "
        f"{selection['best_observed_mean_pr_auc']:.6f}).",
        f"- Seuil hors-pli FPR 1 % : {rf_threshold:.8g}; FPR atteinte "
        f"{threshold['achieved_fpr']:.4%}; scores OOF égaux au seuil : "
        f"{threshold['scores_equal_to_threshold']:,}.",
        "- Graines 42–51; cellules : moyenne ± écart-type / médiane.",
        "",
        "## Recherche (PR-AUC validation)",
        "",
        "| max_samples | min_samples_leaf | pli | PR-AUC | TPR@FPR≤1% | Fit (s) | Modèle mémoire (octets) | Modèle compressé (octets) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in search.sort_values(["max_samples", "min_samples_leaf", "fold"]).itertuples(index=False):
        lines.append(
            f"| {row.max_samples:.1f} | {row.min_samples_leaf} | {row.fold} | "
            f"{row.pr_auc:.6f} | {row.tpr_at_fpr_1pct:.6f} | {row.fit_seconds:.1f} | "
            f"{row.model_memory_bytes:,} | {row.model_compressed_bytes:,} |"
        )
    lines.extend(
        [
            "",
            "## RF contre XGBoost V3 b0",
            "",
            "Valeurs par graine : moyenne ± écart-type / médiane. Les deux modèles utilisent leur seuil calibré sur plis hors-pli.",
            "",
            "| Modèle | Vérité test | PR-AUC | ROC-AUC | TPR@FPR≤0,1% | TPR@FPR≤1% | FP min–max | FN | TPR/FPR au seuil | Part FP signalés |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in aggregate.itertuples(index=False):
        lines.append(
            f"| {row.model} | {row.evaluation} | "
            f"{_format_stat(row.pr_auc_mean, row.pr_auc_std, row.pr_auc_median)} | "
            f"{_format_stat(row.roc_auc_mean, row.roc_auc_std, row.roc_auc_median)} | "
            f"{_format_stat(row.tpr_at_fpr_0_1pct_mean, row.tpr_at_fpr_0_1pct_std, row.tpr_at_fpr_0_1pct_median)} | "
            f"{_format_stat(row.tpr_at_fpr_1pct_mean, row.tpr_at_fpr_1pct_std, row.tpr_at_fpr_1pct_median)} | "
            f"{row.false_positives_min}–{row.false_positives_max} | "
            f"{_format_stat(row.false_negatives_mean, row.false_negatives_std, row.false_negatives_median, 1)} | "
            f"{_format_stat(row.tpr_at_threshold_mean, row.tpr_at_threshold_std, row.tpr_at_threshold_median)} / "
            f"{_format_stat(row.fpr_at_threshold_mean, row.fpr_at_threshold_std, row.fpr_at_threshold_median)} | "
            f"{_format_stat(row.fp_signal_share_mean, row.fp_signal_share_std, row.fp_signal_share_median, 3)} |"
        )
    lines.extend(
        [
            "",
            "## Recall RF par famille v2 et classe d’origine",
            "",
            "| Vérité test | Type | Groupe | Support positif | Recall (moyenne ± écart-type / médiane) |",
            "|---|---|---|---:|---:|",
        ]
    )
    recall_aggregate = (
        recalls_frame.groupby(
            ["evaluation", "group_type", "group"],
            sort=True,
            dropna=False,
        )
        .agg(
            positive_support=("positive_support", "first"),
            mean=("recall", "mean"),
            std=("recall", "std"),
            median=("recall", "median"),
        )
        .reset_index()
    )
    for row in recall_aggregate.itertuples(index=False):
        lines.append(
            f"| {row.evaluation} | {row.group_type} | {row.group} | "
            f"{row.positive_support:,} | "
            f"{_format_stat(row.mean, 0.0 if pd.isna(row.std) else row.std, row.median)} |"
        )
    fit_times = [
        json.loads(
            (
                report_dir / f"training_rf_seed{int(seed)}_rf.json"
            ).read_text(encoding="utf-8")
        )
        for seed in config["seeds"]
        if (report_dir / f"training_rf_seed{int(seed)}_rf.json").exists()
    ]
    peak_bytes = max(
        (
            int(item["peak_working_set_bytes"])
            for item in fit_times
            if item.get("peak_working_set_bytes") is not None
        ),
        default=_peak_working_set_bytes(),
    )
    lines.extend(
        [
            "",
            "## Temps et mémoire",
            "",
            f"- Pic Working Set du processus : {peak_bytes / (1024 ** 3):.2f} Gio (PeakWorkingSet64/psutil selon disponibilité).",
            f"- Fits finaux mesurés : {sum(float(item['training_seconds'] or 0) for item in fit_times):.1f} s; "
            f"inférence totale : {sum(float(item['inference_seconds'] or 0) for item in fit_times):.1f} s.",
            "",
            "## Limites",
            "",
            "- La grille ne couvre que quatre configurations; l’essai de paramètres n’est pas une recherche exhaustive.",
            "- Le seuil est calibré sur les plis V3; le test reste intra-épisode et ne mesure pas une généralisation à une capture indépendante.",
            "- Entraînement et métriques principales utilisent les labels d’origine; les vues v2 sont des analyses de sensibilité.",
            "- Les résultats sont propres à CIC-IDS2017 et ne constituent pas une garantie de performance en production.",
            "",
            f"Recherche : `{_search_path(project)}`. Métriques : `{metrics_path}`.",
            f"Recall : `{recall_path}`. Comparaison XGBoost : `{comparison_path}`.",
        ]
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return metrics_path, recall_path, comparison_path, report_path


def _train_seed(
    config: dict[str, Any],
    project: dict[str, Any],
    train: xgb_model.LoadedSplit,
    test: xgb_model.LoadedSplit,
    threshold: float,
    seed: int,
) -> None:
    model_path = _seed_model_path(project, seed)
    prediction_path = _seed_prediction_path(project, seed)
    timing_path = xgb_model._configured_path(project, "report_dir") / (
        f"training_rf_seed{seed}_rf.json"
    )
    model_path.parent.mkdir(parents=True, exist_ok=True)
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    if prediction_path.exists():
        if not model_path.exists():
            raise FileNotFoundError(
                f"Prédictions présentes sans modèle RF associé : {prediction_path}."
            )
        _validate_seed_prediction(prediction_path, test.flow_ids, seed)
        print(f"RF graine {seed} déjà écrite; reprise sans refit.")
        return
    if np.intersect1d(train.flow_ids, test.flow_ids).size:
        raise ValueError("Un flow_id du test V3 apparaît dans le train.")

    if model_path.exists():
        model = joblib.load(model_path)
        fit_seconds = None
    else:
        model, fit_seconds = _fit(config, train.X, train.y_bin, seed)
        joblib.dump(
            model,
            model_path,
            compress=int(config["model"]["compression"]),
        )
    inference_started = time.perf_counter()
    scores = _positive_probability(model, test.X)
    inference_seconds = time.perf_counter() - inference_started
    predictions = xgb_model.prediction_frame(
        test.flow_ids,
        test.y_bin,
        (scores >= threshold).astype(np.int8),
        scores,
        seed,
    )
    if prediction_path.exists():
        raise FileExistsError(f"Refus d’écraser les prédictions RF : {prediction_path}.")
    predictions.to_parquet(prediction_path, index=False)
    if timing_path.exists():
        raise FileExistsError(f"Refus d’écraser les temps RF : {timing_path}.")
    timing_path.write_text(
        json.dumps(
            {
                "seed": seed,
                "training_seconds": fit_seconds,
                "inference_seconds": inference_seconds,
                "model_memory_bytes": _model_memory_bytes(model),
                "model_compressed_bytes": model_path.stat().st_size,
                "peak_working_set_bytes": _peak_working_set_bytes(),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"RF graine {seed} terminée"
        + (
            f" ({fit_seconds:.1f} s de fit)."
            if fit_seconds is not None
            else " (modèle repris)."
        )
    )
    del model, predictions, scores
    gc.collect()


def run_rf_v3(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Construit les seuils hors-pli puis les prédictions test, avec reprise."""
    base = load_rf_config() if config is None else config
    project = _project_config(base)
    final_paths = [
        xgb_model._configured_path(project, "summary_report_rf"),
        xgb_model._configured_path(project, "rf_metrics_csv"),
        xgb_model._configured_path(project, "rf_recall_csv"),
        xgb_model._configured_path(project, "comparison_csv"),
    ]
    existing = [path for path in final_paths if path.exists()]
    if existing:
        raise FileExistsError(
            "Refus d’écraser le rapport RF ou ses CSV : "
            + ", ".join(str(path) for path in existing)
        )
    train = xgb_model.load_split("train", project)
    selection, search = _run_search(base, project, train)
    selected_config = deepcopy(base)
    selected_config["model"].update(
        {
            "max_samples": selection["max_samples"],
            "min_samples_leaf": selection["min_samples_leaf"],
        }
    )
    oof = _build_oof(selected_config, project, train)
    threshold = _get_or_build_threshold(selected_config, oof)
    test = xgb_model.load_split("test", project)
    for seed in base["seeds"]:
        _train_seed(
            selected_config,
            project,
            train,
            test,
            float(threshold["threshold_fpr_1pct"]),
            int(seed),
        )
    metrics, recalls, comparison, report = _write_evaluation(
        selected_config,
        search,
        selection,
        threshold,
    )
    return {
        "threshold_path": str(_threshold_path(project)),
        "threshold_fpr_1pct": float(threshold["threshold_fpr_1pct"]),
        "selection": selection,
        "search_csv": str(_search_path(project)),
        "report_path": str(report),
        "metrics_csv": str(metrics),
        "recall_csv": str(recalls),
        "comparison_csv": str(comparison),
        "model_dir": str(xgb_model._configured_path(project, "model_dir")),
        "prediction_dir": str(xgb_model._configured_path(project, "prediction_dir")),
    }


def main() -> None:
    print(json.dumps(benchmark_fold_zero(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
