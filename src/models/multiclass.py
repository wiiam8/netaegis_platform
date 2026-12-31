"""Sélection des classes et benchmark isolé du protocole multiclasse V3."""

from __future__ import annotations

import gc
import json
import tempfile
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import confusion_matrix, matthews_corrcoef
from sklearn.metrics import precision_recall_fscore_support
from sklearn.preprocessing import LabelEncoder

from src.models import rf as rf_model
from src.models import xgb as xgb_model
from src.data.schema import PREDICTION_COLUMNS
from src.utils.config import load_config

ModelName = Literal["xgboost", "rf"]
_LABEL_COLUMNS = {"origin": "label_orig_multi", "v2": "canonical_rule"}


def load_multiclass_config(
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    path = (
        Path(config_path)
        if config_path is not None
        else Path(__file__).resolve().parents[2] / "configs" / "multiclass.yaml"
    ).resolve()
    config = load_config(path)
    if config.get("data_variant") != "v3":
        raise ValueError("Le benchmark multiclasse doit utiliser data_variant: v3.")
    if config.get("labels") not in _LABEL_COLUMNS:
        raise ValueError("labels doit valoir 'origin' ou 'v2'.")
    if config.get("bot") not in {"include", "exclude_from_macro"}:
        raise ValueError("bot doit valoir 'include' ou 'exclude_from_macro'.")
    config["_project_root"] = path.parent.parent
    return config


def _project_config(config: dict[str, Any]) -> dict[str, Any]:
    project = xgb_model.load_xgboost_config()
    project.update(
        {
            "data_variant": "v3",
            "cv_folds": int(config["cv_folds"]),
            "search_seed": int(config["seed"]),
        }
    )
    project["paths"].update(config["paths"])
    project["_project_root"] = config["_project_root"]
    project["paths"]["model_dir_v3"] = config["paths"]["xgboost_model_dir"]
    project["paths"]["prediction_dir_v3"] = config["paths"][
        "xgboost_prediction_dir"
    ]
    project["paths"]["report_dir_v3"] = config["paths"]["report_dir"]
    project["paths"]["model_dir"] = config["paths"]["xgboost_model_dir"]
    project["paths"]["prediction_dir"] = config["paths"][
        "xgboost_prediction_dir"
    ]
    project["paths"]["report_dir"] = config["paths"]["report_dir"]
    project["fixed"]["n_estimators"] = int(config["xgboost"]["rounds"])
    project["fixed"]["n_jobs"] = int(config["xgboost"]["n_jobs"])
    project["fixed"]["early_stopping_rounds"] = 0
    return project


def _target_for_split(
    split_name: str,
    config: dict[str, Any],
    project: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    path = xgb_model._configured_path(project, "processed_v3") / (
        f"{split_name}.parquet"
    )
    frame = pd.read_parquet(path, columns=["flow_id", "label_multi"])
    flow_ids = frame["flow_id"].to_numpy(copy=False)
    if config["labels"] == "origin":
        target = frame["label_multi"].astype(str).to_numpy()
        return flow_ids, target

    labels_path = xgb_model._configured_path(project, "labels_v2_all")
    labels = pd.read_parquet(
        labels_path, columns=["flow_id", _LABEL_COLUMNS[config["labels"]]]
    )
    if labels["flow_id"].duplicated().any():
        raise ValueError("labels_v2_all.parquet contient des flow_id dupliqués.")
    aligned = labels.set_index("flow_id")[_LABEL_COLUMNS[config["labels"]]].reindex(
        flow_ids
    )
    if aligned.isna().any():
        raise ValueError(
            f"Les labels v2 ne couvrent pas tout le split {split_name}."
        )
    target = aligned.astype(str).to_numpy()
    del labels, aligned
    return flow_ids, target


def select_classes(
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Retient les labels ayant au moins le seuil de flux en train et test."""
    settings = load_multiclass_config() if config is None else config
    project = _project_config(settings)
    train_ids, train_labels = _target_for_split("train", settings, project)
    test_ids, test_labels = _target_for_split("test", settings, project)
    data_config = xgb_model._data_config(project)
    minimum = int(data_config["split"]["final"]["min_flows_per_block"])
    train_counts = pd.Series(train_labels).value_counts()
    test_counts = pd.Series(test_labels).value_counts()
    all_classes = sorted(set(train_counts.index) | set(test_counts.index))
    selected, excluded = _eligible_classes(
        all_classes,
        train_counts.to_dict(),
        test_counts.to_dict(),
        minimum,
    )
    if "BENIGN" not in selected or len(selected) < 2:
        raise ValueError("La sélection doit contenir BENIGN et au moins une attaque.")
    result = {
        "labels": settings["labels"],
        "minimum_per_block": minimum,
        "classes": selected,
        "counts": {
            label: {
                "train": int(train_counts.get(label, 0)),
                "test": int(test_counts.get(label, 0)),
            }
            for label in selected
        },
        "excluded_classes": excluded,
        "bot_macro_policy": settings["bot"],
        "macro_f1_views": ["avec Bot", "sans Bot"],
        "primary_macro_f1": (
            "avec Bot" if settings["bot"] == "include" else "sans Bot"
        ),
        "train_rows": len(train_ids),
        "test_rows": len(test_ids),
    }
    return result


def _eligible_classes(
    classes: list[str],
    train_counts: dict[str, int],
    test_counts: dict[str, int],
    minimum: int,
) -> tuple[list[str], list[dict[str, int | str]]]:
    selected = [
        label
        for label in classes
        if train_counts.get(label, 0) >= minimum
        and test_counts.get(label, 0) >= minimum
    ]
    excluded = [
        {
            "label": label,
            "train": int(train_counts.get(label, 0)),
            "test": int(test_counts.get(label, 0)),
        }
        for label in classes
        if label not in selected
    ]
    return selected, excluded


def macro_f1_views(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: list[str],
    bot_policy: str = "include",
) -> dict[str, float]:
    """Retourne le Macro-F1 avec Bot et sans Bot lorsque Bot est sélectionné."""
    from sklearn.metrics import f1_score

    if bot_policy not in {"include", "exclude_from_macro"}:
        raise ValueError("bot_policy doit valoir 'include' ou 'exclude_from_macro'.")
    labels = np.asarray(classes, dtype=str)
    truth = np.asarray(y_true, dtype=str)
    prediction = np.asarray(y_pred, dtype=str)
    if len(truth) != len(prediction):
        raise ValueError("y_true et y_pred doivent avoir la même longueur.")
    views = {
        "avec Bot": labels,
        "sans Bot": labels[labels != "Bot"],
    }
    scores = {
        name: float(
            f1_score(
                truth,
                prediction,
                labels=view,
                average="macro",
                zero_division=0,
            )
        )
        for name, view in views.items()
        if len(view)
    }
    if "Bot" in labels:
        primary_view = (
            "avec Bot" if bot_policy == "include" else "sans Bot"
        )
        scores["macro_f1_principal"] = scores[primary_view]
    return scores


def _peak_working_set() -> int:
    return rf_model._peak_working_set_bytes()


def _estimate_fit_cost(
    fit_seconds: float,
    fit_rows: int,
    fold_train_sizes: list[int],
    full_train_rows: int,
) -> tuple[float, float]:
    if fit_seconds <= 0 or fit_rows <= 0:
        raise ValueError("Le temps et l'effectif de référence doivent être positifs.")
    seconds_per_row = fit_seconds / fit_rows
    return (
        seconds_per_row * sum(fold_train_sizes),
        seconds_per_row * full_train_rows,
    )


def _class_encoded(
    labels: np.ndarray,
    indexes: np.ndarray,
    classes: list[str],
) -> tuple[np.ndarray, np.ndarray, LabelEncoder]:
    labels = np.asarray(labels, dtype=str)
    selected = indexes[np.isin(labels[indexes], np.asarray(classes, dtype=str))]
    if not len(selected):
        raise ValueError("Aucune ligne du train ne correspond aux classes retenues.")
    encoder = LabelEncoder()
    encoder.fit(labels[selected])
    if not np.array_equal(encoder.classes_, np.sort(np.asarray(classes, dtype=str))):
        raise ValueError("Les classes retenues diffèrent des classes observées au train.")
    codes = encoder.transform(labels[selected])
    counts = np.bincount(codes, minlength=len(classes))
    if not len(selected) or np.any(counts == 0):
        missing = encoder.classes_[counts == 0].tolist()
        raise ValueError(
            "Le train du pli ne contient pas toutes les classes encodées : "
            + ", ".join(missing)
        )
    return selected, codes.astype(np.int32, copy=False), encoder


def _fold_zero(
    model_name: ModelName,
    config: dict[str, Any],
    selection: dict[str, Any],
) -> dict[str, Any]:
    project = _project_config(config)
    train = xgb_model.load_split("train", project)
    _, labels = _target_for_split("train", config, project)
    fold_ids, purged = xgb_model._fold_data(train, project)
    train_indexes = np.flatnonzero((fold_ids != 0) & ~purged[:, 0])
    validation_indexes = np.flatnonzero(fold_ids == 0)
    classes = selection["classes"]
    available_classes = set(labels[train_indexes])
    fit_classes = [label for label in classes if label in available_classes]
    zero_shot_classes = [label for label in classes if label not in available_classes]
    if len(fit_classes) < 2:
        raise ValueError("Le train du pli 0 doit contenir au moins deux classes.")
    train_indexes, encoded, encoder = _class_encoded(
        labels, train_indexes, fit_classes
    )
    if not len(validation_indexes):
        raise ValueError("Le pli 0 ne contient aucune ligne de validation.")

    started = time.perf_counter()
    if model_name == "xgboost":
        params_path = xgb_model._configured_path(project, "xgboost_best_bin")
        best = json.loads(params_path.read_text(encoding="utf-8"))
        if (
            int(best.get("top_10_trials", [{}])[0].get("trial", -1)) != 24
            or int(best.get("best_rounds", 0)) != 199
        ):
            raise ValueError("best_bin.json ne confirme pas l'essai 24 / 199 rounds.")
        values = np.ascontiguousarray(train.X[train_indexes], dtype=np.float32)
        counts = np.bincount(encoded, minlength=len(fit_classes))
        weights = len(encoded) / (len(fit_classes) * counts[encoded])
        matrix = xgb.DMatrix(
            values,
            label=encoded,
            weight=weights,
            feature_names=train.feature_names,
            nthread=int(config["xgboost"]["n_jobs"]),
        )
        params = dict(best["best_parameters"])
        params.update(
            {
                "booster": "gbtree",
                "tree_method": "hist",
                "eta": 0.05,
                "objective": "multi:softprob",
                "eval_metric": "mlogloss",
                "num_class": len(fit_classes),
                "nthread": int(config["xgboost"]["n_jobs"]),
                "seed": int(config["seed"]),
            }
        )
        model = xgb.train(
            params,
            matrix,
            num_boost_round=int(config["xgboost"]["rounds"]),
            verbose_eval=False,
        )
        elapsed = time.perf_counter() - started
        with tempfile.TemporaryDirectory(prefix="multiclass-xgb-") as directory:
            model_path = Path(directory) / "benchmark.json"
            model.save_model(model_path)
            model_bytes = model_path.stat().st_size
        del model, matrix, values
        effective_rows = len(train_indexes) * int(config["xgboost"]["rounds"])
    else:
        rf_config = rf_model.load_rf_config(
            xgb_model._configured_path(project, "rf_config")
        )
        rf_config["model"].update(config["rf"])
        values = np.ascontiguousarray(train.X[train_indexes], dtype=np.float32)
        model = rf_model._estimator(rf_config, int(config["seed"]))
        model.fit(values, encoded)
        elapsed = time.perf_counter() - started
        model_bytes = rf_model._model_memory_bytes(model)
        with tempfile.TemporaryDirectory(prefix="multiclass-rf-") as directory:
            model_path = Path(directory) / "benchmark.joblib"
            import joblib

            joblib.dump(
                model,
                model_path,
                compress=int(config["rf"]["compression"]),
            )
            compressed_bytes = model_path.stat().st_size
        del model, values
        effective_rows = (
            len(train_indexes)
            * float(config["rf"]["max_samples"])
            * int(config["rf"]["n_estimators"])
        )

    fold_train_sizes = [
        int(
            np.count_nonzero(
                (fold_ids != fold)
                & ~purged[:, fold]
                & np.isin(labels, np.asarray(classes, dtype=str))
            )
        )
        for fold in range(int(config["cv_folds"]))
    ]
    selected_full_rows = int(
        np.count_nonzero(np.isin(labels, np.asarray(classes, dtype=str)))
    )
    oof_estimate, seed_estimate = _estimate_fit_cost(
        elapsed,
        len(train_indexes),
        fold_train_sizes,
        selected_full_rows,
    )
    final_ten_estimate = 10 * seed_estimate
    peak_working_set = _peak_working_set()
    result = {
        "model": model_name,
        "labels": config["labels"],
        "bot_macro_policy": config["bot"],
        "classes": classes,
        "classes_in_benchmark_fit": fit_classes,
        "zero_shot_classes_in_fold": zero_shot_classes,
        "fold": 0,
        "seed": int(config["seed"]),
        "features": len(train.feature_names),
        "train_fold_rows": len(train_indexes),
        "validation_fold_rows": len(validation_indexes),
        "selected_full_train_rows": selected_full_rows,
        "fold_train_rows": fold_train_sizes,
        "rounds_or_trees": (
            int(config["xgboost"]["rounds"])
            if model_name == "xgboost"
            else int(config["rf"]["n_estimators"])
        ),
        "fit_seconds": elapsed,
        "model_memory_bytes": int(model_bytes),
        "model_compressed_bytes": (
            int(compressed_bytes) if model_name == "rf" else int(model_bytes)
        ),
        "process_peak_working_set_bytes": int(peak_working_set),
        "estimated_five_oof_fits_seconds": float(oof_estimate),
        "estimated_one_full_seed_seconds": float(seed_estimate),
        "estimated_ten_seed_fits_seconds": float(final_ten_estimate),
        "estimated_fifteen_fits_seconds": float(oof_estimate + final_ten_estimate),
        "time_estimate_method": (
            "extrapolation linéaire selon le nombre de lignes entraînées"
        ),
    }
    if model_name == "xgboost":
        result["xgboost_version"] = xgb.__version__
    result["rf_parameters"] = (
        deepcopy(config["rf"]) if model_name == "rf" else None
    )
    result["xgboost_parameters"] = (
        deepcopy(best["best_parameters"]) if model_name == "xgboost" else None
    )
    result["effective_work"] = int(effective_rows)
    del train, encoder, labels, fold_ids, purged
    gc.collect()
    return result


def benchmark_one_fit(
    model_name: ModelName,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Mesure un seul fit du pli 0 sans écrire de modèle persistant."""
    if model_name not in {"xgboost", "rf"}:
        raise ValueError("model_name doit valoir 'xgboost' ou 'rf'.")
    settings = load_multiclass_config() if config is None else config
    selection = select_classes(settings)
    report_dir = xgb_model._configured_path(
        _project_config(settings), "report_dir"
    )
    report_dir.mkdir(parents=True, exist_ok=True)
    result_path = report_dir / (
        f"benchmark_{model_name}_{settings['labels']}_multi.json"
    )
    if result_path.exists():
        raise FileExistsError(
            f"Refus d'écraser un benchmark existant : {result_path}."
        )
    result = _fold_zero(model_name, settings, selection)
    result_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    selection_path = report_dir / f"multiclass_classes_{settings['labels']}.json"
    if not selection_path.exists():
        selection_path.write_text(
            json.dumps(selection, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return result


def _output_paths(
    config: dict[str, Any],
    model_name: ModelName,
    seed: int,
) -> tuple[Path, Path, Path]:
    project = _project_config(config)
    if model_name == "xgboost":
        model_dir_key = "xgboost_model_dir"
        prediction_dir_key = "xgboost_prediction_dir"
        model_name_part = "xgb"
        model_suffix = ".json"
    else:
        model_dir_key = "rf_model_dir"
        prediction_dir_key = "rf_prediction_dir"
        model_name_part = "rf"
        model_suffix = ".joblib"
    model_dir = xgb_model._configured_path(project, model_dir_key)
    prediction_dir = xgb_model._configured_path(project, prediction_dir_key)
    report_dir = xgb_model._configured_path(project, "report_dir")
    return (
        model_dir / f"{model_name_part}_seed{seed}_multi{model_suffix}",
        prediction_dir / f"{model_name_part}_seed{seed}_multi.parquet",
        report_dir / f"timing_{model_name_part}_seed{seed}_multi.json",
    )


def _seed_prediction_path(
    config: dict[str, Any],
    model_name: ModelName,
    seed: int,
) -> Path:
    return _output_paths(config, model_name, seed)[1]


def _atomic_save_model(
    model: Any,
    path: Path,
    model_name: ModelName,
    compression: int,
) -> None:
    if path.exists():
        raise FileExistsError(f"Refus d'écraser le modèle : {path}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="multiclass-model-", dir=path.parent) as tmp:
        temporary_path = Path(tmp) / path.name
        if model_name == "xgboost":
            model.save_model(temporary_path)
        else:
            joblib.dump(model, temporary_path, compress=compression)
        if path.exists():
            raise FileExistsError(f"Le modèle est apparu pendant la sauvegarde : {path}.")
        temporary_path.rename(path)


def _write_parquet_new(frame: pd.DataFrame, path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"Refus d'écraser les prédictions : {path}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="multiclass-prediction-", dir=path.parent) as tmp:
        temporary_path = Path(tmp) / path.name
        frame.to_parquet(temporary_path, index=False)
        if path.exists():
            raise FileExistsError(
                f"Les prédictions sont apparues pendant la sauvegarde : {path}."
            )
        temporary_path.rename(path)


def _validate_prediction(
    frame: pd.DataFrame,
    flow_ids: np.ndarray,
    labels: np.ndarray,
    classes: list[str],
    seed: int,
    source: Path,
) -> None:
    if (
        list(frame.columns) != PREDICTION_COLUMNS
        or len(frame) != len(flow_ids)
        or frame["flow_id"].duplicated().any()
        or not np.array_equal(frame["flow_id"].to_numpy(), flow_ids)
        or not np.array_equal(frame["y_true"].astype(str).to_numpy(), labels)
        or not frame["seed"].eq(seed).all()
        or not frame["y_pred"].astype(str).isin(classes).all()
    ):
        raise ValueError(f"Prédictions multiclasse invalides : {source}.")
    scores = frame["score"].to_numpy(dtype=np.float64)
    if not np.isfinite(scores).all() or np.any(scores < 0) or np.any(scores > 1):
        raise ValueError(f"Scores invalides dans {source}.")
    if not frame["recon_error"].isna().all():
        raise ValueError(f"recon_error doit être NaN dans {source}.")


def _decode_probabilities(
    probabilities: np.ndarray,
    encoder: LabelEncoder,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(probabilities, dtype=np.float64)
    if (
        values.ndim != 2
        or values.shape[1] != len(encoder.classes_)
        or not np.isfinite(values).all()
        or np.any(values < 0)
        or np.any(values > 1)
    ):
        raise ValueError("Probabilités multiclasse absentes ou invalides.")
    if not np.allclose(values.sum(axis=1), 1.0, atol=1e-4):
        raise ValueError("Les probabilités multiclasse ne somment pas à 1.")
    predicted_indexes = values.argmax(axis=1)
    return (
        encoder.inverse_transform(predicted_indexes),
        values[np.arange(len(values)), predicted_indexes].astype(np.float32),
    )


def _save_or_validate_encoder(
    model_dir: Path,
    encoder: LabelEncoder,
    label_source: str,
) -> None:
    path = model_dir / f"label_encoder_{label_source}_multi.joblib"
    model_dir.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = joblib.load(path)
        if not np.array_equal(existing.classes_, encoder.classes_):
            raise ValueError(f"LabelEncoder existant incompatible : {path}.")
        return
    with tempfile.TemporaryDirectory(prefix="multiclass-encoder-", dir=model_dir) as tmp:
        temporary_path = Path(tmp) / path.name
        joblib.dump(encoder, temporary_path, compress=3)
        if path.exists():
            raise FileExistsError(f"Refus d'écraser le LabelEncoder : {path}.")
        temporary_path.rename(path)


def train_models(
    model_name: ModelName,
    config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Entraîne ou reprend les graines complètes; aucun pli hors-échantillon."""
    if model_name not in {"xgboost", "rf"}:
        raise ValueError("model_name doit valoir 'xgboost' ou 'rf'.")
    settings = load_multiclass_config() if config is None else config
    if settings["labels"] != "origin":
        raise ValueError("Cette exécution est autorisée uniquement sur les labels d'origine.")
    seeds = [int(seed) for seed in settings["seeds"]]
    if seeds != [42, 43, 44, 45, 46]:
        raise ValueError("Cette exécution doit utiliser les graines 42 à 46.")
    selection = select_classes(settings)
    classes = selection["classes"]
    if len(classes) != 11:
        raise ValueError(f"11 classes sont attendues, {len(classes)} ont été retenues.")

    project = _project_config(settings)
    train = xgb_model.load_split("train", project)
    test = xgb_model.load_split("test", project)
    if len(train.feature_names) != 69 or train.feature_names != test.feature_names:
        raise ValueError("Les splits V3 doivent partager exactement 69 features.")
    if test.seen_in_train is None:
        raise ValueError("seen_in_train est requis pour l'évaluation stricte.")

    train_labels = train.y_multi.astype(str)
    test_labels = test.y_multi.astype(str)
    train_indexes, encoded, encoder = _class_encoded(
        train_labels,
        np.arange(len(train_labels), dtype=np.int64),
        classes,
    )
    train_counts = np.bincount(encoded, minlength=len(classes))
    if np.any(train_counts == 0):
        raise ValueError("Le train complet doit contenir les 11 classes.")
    sample_weights = len(encoded) / (len(classes) * train_counts[encoded])
    model_dir = xgb_model._configured_path(
        project,
        "xgboost_model_dir" if model_name == "xgboost" else "rf_model_dir",
    )
    _save_or_validate_encoder(model_dir, encoder, settings["labels"])

    pending: list[tuple[int, Path, Path, Path]] = []
    results: list[dict[str, Any]] = []
    for seed in seeds:
        model_path, prediction_path, timing_path = _output_paths(
            settings, model_name, seed
        )
        if prediction_path.exists():
            if not model_path.exists():
                raise FileNotFoundError(
                    f"Prédictions présentes sans modèle associé : {prediction_path}."
                )
            frame = pd.read_parquet(prediction_path)
            _validate_prediction(
                frame, test.flow_ids, test_labels, classes, seed, prediction_path
            )
            results.append({"seed": seed, "status": "déjà terminé"})
            print(f"{model_name} graine {seed} déjà écrite; reprise sans refit.")
            continue
        pending.append((seed, model_path, prediction_path, timing_path))

    if not pending:
        del train, test
        gc.collect()
        return results

    training_matrix = None
    test_matrix = None
    training_values = None
    rf_config = None
    if model_name == "xgboost":
        best_path = xgb_model._configured_path(project, "xgboost_best_bin")
        best = json.loads(best_path.read_text(encoding="utf-8"))
        if (
            int(best.get("top_10_trials", [{}])[0].get("trial", -1)) != 24
            or int(best.get("best_rounds", 0)) != 199
            or int(settings["xgboost"]["rounds"]) != 199
        ):
            raise ValueError("L'essai XGBoost 24 et ses 199 rounds doivent être confirmés.")
        values = np.ascontiguousarray(train.X[train_indexes], dtype=np.float32)
        training_matrix = xgb.DMatrix(
            values,
            label=encoded,
            weight=sample_weights,
            feature_names=train.feature_names,
            nthread=int(settings["xgboost"]["n_jobs"]),
        )
        test_matrix = xgb.DMatrix(
            test.X,
            feature_names=test.feature_names,
            nthread=int(settings["xgboost"]["n_jobs"]),
        )
        del values
        parameters = dict(best["best_parameters"])
        parameters.update(
            {
                "booster": "gbtree",
                "tree_method": "hist",
                "eta": 0.05,
                "objective": "multi:softprob",
                "eval_metric": "mlogloss",
                "num_class": len(classes),
                "nthread": int(settings["xgboost"]["n_jobs"]),
            }
        )
    else:
        rf_config = rf_model.load_rf_config(
            xgb_model._configured_path(project, "rf_config")
        )
        rf_config["model"].update(settings["rf"])
        training_values = np.ascontiguousarray(
            train.X[train_indexes], dtype=np.float32
        )

    for seed, model_path, prediction_path, timing_path in pending:
        fit_seconds: float | None = None
        if model_path.exists():
            if model_name == "xgboost":
                model = xgb.Booster()
                model.load_model(model_path)
            else:
                model = joblib.load(model_path)
            print(f"{model_name} graine {seed}: modèle existant, inférence seule.")
        elif model_name == "xgboost":
            fit_parameters = dict(parameters)
            fit_parameters["seed"] = seed
            started = time.perf_counter()
            model = xgb.train(
                fit_parameters,
                training_matrix,
                num_boost_round=int(settings["xgboost"]["rounds"]),
                verbose_eval=False,
            )
            fit_seconds = time.perf_counter() - started
            _atomic_save_model(model, model_path, model_name, compression=0)
        else:
            model = rf_model._estimator(rf_config, seed)
            started = time.perf_counter()
            model.fit(training_values, encoded)
            fit_seconds = time.perf_counter() - started
            _atomic_save_model(
                model,
                model_path,
                model_name,
                compression=int(settings["rf"]["compression"]),
            )

        inference_started = time.perf_counter()
        if model_name == "xgboost":
            probabilities = np.asarray(
                model.predict(test_matrix), dtype=np.float32
            )
        else:
            probabilities = np.asarray(model.predict_proba(test.X), dtype=np.float32)
            if not np.array_equal(
                np.asarray(model.classes_, dtype=np.int32),
                np.arange(len(classes), dtype=np.int32),
            ):
                raise ValueError("Les classes RF ne correspondent pas au LabelEncoder.")
        predictions, scores = _decode_probabilities(probabilities, encoder)
        prediction_frame = xgb_model.prediction_frame(
            test.flow_ids,
            test_labels,
            predictions,
            scores,
            seed,
        )
        _validate_prediction(
            prediction_frame,
            test.flow_ids,
            test_labels,
            classes,
            seed,
            prediction_path,
        )
        _write_parquet_new(prediction_frame, prediction_path)
        inference_seconds = time.perf_counter() - inference_started
        if not timing_path.exists():
            timing_path.parent.mkdir(parents=True, exist_ok=True)
            timing_path.write_text(
                json.dumps(
                    {
                        "model": model_name,
                        "seed": seed,
                        "training_seconds": fit_seconds,
                        "inference_seconds": inference_seconds,
                        "train_rows": len(train_indexes),
                        "test_rows": len(test.flow_ids),
                        "classes": classes,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        results.append(
            {
                "seed": seed,
                "status": "entraîné" if fit_seconds is not None else "inférence reprise",
                "training_seconds": fit_seconds,
                "inference_seconds": inference_seconds,
            }
        )
        print(
            f"{model_name} graine {seed}: fit="
            f"{'repris' if fit_seconds is None else f'{fit_seconds:.1f} s'}, "
            f"inférence={inference_seconds:.1f} s."
        )
        del model, probabilities, predictions, scores, prediction_frame
        gc.collect()

    del training_matrix, test_matrix, training_values, train, test
    gc.collect()
    return results


def _analyze_subset(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    subset_mask: np.ndarray,
    classes: list[str],
    bot_policy: str,
) -> tuple[dict[str, float], dict[str, dict[str, float | int]], np.ndarray]:
    truth = np.asarray(y_true, dtype=str)[subset_mask]
    predicted = np.asarray(y_pred, dtype=str)[subset_mask]
    known_mask = np.isin(truth, classes)
    macro_scores = macro_f1_views(
        truth[known_mask],
        predicted[known_mask],
        classes,
        bot_policy=bot_policy,
    )
    global_metrics = {
        "macro_f1_avec_bot": macro_scores["avec Bot"],
        "macro_f1_sans_bot": macro_scores["sans Bot"],
        "mcc": float(matthews_corrcoef(truth, predicted)),
    }

    confusion_labels = [*classes, "HORS_11"]
    grouped_truth = np.where(known_mask, truth, "HORS_11")
    matrix = confusion_matrix(
        grouped_truth,
        predicted,
        labels=confusion_labels,
    )
    class_metrics: dict[str, dict[str, float | int]] = {}
    for index, label in enumerate(classes):
        support = int(matrix[index, :].sum())
        predicted_count = int(matrix[:, index].sum())
        true_positive = int(matrix[index, index])
        precision = true_positive / predicted_count if predicted_count else 0.0
        recall = true_positive / support if support else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        class_metrics[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    return global_metrics, class_metrics, matrix


def _seed_metric_records(
    model_name: ModelName,
    seed: int,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: list[str],
    strict_mask: np.ndarray,
    bot_policy: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, np.ndarray]]:
    global_records: list[dict[str, Any]] = []
    class_records: list[dict[str, Any]] = []
    confusion: dict[str, np.ndarray] = {}
    for subset_name, subset_mask in (
        ("test_complet", np.ones(len(y_true), dtype=bool)),
        ("test_strict", strict_mask),
    ):
        global_metrics, class_metrics, matrix = _analyze_subset(
            y_true,
            y_pred,
            subset_mask,
            classes,
            bot_policy,
        )
        confusion[subset_name] = matrix
        for metric, value in global_metrics.items():
            global_records.append(
                {
                    "modele": model_name,
                    "vue": subset_name,
                    "graine": seed,
                    "metrique": metric,
                    "classe": "",
                    "valeur": value,
                    "effectif": int(np.count_nonzero(subset_mask)),
                }
            )
        for label, metrics in class_metrics.items():
            for metric in ("precision", "recall", "f1"):
                class_records.append(
                    {
                        "modele": model_name,
                        "vue": subset_name,
                        "graine": seed,
                        "metrique": metric,
                        "classe": label,
                        "valeur": float(metrics[metric]),
                        "effectif": int(metrics["support"]),
                    }
                )
    return global_records, class_records, confusion


def _summarize_records(
    records: list[dict[str, Any]],
    group_fields: tuple[str, ...],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for record in records:
        key = tuple(record[field] for field in group_fields)
        grouped.setdefault(key, []).append(record)
    summaries = []
    for key, group in grouped.items():
        values = np.asarray([item["valeur"] for item in group], dtype=np.float64)
        summary = {field: value for field, value in zip(group_fields, key)}
        summary.update(
            {
                "moyenne": float(np.mean(values)),
                "ecart_type": (
                    float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
                ),
                "mediane": float(np.median(values)),
                "effectif": int(group[0]["effectif"]),
            }
        )
        summaries.append(summary)
    return summaries


def _fold_absence_report(
    config: dict[str, Any],
    classes: list[str],
) -> list[dict[str, Any]]:
    project = _project_config(config)
    processed_dir = xgb_model._configured_path(project, "processed_v3")
    train = pd.read_parquet(
        processed_dir / "train.parquet",
        columns=["flow_id", "label_multi"],
    )
    fold_source = xgb_model.LoadedSplit(
        "train",
        [],
        np.empty((len(train), 0), dtype=np.float32),
        np.zeros(len(train), dtype=np.int8),
        train["label_multi"].to_numpy(copy=False),
        train["flow_id"].to_numpy(copy=False),
    )
    fold_ids, purged = xgb_model._fold_data(fold_source, project)
    labels = train["label_multi"].astype(str).to_numpy()
    absent: list[dict[str, Any]] = []
    for fold in range(int(config["cv_folds"])):
        outside = fold_ids != fold
        kept = outside & ~purged[:, fold]
        for label in classes:
            if np.any(kept & (labels == label)):
                continue
            available_outside = int(np.count_nonzero(outside & (labels == label)))
            heldout = int(np.count_nonzero(~outside & (labels == label)))
            absent.append(
                {
                    "pli": fold,
                    "classe": label,
                    "flux_hors_pli": available_outside,
                    "flux_dans_pli": heldout,
                    "cause": (
                        "purge complète des flux hors pli"
                        if available_outside
                        else "classe entièrement dans le pli de validation"
                    ),
                }
            )
    return absent


def _confusion_rows(
    model_name: ModelName,
    matrix: np.ndarray,
    classes: list[str],
    subset: str,
) -> list[dict[str, Any]]:
    labels = [*classes, "HORS_11"]
    totals = matrix.sum(axis=1)
    normalized = np.divide(
        matrix,
        totals[:, None],
        out=np.zeros(matrix.shape, dtype=np.float64),
        where=totals[:, None] != 0,
    )
    return [
        {
            "type_ligne": "matrice_graine_42",
            "modele": model_name,
            "vue": subset,
            "graine": 42,
            "metrique": "proportion_ligne",
            "classe": labels[row],
            "classe_predite": labels[column],
            "valeur": float(normalized[row, column]),
            "effectif": int(matrix[row, column]),
        }
        for row in range(len(labels))
        for column in range(len(classes))
    ]


def _format_stat(summary: dict[str, Any], digits: int = 4) -> str:
    return (
        f"{summary['moyenne']:.{digits}f} ± "
        f"{summary['ecart_type']:.{digits}f} / "
        f"{summary['mediane']:.{digits}f}"
    )


def evaluate_multiclass(
    config: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Évalue les cinq graines et écrit le rapport et son CSV."""
    settings = load_multiclass_config() if config is None else config
    if settings["labels"] != "origin":
        raise ValueError("L'évaluation autorisée ici porte sur les labels d'origine.")
    project = _project_config(settings)
    report_path = xgb_model._configured_path(project, "summary_report")
    csv_path = xgb_model._configured_path(project, "summary_csv")
    if report_path.exists() or csv_path.exists():
        raise FileExistsError(
            "Refus d'écraser un rapport multiclasse ou son CSV existant."
        )

    classes = select_classes(settings)["classes"]
    _, train_labels = _target_for_split("train", settings, project)
    train_counts = pd.Series(train_labels).value_counts()
    selected_train_counts = {
        label: int(train_counts.get(label, 0)) for label in classes
    }
    selected_rows = sum(selected_train_counts.values())
    class_weights = {
        label: selected_rows / (len(classes) * count)
        for label, count in selected_train_counts.items()
    }
    minimum = int(
        xgb_model._data_config(project)["split"]["final"]["min_flows_per_block"]
    )
    test_ids, y_true = _target_for_split("test", settings, project)
    seen = xgb_model._attach_seen_flag(
        test_ids,
        "test",
        xgb_model._split_processed_dir(project),
    )
    strict_mask = ~seen
    if not strict_mask.any():
        raise ValueError("Le test strict ne contient aucune ligne.")

    all_global_records: list[dict[str, Any]] = []
    all_class_records: list[dict[str, Any]] = []
    model_results: dict[str, dict[str, Any]] = {}
    confusion_rows: list[dict[str, Any]] = []
    unknown_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    for model_name in ("rf", "xgboost"):
        model_global_records: list[dict[str, Any]] = []
        model_class_records: list[dict[str, Any]] = []
        confusion_by_view: dict[str, np.ndarray] = {}
        pair_counts = np.zeros((len(classes), len(classes)), dtype=np.int64)
        seed42_prediction: np.ndarray | None = None

        for seed in settings["seeds"]:
            seed = int(seed)
            prediction_path = _seed_prediction_path(settings, model_name, seed)
            if not prediction_path.exists():
                raise FileNotFoundError(
                    f"Prédictions manquantes pour {model_name}, graine {seed}: "
                    f"{prediction_path}."
                )
            frame = pd.read_parquet(prediction_path)
            _validate_prediction(
                frame,
                test_ids,
                y_true,
                classes,
                seed,
                prediction_path,
            )
            y_pred = frame["y_pred"].astype(str).to_numpy()
            seed_global, seed_classes, seed_confusion = _seed_metric_records(
                model_name,
                seed,
                y_true,
                y_pred,
                classes,
                strict_mask,
                settings["bot"],
            )
            model_global_records.extend(seed_global)
            model_class_records.extend(seed_classes)
            for subset, matrix in seed_confusion.items():
                if seed == 42:
                    confusion_by_view[subset] = matrix
                if subset == "test_complet":
                    pair_counts += matrix[: len(classes), : len(classes)]
            if seed == 42:
                seed42_prediction = y_pred
            del frame, y_pred

        all_global_records.extend(model_global_records)
        all_class_records.extend(model_class_records)
        model_results[model_name] = {
            "global": _summarize_records(
                model_global_records, ("modele", "vue", "metrique")
            ),
            "classes": _summarize_records(
                model_class_records,
                ("modele", "vue", "metrique", "classe"),
            ),
            "confusion": confusion_by_view,
        }
        for subset, matrix in confusion_by_view.items():
            confusion_rows.extend(_confusion_rows(model_name, matrix, classes, subset))

        if seed42_prediction is None:
            raise ValueError(f"Prédictions graine 42 manquantes pour {model_name}.")
        outside = ~np.isin(y_true, classes)
        for actual_label in sorted(set(y_true[outside])):
            actual_mask = y_true == actual_label
            predicted_counts = pd.Series(
                seed42_prediction[actual_mask]
            ).value_counts()
            unknown_rows.append(
                {
                    "modele": model_name,
                    "classe_vraie": actual_label,
                    "flux": int(actual_mask.sum()),
                    "classes_predites": "; ".join(
                        f"{label}={int(count)}"
                        for label, count in predicted_counts.items()
                    ),
                }
            )
        for true_index, true_label in enumerate(classes):
            for pred_index, pred_label in enumerate(classes):
                count = int(pair_counts[true_index, pred_index])
                if true_index == pred_index or not count:
                    continue
                pair_rows.append(
                    {
                        "modele": model_name,
                        "classe_vraie": true_label,
                        "classe_predite": pred_label,
                        "confusions_sur_5_graines": count,
                    }
                )

    all_global_summary = _summarize_records(
        all_global_records, ("modele", "vue", "metrique")
    )
    all_class_summary = _summarize_records(
        all_class_records,
        ("modele", "vue", "metrique", "classe"),
    )
    csv_rows: list[dict[str, Any]] = [
        {"type_ligne": "graine", **record}
        for record in all_global_records + all_class_records
    ]
    csv_rows.extend(
        {"type_ligne": "resume", **record}
        for record in all_global_summary + all_class_summary
    )
    csv_rows.extend(confusion_rows)
    csv_rows.extend(
        {"type_ligne": "classe_hors_11", **record} for record in unknown_rows
    )
    csv_rows.extend(
        {"type_ligne": "paire_confondue", **record} for record in pair_rows
    )
    csv_rows.extend(
        {
            "type_ligne": "poids_classe",
            "classe": label,
            "effectif": count,
            "valeur": class_weights[label],
            "metrique": "poids_equilibre_XGBoost",
        }
        for label, count in selected_train_counts.items()
    )
    absent_folds = _fold_absence_report(settings, classes)
    strict_support = {
        label: int(np.count_nonzero((y_true == label) & strict_mask))
        for label in classes
    }
    below_100 = [label for label, count in strict_support.items() if count < 100]

    report_lines = [
        "# Évaluation multiclasse V3",
        "",
        "## Protocole",
        "",
        f"- Split V3, labels d'origine; 11 classes retenues (seuil "
        f"{minimum} en train et test): "
        + ", ".join(classes)
        + ".",
        "- XGBoost: essai 24, 199 rounds fixes, `multi:softprob`, poids équilibrés "
        "calculés sur le train complet.",
        "- Random Forest: 100 arbres, `max_samples=0,5`, `min_samples_leaf=5`, "
        "`class_weight=balanced_subsample`.",
        "- Cinq graines: 42–46. Aucun fit hors-pli ni seuil; décision par argmax.",
        "- Le Macro-F1 exclut les flux dont la vraie classe est hors des 11; "
        "le MCC et la précision par classe les conservent comme erreurs possibles.",
        "- Le test strict correspond à `seen_in_train == False`.",
    ]
    report_lines.extend(
        [
            "",
            "## Poids de classes XGBoost",
            "",
            f"Formule équilibrée: `N / (K × n_classe)`, avec N={selected_rows:,} "
            f"flux retenus et K={len(classes)} classes.",
            "",
            "| Classe | Effectif train complet | Poids |",
            "|---|---:|---:|",
        ]
    )
    for label in classes:
        report_lines.append(
            f"| {label} | {selected_train_counts[label]:,} | "
            f"{class_weights[label]:.4f} |"
        )
    maximum_weight_class = max(class_weights, key=class_weights.get)
    maximum_weight = class_weights[maximum_weight_class]
    report_lines.append(
        f"| Maximum | {selected_train_counts[maximum_weight_class]:,} | "
        f"{maximum_weight:.4f} ({maximum_weight_class}) |"
    )
    report_lines.extend(
        [
            "",
            "Le Random Forest utilise `class_weight=balanced_subsample`.",
            "",
            "## Comparaison globale",
            "",
            "| Vue | Modèle | Macro-F1 avec Bot | Macro-F1 sans Bot | MCC |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for subset in ("test_complet", "test_strict"):
        for model_name in ("rf", "xgboost"):
            values = {
                record["metrique"]: record
                for record in model_results[model_name]["global"]
                if record["vue"] == subset
            }
            report_lines.append(
                f"| {subset} | {model_name} | "
                f"{_format_stat(values['macro_f1_avec_bot'])} | "
                f"{_format_stat(values['macro_f1_sans_bot'])} | "
                f"{_format_stat(values['mcc'])} |"
            )

    for subset, title in (
        ("test_complet", "Test complet"),
        ("test_strict", "Test strict"),
    ):
        report_lines.extend(
            [
                "",
                f"## Précision, rappel et F1 par classe — {title}",
                "",
                "| Modèle | Classe | Effectif vrai | Précision | Rappel | F1 |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for model_name in ("rf", "xgboost"):
            summaries = model_results[model_name]["classes"]
            values = {
                (record["classe"], record["metrique"]): record
                for record in summaries
                if record["vue"] == subset
            }
            for label in classes:
                precision = values[(label, "precision")]
                recall = values[(label, "recall")]
                f1 = values[(label, "f1")]
                report_lines.append(
                    f"| {model_name} | {label} | {precision['effectif']:,} | "
                    f"{_format_stat(precision)} | {_format_stat(recall)} | "
                    f"{_format_stat(f1)} |"
                )

    report_lines.extend(["", "## Confusion — graine 42, normalisée par ligne", ""])
    for model_name in ("rf", "xgboost"):
        matrix = model_results[model_name]["confusion"]["test_complet"]
        row_totals = matrix.sum(axis=1)
        normalized = np.divide(
            matrix,
            row_totals[:, None],
            out=np.zeros(matrix.shape, dtype=np.float64),
            where=row_totals[:, None] != 0,
        )
        labels = [*classes, "HORS_11"]
        report_lines.extend(
            [
                f"### {model_name}",
                "",
                "| Vraie classe | " + " | ".join(classes) + " | HORS_11 |",
                "|" + "---|" * (len(classes) + 2),
            ]
        )
        for index, label in enumerate(labels):
            values = " | ".join(f"{value:.1%}" for value in normalized[index, :])
            report_lines.append(f"| {label} | {values} |")

    report_lines.extend(
        [
            "",
            "## Cinq paires les plus confondues",
            "",
            "Comptages agrégés sur cinq graines; les directions sont distinctes.",
            "",
            "| Modèle | Vraie classe | Classe prédite | Confusions |",
            "|---|---|---|---:|",
        ]
    )
    for model_name in ("rf", "xgboost"):
        top = sorted(
            (row for row in pair_rows if row["modele"] == model_name),
            key=lambda row: row["confusions_sur_5_graines"],
            reverse=True,
        )[:5]
        for row in top:
            report_lines.append(
                f"| {model_name} | {row['classe_vraie']} | "
                f"{row['classe_predite']} | {row['confusions_sur_5_graines']:,} |"
            )

    report_lines.extend(
        [
            "",
            "## Classes hors des 11 — graine 42",
            "",
            "Ces flux restent dans le test; ils sont exclus du Macro-F1.",
            "",
            "| Modèle | Classe vraie | Flux | Répartition des classes prédites |",
            "|---|---|---:|---|",
        ]
    )
    for row in unknown_rows:
        report_lines.append(
            f"| {row['modele']} | {row['classe_vraie']} | {row['flux']:,} | "
            f"{row['classes_predites']} |"
        )

    report_lines.extend(
        [
            "",
            "## Plis non utilisés et classes absentes",
            "",
            "Les plis purgés ne servent ni à entraîner ni à sélectionner un seuil: "
            "des classes y sont absentes du train restant.",
            "",
            "| Pli V3 | Classe absente | Flux hors pli avant purge | Flux tenus dans le pli | Cause |",
            "|---:|---|---:|---:|---|",
        ]
    )
    for item in absent_folds:
        report_lines.append(
            f"| {item['pli']} | {item['classe']} | {item['flux_hors_pli']:,} | "
            f"{item['flux_dans_pli']:,} | {item['cause']} |"
        )
    report_lines.extend(
        [
            "",
            "## Limites",
            "",
            "- Résultats provisoires : version des labels et traitement de Bot à confirmer à quatre.",
            "- Bot n'est pas mesurable de manière fiable en raison de la contradiction connue entre labels.",
            "- Classes ayant moins de 100 flux en test strict : "
            + (
                ", ".join(
                    f"{label} ({strict_support[label]})" for label in below_100
                )
                if below_100
                else "aucune"
            )
            + ".",
            "- Une seule configuration RF; aucune recherche d'hyperparamètres multiclasse.",
            "- Les plis sont inutilisés car des classes sont absentes après purge; aucun seuil n'est calibré.",
            f"- Le poids équilibré maximal est {maximum_weight:.2f} (>100); "
            "un plafond à 100 ou une racine carrée peuvent être testés plus tard, "
            "sans modification du présent protocole.",
        ]
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="multiclass-report-", dir=report_path.parent
    ) as tmp:
        temporary_report = Path(tmp) / report_path.name
        temporary_csv = Path(tmp) / csv_path.name
        temporary_report.write_text(
            "\n".join(report_lines) + "\n",
            encoding="utf-8",
        )
        pd.DataFrame(csv_rows).to_csv(temporary_csv, index=False, encoding="utf-8")
        if report_path.exists() or csv_path.exists():
            raise FileExistsError("Refus d'écraser les sorties multiclasse.")
        temporary_report.rename(report_path)
        temporary_csv.rename(csv_path)
    return report_path, csv_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("benchmark", "train", "evaluate"))
    parser.add_argument("model", nargs="?", choices=("xgboost", "rf"))
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    settings = load_multiclass_config(args.config)
    if args.action == "evaluate":
        if args.model is not None:
            parser.error("evaluate ne prend pas de modèle en argument.")
        paths = evaluate_multiclass(settings)
        print(json.dumps([str(path) for path in paths], ensure_ascii=False, indent=2))
    else:
        if args.model is None:
            parser.error("benchmark et train exigent un modèle.")
        runner = benchmark_one_fit if args.action == "benchmark" else train_models
        print(
            json.dumps(
                runner(args.model, settings),
                ensure_ascii=False,
                indent=2,
            )
        )
