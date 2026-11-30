"""Entraînement du MAE sur le bénin du train, seuil sur validation, prédictions au format commun.

Exemples :
    python -m src.models.embeddings --dummy
    python -m src.models.ssl_train --seeds 42 --epochs 5            # développement (embeddings factices)
    python -m src.models.ssl_train --encoder egraphsage             # après le point de contrôle (R1)
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.models.embeddings import load_embeddings, resolve_encoder_name
from src.models.flows import load_flows
from src.models.ssl_mae import MaskedFlowAutoencoder, make_chunks, masked_loss, random_mask, score_chunks
from src.models.ssl_metrics import choose_threshold, detection_metrics, recall_per_class
from src.utils.m3_config import load_m3_config
from src.utils.predictions import make_predictions, write_predictions

_META = ["flow_id", "day", "label_bin", "label_multi"]


def _device(name: str) -> torch.device:
    return torch.device("cuda" if name == "auto" and torch.cuda.is_available() else "cpu" if name == "auto" else name)


def _load_split(config: dict, encoder: str, split: str):
    """Embeddings alignés sur les flux (même flow_id, même ordre chronologique)."""
    ids, emb = load_embeddings(config["paths"]["embeddings"], encoder, split)
    flows = load_flows(split, config["data_source"], _META)
    frame = pd.DataFrame({"flow_id": ids, "_row": np.arange(len(ids))})
    merged = flows.merge(frame, on="flow_id", how="left", validate="one_to_one")
    if merged["_row"].isna().any():
        raise ValueError(
            f"{split} : {int(merged['_row'].isna().sum())} flux sans embedding. Les embeddings de « {encoder} » ne "
            f"correspondent pas aux flux de la source « {config['data_source']} ». Régénérer : "
            f"python -m src.models.embeddings --dummy --source {config['data_source']}"
        )
    return flows, emb[merged["_row"].to_numpy()]


def train_one_seed(config: dict, seed: int, data: dict, out_dir: Path, device: torch.device) -> dict:
    mae_cfg, tr_cfg, th_cfg = config["mae"], config["train"], config["threshold"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    emb_train, flows_train = data["train"][1], data["train"][0]
    benign = (flows_train["label_bin"].to_numpy() == 0)
    emb_b, day_b = emb_train[benign], flows_train["day"].to_numpy()[benign]
    cap = int(tr_cfg["max_benign_train"])
    if len(emb_b) > cap:  # sous-échantillonnage du bénin, entraînement uniquement, ordre conservé
        keep = np.sort(rng.choice(len(emb_b), cap, replace=False))
        emb_b, day_b = emb_b[keep], day_b[keep]

    mean, std = emb_b.mean(0, keepdims=True), emb_b.std(0, keepdims=True) + 1e-6
    chunk_len = int(mae_cfg["chunk_len"])
    train_chunks = make_chunks((emb_b - mean) / std, day_b, chunk_len)
    val_flows, val_emb = data["val"]
    val_chunks = make_chunks((val_emb - mean) / std, val_flows["day"].to_numpy(), chunk_len)
    val_benign = val_flows["label_bin"].to_numpy() == 0

    model = MaskedFlowAutoencoder(
        emb_dim=emb_b.shape[1], chunk_len=chunk_len, d_model=mae_cfg["d_model"], n_heads=mae_cfg["n_heads"],
        n_layers=mae_cfg["n_layers"], ff_mult=mae_cfg["ff_mult"], dropout=mae_cfg["dropout"], causal=mae_cfg["causal"],
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(tr_cfg["lr"]), weight_decay=float(tr_cfg["weight_decay"]))
    generator = torch.Generator().manual_seed(seed)
    batch_size, stride = int(tr_cfg["batch_size"]), int(mae_cfg["eval_mask_stride"])

    best, best_state, bad, history = float("inf"), None, 0, []
    for epoch in range(int(tr_cfg["epochs"])):
        model.train()
        order = torch.randperm(len(train_chunks.x), generator=generator)
        losses = []
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            x, valid = train_chunks.x[idx].to(device), train_chunks.valid[idx].to(device)
            mask = random_mask(valid, float(mae_cfg["mask_ratio"]), generator).to(device)
            loss = masked_loss(model(x, mask, valid), x, mask)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
        val_scores = score_chunks(model, val_chunks, stride, device=device)
        val_loss = float(val_scores[val_benign].mean())  # critère : erreur sur le bénin de validation
        history.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "val_benign_error": val_loss})
        print(f"[seed {seed}] epoch {epoch + 1}: train {np.mean(losses):.4f}  val bénin {val_loss:.4f}")
        if val_loss < best - 1e-5:
            best, bad = val_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= int(tr_cfg["patience"]):
                break
    model.load_state_dict(best_state)

    val_scores = score_chunks(model, val_chunks, stride, device=device)
    threshold = choose_threshold(val_flows["label_bin"].to_numpy(), val_scores, th_cfg["method"], float(th_cfg["quantile"]))

    results = {"seed": seed, "threshold": threshold, "epochs_run": len(history), "history": history}
    for split in ("val", "test"):
        flows, emb = data[split]
        chunks = val_chunks if split == "val" else make_chunks((emb - mean) / std, flows["day"].to_numpy(), chunk_len)
        scores = val_scores if split == "val" else score_chunks(model, chunks, stride, device=device)
        y_true = flows["label_bin"].to_numpy()
        results[split] = detection_metrics(y_true, scores, threshold)
        results[split]["recall_per_class"] = recall_per_class(flows["label_multi"], scores >= threshold)
        data[f"pred_{split}"].append(
            make_predictions(flows["flow_id"], y_true, scores, recon_error=scores, threshold=threshold, seed=seed)
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": best_state, "mean": mean, "std": std, "threshold": threshold, "config": config["mae"], "seed": seed},
        out_dir / f"ssl_mae_seed{seed}.pt",
    )
    return results


def summarize(all_results: list[dict], encoder: str, path: Path) -> None:
    rows = []
    warnings.simplefilter("ignore", RuntimeWarning)
    for split in ("val", "test"):
        for key in ("pr_auc", "roc_auc", "fpr_at_tpr95", "tpr_at_fpr1", "f1", "recall", "fpr"):
            values = np.array([r[split][key] for r in all_results], dtype=float)
            rows.append(f"| {split} | {key} | {np.nanmean(values):.4f} | {np.nanstd(values, ddof=1) if len(values) > 1 else float('nan'):.4f} |")
    lines = [
        f"# MAE inspiré de GraphIDS — encodeur `{encoder}`",
        "",
        f"Graines : {[r['seed'] for r in all_results]}. Seuil choisi sur la validation.",
        "",
        "| split | métrique | moyenne | écart-type |", "|---|---|---|---|", *rows, "",
    ]
    if encoder == "dummy":
        lines.insert(2, "> **Embeddings factices (R1) : résultats de développement, à ne pas publier.**\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--encoder", default=None, help="Dossier d'embeddings (défaut : encoder.name).")
    parser.add_argument("--source", default=None, choices=["fake", "synthetic", "real"])
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    config = load_m3_config(args.config)
    if args.source:
        config["data_source"] = args.source
    if args.epochs:
        config["train"]["epochs"] = args.epochs
    encoder = resolve_encoder_name(config, args.encoder)
    seeds = args.seeds or config["train"]["seeds"]
    device = _device(config["train"]["device"])

    data = {s: _load_split(config, encoder, s) for s in ("train", "val", "test")}
    data["pred_val"], data["pred_test"] = [], []
    out_dir = config["paths"]["checkpoints"]
    start = time.time()
    results = [train_one_seed(config, seed, data, out_dir, device) for seed in seeds]

    pred_dir = config["paths"]["predictions"] if config["data_source"] == "real" else config["paths"]["fake_predictions"].parent / f"{config['data_source']}_predictions"
    name = f"ssl_mae_{encoder}"
    for split in ("val", "test"):
        write_predictions(pd.concat(data[f"pred_{split}"], ignore_index=True), pred_dir / f"{name}_{split}.parquet")
    report_dir = config["paths"]["reports"]
    summarize(results, encoder, report_dir / f"{name}_results.md")
    (report_dir / f"{name}_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Terminé en {time.time() - start:.0f} s. Prédictions : {pred_dir}/{name}_*.parquet")


if __name__ == "__main__":
    main()
