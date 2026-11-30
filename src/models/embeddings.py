"""Embeddings de flux : encodeur factice (règle R1) et contrat avec l'encodeur de M1.

Contrat M1 -> M3 : un fichier `<dossier embeddings>/<encodeur>/<split>.npz` contenant
  - `flow_id` : tableau de chaînes (même ordre que `emb`)
  - `emb`     : float32 [n_flux, d]
M1 peut l'écrire avec `save_embeddings(...)` à la fin de son entraînement
(`encode(graphe) -> embeddings par flux`, guide tâche 10). Le MAE ne dépend que de ce fichier.
"""

from pathlib import Path

import numpy as np
import torch

from src.models.flows import feature_columns, load_flows, safe_float32
from src.utils.m3_config import load_m3_config


class DummyFlowEncoder(torch.nn.Module):
    """Encodeur factice figé : MLP aléatoire (graine fixe) sur les features d'un flux.

    Il conserve la structure des features (les attaques restent séparables) sans graphe.
    À n'utiliser que pour développer (R1) : aucun résultat publié avec lui.
    """

    def __init__(self, n_features: int, dim: int = 64, seed: int = 42):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        hidden = max(dim * 2, 64)
        self.w1 = torch.randn(n_features, hidden, generator=generator) / np.sqrt(n_features)
        self.w2 = torch.randn(hidden, dim, generator=generator) / np.sqrt(hidden)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(x @ self.w1) @ self.w2


def resolve_encoder_name(config: dict, encoder: str | None = None) -> str:
    """Nom du dossier d'embeddings. L'encodeur factice est séparé par source (dummy_fake / dummy_real)
    pour ne jamais mélanger des embeddings factices avec les flux réels."""
    name = encoder or config["encoder"]["name"]
    return f"dummy_{config['data_source']}" if name == "dummy" else name


def embedding_path(base: Path, encoder: str, split: str) -> Path:
    return Path(base) / encoder / f"{split}.npz"


def save_embeddings(base: Path, encoder: str, split: str, flow_id, emb: np.ndarray) -> Path:
    path = embedding_path(base, encoder, split)
    path.parent.mkdir(parents=True, exist_ok=True)
    emb = safe_float32(emb)
    ids = np.asarray(flow_id).astype(str)
    if len(ids) != len(emb):
        raise ValueError("flow_id et emb n'ont pas la même longueur.")
    np.savez(path, flow_id=ids, emb=emb)
    return path


def load_embeddings(base: Path, encoder: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    path = embedding_path(base, encoder, split)
    if not path.exists():
        raise FileNotFoundError(
            f"Embeddings introuvables : {path}. "
            "Pour l'encodeur factice : python -m src.models.embeddings --dummy"
        )
    with np.load(path, allow_pickle=False) as data:
        return data["flow_id"], data["emb"].astype(np.float32, copy=False)


def export_dummy_embeddings(config: dict | None = None, batch_size: int = 100_000) -> list[Path]:
    """Calcule et sauvegarde les embeddings factices des trois splits."""
    config = config or load_m3_config()
    source = config["data_source"]
    enc_cfg = config["encoder"]
    out = []
    encoder = None
    for split in ("train", "val", "test"):
        frame = load_flows(split, source)
        features = feature_columns(frame)
        if encoder is None:
            encoder = DummyFlowEncoder(len(features), int(enc_cfg["dim"]), int(enc_cfg["seed"]))
        matrix = torch.from_numpy(safe_float32(frame[features].to_numpy()))
        parts = [encoder(matrix[i : i + batch_size]) for i in range(0, len(matrix), batch_size)]
        emb = torch.cat(parts).numpy()
        out.append(
            save_embeddings(
                config["paths"]["embeddings"], resolve_encoder_name(config), split, frame["flow_id"].to_numpy(), emb
            )
        )
        print(f"{split}: {emb.shape} -> {out[-1]}")
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dummy", action="store_true", help="Exporter les embeddings factices.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--source", default=None, choices=["fake", "synthetic", "real"], help="Surcharge data_source.")
    args = parser.parse_args()
    if not args.dummy:
        parser.error("Rien à faire sans --dummy.")
    cfg = load_m3_config(args.config)
    if args.source:
        cfg["data_source"] = args.source
    export_dummy_embeddings(cfg)
