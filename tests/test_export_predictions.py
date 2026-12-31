import numpy as np
import pandas as pd

from src.utils.export_predictions import main

COLS = ["flow_id", "y_true", "y_pred", "score", "recon_error", "seed"]


def write(path, file_seed, n=50, **override):
    rng = np.random.default_rng(file_seed)
    df = pd.DataFrame({"flow_id": [f"f{i}" for i in range(n)], "y_true": rng.integers(0, 2, n).astype("int8"),
                       "y_pred": rng.integers(0, 2, n).astype("int8"), "score": rng.random(n).astype("float32"),
                       "recon_error": np.float32("nan"), "seed": np.int32(file_seed)})
    for k, v in override.items():
        df[k] = v
    df.to_parquet(path, index=False)


def test_export_validates_copies_and_writes_manifest(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    for tag in ("mlp_feat_v3", "e_graphsage"):
        for s in (42, 43):
            write(src / f"{tag}_seed{s}.parquet", s)
    assert main(["--src", str(src), "--dst", str(dst), "--zip"]) == 0
    m = pd.read_csv(dst / "MANIFEST.csv")
    assert len(m) == 4 and set(m.split_version) == {"V3", "V2 (déduit)"}
    assert (tmp_path / "out.zip").exists()
    # relancer sans changement ne casse rien ; un fichier modifié est refusé sans --force
    assert main(["--src", str(src), "--dst", str(dst)]) == 0
    write(src / "mlp_feat_v3_seed42.parquet", 42, n=60)
    assert main(["--src", str(src), "--dst", str(dst)]) == 1
    assert main(["--src", str(src), "--dst", str(dst), "--force"]) == 0


def test_export_rejects_bad_files(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    write(src / "bad_seed42.parquet", 42, seed=np.int32(7))          # graine incohérente
    write(src / "bad_seed43.parquet", 43, score=np.float32(1.5))     # score hors [0,1]
    assert main(["--src", str(src), "--dst", str(dst)]) == 1
    assert not list(dst.glob("*.parquet"))
