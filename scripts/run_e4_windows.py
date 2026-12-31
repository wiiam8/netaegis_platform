import time
import numpy as np
import pandas as pd


def evaluate_windows_on_split(
    df: pd.DataFrame,
    split_name: str,
    configs: list[tuple[float, float]],
) -> pd.DataFrame:
    """Évalue coût, taille et chevauchement des fenêtres causales (ts_end <= t) sur une partition."""
    ts = np.sort(pd.to_numeric(df["ts_end"], errors="coerce").dropna().to_numpy(dtype=np.float64))
    if ts.size == 0:
        raise ValueError(f"Aucun ts_end valide dans {split_name}.")

    t_start = float(ts[0])
    t_end = float(ts[-1])
    rows = []

    for win, step in configs:
        t0 = time.perf_counter()
        grid_t = np.arange(t_start, t_end + 1e-9, step, dtype=np.float64)
        left_idx = np.searchsorted(ts, grid_t - win, side="right")
        right_idx = np.searchsorted(ts, grid_t, side="right")
        counts = right_idx - left_idx

        non_empty = counts > 0
        active_counts = counts[non_empty]
        total_flow_refs = int(active_counts.sum())
        unique_flows = int(ts.size)
        multiplicity = float(total_flow_refs / unique_flows) if unique_flows > 0 else 0.0
        overlap_ratio = max(0.0, 1.0 - (step / win))
        elapsed_s = time.perf_counter() - t0

        rows.append({
            "split": split_name,
            "window_s": win,
            "step_s": step,
            "overlap_ratio": round(overlap_ratio, 4),
            "n_grid_steps": int(grid_t.size),
            "n_non_empty_windows": int(active_counts.size),
            "flows_per_win_median": float(np.median(active_counts)) if active_counts.size else 0.0,
            "flows_per_win_p95": float(np.percentile(active_counts, 95)) if active_counts.size else 0.0,
            "flows_per_win_max": int(active_counts.max()) if active_counts.size else 0,
            "total_flow_refs": total_flow_refs,
            "flow_multiplicity": round(multiplicity, 4),
            "elapsed_s": round(elapsed_s, 4),
        })

    return pd.DataFrame(rows)


def main() -> None:
    val_df = pd.read_parquet("data/processed_v3/val.parquet", columns=["ts_end"])
    configs = [
        (60.0, 10.0),
        (60.0, 30.0),
        (60.0, 60.0),
        (300.0, 30.0),
        (300.0, 60.0),
        (300.0, 300.0),
    ]
    res_val = evaluate_windows_on_split(val_df, "val", configs)
    out_path = "reports/m2_e4_val_windows.csv"
    res_val.to_csv(out_path, index=False)
    print(res_val.to_string(index=False))
    print(f"\nSauvegardé : {out_path}")


if __name__ == "__main__":
    main()
