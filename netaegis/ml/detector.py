"""Détecteur de production : XGBoost (flux) + E-GraphSAGE (contexte réseau, optionnel) + détecteur d'anomalies (attaques inconnues)."""

from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from netaegis.ml.bundle import Bundle, load_bundle
from netaegis.schema import FEATURES

PROFILES = {"strict": "p001", "balanced": "p005", "sensitive": "p020"}   # FPR cible 0,1 % / 0,5 % / 2 % sur le bénin de validation
SEVERITY_BASE = {"DDoS": "high", "DoS Hulk": "high", "DoS slowloris": "medium", "PortScan": "low", "FTP-Patator": "medium",
                 "SSH-Patator": "high", "Web Attack - Brute Force": "medium", "Bot": "high", "Infiltration": "critical",
                 "Unknown anomaly": "medium"}
_RANK = ["info", "low", "medium", "high", "critical"]


def bump(severity: str, steps: int = 1) -> str:
    return _RANK[min(_RANK.index(severity) + steps, len(_RANK) - 1)]


class Detector:
    def __init__(self, bundle: Bundle, profile: str = "balanced"):
        self.b = bundle
        self.profile = profile
        self.gnn = None
        if bundle.gnn_path and Path(bundle.gnn_path).exists():
            try:
                from netaegis.ml.gnn import GnnScorer
                self.gnn = GnnScorer(bundle.gnn_path)
            except Exception as exc:                  # torch absent, checkpoint illisible : on continue sans GNN
                bundle.notes.append(f"GNN désactivé : {exc}")
        self._booster = bundle.xgb_bin.get_booster()
        self.override: dict | None = None             # seuils calibrés sur le trafic du site (prioritaires sur ceux de l'entraînement)
        self.allow: list[dict] = []                   # règles de liste blanche : {"src": ip, "dst": ip, "port": int} (champs optionnels)

    @classmethod
    def from_dir(cls, directory: str | Path, profile: str = "balanced") -> "Detector":
        d = Path(directory)
        b = load_bundle(d / "bundle.joblib")
        if b.gnn_path and not Path(b.gnn_path).exists() and (d / "e_graphsage.pt").exists():
            b.gnn_path = str(d / "e_graphsage.pt")      # dossier déplacé
        return cls(b, profile)

    # ------------------------------------------------------------------ seuils
    @property
    def threshold(self) -> float:
        ops = (self.override or {}).get("operating_points") or self.b.thresholds["operating_points"]
        return float(ops.get(PROFILES.get(self.profile, "p005"), self.b.thresholds["bin"]))

    def set_profile(self, profile: str) -> None:
        if profile not in PROFILES:
            raise ValueError(f"profil inconnu : {profile} (choix : {', '.join(PROFILES)})")
        self.profile = profile

    # ------------------------------------------------------------------ scoring
    def scores(self, df: pd.DataFrame, context: pd.DataFrame | None = None) -> pd.DataFrame:
        x = self.b.prep.transform(df)
        p = self.b.xgb_bin.predict_proba(x)[:, 1]
        out = pd.DataFrame({"p_xgb": p}, index=df.index)
        out["p_gnn"] = np.nan
        if self.gnn is not None and len(df):
            full = df if context is None or len(context) == 0 else pd.concat([context, df], ignore_index=True)
            xf = x if full is df else np.vstack([self.b.prep.transform(context), x])
            g = self.gnn.score(full, xf, only=set(df["flow_id"]))
            out["p_gnn"] = df["flow_id"].map(g).to_numpy()
        w = self.b.ensemble_weight
        has = out["p_gnn"].notna()
        out["score"] = np.where(has, w * out["p_xgb"] + (1 - w) * out["p_gnn"].fillna(0), out["p_xgb"])
        out["anomaly"] = -self.b.iforest.score_samples(x)
        return out

    def predict(self, df: pd.DataFrame, context: pd.DataFrame | None = None) -> pd.DataFrame:
        df = df.reset_index(drop=True)
        if len(df) == 0:
            return pd.DataFrame(columns=["score", "p_xgb", "p_gnn", "anomaly", "is_attack", "attack_type", "confidence", "severity", "method"])
        s = self.scores(df, context)
        x = self.b.prep.transform(df)
        proba = self.b.xgb_multi.predict_proba(x)
        classes = np.array(self.b.multi_classes)
        attack_idx = [i for i, c in enumerate(classes) if c != "BENIGN"]
        best = np.array(attack_idx)[proba[:, attack_idx].argmax(1)]
        sup = s["score"].to_numpy() >= self.threshold
        ano_t = (self.override or {}).get("anomaly", self.b.thresholds["anomaly"])
        ano = (s["anomaly"].to_numpy() >= ano_t) & ~sup
        if self.allow:                                 # liste blanche : jamais d'alerte pour ces flux
            ok = np.zeros(len(df), bool)
            for r in self.allow:
                m = np.ones(len(df), bool)
                for col, key in (("src_ip", "src"), ("dst_ip", "dst"), ("dst_port", "port")):
                    if r.get(key) not in (None, ""):
                        m &= df[col].astype(str).to_numpy() == str(r[key])
                ok |= m
            sup, ano = sup & ~ok, ano & ~ok
        s["is_attack"] = sup | ano
        s["attack_type"] = np.where(sup, classes[best], np.where(ano, "Unknown anomaly", "BENIGN"))
        s["confidence"] = np.where(sup, proba[np.arange(len(df)), best] * s["score"], np.where(ano, 0.5, 1 - s["score"]))
        s["method"] = np.where(sup, "supervised" if s["p_gnn"].isna().all() else "xgboost+gnn", np.where(ano, "anomaly", ""))
        sev = [SEVERITY_BASE.get(t, "info") if a else "info" for t, a in zip(s["attack_type"], s["is_attack"])]
        sev = [bump(v) if (a and sc >= 0.995 and v in ("low", "medium")) else v for v, a, sc in zip(sev, s["is_attack"], s["score"])]
        s["severity"] = sev
        return s

    # ------------------------------------------------------------------ explications
    def explain(self, df: pd.DataFrame, top: int = 6) -> list[list[dict]]:
        """Contributions par feature (valeurs de Shapley exactes de XGBoost) pour chaque ligne de `df`."""
        x = self.b.prep.transform(df)
        contrib = self._booster.predict(xgb.DMatrix(x, feature_names=FEATURES), pred_contribs=True)[:, :-1]
        raw = df[FEATURES].to_numpy(np.float64)
        out = []
        for i in range(len(df)):
            idx = np.argsort(-np.abs(contrib[i]))[:top]
            rows = []
            for j in idx:
                q = self.b.benign_quantiles.get(FEATURES[j])
                pos = "—"
                if q:
                    pos = "sous la plage bénigne" if raw[i, j] < q[0] else "au-dessus de la plage bénigne" if raw[i, j] > q[2] else "dans la plage bénigne"
                rows.append({"feature": FEATURES[j], "value": float(raw[i, j]), "contribution": float(contrib[i, j]),
                             "direction": "attaque" if contrib[i, j] > 0 else "bénin", "vs_benign": pos})
            out.append(rows)
        return out

    def global_importance(self, top: int = 15) -> list[dict]:
        gain = self._booster.get_score(importance_type="gain")
        items = sorted(gain.items(), key=lambda kv: -kv[1])[:top]
        total = sum(gain.values()) or 1.0
        name = lambda k: FEATURES[int(k[1:])] if k[:1] == "f" and k[1:].isdigit() and int(k[1:]) < len(FEATURES) else k   # le booster nomme f0, f1…
        return [{"feature": name(k), "importance": v / total} for k, v in items]
