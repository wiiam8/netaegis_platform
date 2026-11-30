"""Agent capteur NetAegis : transforme du trafic réseau en flux et les envoie en continu à la plateforme (POST /api/ingest).

Trois modes :
  --iface eth0        capture en direct avec tcpdump (root requis), fichiers de 30 s, envoi dès qu'un fichier est fermé
  --watch DIR         surveille un dossier où un autre outil écrit des .pcap tournants (tcpdump -G 30, Arkime, une sonde, un TAP…)
  --pcap fichier.pcap rejoue une capture comme si elle arrivait en direct (démonstration, test de la chaîne)

    python -m netaegis.agent.sensor --url http://localhost:8000 --key na_xxx --pcap samples/demo_capture.pcap --speed 20 --shift-to-now

Limites : les flux sont reconstruits par fichier. Un flux à cheval sur deux fichiers est coupé en deux (latence d'environ la durée du fichier,
30 s par défaut). Ce n'est pas du « paquet par paquet » : la détection a lieu quelques dizaines de secondes après la fin du flux.
"""

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

from netaegis.flows.pcap import pcap_to_flows


def _clean(v):
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return 0.0
    return v.item() if hasattr(v, "item") else v


def post(url: str, key: str, records: list[dict], retries: int = 5) -> dict:
    body = json.dumps({"flows": records}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/api/ingest", data=body, headers={"X-API-Key": key, "Content-Type": "application/json"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as exc:
            if exc.code in (400, 401, 403, 413, 422):          # erreur définitive : inutile de réessayer
                raise SystemExit(f"Refusé par la plateforme ({exc.code}) : {exc.read().decode()[:300]}")
            err = exc
        except (urllib.error.URLError, TimeoutError) as exc:
            err = exc
        wait = min(30, 2 ** attempt)
        print(f"  plateforme injoignable ({err}), nouvel essai dans {wait} s", file=sys.stderr)
        time.sleep(wait)
    raise SystemExit("Plateforme injoignable : abandon.")


def to_records(df: pd.DataFrame, tag: str, shift: float = 0.0) -> list[dict]:
    recs = []
    for r in df.to_dict(orient="records"):
        r = {k: _clean(v) for k, v in r.items()}
        r["ts_end"] = float(r["ts_end"]) + shift
        # identifiant déterministe : renvoyer le même fichier ne crée pas de doublons côté plateforme
        r["flow_id"] = hashlib.sha1(f"{tag}|{r['src_ip']}|{r['src_port']}|{r['dst_ip']}|{r['dst_port']}|{r['ts_end']:.3f}".encode()).hexdigest()[:16]
        recs.append(r)
    return recs


def send_frame(args, df: pd.DataFrame, tag: str, shift: float = 0.0) -> int:
    sent = 0
    for i in range(0, len(df), args.batch):
        res = post(args.url, args.key, to_records(df.iloc[i:i + args.batch], tag, shift))
        sent += len(df.iloc[i:i + args.batch])
        print(f"  lot {i // args.batch + 1} : {res.get('accepted', 0)} flux acceptés, {res.get('attacks', 0)} suspects, {res.get('new_incidents', 0)} nouvel(le)s incident(s)")
    return sent


def replay(args) -> None:
    df = pcap_to_flows(args.pcap)
    if df.empty:
        raise SystemExit("Aucun flux dans cette capture.")
    t0, t1 = float(df.ts_end.min()), float(df.ts_end.max())
    shift = (time.time() - t1 - 5) if args.shift_to_now else 0.0
    print(f"{len(df)} flux sur {t1 - t0:.0f} s de capture, rejoués à x{args.speed}" + (" (horodatage ramené à maintenant)" if shift else ""))
    start, cursor = time.time(), t0
    while cursor <= t1:
        chunk_end = cursor + args.window
        part = df[(df.ts_end >= cursor) & (df.ts_end < chunk_end + (1e-6 if chunk_end > t1 else 0))]
        if len(part):
            send_frame(args, part, Path(args.pcap).name, shift)
        cursor = chunk_end
        wait = (cursor - t0) / args.speed - (time.time() - start)
        if wait > 0 and cursor <= t1:
            time.sleep(wait)
    print("Rejeu terminé.")


def watch(args) -> None:
    d = Path(args.watch)
    d.mkdir(parents=True, exist_ok=True)
    print(f"Surveillance de {d} (Ctrl-C pour arrêter)")
    while True:
        for f in sorted(d.glob("*.pcap")) + sorted(d.glob("*.pcapng")):
            done = f.with_suffix(f.suffix + ".done")
            if done.exists() or time.time() - f.stat().st_mtime < args.settle:      # fichier encore en cours d'écriture
                continue
            try:
                df = pcap_to_flows(f)
                print(f"{f.name} : {len(df)} flux")
                if len(df):
                    send_frame(args, df, f.name)
            except Exception as exc:
                print(f"  {f.name} ignoré : {exc}", file=sys.stderr)
            done.touch()
            if args.delete:
                f.unlink(missing_ok=True)
        time.sleep(2)


def capture(args) -> None:
    if not shutil.which("tcpdump"):
        raise SystemExit("tcpdump est introuvable. Installez-le (apt install tcpdump) ou utilisez --watch avec votre propre sonde.")
    d = Path(args.dir)
    d.mkdir(parents=True, exist_ok=True)
    cmd = ["tcpdump", "-i", args.iface, "-n", "-s", "128", "-G", str(args.rotate), "-w", str(d / "cap-%Y%m%d-%H%M%S.pcap"), "-Z", "root"]
    print("Capture :", " ".join(cmd))
    proc = subprocess.Popen(cmd)
    args.watch, args.settle = str(d), 2
    try:
        watch(args)
    finally:
        proc.terminate()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--key", required=True, help="clé d'API du capteur (Console > Capteurs & API)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--iface")
    g.add_argument("--watch")
    g.add_argument("--pcap")
    ap.add_argument("--dir", default="captures", help="dossier des fichiers de capture (mode --iface)")
    ap.add_argument("--rotate", type=int, default=30, help="durée d'un fichier de capture, en secondes")
    ap.add_argument("--settle", type=int, default=3, help="secondes sans modification avant de lire un fichier")
    ap.add_argument("--delete", action="store_true", help="supprimer les .pcap après envoi (économise le disque)")
    ap.add_argument("--batch", type=int, default=2000)
    ap.add_argument("--speed", type=float, default=10.0, help="accélération du rejeu (--pcap)")
    ap.add_argument("--window", type=float, default=15.0, help="largeur d'un envoi en secondes de capture (--pcap)")
    ap.add_argument("--shift-to-now", action="store_true", help="--pcap : ramène l'horodatage à l'heure actuelle")
    args = ap.parse_args()
    {"pcap": replay, "watch": watch, "iface": capture}[next(k for k in ("pcap", "watch", "iface") if getattr(args, k))](args)


if __name__ == "__main__":
    main()
