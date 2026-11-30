"""Lance Zeek sur UN PCAP (un jour à la fois) et produit conn.log (JSON) dans data/zeek/<nom>/.

    python -m src.zeek.run_zeek --pcap data/zeek/Friday-WorkingHours.pcap

Sous WSL2 : sudo apt install zeek (ou image Docker `zeek/zeek`). Le PCAP n'est jamais chargé en
mémoire (Zeek le lit en flux). Vérifie l'espace disque avant de lancer.
"""

import argparse
import shutil
import subprocess
from pathlib import Path

from src.utils.m3_config import load_m3_config

_DISK_FACTOR = 0.5  # conn.log + logs annexes : on exige 50 % de la taille du PCAP libres


def run_zeek(pcap: Path, out_dir: Path, zeek_bin: str = "zeek") -> Path:
    pcap, out_dir = Path(pcap), Path(out_dir)
    if not pcap.exists():
        raise FileNotFoundError(f"PCAP introuvable : {pcap}")
    binary = shutil.which(zeek_bin)
    if binary is None:
        raise RuntimeError("Zeek introuvable dans le PATH (WSL2 : `sudo apt install zeek`, ou Docker).")
    out_dir.mkdir(parents=True, exist_ok=True)
    free, need = shutil.disk_usage(out_dir).free, pcap.stat().st_size * _DISK_FACTOR
    if free < need:
        raise RuntimeError(f"Espace disque insuffisant : {free / 1e9:.1f} Go libres, {need / 1e9:.1f} Go requis.")
    # -C : ignore les checksums (PCAP capturés avec offloading) ; JSON : un objet par ligne.
    subprocess.run([binary, "-C", "-r", str(pcap.resolve()), "LogAscii::use_json=T"], cwd=out_dir, check=True)
    conn = out_dir / "conn.log"
    if not conn.exists():
        raise RuntimeError("Zeek n'a pas produit conn.log.")
    return conn


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pcap", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--zeek-bin", default="zeek")
    args = parser.parse_args()
    cfg = load_m3_config()
    pcap = Path(args.pcap) if args.pcap else cfg["zeek"]["pcap"]
    out = Path(args.out) if args.out else cfg["paths"]["zeek"] / pcap.stem
    print(run_zeek(pcap, out, args.zeek_bin))
