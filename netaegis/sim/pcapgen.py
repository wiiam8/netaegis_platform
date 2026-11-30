"""Génère de VRAIS paquets (fichier PCAP) à partir des profils de trafic simulés : sert à la démo « scanner une capture » et aux tests.

    python -m netaegis.sim.pcapgen --out samples/demo_capture.pcap --seed 5
"""

import argparse
import socket
from pathlib import Path

import dpkt
import numpy as np

from netaegis.sim.profiles import ATTACKS, BENIGN, DEFAULT_PORT


def _packets(flow: dict) -> list[tuple[float, bytes]]:
    ts, plen, hlen, d, fl, win, proto = flow["arrays"]
    src, dst, sport, dport = flow["src"], flow["dst"], flow["sport"], flow["dport"]
    out = []
    for t, pl, hl, dr, f, w in zip(ts, plen, hlen, d, fl, win):
        a, b, pa, pb = (src, dst, sport, dport) if dr == 0 else (dst, src, dport, sport)
        if proto == 6:
            l4 = dpkt.tcp.TCP(sport=pa, dport=pb, flags=int(f), win=int(max(w, 0)), opts=b"\x01" * int(max(hl - 20, 0)), data=b"\x00" * int(pl))
        else:
            l4 = dpkt.udp.UDP(sport=pa, dport=pb, data=b"\x00" * int(pl))
            l4.ulen = 8 + int(pl)
        ip = dpkt.ip.IP(src=socket.inet_aton(a), dst=socket.inet_aton(b), p=proto, data=bytes(l4))
        ip.len = 20 + len(bytes(l4))
        eth = dpkt.ethernet.Ethernet(src=b"\x02\x00\x00\x00\x00\x01", dst=b"\x02\x00\x00\x00\x00\x02", type=dpkt.ethernet.ETH_TYPE_IP, data=bytes(ip))
        out.append((flow["start"] + float(t), bytes(eth)))
    return out


def write_pcap(path: str | Path, flows: list[dict]) -> int:
    pk = sorted((p for f in flows for p in _packets(f)), key=lambda x: x[0])
    with open(path, "wb") as fh:
        w = dpkt.pcap.Writer(fh, linktype=dpkt.pcap.DLT_EN10MB)
        for t, b in pk:
            w.writepkt(b, t)
    return len(pk)


def demo_flows(seed: int = 5, t0: float = 1_768_100_000.0, n_benign: int = 300) -> list[dict]:
    """Mélange réaliste : trafic de bureau + un scan de ports + une force brute SSH + un flood HTTP."""
    rng = np.random.default_rng(seed)
    hosts = [f"10.20.1.{i}" for i in range(10, 40)]
    srv = {"web": "10.20.0.10", "ssh": "10.20.0.13", "dns": "10.20.0.2", "mail": "10.20.0.11"}
    ext = [f"93.184.{rng.integers(0, 255)}.{rng.integers(1, 254)}" for _ in range(40)]
    flows = []
    kinds = list(BENIGN)
    p = np.array([0.3, 0.06, 0.25, 0.02, 0.03, 0.1, 0.03, 0.08, 0.05, 0.08]); p = p / p.sum()
    for _ in range(n_benign):
        k = str(rng.choice(kinds, p=p[:len(kinds)] / p[:len(kinds)].sum()))
        dst = srv["dns"] if k == "dns" else srv["mail"] if k == "mail" else srv["ssh"] if k == "ssh" else str(rng.choice(ext))
        flows.append({"arrays": BENIGN[k](rng), "src": str(rng.choice(hosts)), "dst": dst, "sport": int(rng.integers(1024, 65535)), "dport": DEFAULT_PORT[k], "start": t0 + float(rng.uniform(0, 600))})
    for label, n, src, window in (("PortScan", 250, "185.220.101.7", (120, 150)), ("SSH-Patator", 100, "45.155.205.9", (200, 330)), ("DDoS", 120, "91.240.118.4", (400, 450))):
        for _ in range(n):
            dport = int(rng.integers(1, 10000)) if label == "PortScan" else DEFAULT_PORT[label]
            dst = str(rng.choice(hosts + list(srv.values()))) if label == "PortScan" else srv["ssh"] if label == "SSH-Patator" else srv["web"]
            flows.append({"arrays": ATTACKS[label](rng), "src": src, "dst": dst, "sport": int(rng.integers(1024, 65535)), "dport": dport,
                          "start": t0 + float(rng.uniform(*window))})
    return flows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="samples/demo_capture.pcap")
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    print(f"{write_pcap(a.out, demo_flows(a.seed)):,} paquets -> {a.out}")


if __name__ == "__main__":
    main()
