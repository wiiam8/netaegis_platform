"""Profils de trafic : chaque profil produit les PAQUETS d'un flux (puis les mêmes features que pour un vrai PCAP).

Les profils bénins imitent des usages courants (web, DNS, SSH interactif, courrier, NTP, sauvegardes, mises à jour) ; les profils d'attaque
imitent les familles de CIC-IDS2017 (DoS/DDoS, scan de ports, force brute FTP/SSH/web, bot, infiltration). Ce sont des simulations
simplifiées : elles servent à tester la plateforme et à entraîner un modèle de DÉMONSTRATION, pas à publier des résultats.
"""

import numpy as np

from netaegis.flows.features import ACK, FIN, PSH, RST, SYN, flow_features

TCP, UDP = 6, 17


class _Plan:
    """Liste de paquets (dt, sens, charge utile, flags), construite pas à pas."""

    def __init__(self, rng, proto=TCP, hl_f=None, hl_b=None, win_f=None, win_b=None):
        self.rng, self.proto, self.rows = rng, proto, []
        self.hl_f = hl_f if hl_f is not None else (8 if proto == UDP else int(rng.choice([20, 32], p=[0.3, 0.7])))
        self.hl_b = hl_b if hl_b is not None else (8 if proto == UDP else int(rng.choice([20, 32], p=[0.3, 0.7])))
        self.win_f = win_f if win_f is not None else int(rng.choice([229, 8192, 29200, 65535]))
        self.win_b = win_b if win_b is not None else int(rng.choice([229, 235, 14600, 28960]))

    def add(self, dt, d, plen, flags=0):
        self.rows.append((max(float(dt), 0.0), d, int(plen), flags))
        return self

    def handshake(self, rtt):
        return self.add(0, 0, 0, SYN).add(rtt, 1, 0, SYN | ACK).add(rtt * 0.2, 0, 0, ACK)

    def close(self, rtt, rst=False):
        if rst:
            return self.add(rtt, 1, 0, RST | ACK)
        return self.add(rtt, 0, 0, FIN | ACK).add(rtt, 1, 0, FIN | ACK).add(rtt * 0.3, 0, 0, ACK)

    def build(self):
        a = np.array(self.rows, dtype=np.float64)
        ts = np.cumsum(a[:, 0])
        d = a[:, 1].astype(int)
        plen = a[:, 2]
        if self.proto == TCP:
            hlen = np.where(d == 0, self.hl_f, self.hl_b).astype(float)
            win = np.where(d == 0, self.win_f, self.win_b)
        else:
            hlen, win = np.full(len(a), 8.0), np.full(len(a), -1)
        return ts, plen, hlen, d, a[:, 3].astype(int), win, self.proto


def _rtt(rng):
    return float(rng.lognormal(np.log(0.012), 0.8))


# --------------------------------------------------------------------------- bénin
def web(rng, https=True):
    p, rtt = _Plan(rng), _rtt(rng)
    p.handshake(rtt)
    for _ in range(int(rng.integers(1, 5))):
        p.add(rng.exponential(0.08), 0, rng.integers(200, 900), ACK | PSH)
        n = int(min(rng.pareto(1.3) * 3 + 2, 80))
        p.add(rtt + rng.exponential(0.04), 1, rng.integers(200, 1448), ACK)
        for _ in range(n):
            p.add(rng.exponential(0.003), 1, 1448 if rng.random() < 0.8 else rng.integers(100, 1448), ACK)
        p.add(rtt, 0, 0, ACK)
        if rng.random() < 0.5:
            p.add(rng.exponential(0.8), 0, 0, ACK)
    p.close(rtt, rst=rng.random() < 0.05)
    return p.build()


def dns(rng):
    p = _Plan(rng, UDP)
    p.add(0, 0, rng.integers(28, 70)).add(rng.lognormal(np.log(0.02), 0.7), 1, rng.integers(60, 300))
    return p.build()


def ntp(rng):
    p = _Plan(rng, UDP)
    p.add(0, 0, 48).add(rng.lognormal(np.log(0.03), 0.6), 1, 48)
    return p.build()


def ssh_interactive(rng):
    p, rtt = _Plan(rng), _rtt(rng)
    p.handshake(rtt)
    p.add(rtt, 1, 41, ACK | PSH).add(rtt, 0, 41, ACK | PSH)
    for _ in range(int(rng.integers(30, 200))):
        p.add(rng.exponential(0.6), 0, rng.integers(36, 100), ACK | PSH)
        p.add(rtt + rng.exponential(0.01), 1, rng.integers(36, 400), ACK | PSH)
    p.close(rtt)
    return p.build()


def mail(rng):
    p, rtt = _Plan(rng), _rtt(rng)
    p.handshake(rtt)
    for _ in range(int(rng.integers(4, 12))):
        p.add(rng.exponential(0.05), 0, rng.integers(20, 300), ACK | PSH)
        p.add(rtt, 1, rng.integers(30, 900), ACK | PSH)
    for _ in range(int(rng.integers(0, 40))):
        p.add(rng.exponential(0.004), 0, 1448, ACK)
    p.close(rtt)
    return p.build()


def bulk(rng):
    """Sauvegarde / mise à jour : gros transfert (typique de la nuit)."""
    p, rtt = _Plan(rng), _rtt(rng)
    p.handshake(rtt)
    p.add(rtt, 0, 300, ACK | PSH)
    big = int(rng.integers(150, 500))
    up = rng.random() < 0.5
    for _ in range(big):
        p.add(rng.exponential(0.002), 0 if up else 1, 1448, ACK)
        if rng.random() < 0.1:
            p.add(rtt * 0.5, 1 if up else 0, 0, ACK)
    p.close(rtt)
    return p.build()


def keepalive(rng):
    """Connexion longue (VPN, chat) : peu de paquets, très espacés (activité résiduelle de nuit)."""
    p, rtt = _Plan(rng), _rtt(rng)
    p.handshake(rtt)
    for _ in range(int(rng.integers(4, 12))):
        p.add(rng.uniform(5, 30), 0, rng.integers(0, 60), ACK | PSH)
        p.add(rtt, 1, rng.integers(0, 60), ACK)
    p.close(rtt)
    return p.build()


def healthcheck(rng):
    """Supervision / monitoring : sondes très courtes (SYN puis RST), proches d'un scan de ports mais légitimes."""
    p, rtt = _Plan(rng, hl_f=24, hl_b=24, win_f=int(rng.choice([1024, 14600])), win_b=int(rng.choice([0, 28960]))), _rtt(rng)
    p.add(0, 0, 0, SYN).add(rtt, 1, 0, SYN | ACK).add(rtt * 0.1, 0, 0, RST if rng.random() < 0.6 else ACK)
    if rng.random() < 0.4:
        p.add(rtt, 1, 0, RST | ACK)
    return p.build()


def api_burst(rng):
    """Appel d'API / crawler légitime : requêtes HTTP courtes et rapprochées, proches d'un flood HTTP."""
    p, rtt = _Plan(rng, win_f=int(rng.choice([8192, 29200]))), _rtt(rng)
    p.handshake(rtt)
    for _ in range(int(rng.integers(1, 4))):
        p.add(rng.exponential(0.01), 0, rng.integers(250, 650), ACK | PSH)
        p.add(rtt, 1, rng.integers(150, 1448), ACK | PSH)
        for _ in range(int(rng.integers(0, 6))):
            p.add(rng.exponential(0.002), 1, 1448, ACK)
    p.close(rtt, rst=rng.random() < 0.3)
    return p.build()


# --------------------------------------------------------------------------- attaques
def portscan(rng):
    p, rtt = _Plan(rng, hl_f=24, hl_b=24, win_f=1024, win_b=0), _rtt(rng)
    p.add(0, 0, 0, SYN)
    if rng.random() < 0.15:                                   # port ouvert
        p.add(rtt, 1, 0, SYN | ACK).add(rtt * 0.1, 0, 0, RST)
    else:
        p.add(rtt, 1, 0, RST | ACK)
    return p.build()


def ddos(rng):
    p, rtt = _Plan(rng, win_f=int(rng.choice([8192, 65535])), win_b=29200), _rtt(rng)
    p.handshake(rtt)
    p.add(rng.exponential(0.005), 0, rng.integers(180, 420), ACK | PSH)
    p.add(rtt, 1, rng.integers(0, 160), ACK)
    for _ in range(int(rng.integers(1, 4))):
        p.add(rng.exponential(0.01), 0, rng.integers(0, 120), ACK)
    p.close(rtt, rst=rng.random() < 0.6)
    return p.build()


def dos_hulk(rng):
    p, rtt = _Plan(rng, win_f=int(rng.choice([229, 8192])), win_b=235), _rtt(rng)
    p.handshake(rtt)
    p.add(rng.exponential(0.02), 0, rng.integers(300, 700), ACK | PSH)
    for _ in range(int(rng.integers(3, 14))):
        p.add(rng.exponential(0.002), 1, 1448, ACK)
    p.add(rtt, 0, 0, ACK).close(rtt)
    return p.build()


def slowloris(rng):
    p, rtt = _Plan(rng), _rtt(rng)
    p.handshake(rtt)
    p.add(rng.exponential(0.1), 0, rng.integers(60, 200), ACK | PSH)
    for _ in range(int(rng.integers(4, 12))):
        p.add(rng.uniform(8, 20), 0, rng.integers(4, 30), ACK | PSH)
        p.add(rtt, 1, 0, ACK)
    return p.build()


def ftp_patator(rng):
    p, rtt = _Plan(rng, win_f=29200, win_b=229), _rtt(rng)
    p.handshake(rtt)
    p.add(rtt, 1, 20, ACK | PSH)
    for _ in range(int(rng.integers(1, 3))):
        p.add(rng.exponential(0.1), 0, rng.integers(10, 22), ACK | PSH).add(rtt, 1, rng.integers(20, 40), ACK | PSH)
    p.close(rtt)
    return p.build()


def ssh_patator(rng):
    p, rtt = _Plan(rng, hl_f=32, hl_b=32, win_f=29200, win_b=235), _rtt(rng)
    p.handshake(rtt)
    for size in (41, 41, 1048, 1344, 144, 48, 52, 64):
        p.add(rtt + rng.exponential(0.01), int(rng.random() < 0.5), size + int(rng.integers(-6, 6)), ACK | PSH)
    p.close(rtt, rst=rng.random() < 0.4)
    return p.build()


def web_bruteforce(rng):
    p, rtt = _Plan(rng, win_f=29200, win_b=235), _rtt(rng)
    p.handshake(rtt)
    p.add(rng.exponential(0.02), 0, rng.integers(380, 600), ACK | PSH)
    p.add(rtt, 1, rng.integers(300, 700), ACK | PSH)
    for _ in range(int(rng.integers(0, 3))):
        p.add(rng.exponential(0.01), 1, 1448, ACK)
    p.close(rtt)
    return p.build()


def bot_beacon(rng):
    p, rtt = _Plan(rng, win_f=8192, win_b=14600), _rtt(rng)
    p.handshake(rtt)
    for _ in range(int(rng.integers(2, 5))):
        p.add(rng.normal(0.4, 0.05), 0, rng.integers(40, 140), ACK | PSH).add(rtt, 1, rng.integers(10, 400), ACK | PSH)
    p.close(rtt)
    return p.build()


def infiltration(rng):
    p, rtt = _Plan(rng, win_f=65535, win_b=29200), _rtt(rng)
    p.handshake(rtt)
    for _ in range(int(rng.integers(200, 480))):
        p.add(rng.exponential(0.004), 0, 1448 if rng.random() < 0.9 else rng.integers(100, 1448), ACK)
        if rng.random() < 0.15:
            p.add(rtt * 0.4, 1, 0, ACK)
    p.close(rtt)
    return p.build()


BENIGN = {"web_https": lambda r: web(r, True), "web_http": lambda r: web(r, False), "dns": dns, "ntp": ntp, "ssh": ssh_interactive,
          "mail": mail, "bulk": bulk, "keepalive": keepalive, "healthcheck": healthcheck, "api_burst": api_burst}
ATTACKS = {"PortScan": portscan, "DDoS": ddos, "DoS Hulk": dos_hulk, "DoS slowloris": slowloris, "FTP-Patator": ftp_patator,
           "SSH-Patator": ssh_patator, "Web Attack - Brute Force": web_bruteforce, "Bot": bot_beacon, "Infiltration": infiltration}
DEFAULT_PORT = {"web_https": 443, "web_http": 80, "dns": 53, "ntp": 123, "ssh": 22, "mail": 993, "bulk": 443, "keepalive": 1194, "healthcheck": 8443, "api_burst": 443,
                "PortScan": None, "DDoS": 80, "DoS Hulk": 80, "DoS slowloris": 80, "FTP-Patator": 21, "SSH-Patator": 22,
                "Web Attack - Brute Force": 80, "Bot": 8080, "Infiltration": 4444}


def flow_vector(kind: str, rng):
    gen = BENIGN.get(kind) or ATTACKS[kind]
    return flow_features(*gen(rng)), gen
