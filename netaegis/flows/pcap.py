"""Lecture de captures PCAP / PCAPNG (Ethernet, Linux cooked, raw IP ; IPv4 et IPv6 ; TCP, UDP, ICMP) -> flux avec features."""

import socket
from pathlib import Path

import dpkt
import pandas as pd

from netaegis.flows.assembler import FlowAssembler


def _reader(fh):
    head = fh.read(4)
    fh.seek(0)
    return dpkt.pcapng.Reader(fh) if head == b"\x0a\x0d\x0d\x0a" else dpkt.pcap.Reader(fh)


def _ip_of(buf: bytes, link: int):
    if link == dpkt.pcap.DLT_EN10MB:
        eth = dpkt.ethernet.Ethernet(buf)
        while isinstance(eth.data, dpkt.ethernet.Ethernet) is False and eth.type == dpkt.ethernet.ETH_TYPE_8021Q:
            break
        return eth.data if isinstance(eth.data, (dpkt.ip.IP, dpkt.ip6.IP6)) else None
    if link == 113:                                  # Linux cooked capture
        sll = dpkt.sll.SLL(buf)
        return sll.data if isinstance(sll.data, (dpkt.ip.IP, dpkt.ip6.IP6)) else None
    if link in (dpkt.pcap.DLT_RAW, 101):
        return dpkt.ip.IP(buf) if (buf[0] >> 4) == 4 else dpkt.ip6.IP6(buf)
    return None


def _addr(ip) -> tuple[str, str]:
    fam = socket.AF_INET if isinstance(ip, dpkt.ip.IP) else socket.AF_INET6
    return socket.inet_ntop(fam, ip.src), socket.inet_ntop(fam, ip.dst)


def pcap_to_flows(path: str | Path, max_packets: int | None = None) -> pd.DataFrame:
    asm = FlowAssembler()
    with open(path, "rb") as fh:
        reader = _reader(fh)
        link = reader.datalink()
        for ts, buf in reader:
            try:
                ip = _ip_of(buf, link)
                if ip is None:
                    continue
                src, dst = _addr(ip)
                l4 = ip.data
                if isinstance(l4, dpkt.tcp.TCP):
                    payload = len(l4.data)
                    asm.feed(ts, 6, src, l4.sport, dst, l4.dport, payload, l4.off * 4, l4.flags, l4.win)
                elif isinstance(l4, dpkt.udp.UDP):
                    asm.feed(ts, 17, src, l4.sport, dst, l4.dport, max(l4.ulen - 8, 0), 8, 0, -1)
                elif isinstance(l4, (dpkt.icmp.ICMP, dpkt.icmp6.ICMP6)):
                    asm.feed(ts, 1, src, 0, dst, 0, len(bytes(l4.data)), 8, 0, -1)
            except (dpkt.UnpackError, ValueError, IndexError):
                continue
            if max_packets and asm.packets >= max_packets:
                break
    asm.flush()
    out = asm.take()
    return out.sort_values("ts_end").reset_index(drop=True)
