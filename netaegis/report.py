"""Rapports d'analyse : PDF (ReportLab), CSV des flux suspects, JSON complet."""

import io
import time

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

SEV_COL = {"critical": "#E5484D", "high": "#F76B15", "medium": "#F5A524", "low": "#3E8BFF", "info": "#8B8D98"}


def _fmt_ts(ts: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(ts)) + " UTC"


def build_pdf(scan, incidents: list[dict]) -> bytes:
    s = scan.summary or {}
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=16 * mm, bottomMargin=16 * mm, title=f"NetAegis - {scan.name}")
    st = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=st["Title"], fontSize=22, alignment=0, textColor=colors.HexColor("#111111"))
    h2 = ParagraphStyle("h2", parent=st["Heading2"], textColor=colors.HexColor("#C2410C"), spaceBefore=10)
    body = ParagraphStyle("b", parent=st["BodyText"], fontSize=9.5, leading=13)
    small = ParagraphStyle("s", parent=body, fontSize=8, textColor=colors.HexColor("#555555"))
    el = [Paragraph("NetAegis · Rapport d'analyse", h1), Paragraph(f"<b>{scan.name}</b> — {scan.filename}", body),
          Paragraph(f"Généré le {_fmt_ts(time.time())} · modèle {s.get('timings', {}).get('model', '?')} · profil {s.get('timings', {}).get('profile', '?')}", small), Spacer(1, 6)]
    kp = [["Flux analysés", f"{s.get('n_flows', 0):,}"], ["Flux suspects", f"{s.get('n_attacks', 0):,} ({s.get('attack_rate', 0) * 100:.1f} %)"],
          ["Incidents", str(s.get("incidents", 0))], ["Période", f"{_fmt_ts(s['start'])} → {_fmt_ts(s['end'])}" if s.get("start") else "—"],
          ["Débit d'analyse", f"{s.get('timings', {}).get('flows_per_s', 0):,} flux/s"]]
    t = Table(kp, colWidths=[45 * mm, 130 * mm])
    t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 9.5), ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#666666")), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                           ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#DDDDDD"))]))
    el += [t, Paragraph("Types d'attaque détectés", h2)]
    rows = [["Type", "Flux"]] + [[k, f"{v:,}"] for k, v in (s.get("by_type") or {}).items()] or [["—", "—"]]
    t = Table(rows, colWidths=[90 * mm, 30 * mm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F3F3F3")), ("FONTSIZE", (0, 0), (-1, -1), 9), ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#DDDDDD"))]))
    el.append(t)
    el.append(Paragraph("Incidents", h2))
    rows = [["Gravité", "Type", "Source", "Cible", "Flux", "Début"]]
    for i in incidents[:40]:
        rows.append([i["severity"].upper(), i["attack_type"], str(i["src"])[:22], str(i["dst"])[:22], f"{i['n_flows']:,}", _fmt_ts(i["first_seen"])[:16]])
    t = Table(rows, colWidths=[18 * mm, 34 * mm, 36 * mm, 36 * mm, 15 * mm, 33 * mm], repeatRows=1)
    style = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F3F3F3")), ("FONTSIZE", (0, 0), (-1, -1), 8), ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#DDDDDD"))]
    for n, i in enumerate(incidents[:40], 1):
        style.append(("TEXTCOLOR", (0, n), (0, n), colors.HexColor(SEV_COL.get(i["severity"], "#444444"))))
    t.setStyle(TableStyle(style))
    el.append(t)
    for i in incidents[:6]:
        for smp in (i.get("detail") or i).get("samples", [])[:1]:
            el.append(Paragraph(f"<b>{i['attack_type']}</b> — facteurs déterminants (flux {smp['flow_id']})", h2))
            rows = [["Feature", "Valeur", "Contribution", "Par rapport au bénin"]] + [[e["feature"], f"{e['value']:.4g}", f"{e['contribution']:+.2f}", e["vs_benign"]] for e in smp["explain"]]
            tt = Table(rows, colWidths=[55 * mm, 30 * mm, 28 * mm, 55 * mm])
            tt.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 8), ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#DDDDDD")), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F3F3F3"))]))
            el.append(tt)
    gt = s.get("ground_truth")
    if gt:
        el += [Paragraph("Vérification sur étiquettes fournies", h2), Paragraph(f"Précision {gt['precision']:.3f} · rappel {gt['recall']:.3f} · taux de fausses alertes {gt['fpr']:.4f} "
                                                                                 f"(TP {gt['tp']:,} · FP {gt['fp']:,} · FN {gt['fn']:,} · TN {gt['tn']:,}).", body)]
    el += [Spacer(1, 8), Paragraph("Limites : la détection est probabiliste. Un score élevé n'est pas une preuve ; les explications décrivent l'effet des features sur le modèle, pas une causalité réseau. "
                                   "Si le modèle chargé est un modèle de démonstration (données simulées), ces résultats ne sont pas représentatifs de votre trafic.", small)]
    doc.build(el)
    return buf.getvalue()
