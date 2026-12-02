"""Invented sample corpus (emails, chat, PDF) that exercises every part of the guide's pipeline."""
from __future__ import annotations

from pathlib import Path

EMAILS = {
"email_01.eml": """From: Priya Sharma <priya@docfyn.com>
To: Amit Rao <amit.rao@heritagehospitals.in>
Cc: Sunita Rao <sunita.rao@heritagehospitals.in>
Date: Mon, 02 Mar 2026 09:30:00 +0000
Subject: Introduction

Hi Amit,

I joined Docfyn on 1 March 2026 and I will manage the Google Ads campaign for Heritage Hospitals.
Amit Rao is the cardiologist at Heritage Hospitals. Sunita Rao is the Head of Finance at Heritage Hospitals.

Regards,
Priya Sharma
Docfyn | +91 99999 00000
""",
"email_02.eml": """From: Priya Sharma <priya@docfyn.com>
To: Amit Rao <amit.rao@heritagehospitals.in>
Cc: Sunita Rao <sunita.rao@heritagehospitals.in>
Date: Thu, 12 Nov 2026 10:00:00 +0000
Subject: Budget and OT schedule

Priya from Docfyn confirmed on 12 Nov that Heritage Hospitals approved the Google Ads budget.
Dr Rao confirmed the OT schedule for the cardiology department. The OT schedule review is scheduled for 20 Nov.

Thanks,
Priya

On Tue, 10 Nov 2026, Amit Rao wrote:
> Sunita Rao rejected the old Meta Ads plan.
""",
"email_03.eml": """From: Accounts <accounts@heritagehospitals.in>
To: Priya Sharma <priya@docfyn.com>
Date: Thu, 05 Nov 2026 15:00:00 +0000
Subject: Invoice

Rao sent the invoice to Docfyn yesterday.
""",
"email_04.eml": """From: Priya Sharma <priya@docfyn.com>
To: Amit Rao <amit.rao@heritagehospitals.in>
Date: Mon, 16 Nov 2026 08:00:00 +0000
Subject: Update

I joined Acme Digital on 1 November 2026 and I left Docfyn on 31 October 2026.
""",
}

CHAT = """[2026-11-14 10:02] Priya Sharma: I am meeting Amit Rao at Heritage Hospitals on Monday.
[2026-11-14 10:03] Amit Rao: Great, you can send me the invoice. I will approve the NABH awareness campaign.
"""


def make_pdf(path: Path) -> bool:
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas
    except ImportError:
        return False
    c = canvas.Canvas(str(path), pagesize=A4)
    pages = [
        ["Overview", "Heritage Hospitals is located in Hyderabad.", "Sunita Rao manages the finance team at Heritage Hospitals.",
         "Campaigns", "Docfyn manages the Google Ads campaign for Heritage Hospitals.",
         "The NABH awareness campaign was approved by Sunita Rao.",
         "Campaign    |    Budget    |    Owner", "NABH awareness | 3 lakh | Sunita Rao"],
    ]
    for n, lines in enumerate(pages, 1):
        c.setFont("Helvetica", 9); c.drawString(50, 810, "CONFIDENTIAL - Heritage Hospitals Campaign Report")
        y = 770
        for ln in lines:
            c.setFont("Helvetica-Bold" if ln in ("Overview", "Campaigns") else "Helvetica", 11)
            c.drawString(50, y, ln); y -= 22
        c.setFont("Helvetica", 9); c.drawString(280, 30, f"Page {n}")
        c.showPage()
    c.save()
    return True


def write_sample(data_dir: Path) -> list[Path]:
    data_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for name, body in EMAILS.items():
        p = data_dir / name; p.write_text(body, encoding="utf-8"); out.append(p)
    p = data_dir / "chat_01.txt"; p.write_text(CHAT, encoding="utf-8"); out.append(p)
    pdf = data_dir / "report_01.pdf"
    if make_pdf(pdf):
        out.append(pdf)
    return out


GOLD = {
    "triples": [
        ["Priya Sharma", "works at", "Docfyn"],
        ["Priya Sharma", "works at", "Acme Digital"],
        ["Heritage Hospitals", "approved", "Google Ads budget"],
        ["Amit Rao", "works at", "Heritage Hospitals"],
        ["Sunita Rao", "works at", "Heritage Hospitals"],
        ["Heritage Hospitals", "located in", "Hyderabad"],
        ["Sunita Rao", "manages", "finance team"],
        ["Docfyn", "manages", "Google Ads campaign"],
        ["Sunita Rao", "approved", "NABH awareness campaign"],
        ["Amit Rao", "approved", "NABH awareness campaign"],
        ["Priya Sharma", "manages", "Google Ads campaign"],
        ["Amit Rao", "has role", "cardiologist"],
        ["Sunita Rao", "has role", "Head of Finance"],
        ["OT schedule", "scheduled for", "20 Nov"],
        ["Amit Rao", "confirmed", "OT schedule"],
        ["invoice", "sent to", "Docfyn"],
    ],
    "clusters": [
        {"id": "priya", "mentions": [["email_01", "Priya Sharma"], ["email_02", "Priya"], ["chat_01", "Priya Sharma"]]},
        {"id": "amit", "mentions": [["email_01", "Amit Rao"], ["chat_01", "Amit Rao"]]},
        {"id": "sunita", "mentions": [["email_01", "Sunita Rao"], ["report_01", "Sunita Rao"]]},
    ],
}
