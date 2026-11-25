"""Generate the small fictional corpus shared by the demo, the eval and the
live test. Every fact sits on a known page so citations can be checked.

Corpus:
- northwind_q3_2026.pdf (3 pages) — Q3 revenue $4.2M on p.2, headcount 87 on p.3
- northwind_q2_2026.pdf (2 pages) — Q2 revenue $3.6M on p.2 (the distractor)
- helios_solar_2025.txt            — 240 MW installed in 2025, revenue $18.9M
- northwind_handbook.md            — 25 days of paid time off
"""

from __future__ import annotations

from pathlib import Path

Q3_PAGES = [
    (
        "Northwind Robotics — Q3 2026 Investor Update\n\n"
        "Northwind Robotics builds autonomous robots for warehouse fulfilment. "
        "This update summarises the third quarter of 2026 for investors. "
        "The company ships two robot models, the NW-100 picker and the "
        "NW-200 transporter, to logistics operators across North America."
    ),
    (
        "Financial results\n\n"
        "Revenue for Q3 2026 was $4.2 million, up 18 percent from the previous "
        "quarter. Gross margin reached 41 percent, helped by lower battery "
        "costs. Operating expenses were $2.9 million for the quarter."
    ),
    (
        "Team and operations\n\n"
        "Headcount at the end of Q3 2026 was 87 employees, including 41 "
        "engineers. The company opened a second warehouse in Austin, Texas, "
        "and signed a lease for a support office in Rotterdam."
    ),
]

Q2_PAGES = [
    (
        "Northwind Robotics — Q2 2026 Investor Update\n\n"
        "Northwind Robotics builds autonomous robots for warehouse fulfilment. "
        "This update summarises the second quarter of 2026 for investors."
    ),
    (
        "Financial results\n\n"
        "Revenue for Q2 2026 was $3.6 million. Gross margin was 38 percent. "
        "Operating expenses were $2.7 million for the quarter."
    ),
]

HELIOS_TXT = """Helios Solar — Annual Report 2025

Helios Solar develops and operates utility-scale solar farms.

In 2025, Helios Solar installed 240 megawatts of new generating capacity.
Revenue for 2025 was $18.9 million. The largest project completed was the
Sonora Desert array, at 60 megawatts. The company employs 132 people.
"""

HANDBOOK_MD = """# Northwind Robotics Employee Handbook

Welcome to Northwind Robotics. This handbook covers the basics.

## Time off

Employees receive 25 days of paid time off per year, plus public holidays.
The office closes between Christmas and New Year; those days do not count
against paid time off.

## Equipment

Every employee receives a laptop and a monitor. Robots in the lab must be
signed out before use.
"""


def _write_pdf(path: Path, pages: list[str]) -> None:
    from reportlab.lib.pagesizes import LETTER
    from reportlab.pdfgen import canvas

    c = canvas.Canvas(str(path), pagesize=LETTER)
    for page_text in pages:
        y = 720
        for line in page_text.split("\n"):
            for wrapped in _wrap(line, 88):
                c.drawString(56, y, wrapped)
                y -= 15
            y -= 4
        c.showPage()
    c.save()


def _wrap(line: str, width: int) -> list[str]:
    words, out, current = line.split(), [], ""
    for word in words:
        if len(current) + len(word) + 1 > width:
            out.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        out.append(current)
    return out or [""]


# (filename, metadata) for every generated document
CORPUS_META = {
    "northwind_q3_2026.pdf": {"doc_type": "report", "year": 2026},
    "northwind_q2_2026.pdf": {"doc_type": "report", "year": 2026},
    "helios_solar_2025.txt": {"doc_type": "report", "year": 2025},
    "northwind_handbook.md": {"doc_type": "handbook", "year": 2026},
}


def make_corpus(directory: Path) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    _write_pdf(directory / "northwind_q3_2026.pdf", Q3_PAGES)
    _write_pdf(directory / "northwind_q2_2026.pdf", Q2_PAGES)
    (directory / "helios_solar_2025.txt").write_text(HELIOS_TXT, encoding="utf-8")
    (directory / "northwind_handbook.md").write_text(HANDBOOK_MD, encoding="utf-8")
    return directory


# Scripted questions: (question, expected substring, expected source, expected page)
QUESTIONS = [
    (
        "What was Northwind Robotics revenue in Q3 2026?",
        "4.2",
        "northwind_q3_2026.pdf",
        2,
    ),
    (
        "How many employees did Northwind Robotics have at the end of Q3 2026?",
        "87",
        "northwind_q3_2026.pdf",
        3,
    ),
    (
        "How much new capacity did Helios Solar install in 2025?",
        "240",
        "helios_solar_2025.txt",
        1,
    ),
    (
        "How many days of paid time off do Northwind Robotics employees receive?",
        "25",
        "northwind_handbook.md",
        1,
    ),
]

UNANSWERABLE = "What is the airspeed velocity of an unladen swallow?"
NEAR_MISS_UNANSWERABLE = "What was Northwind Robotics revenue in Q4 2026?"
