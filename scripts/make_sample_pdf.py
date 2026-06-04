from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

TEXT = [
    ("ACME Corp Employee Handbook", "Title"),
    (
        "Vacation. Full-time employees receive 15 paid vacation days per year. "
        "After five years of service this increases to 20 days per year. Unused "
        "vacation days can be carried over up to a maximum of 5 days.",
        "BodyText",
    ),
    (
        "Remote work. Employees may work remotely up to 3 days per week with manager "
        "approval. Fully remote arrangements require director approval and are "
        "reviewed every six months.",
        "BodyText",
    ),
    (
        "Severance. Severance pay is calculated as two weeks of salary for each year "
        "of service, with a minimum of four weeks. It is paid in a single lump sum.",
        "BodyText",
    ),
    (
        "Working hours. Standard working hours are 9:00 to 18:00, Monday to Friday, "
        "with a one hour lunch break.",
        "BodyText",
    ),
]


def main() -> None:
    out = Path("data/handbook.pdf")
    out.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(out), pagesize=letter)
    story = []
    for text, style in TEXT:
        story.append(Paragraph(text, styles[style]))
        story.append(Spacer(1, 12))
    doc.build(story)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
