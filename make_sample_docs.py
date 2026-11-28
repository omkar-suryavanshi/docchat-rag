"""Create a few demo PDFs from Wikipedia articles in SQuAD so the app works out of the box."""
from pathlib import Path

from datasets import load_dataset
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer

TITLES = ["Computational_complexity_theory", "Oxygen", "Black_Death", "Amazon_rainforest"]

ds = load_dataset("rajpurkar/squad", split="validation")
out = Path(__file__).parent / "sample_docs"
out.mkdir(exist_ok=True)
styles = getSampleStyleSheet()

for title in TITLES:
    paras = list(dict.fromkeys(c for t, c in zip(ds["title"], ds["context"]) if t == title))
    if not paras:
        continue
    story = [Paragraph(title.replace("_", " "), styles["Title"]), Spacer(1, 12)]
    for p in paras:
        story += [Paragraph(p.replace("&", "&amp;").replace("<", "&lt;"), styles["BodyText"]), Spacer(1, 8)]
    SimpleDocTemplate(str(out / f"{title}.pdf"), pagesize=A4).build(story)
    print("wrote", title)
