"""Render a compact API walkthrough GIF from real responses (not a UI recording)."""
import io
import sys
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from loanguard.api import create_app
from loanguard.schemas import EXAMPLE

ROOT = Path(__file__).resolve().parents[1]


def main():
    with TestClient(create_app(database_url="sqlite:///:memory:", api_key="",
                               monitoring_key="", rate_limit=0)) as client:
        prediction = client.post("/predict", json=EXAMPLE).json()
        batch = client.post("/predict/batch", json={"rows": [EXAMPLE, {**EXAMPLE, "open_acc": 99}]}).json()
        portfolio = client.post("/portfolio/simulate", json={}).json()
    pages = [
        ("01 / Score an application", [
            "POST /predict", "$10,000 loan | 36 months | Grade C",
            f"Default probability: {prediction['probability']:.1%}",
            f"Policy suggestion: {prediction['decision'].replace('_', ' ').title()}",
            prediction["drivers"][0]["reason"],
        ]),
        ("02 / Validate a loan book", [
            "POST /predict/batch", "Two applications submitted",
            f"{batch['scored']} scored | {len(batch['errors'])} row rejected",
            "Row 2: open accounts exceed total accounts",
            "Download scored.csv and a separate errors.csv",
        ]),
        ("03 / Explore portfolio costs", [
            "POST /portfolio/simulate", f"{portfolio['n']:,} held-out historical loans",
            f"Selected approval threshold: {portfolio['optimal_threshold']:.0%}",
            f"Approval rate: {portfolio['approval_rate']:.1%}",
            f"Sample savings vs approve-all: $ {portfolio['savings_vs_approve_all']:,.0f}",
        ]),
    ]
    frames = []
    for title, lines in pages:
        frame = Image.new("RGB", (1000, 450), "#f3f7fd")
        draw = ImageDraw.Draw(frame)
        draw.rounded_rectangle((20, 20, 980, 430), radius=24, fill="white", outline="#d9e5f7")
        draw.text((50, 45), "LoanGuard  /  API workflow demo", font=ImageFont.load_default(size=30), fill="#175cd3")
        draw.text((50, 105), title, font=ImageFont.load_default(size=26), fill="#162b4c")
        for index, line in enumerate(lines):
            draw.text((50, 163 + index * 41), line, font=ImageFont.load_default(size=20), fill="#34445f")
        draw.text((50, 395), "Real local API responses. Research demo; costs are illustrative.",
                  font=ImageFont.load_default(size=15), fill="#60708b")
        frames.append(frame)
    destination = ROOT / "docs/demo.gif"
    destination.parent.mkdir(exist_ok=True)
    buffer = io.BytesIO()
    frames[0].save(buffer, format="GIF", save_all=True, append_images=frames[1:],
                   duration=3000, loop=0)
    destination.write_bytes(buffer.getvalue())
    print(destination)


if __name__ == "__main__":
    main()
