"""The five demo invoices: one per story. Used by scripts/prepare_demo.py and the dashboard filter.

Only the ids are written here; everything else comes from evals/ground_truth.json, so a rebuilt
dataset is followed automatically (and a different seed is noticed: the scenario must match).
"""

import json
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

GROUND_TRUTH = Path(__file__).resolve().parent.parent / "evals" / "ground_truth.json"

Story = Literal["clean", "resumed", "price", "reissue", "unknown_vendor"]

# ground-truth id, story, expected scenario, title
_STARS: list[tuple[str, Story, str, str]] = [
    ("INV-052", "clean", "clean", "Clean invoice"),
    ("INV-037", "resumed", "partial_completes", "Parked, then resumed"),
    ("INV-024", "price", "price_above_po", "Price above the PO"),
    ("INV-027", "reissue", "reissue", "Re-issued invoice"),
    ("INV-035", "unknown_vendor", "unknown_vendor", "Unknown vendor"),
]


class Star(BaseModel):
    id: str
    story: Story
    title: str
    thread_id: str
    vendor: str
    invoice_number: str
    po_number: str | None
    ready_day: date | None  # the day the last delivery arrives (resumed story only)


def load_stars(path: Path = GROUND_TRUTH) -> list[Star]:
    """The five invoices, in the order of the demo script. ValueError if the dataset differs."""
    entries = {e["id"]: e for e in json.loads(path.read_text(encoding="utf-8"))["invoices"]}
    out: list[Star] = []
    for gt_id, story, scenario, title in _STARS:
        e = entries.get(gt_id)
        if e is None or e["scenario"] != scenario:
            raise ValueError(f"{gt_id} is not a {scenario} invoice in {path.name}; see stars.py")
        out.append(
            Star(
                id=gt_id,
                story=story,
                title=title,
                thread_id=f"invoice-{e['pdf_sha256']}",
                vendor=e["fields"]["vendor_name"],
                invoice_number=e["fields"]["invoice_number"],
                po_number=e["source_po"],
                ready_day=e["ready_day"],
            )
        )
    return out
