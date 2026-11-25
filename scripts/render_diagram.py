"""Render the architecture diagram (muted cool palette, no overlap)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parent.parent / "docs" / "architecture.png"

INK = "#1f3557"
BOX = "#dbe5f1"
BOX2 = "#cfdcec"
EDGE = "#5b7ba5"
KNOB = "#e8eef7"
TEXT = "#1f3557"


def box(ax, x, y, w, h, title, lines, face=BOX, title_size=11):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            linewidth=1.2, edgecolor=EDGE, facecolor=face,
        )
    )
    ax.text(x + w / 2, y + h - 0.42, title, ha="center", va="center",
            fontsize=title_size, fontweight="bold", color=TEXT)
    for i, line in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.85 - i * 0.34, line, ha="center",
                va="center", fontsize=9, color=TEXT)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(
        FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="->",
                        mutation_scale=14, linewidth=1.4, color=EDGE)
    )


def main() -> None:
    fig, ax = plt.subplots(figsize=(11.5, 6.4), dpi=200)
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 6.4)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(5.75, 6.12, "agent-rag-ingestion — one-call ingestion, one-call cited search",
            ha="center", fontsize=13.5, fontweight="bold", color=INK)

    # Ingest row
    box(ax, 0.3, 4.35, 2.1, 1.25, "Files", ["PDF · DOCX · TXT · MD", "video / audio"])
    box(ax, 2.95, 4.35, 2.1, 1.25, "Parse", ["page-aware text", "whisper transcripts"])
    box(ax, 5.6, 4.35, 2.5, 1.25, "Segment", ["token-window or per-page", "every segment knows its pages"])
    box(ax, 8.65, 4.35, 2.5, 1.25, "Embed", ["Gemini embeddings", "or offline stub"])
    arrow(ax, 2.42, 4.97, 2.93, 4.97)
    arrow(ax, 5.07, 4.97, 5.58, 4.97)
    arrow(ax, 8.12, 4.97, 8.63, 4.97)

    # Store
    box(ax, 8.65, 2.55, 2.5, 1.25, "Backing collection", ["one SQLite file", "segments + vectors + metadata"], face=BOX2)
    arrow(ax, 9.9, 4.33, 9.9, 3.82)

    # Search row
    box(ax, 5.6, 2.55, 2.5, 1.25, "Hybrid search", ["vector + BM25, fused", "metadata filters · rerank toggle"])
    arrow(ax, 8.63, 3.17, 8.12, 3.17)
    box(ax, 2.95, 2.55, 2.1, 1.25, "Agent", ["LlamaIndex ReAct", "LiteLLM chat model"])
    arrow(ax, 5.58, 3.17, 5.07, 3.17)
    box(ax, 0.3, 2.55, 2.1, 1.25, "Answer", ["cited claims only", "or an honest refusal"])
    arrow(ax, 2.93, 3.17, 2.42, 3.17)

    # One-call API strip
    box(ax, 0.3, 0.95, 10.85, 0.95, "The whole API",
        ["store = RagStore(\"docs.db\")   ·   store.ingest(\"files/\")   ·   store.search(\"q\")   ·   RagAgent(store).ask(\"q\")"],
        face=KNOB)

    # Knobs strip
    ax.text(5.75, 0.52,
            "Knobs Google hides, all visible here:  chunk size · segmentation · embedding model · hybrid weights · reranking",
            ha="center", fontsize=9.5, style="italic", color=INK)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
