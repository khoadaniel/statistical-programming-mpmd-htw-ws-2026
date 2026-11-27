"""Draw split-timeline.png: which preparation steps may run before the train-test split, and which are fitted after it.

Used in workbooks/03-end-to-end-practice-imputation-scaling-linear-regression.ipynb, Section 3.
Run from the repository root: .venv/bin/python sessions/04-data-quality/figures/split_timeline.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent / "split-timeline.png"

INK, GREY, LIGHT, PAPER = "#363636", "#8e8e8e", "#f0f0f0", "#fcfcfc"
GREEN, GREEN_TINT, GREEN_MID = "#1f7a4d", "#eaf5ef", "#7fc4a0"
FONT = "Arial"

fig, ax = plt.subplots(figsize=(18, 10), dpi=110)
fig.patch.set_facecolor(PAPER)
ax.set_facecolor(PAPER)
ax.set_xlim(left=0, right=18)
ax.set_ylim(bottom=0, top=10)
ax.axis("off")


def box(x, y, w, h, title, detail, face, edge, title_colour=INK, detail_colour=INK):
    """A rounded box with a bold first line and a smaller explanation under it."""
    ax.add_patch(FancyBboxPatch(xy=(x, y), width=w, height=h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                facecolor=face, edgecolor=edge, linewidth=1.6))
    ax.text(x=x + 0.18, y=y + h - 0.2, s=title, fontsize=13, fontweight="bold", color=title_colour,
            va="top", ha="left", fontfamily=FONT)
    ax.text(x=x + 0.18, y=y + h - 0.58, s=detail, fontsize=11, color=detail_colour, va="top", ha="left",
            fontfamily=FONT, linespacing=1.35)


def arrow(start, end, colour, style="-|>", dashed=False):
    ax.add_patch(FancyArrowPatch(posA=start, posB=end, arrowstyle=style, mutation_scale=18, color=colour,
                                 linewidth=1.8, linestyle=(0, (4, 3)) if dashed else "-"))


# Title and the timeline axis at the bottom
ax.text(x=0.2, y=9.75, s="Figure 1. What happens before and after the train-test split", fontsize=19,
        fontweight="bold", color=INK, va="top", fontfamily=FONT)
ax.text(x=0.2, y=9.25, s="Time runs from left to right. The question that decides where a step goes: "
                         "does it learn a number from the rows?", fontsize=13, color=INK, va="top", fontfamily=FONT)
arrow(start=(0.3, 0.35), end=(17.7, 0.35), colour=GREY)
ax.text(x=17.7, y=0.55, s="time", fontsize=11, color=GREY, ha="right", fontfamily=FONT)

# Stage 1: before the split, steps that treat each row on its own
ax.text(x=0.3, y=8.55, s="1  Before the split", fontsize=15, fontweight="bold", color=INK, fontfamily=FONT)
ax.text(x=0.3, y=8.2, s="Each row is handled alone: nothing is learned", fontsize=11.5, color=GREY, fontfamily=FONT)
before_steps = [
    ("Select and rename columns", "accommodates → num_of_guests"),
    ("Fix the types", '"$1,200" → 1200.0'),
    ("Mark placeholders as missing", '"N/A" or 9999 → NaN'),
    ("Drop exact duplicate rows", "one listing must not land in both parts"),
    ("Drop rows without a target", "no price: nothing to learn or to score"),
    ("Apply rules fixed in advance", "a business rule, e.g. Airbnb's 28 nights"),
]
for k, (title, detail) in enumerate(before_steps):
    box(x=0.3, y=7.15 - k * 1.08, w=4.9, h=0.92, title=title, detail=detail, face=LIGHT, edge=GREY)
ax.text(x=0.3, y=0.85, s="Learns nothing  →  safe before the split", fontsize=12, fontweight="bold",
        color=INK, fontfamily=FONT)

# Stage 2: the split
ax.add_patch(FancyBboxPatch(xy=(5.65, 1.3), width=1.1, height=7.2, boxstyle="round,pad=0.02,rounding_size=0.15",
                            facecolor=INK, edgecolor=INK))
ax.text(x=6.2, y=4.9, s="2  train_test_split", fontsize=14, fontweight="bold", color=PAPER, rotation=90,
        ha="center", va="center", fontfamily=FONT)
arrow(start=(5.25, 4.9), end=(5.62, 4.9), colour=INK)
arrow(start=(6.78, 5.6), end=(7.25, 6.6), colour=GREEN)
arrow(start=(6.78, 4.2), end=(7.25, 3.07), colour=INK)

# Stage 3: after the split, two lanes
ax.text(x=7.3, y=8.55, s="3  After the split", fontsize=15, fontweight="bold", color=INK, fontfamily=FONT)
ax.add_patch(FancyBboxPatch(xy=(7.25, 5.2), width=10.45, height=3.0, boxstyle="round,pad=0.02,rounding_size=0.15",
                            facecolor=GREEN_TINT, edgecolor="none"))
ax.text(x=7.45, y=7.95, s="Training rows (80 %): fit, i.e. learn the numbers", fontsize=12.5, fontweight="bold",
        color=GREEN, va="top", fontfamily=FONT)
ax.add_patch(FancyBboxPatch(xy=(7.25, 1.3), width=10.45, height=3.0, boxstyle="round,pad=0.02,rounding_size=0.15",
                            facecolor=PAPER, edgecolor=GREY, linewidth=1.2, linestyle=(0, (4, 3))))
ax.text(x=7.45, y=1.45, s="Test rows (20 %): apply the same numbers, never fit", fontsize=12.5, fontweight="bold",
        color=INK, va="bottom", fontfamily=FONT)

columns_x = [7.45, 10.0, 12.55, 15.1]
train_steps = [
    ("Look and choose", "plots, cut-offs such as\na price cap"),
    ("imputer.fit", "learns the median\nof each column"),
    ("scaler.fit", "learns the mean and the\nstandard deviation"),
    ("model.fit", "learns the slope and\nthe intercept"),
]
test_steps = [
    ("Not looked at", "set aside until the\nend, untouched"),
    ("imputer.transform", "fills the gaps with the\ntraining median"),
    ("scaler.transform", "scales with the training\nmean and deviation"),
    ("model.predict", "predicts, then compare:\nR² and MAE"),
]
for x, (title, detail) in zip(columns_x, train_steps):
    box(x=x, y=5.45, w=2.35, h=1.95, title=title, detail=detail, face=GREEN, edge=GREEN, title_colour=PAPER,
        detail_colour=PAPER)
for x, (title, detail) in zip(columns_x, test_steps):
    box(x=x, y=2.1, w=2.35, h=1.95, title=title, detail=detail, face=PAPER, edge=INK)
for left, right in zip(columns_x[:-1], columns_x[1:]):
    arrow(start=(left + 2.38, 6.42), end=(right - 0.03, 6.42), colour=GREEN)
    arrow(start=(left + 2.38, 3.07), end=(right - 0.03, 3.07), colour=INK)
for x in columns_x[1:]:
    arrow(start=(x + 1.17, 5.42), end=(x + 1.17, 4.08), colour=GREEN_MID, dashed=True)
    ax.text(x=x + 1.28, y=4.75, s="the same stored numbers", fontsize=10, color=GREEN, va="center",
            fontfamily=FONT)

ax.text(x=7.3, y=0.85, s="Learns a number  →  fit on the training rows, apply to both. "
                         "A pipeline does this for you.", fontsize=12, fontweight="bold", color=INK, fontfamily=FONT)

fig.savefig(OUT, bbox_inches="tight", facecolor=PAPER)
print("wrote", OUT)
