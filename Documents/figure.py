import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch

# ---------- Canvas: wide, and axes fill the whole figure (no margins) ----------
fig = plt.figure(figsize=(7.0, 4.2))          # ~ final printed size
ax  = fig.add_axes([0, 0, 1, 1])              # kills matplotlib's default margins
ax.set_xlim(0, 12.6)
ax.set_ylim(0, 7.5)
ax.axis("off")

# ---------- Phase colors ----------
phase_color = {
    "Input":      "#B3D9F2",
    "Processing": "#B7E4C7",
    "Training":   "#FCE38A",
    "Testing":    "#F8C7A0",
    "Deployment": "#D7BDE2",
}

# (title, description, column, row, phase)  -- snake order 1..8
L, R = 3.2, 9.4          # column centres
rows = [5.4, 3.9, 2.4, 0.9]
steps = [
    ("1. Take a Photo",     "A single picture of a face",        L, 0, "Input"),
    ("2. Find the Face",    "Locate face and key points",        R, 0, "Processing"),
    ("3. Measure Features", "Distances between facial points",   R, 1, "Processing"),
    ("4. Explore the Data", "Visualize features, spot patterns", L, 1, "Training"),
    ("5. Train the Model",  "Learn happy / sad / neutral",       L, 2, "Training"),
    ("6. Check Results",    "Measure how well it performs",      R, 2, "Testing"),
    ("7. Save the Model",   "Store it for later use",            R, 3, "Deployment"),
    ("8. Try It Live",      "Recognize from a webcam",           L, 3, "Deployment"),
]

BW, BH = 4.6, 1.1        # box width / height

# ---------- Boxes ----------
for title, desc, cx, r, phase in steps:
    y = rows[r]
    ax.add_patch(FancyBboxPatch(
        (cx - BW / 2, y - BH / 2), BW, BH,
        boxstyle="round,pad=0.04,rounding_size=0.16",
        linewidth=1.3, edgecolor="#333333",
        facecolor=phase_color[phase], zorder=2))
    ax.text(cx, y + 0.20, title, ha="center", va="center",
            fontsize=10, fontweight="bold", color="#1a1a1a", zorder=3)
    ax.text(cx, y - 0.20, desc, ha="center", va="center",
            fontsize=8, color="#2b2b2b", zorder=3)

# ---------- Arrows (snake flow) ----------
def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
        arrowstyle="-|>", mutation_scale=12,
        linewidth=1.4, color="#555555", zorder=2))

# horizontal within rows (left->right, then right->left)
arrow(L + BW/2, rows[0], R - BW/2, rows[0])
arrow(R - BW/2, rows[1], L + BW/2, rows[1])
arrow(L + BW/2, rows[2], R - BW/2, rows[2])
arrow(R - BW/2, rows[3], L + BW/2, rows[3])
# vertical connectors at the row ends
arrow(R, rows[0] - BH/2, R, rows[1] + BH/2)
arrow(L, rows[1] - BH/2, L, rows[2] + BH/2)
arrow(R, rows[2] - BH/2, R, rows[3] + BH/2)

# ---------- Title ----------
ax.text(6.3, 7.20, "How the Facial Expression Recognizer Works",
        ha="center", va="center", fontsize=12, fontweight="bold", color="#1a1a1a")
ax.text(6.3, 6.88, "From a single photo to a live expression prediction",
        ha="center", va="center", fontsize=8.5, color="dimgray")

# ---------- Legend ----------
handles = [Patch(facecolor=c, edgecolor="#333333", label=n)
           for n, c in phase_color.items()]
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.905),
          ncol=5, frameon=False, fontsize=7.5,
          handlelength=1.1, handletextpad=0.35, columnspacing=1.1)

plt.savefig("Figure_1.png", dpi=300,
            bbox_inches="tight", pad_inches=0.02, facecolor="white")
plt.savefig("Figure_1.pdf", bbox_inches="tight", pad_inches=0.02,
            facecolor="white")
plt.show()