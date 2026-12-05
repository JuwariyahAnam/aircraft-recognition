import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from data import *
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
NAVY, ORANGE = "#2E3192", "#E8590C"
COL = {"Random search": "#9AA0A6", "PSO": ORANGE, "Genetic Algorithm": "#2B8A3E", "Grey Wolf": NAVY}
# convergence (best so far)
fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=200)
for k, s in SCORES.items():
    ax.plot(range(1, 31), np.maximum.accumulate(s) * 100, label=k, color=COL[k], lw=2.2 if k == "PSO" else 1.8)
ax.axhline(70.25, color="#888", ls="--", lw=1); ax.text(1.4, 70.6, "manual settings 70.3%", ha="left", fontsize=9, color="#555")
ax.set_xlabel("Training runs used"); ax.set_ylabel("Best validation accuracy (%)"); ax.set_ylim(69, 78.5); ax.set_xlim(1, 30)
ax.legend(frameon=False, fontsize=9, loc="lower right"); ax.set_title("Optimizer convergence (same 30-run budget)", fontsize=12)
fig.tight_layout(); fig.savefig("optimizer_convergence.png"); plt.close(fig)
# confusion matrix (image)
names = ["Passenger jet", "Fighter jet", "Helicopter", "Propeller"]
def conf(m, title, fn, short=False):
    m = np.array(m); fig, ax = plt.subplots(figsize=(4.6, 4.0), dpi=200)
    rows = m.sum(1, keepdims=True); pct = np.divide(m, rows, where=rows > 0, out=np.zeros_like(m, float))
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, str(m[i, j]), ha="center", va="center", color="white" if pct[i, j] > .55 else "#222", fontsize=11)
    ax.set_xticks(range(4)); ax.set_yticks(range(4)); ax.set_xticklabels(names, rotation=30, ha="right", fontsize=9); ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title, fontsize=11)
    for s in ax.spines.values(): s.set_visible(False)
    fig.tight_layout(); fig.savefig(fn); plt.close(fig)
conf(CONF_IMG, "Image test set (600 photos): 80.0% accuracy", "confusion_image.png")
conf(CONF_AUD, "Audio test set (113 clips): 71.7% accuracy", "confusion_audio.png")
# results progression
fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
labels = ["Baseline", "+ U-Net\n(default settings)", "+ PSO\nsettings", "+ pseudo-\nlabels"]
img = [76.67, 68.33, 78.0, 80.0]; aud = [60.18, None, 71.68, 54.87]
x = np.arange(4); w = .38
b1 = ax.bar(x - w/2, img, w, color=NAVY, label="Image")
b2 = ax.bar(x[[0,2,3]] + w/2, [aud[0], aud[2], aud[3]], w, color=ORANGE, label="Audio")
for b in list(b1) + list(b2): ax.text(b.get_x() + b.get_width()/2, b.get_height() + .8, f"{b.get_height():.1f}", ha="center", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9); ax.set_ylabel("Test accuracy (%)"); ax.set_ylim(40, 88)
ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("Test accuracy at each stage", fontsize=12)
fig.tight_layout(); fig.savefig("results_bars.png"); plt.close(fig)
# synthesis
fig, ax = plt.subplots(figsize=(5.2, 3.4), dpi=200)
ax.plot([s[0] for s in SYNTH], [s[1]*100 for s in SYNTH], "o-", color=NAVY, lw=2)
for n, a in SYNTH: ax.text(n, a*100 + .35, f"{a*100:.1f}%", ha="center", fontsize=9)
ax.set_xscale("log"); ax.minorticks_off(); ax.set_xticks([30, 75, 300, 750]); ax.set_xticklabels(["30", "75", "300", "750"])
ax.set_xlabel("Training images per class (augmented)"); ax.set_ylabel("Test accuracy (%)"); ax.set_ylim(56, 64)
ax.set_title("Data synthesis: accuracy vs training-set size", fontsize=11)
fig.tight_layout(); fig.savefig("synthesis.png"); plt.close(fig)
print("charts done")
