import json
import os
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from rdflib import Graph, RDF, RDFS, OWL, URIRef

METRIC = "euclidean"          # try "cosine" too
OUTDIR = f"figures_bert_{METRIC}"
os.makedirs(OUTDIR, exist_ok=True)

# ---- Load saved activations and labels ----
X = np.load("bfo_bert_activations.npy")          # [35, 13, 768]
labels = json.load(open("bfo_labels.json"))      # same row order as X

# ---- Rebuild the BFO hierarchy to get each label's top-level branch ----
g = Graph()
g.parse("bfo_classes_only.owl", format="xml")
classes = [c for c in g.subjects(RDF.type, OWL.Class) if isinstance(c, URIRef)]
name = {c: str(g.value(c, RDFS.label)) for c in classes}
parent = {}
for c in classes:
    for p in g.objects(c, RDFS.subClassOf):
        if p in name:
            parent[name[c]] = name[p]

def branch(n):
    """Walk up until we reach a direct child of 'entity'."""
    while n in parent and parent[n] != "entity":
        n = parent[n]
    return n

colors = {"continuant": "tab:blue", "occurrent": "tab:red", "entity": "black"}
legend = [Patch(color=c, label=b) for b, c in colors.items()]

# ---- Loop over all layers ----
for layer in range(X.shape[1]):
    Z = linkage(X[:, layer, :], method="single", metric=METRIC)

    fig, ax = plt.subplots(figsize=(8, 10))
    dendrogram(Z, labels=labels, orientation="right", ax=ax)
    for t in ax.get_ymajorticklabels():
        t.set_color(colors.get(branch(t.get_text()), "gray"))
    ax.set_title(f"BERT layer {layer} ({METRIC}, single linkage)")
    ax.legend(handles=legend, loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{OUTDIR}/layer_{layer:02d}.png", dpi=150)
    plt.close(fig)

    # ---- Quick check: does a 2-cluster cut separate continuant/occurrent? ----
    cut = fcluster(Z, t=2, criterion="maxclust")
    print(f"\nLayer {layer}")
    for k in sorted(set(cut)):
        members = [labels[i] for i in range(len(labels)) if cut[i] == k]
        print(f"  cluster {k}: {len(members)} items",
              dict(Counter(branch(m) for m in members)))

print(f"\nSaved figures to {OUTDIR}/")