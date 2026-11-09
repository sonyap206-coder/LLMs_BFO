import json, os, re
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from transformers import AutoTokenizer, AutoModel
from scipy.cluster.hierarchy import linkage, dendrogram
from rdflib import Graph, RDF, RDFS, OWL, URIRef
from rdflib.namespace import SKOS

MODE = "example"        # "label", "definition", or "example"
METRIC = "euclidean"
DROP_AS_FOR = True       # example mode: drop "As for X, Y, Z" entries (they list child classes)

OUTDIR = f"figures_bert_{MODE}{'_noasfor' if DROP_AS_FOR else ''}_{METRIC}"
os.makedirs(OUTDIR, exist_ok=True)

# ---- 1. Pull text per class from bfo-core.owl ----
g = Graph()
g.parse("bfo-core.owl", format="xml")
classes = [c for c in g.subjects(RDF.type, OWL.Class) if isinstance(c, URIRef)]
name = {c: str(g.value(c, RDFS.label)) for c in classes}

def clean(t):
    return re.sub(r"^\(Elucidation\)\s*", "", t.strip())

texts = {}
for c in classes:
    if MODE == "label":
        t = [name[c]]
    elif MODE == "definition":
        t = [clean(str(o)) for o in g.objects(c, SKOS.definition)]
    elif MODE == "example":
        t = [str(o).strip() for o in g.objects(c, SKOS.example)]
        if DROP_AS_FOR:
            t = [x for x in t if not x.lower().startswith("as for")]
    if t:
        texts[name[c]] = t

labels_all = sorted(name.values())
labels = [l for l in labels_all if l in texts]
print(f"{len(labels)} of {len(labels_all)} classes have text for mode '{MODE}'")
print("dropped:", [l for l in labels_all if l not in texts])

# ---- 2. BERT ----
tok = AutoTokenizer.from_pretrained("bert-base-uncased")
model = AutoModel.from_pretrained("bert-base-uncased", output_hidden_states=True)
model.eval()

def embed(text):
    inputs = tok(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        out = model(**inputs)
    return np.stack([h[0, 1:-1].mean(dim=0).numpy() for h in out.hidden_states])

# several texts per class: embed each, then average
X = np.stack([np.mean([embed(t) for t in texts[l]], axis=0) for l in labels])
tag = f"{MODE}{'_noasfor' if DROP_AS_FOR else ''}"
np.save(f"bfo_bert_{tag}_activations.npy", X)
json.dump(labels, open(f"bfo_{tag}_labels.json", "w"))
print("activations shape:", X.shape)

# ---- 3. Top-level branch (answer key for label colors) ----
parent = {}
for c in classes:
    for p in g.objects(c, RDFS.subClassOf):
        if p in name:
            parent[name[c]] = name[p]

def branch(n):
    while n in parent and parent[n] != "entity":
        n = parent[n]
    return n

colors = {"continuant": "tab:blue", "occurrent": "tab:red", "entity": "black"}
legend = [Patch(color=c, label=b) for b, c in colors.items()]

# ---- 4. One dendrogram per layer ----
for layer in range(X.shape[1]):
    Z = linkage(X[:, layer, :], method="single", metric=METRIC)
    fig, ax = plt.subplots(figsize=(8, 10))
    dendrogram(Z, labels=labels, orientation="right", ax=ax,
               color_threshold=0, above_threshold_color="gray")
    for t in ax.get_ymajorticklabels():
        t.set_color(colors.get(branch(t.get_text()), "gray"))
    ax.set_title(f"BERT {tag}, layer {layer} ({METRIC}, single linkage)")
    ax.legend(handles=legend, loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{OUTDIR}/layer_{layer:02d}.png", dpi=150)
    plt.close(fig)

print(f"Saved figures to {OUTDIR}/")