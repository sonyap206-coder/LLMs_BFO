"""
BFO alignment for any Hugging Face model (default: Pythia-70m).

Pipeline, for each text mode (label, definition, example, example_noasfor):
  1. Embed the text of every BFO class at every layer (layer 0 = embedding layer).
  2. Single-linkage clustering -> one dendrogram per layer.
  3. Order-metric distance discrepancy (Joslyn & Hogan, HAIS 2010) between each
     dendrogram and the BFO hierarchy.

Outputs (in results_<model>/<mode>/):
  pair_discrepancies_all_layers.csv   every class pair at every layer
  summary_by_layer.csv                mean / total discrepancy per layer
  per_class_delta_by_layer.csv        average discrepancy of each class per layer
  pairwise_misalignment_mean.csv      BFO + all layers, each vs each (symmetric, zero diagonal)
  pairwise_misalignment_total.csv     same table with summed discrepancies
  figures: dendrograms/layer_XX.png, misalignment_by_layer.png,
           per_class_delta_heatmap.png, pairwise_misalignment_table.png
and, across modes (in results_<model>/):
  summary_all_modes.csv, summary_overview.csv, mean_discrepancy_by_layer_all_modes.png,
  run_settings.json (every setting and library version used for the run)

Run, from the folder that holds bfo-core.owl:
  python bfo_model_alignment.py                                  # Pythia-70m, all four modes
  python bfo_model_alignment.py --model EleutherAI/pythia-160m
  python bfo_model_alignment.py --model bert-base-uncased        # also works for BERT-style models
"""
import argparse, json, os, re
from datetime import datetime
from importlib.metadata import version, PackageNotFoundError
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import linkage, dendrogram
from rdflib import Graph, RDF, RDFS, OWL, URIRef
from rdflib.namespace import SKOS

OWL_FILE = "bfo-core.owl"
LINKAGE_METHOD = "single"
ORDER_METRIC = "upper"        # "upper" = d_u (uses up-sets); "lower" = d_l (degenerate on trees, see notes)
MAX_LEN = 512                 # max tokens per text
ALL_MODES = ["label", "definition", "example", "example_noasfor"]


# ====================== 1. text and hierarchy from the OWL file ======================
def clean(t):
    return re.sub(r"^\(Elucidation\)\s*", "", t.strip())


def class_texts(g, mode):
    """{class label: [texts]} for one mode; classes with no text in that mode are left out."""
    classes = [c for c in g.subjects(RDF.type, OWL.Class)
               if isinstance(c, URIRef) and g.value(c, RDFS.label) is not None]
    name = {c: str(g.value(c, RDFS.label)) for c in classes}
    texts = {}
    for c in classes:
        if mode == "label":
            t = [name[c]]
        elif mode == "definition":
            t = [clean(str(o)) for o in g.objects(c, SKOS.definition)]
        else:  # "example" or "example_noasfor"
            t = [str(o).strip() for o in g.objects(c, SKOS.example)]
            if mode == "example_noasfor":
                t = [x for x in t if not x.lower().startswith("as for")]
        if t:
            texts[name[c]] = t
    return texts


def load_bfo_parents(g):
    classes = [c for c in g.subjects(RDF.type, OWL.Class)
               if isinstance(c, URIRef) and g.value(c, RDFS.label) is not None]
    name = {c: str(g.value(c, RDFS.label)) for c in classes}
    parents = {name[c]: set() for c in classes}
    for c in classes:
        for p in g.objects(c, RDFS.subClassOf):
            if p in name:
                parents[name[c]].add(name[p])
    return parents


# ====================== 2. embeddings ======================
def load_model(model_name, device):
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, output_hidden_states=True)
    model.to(device).eval()
    return tok, model


def embed_one(tok, model, text, pooling, device):
    """-> (n_layers + 1, hidden_dim); entry 0 is the embedding layer."""
    import torch
    enc = tok(text, return_tensors="pt", truncation=True, max_length=MAX_LEN,
              add_special_tokens=False).to(device)      # no [CLS]/[SEP]/BOS, so BERT-style and GPT-style models are treated alike
    with torch.no_grad():
        out = model(**enc)
    hs = torch.stack(out.hidden_states)[:, 0]            # (layers + 1, tokens, dim)
    v = hs.mean(dim=1) if pooling == "mean" else hs[:, -1, :]
    return v.float().cpu().numpy()


def get_embeddings(mode, labels, texts, args, out_dir, short):
    act_file = os.path.join(out_dir, f"{short}_{mode}_activations.npy")
    lab_file = os.path.join(out_dir, f"{short}_{mode}_labels.json")
    if os.path.exists(act_file) and os.path.exists(lab_file) and not args.recompute:
        print(f"  using saved embeddings ({act_file})")
        return np.load(act_file), json.load(open(lab_file))
    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if not hasattr(get_embeddings, "_model"):
        print(f"  loading {args.model} on {device}")
        get_embeddings._model = load_model(args.model, device)
    tok, model = get_embeddings._model
    X = []
    for i, l in enumerate(labels):
        X.append(np.mean([embed_one(tok, model, t, args.pooling, device) for t in texts[l]], axis=0))
        print(f"  embedded {i + 1}/{len(labels)}", end="\r")
    X = np.stack(X)                                      # (n_classes, n_layers + 1, dim)
    np.save(act_file, X)
    json.dump(labels, open(lab_file, "w"))
    print(f"  activations shape: {X.shape}          ")
    return X, labels


# ====================== 3. posets and order metrics ======================
class Poset:
    """
    Finite hierarchy given as {node: set of parents}; root at the top, a <= b means b is an ancestor of a.
    up[a] = a and everything above it, down[a] = a and everything below it.
    A virtual bottom node is added only for the lower metric.
    """
    BOTTOM = "__0__"

    def __init__(self, parents, add_bottom=False):
        nodes = set(parents) | {p for ps in parents.values() for p in ps}
        self.parents = {n: set(parents.get(n, ())) for n in nodes}
        self.nodes = sorted(nodes, key=str)
        self.up = {}

        def ups(n):
            if n not in self.up:
                s = {n}
                for p in self.parents[n]:
                    s |= ups(p)
                self.up[n] = s
            return self.up[n]
        for n in self.nodes:
            ups(n)
        self.down = {n: {n} for n in self.nodes}
        for n in self.nodes:
            for a in self.up[n]:
                self.down[a].add(n)
        if add_bottom:
            for n in self.nodes:
                self.down[n].add(self.BOTTOM)
            self.down[self.BOTTOM] = {self.BOTTOM}
            self.up[self.BOTTOM] = set(self.nodes) | {self.BOTTOM}
            self.nodes = self.nodes + [self.BOTTOM]

    def roots(self):
        return [n for n in self.nodes if not self.parents.get(n)]

    def dist(self, a, b, kind):
        if kind == "upper":     # |up a| + |up b| - 2 |up a  intersect  up b|
            ua, ub = self.up[a], self.up[b]
            return len(ua) + len(ub) - 2 * len(ua & ub)
        da, db = self.down[a], self.down[b]     # lower: |down a| + |down b| - 2 max |down c|
        return len(da) + len(db) - 2 * max(len(self.down[c]) for c in da & db)

    def normalized_matrix(self, kind):
        n = len(self.nodes)
        M = np.zeros((n, n))
        for i, a in enumerate(self.nodes):
            for j in range(i + 1, n):
                M[i, j] = M[j, i] = self.dist(a, self.nodes[j], kind)
        return M / M.max(), M.max()


def selftest():
    """The paper's 3-cube (Fig. 6 / Table 1)."""
    cube = {"A": set(), "B": {"A"}, "C": {"A"}, "D": {"A"},
            "E": {"B", "C"}, "F": {"B", "D"}, "G": {"C", "D"}, "H": {"E", "F", "G"}}
    P = Poset(cube)
    assert P.dist("B", "G", "upper") == 4 and P.dist("A", "H", "upper") == 7
    assert sum(P.dist(a, b, "upper") for i, a in enumerate(P.nodes) for b in P.nodes[i + 1:]) == 91


def dendrogram_parents(Z, n):
    """scipy linkage -> {node: {parent}}; leaves are 0..n-1, internal nodes n..2n-2."""
    parents = {i: set() for i in range(2 * n - 1)}
    for k, row in enumerate(Z):
        parents[int(row[0])].add(n + k)
        parents[int(row[1])].add(n + k)
    return parents


# ====================== 4. one mode: dendrograms, discrepancies, tables, figures ======================
def branch_of(bfo, label, root):
    cur = label
    while True:
        ps = bfo.parents.get(cur)
        if not ps:
            return cur
        p = sorted(ps)[0]
        if p == root:
            return cur
        cur = p


def analyse_mode(mode, X, labels, bfo, DP_full, args, out_dir, short):
    mode_dir = os.path.join(out_dir, mode)
    os.makedirs(os.path.join(mode_dir, "dendrograms"), exist_ok=True)
    n, n_states, _ = X.shape
    iu = np.triu_indices(n, 1)
    idx = [bfo.nodes.index(l) for l in labels]
    DP = DP_full[np.ix_(idx, idx)]                        # BFO distances between the anchors

    root = bfo.roots()[0]
    colors = {"continuant": "tab:blue", "occurrent": "tab:red", root: "black"}
    legend = [Patch(color=c, label=b) for b, c in colors.items()]

    pair_rows, summary_rows, per_class = [], [], {}
    mats = {"BFO": DP}
    for layer in range(n_states):
        Z = linkage(X[:, layer, :], method=LINKAGE_METHOD, metric=args.linkage_metric)
        dend = Poset(dendrogram_parents(Z, n), add_bottom=(ORDER_METRIC == "lower"))
        DQ_full, diam_Q = dend.normalized_matrix(ORDER_METRIC)
        pos = [dend.nodes.index(i) for i in range(n)]     # leaf i <-> labels[i]
        DQ = DQ_full[np.ix_(pos, pos)]
        mats[f"L{layer}"] = DQ

        delta = np.abs(DP - DQ)
        per_node = delta.sum(axis=1)                      # delta_f(a), eq. 8
        pair_rows.append(pd.DataFrame({
            "layer": layer,
            "class_a": [labels[i] for i in iu[0]], "class_b": [labels[j] for j in iu[1]],
            "bfo_distance": DP[iu], "dendrogram_distance": DQ[iu], "discrepancy": delta[iu]}))
        summary_rows.append({
            "layer": layer, "n_classes": n, "n_pairs": len(iu[0]),
            "mean_pair_delta": delta[iu].mean(),
            "total_pairs_delta": delta[iu].sum(),         # each unordered pair once
            "total_eq8": per_node.sum(),                  # paper's eq. 8: each pair counted twice
            "dendrogram_diameter": diam_Q})
        per_class[layer] = per_node / (n - 1)
        print(f"  layer {layer:2d}: mean discrepancy = {delta[iu].mean():.4f}")

        fig, ax = plt.subplots(figsize=(8, 10))           # dendrogram figure, labels colored by BFO branch
        dendrogram(Z, labels=labels, orientation="right", ax=ax,
                   color_threshold=0, above_threshold_color="gray")
        for t in ax.get_ymajorticklabels():
            t.set_color(colors.get(branch_of(bfo, t.get_text(), root), "gray"))
        ax.set_title(f"{short} {mode}, layer {layer} ({args.linkage_metric}, {LINKAGE_METHOD} linkage)")
        ax.legend(handles=legend, loc="lower right")
        fig.tight_layout()
        fig.savefig(os.path.join(mode_dir, "dendrograms", f"layer_{layer:02d}.png"), dpi=150)
        plt.close(fig)

    pd.concat(pair_rows).to_csv(os.path.join(mode_dir, "pair_discrepancies_all_layers.csv"), index=False)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(os.path.join(mode_dir, "summary_by_layer.csv"), index=False)
    per_class_df = pd.DataFrame(per_class, index=labels)
    per_class_df.to_csv(os.path.join(mode_dir, "per_class_delta_by_layer.csv"))

    names = list(mats)                                    # BFO + every layer, each vs each
    T = pd.DataFrame(0.0, index=names, columns=names)
    for a in names:
        for b in names:
            T.loc[a, b] = np.abs(mats[a] - mats[b])[iu].mean()
    T.to_csv(os.path.join(mode_dir, "pairwise_misalignment_mean.csv"))
    (T * len(iu[0])).to_csv(os.path.join(mode_dir, "pairwise_misalignment_total.csv"))

    fig, ax = plt.subplots(figsize=(7, 4))                # mean discrepancy by layer
    ax.plot(summary.layer, summary.mean_pair_delta, "o-")
    ax.set_xlabel("layer (0 = embeddings)")
    ax.set_ylabel("mean pair discrepancy (lower = closer to BFO)")
    ax.set_title(f"{short}, {mode}: {ORDER_METRIC} order metric")
    fig.tight_layout()
    fig.savefig(os.path.join(mode_dir, "misalignment_by_layer.png"), dpi=150)
    plt.close(fig)

    order = per_class_df.mean(axis=1).sort_values().index  # per-class heatmap
    fig, ax = plt.subplots(figsize=(8, 10))
    im = ax.imshow(per_class_df.loc[order].values, aspect="auto", cmap="viridis")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=7)
    ax.set_xlabel("layer")
    ax.set_title("average discrepancy per class")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(os.path.join(mode_dir, "per_class_delta_heatmap.png"), dpi=150)
    plt.close(fig)

    fs = max(5, 9 - 0.2 * len(names))                     # BFO + layers table heatmap
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(T.values, cmap="viridis")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=90)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{T.values[i, j]:.2f}", ha="center", va="center", fontsize=fs, color="white")
    ax.set_title(f"{short}, {mode}: pairwise misalignment")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(os.path.join(mode_dir, "pairwise_misalignment_table.png"), dpi=150)
    plt.close(fig)
    return summary


# ====================== 4b. record the settings of this run ======================
def write_settings(args, out_dir, n_bfo_nodes, bfo_diameter, sources, class_counts, n_states, dim):
    libs = {}
    for pkg in ["torch", "transformers", "numpy", "scipy", "pandas", "rdflib"]:
        try:
            libs[pkg] = version(pkg)
        except PackageNotFoundError:
            libs[pkg] = None
    settings = {
        "model": args.model,
        "pooling": args.pooling,
        "special_tokens_added": False,
        "max_tokens": MAX_LEN,
        "linkage_method": LINKAGE_METHOD,
        "linkage_metric": args.linkage_metric,
        "order_metric": ORDER_METRIC,
        "owl_file": OWL_FILE,
        "bfo_nodes": n_bfo_nodes,
        "bfo_diameter": bfo_diameter,
        "n_hidden_states": n_states,          # includes layer 0 (the embedding layer)
        "n_transformer_layers": n_states - 1,
        "hidden_dim": dim,
        "modes": args.modes,
        "classes_per_mode": class_counts,
        "embeddings_source": sources,         # computed in this run, or loaded from a saved file
        "libraries": libs,
        "run_time": datetime.now().isoformat(timespec="seconds"),
    }
    json.dump(settings, open(os.path.join(out_dir, "run_settings.json"), "w"), indent=2)


# ====================== 5. main ======================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-70m")
    ap.add_argument("--modes", nargs="+", default=ALL_MODES, choices=ALL_MODES)
    ap.add_argument("--pooling", choices=["mean", "last"], default="mean",
                    help="mean over tokens (as in the BERT runs) or the last token (natural for decoder models)")
    ap.add_argument("--linkage-metric", dest="linkage_metric", default="euclidean")
    ap.add_argument("--device", default=None)
    ap.add_argument("--recompute", action="store_true", help="re-embed even if saved activations exist")
    args = ap.parse_args()

    selftest()
    short = args.model.replace("/", "_")
    suffix = ""                                  # non-default settings get their own folder
    if args.pooling != "mean":
        suffix += f"_{args.pooling}"
    if args.linkage_metric != "euclidean":
        suffix += f"_{args.linkage_metric}"
    out_dir = f"results_{short}{suffix}"
    os.makedirs(out_dir, exist_ok=True)

    g = Graph()
    g.parse(OWL_FILE, format="xml")
    bfo = Poset(load_bfo_parents(g), add_bottom=(ORDER_METRIC == "lower"))
    DP_full, diam_P = bfo.normalized_matrix(ORDER_METRIC)
    print(f"BFO poset: {len(bfo.nodes)} nodes, roots = {bfo.roots()}, diameter = {diam_P:.0f}")

    all_summ, sources, class_counts = [], {}, {}
    for mode in args.modes:
        print(f"\n=== {args.model}: {mode} ===")
        texts = class_texts(g, mode)
        labels = sorted(texts)
        print(f"  {len(labels)} classes have text in this mode")
        cached = (os.path.exists(os.path.join(out_dir, f"{short}_{mode}_activations.npy"))
                  and not args.recompute)
        X, labels = get_embeddings(mode, labels, texts, args, out_dir, short)
        sources[mode] = "loaded from saved file" if cached else "computed in this run"
        class_counts[mode] = len(labels)
        n_states, dim = X.shape[1], X.shape[2]
        missing = [l for l in labels if l not in bfo.nodes]
        assert not missing, f"labels not found in the OWL file: {missing}"
        s = analyse_mode(mode, X, labels, bfo, DP_full, args, out_dir, short)
        s.insert(0, "mode", mode)
        all_summ.append(s)

    S = pd.concat(all_summ)
    S[["mode", "layer", "n_classes", "mean_pair_delta", "total_pairs_delta"]].to_csv(
        os.path.join(out_dir, "summary_all_modes.csv"), index=False)
    rows = []
    for mode, d in S.groupby("mode", sort=False):
        d = d.reset_index(drop=True)
        best = d.mean_pair_delta.idxmin()
        rows.append({"mode": mode, "n_classes": d.n_classes.iloc[0],
                     "layer0": d.mean_pair_delta.iloc[0], "last_layer": d.mean_pair_delta.iloc[-1],
                     "best_layer": int(d.layer.iloc[best]), "best_value": d.mean_pair_delta.iloc[best],
                     "mean_over_layers": d.mean_pair_delta.mean()})
    overview = pd.DataFrame(rows).set_index("mode")
    overview.to_csv(os.path.join(out_dir, "summary_overview.csv"))
    print("\n", overview.round(4).to_string())

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for mode, d in S.groupby("mode"):
        ax.plot(d.layer, d.mean_pair_delta, "o-", label=mode)
    ax.set_xlabel("layer (0 = embeddings)")
    ax.set_ylabel("mean pair discrepancy (lower = closer to BFO)")
    ax.set_title(f"{short}: {ORDER_METRIC} order metric")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "mean_discrepancy_by_layer_all_modes.png"), dpi=150)
    plt.close(fig)
    write_settings(args, out_dir, len(bfo.nodes), diam_P, sources, class_counts, n_states, dim)
    print(f"\nsaved to {out_dir}/")


if __name__ == "__main__":
    main()
