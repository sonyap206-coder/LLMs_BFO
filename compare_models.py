"""
Compare results across models.

Run this in the folder that holds the results_* folders, after bfo_model_alignment.py
has been run for two or more models (each run writes run_settings.json and summary_all_modes.csv).

Writes:
  models_settings_table.csv        one row per run: model, layers, dimension, pooling, linkage, library versions
  models_comparison_table.csv      one row per run and text mode: layer 0, last layer, best layer
                                   (and its relative depth), mean over layers
  models_comparison_by_depth.png   mean discrepancy against relative depth (layer / last layer),
                                   one line per run, one panel per text mode
Relative depth lets models with different numbers of layers be compared on one axis.
"""
import glob, json, math, os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

runs = []
for d in sorted(glob.glob("results_*")):
    sj, sc = os.path.join(d, "run_settings.json"), os.path.join(d, "summary_all_modes.csv")
    if os.path.exists(sj) and os.path.exists(sc):
        runs.append((d[len("results_"):], json.load(open(sj)), pd.read_csv(sc)))
if not runs:
    raise SystemExit("No results_* folders with run_settings.json and summary_all_modes.csv were found.")

settings_rows, table_rows = [], []
for name, st, df in runs:
    settings_rows.append({
        "run": name, "model": st["model"], "pooling": st["pooling"],
        "linkage_method": st["linkage_method"], "linkage_metric": st["linkage_metric"],
        "order_metric": st["order_metric"], "transformer_layers": st["n_transformer_layers"],
        "hidden_dim": st["hidden_dim"], "bfo_diameter": st["bfo_diameter"],
        "torch": st["libraries"].get("torch"), "transformers": st["libraries"].get("transformers"),
        "run_time": st["run_time"]})
    last = st["n_transformer_layers"]
    for mode, d in df.groupby("mode", sort=False):
        d = d.reset_index(drop=True)
        best = d.mean_pair_delta.idxmin()
        table_rows.append({
            "run": name, "mode": mode, "n_classes": d.n_classes.iloc[0],
            "layer0": d.mean_pair_delta.iloc[0], "last_layer": d.mean_pair_delta.iloc[-1],
            "best_layer": int(d.layer.iloc[best]), "best_relative_depth": d.layer.iloc[best] / last,
            "best_value": d.mean_pair_delta.iloc[best], "mean_over_layers": d.mean_pair_delta.mean()})

pd.DataFrame(settings_rows).to_csv("models_settings_table.csv", index=False)
table = pd.DataFrame(table_rows)
table.to_csv("models_comparison_table.csv", index=False)
print(table.round(4).to_string(index=False))

modes = list(dict.fromkeys(table["mode"]))
ncols = 2
nrows = math.ceil(len(modes) / ncols)
fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4 * nrows), squeeze=False, sharey=True)
for ax, mode in zip(axes.ravel(), modes):
    for name, st, df in runs:
        d = df[df["mode"] == mode]
        if len(d):
            ax.plot(d.layer / st["n_transformer_layers"], d.mean_pair_delta, "o-", label=name)
    ax.set_title(mode)
    ax.set_xlabel("relative depth (0 = embeddings, 1 = last layer)")
    ax.set_ylabel("mean pair discrepancy")
    ax.legend(fontsize=7)
for ax in axes.ravel()[len(modes):]:
    ax.axis("off")
fig.tight_layout()
fig.savefig("models_comparison_by_depth.png", dpi=150)
print("saved models_settings_table.csv, models_comparison_table.csv, models_comparison_by_depth.png")
