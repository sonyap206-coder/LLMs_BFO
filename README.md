# LLMs_BFO
Exploratory code that compares embedding cluster with the BFO
> **Status:** early exploration. No formal experiments or results yet.

## Idea

Ontology-embedding work usually goes from ontology to vector space. This
project goes the other way: take a pretrained LLM, give it the English name
of each BFO class with no system prompt or template, extract activations
(e.g. first attention layer or final layer), and ask whether the BFO order
structure shows up in them.

## Approach

**Phase 1 (current): single-linkage clustering**
1. Embed BFO class names and extract activations from a chosen layer.
2. Run single-linkage clustering (SLC), motivated by Carlsson & Mémoli's
   axioms for clustering, and inspect the resulting dendrograms.
3. Compare the dendrograms to the BFO hierarchy, initially by eye, later
   with order metrics (Joslyn & Hogan, *Order Metrics for Semantic Knowledge
   Systems*, HAIS 2010).

**Phase 2 (planned): Formal Concept Analysis**
- Treat the activations as a relation matrix and build concept lattices.
- Handle thresholding with a filtration (Dowker complexes and persistent
  homology) instead of a single cutoff.
- Compare recovered lattices to the BFO lattice.

## Open questions

- Does the recovered structure depend on model, layer, or distance measure?
- How well does SLC recover BFO's top-level splits versus finer distinctions?
- Is a persistence-based approach needed to avoid arbitrary thresholds?

## Repo contents

Notebooks and scripts here are exploratory and may change or break.
