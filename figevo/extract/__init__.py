"""B1: learning shapes and styles from human-drawn figures (no edit signal).

colors.py     deterministic palette extraction (CIELAB k-means), role assignment,
              palette distance
verify.py     deterministic shape verification: silhouette of a crop vs the shape
inventory.py  vision-model inventory of a human figure (shapes as data, elements,
              style form, unsupported structures)
aggregate.py  cross-paper merging: styles (deduplicated), shapes, conventions
tfidf.py      paper similarity used to pick a style for a new paper
run.py        per-paper extraction with caching
"""
