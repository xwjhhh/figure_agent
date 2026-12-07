"""Fixed concept taxonomy: what an element *is about* (image, latent tensor, ...).

It is the key that connects human figures to new plans. B1 labels each element of a
human figure with a concept (by the vision model, from this closed list); after
planning, ``tag`` labels the planner's elements deterministically from their text.
An asset learned for concept "image" can then be used for any planned element that
is about images. The taxonomy is part of the fixed harness.
"""

from __future__ import annotations

import re

# concept -> keywords (lower case; multi-word phrases count double)
CONCEPTS: dict[str, tuple[str, ...]] = {
    "image": ("image", "images", "photo", "photos", "picture", "pictures", "rgb", "pixel",
              "pixels", "camera", "img", "frame", "patch", "patches", "visual input"),
    "video": ("video", "videos", "clip", "clips", "frames", "temporal"),
    "text": ("text", "sentence", "sentences", "prompt", "prompts", "caption", "instruction",
             "query", "question", "answer", "document", "documents", "paper", "article", "report"),
    "tokens": ("token", "tokens", "sequence", "embedding", "embeddings", "vocabulary", "word"),
    "tensor": ("feature", "features", "feature map", "tensor", "latent", "latents", "hidden",
               "activation", "activations", "representation", "representations", "vector"),
    "distribution": ("distribution", "density", "gaussian", "probability", "posterior", "prior",
                     "likelihood", "noise", "sampling", "sampled", "mixture"),
    "graph": ("graph", "graphs", "node", "nodes", "gnn", "knowledge graph", "tree", "relation"),
    "point_cloud": ("point cloud", "mesh", "3d", "voxel", "voxels", "depth", "scene"),
    "database": ("database", "db", "memory", "storage", "cache", "library", "bank", "index",
                 "retrieval", "repository"),
    "dataset": ("dataset", "datasets", "data", "corpus", "benchmark", "training data", "samples"),
    "network": ("network", "encoder", "decoder", "transformer", "backbone", "layer", "layers",
                "cnn", "mlp", "unet", "u-net", "vit", "head", "module", "model"),
    "llm": ("llm", "llms", "language model", "gpt", "vlm", "mllm", "chatbot"),
    "agent": ("agent", "agents", "policy", "planner", "actor", "reasoner", "solver"),
    "human": ("human", "user", "users", "annotator", "annotators", "expert", "experts", "person"),
    "tool": ("tool", "tools", "api", "search engine", "calculator", "interpreter", "environment",
             "simulator", "robot", "web"),
    "code": ("code", "program", "programs", "script", "function", "svg", "python"),
    "loss": ("loss", "losses", "objective", "reward", "kl", "penalty", "gradient", "gradients"),
    "chart": ("score", "scores", "metric", "metrics", "plot", "curve", "accuracy", "evaluation",
              "result", "results", "chart"),
    "molecule": ("molecule", "molecules", "protein", "proteins", "atom", "atoms", "drug", "dna",
                 "rna", "cell", "cells", "gene", "genes"),
    "audio": ("audio", "speech", "waveform", "spectrogram", "sound", "voice"),
    "operation": ("concat", "concatenate", "concatenation", "add", "sum", "multiply", "product",
                  "softmax", "pooling", "+", "×", "⊕", "⊗"),
}
CONCEPT_NAMES = tuple(CONCEPTS) + ("other",)

# words that appear in many labels; they count half
GENERIC = {"model", "data", "samples", "result", "results", "feature", "features", "module",
           "frame", "head", "vector", "scene", "index"}
# tie-break order: more specific concepts first
PRIORITY = ("llm", "agent", "human", "tool", "molecule", "audio", "video", "image",
            "point_cloud", "graph", "distribution", "tokens", "code", "chart", "loss", "database",
            "text", "tensor", "dataset", "network", "operation")

_word = re.compile(r"[a-z0-9\-\+×⊕⊗]+")


def _phrases(label: str) -> set[str]:
    words = _word.findall(label.lower())
    out = set(words)
    for n in (2, 3):
        out |= {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}
    return out


def scores(label: str) -> dict[str, float]:
    ph = _phrases(label or "")
    out: dict[str, float] = {}
    for c, kws in CONCEPTS.items():
        s = 0.0
        for k in kws:
            if k in ph:
                s += 2.0 if " " in k else (0.5 if k in GENERIC else 1.0)
        if s:
            out[c] = s
    return out


def tag(label: str, etype: str = "", role: str = "") -> str:
    """Concept of a planned element from its label (deterministic)."""
    sc = scores(label)
    if not sc:
        if etype == "op":
            return "operation"
        if role == "loss":
            return "loss"
        return "other"
    best = max(sc.values())
    tied = [c for c in PRIORITY if sc.get(c) == best]
    return tied[0]
