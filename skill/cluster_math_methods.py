"""Reproducible curator-only MATH candidate clustering; not a validated skill bank."""

import collections
import csv
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
from datasets import Dataset
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/skill/clustering"
OUT.mkdir(parents=True, exist_ok=True)
rev = "21a5633873b6a120296cce3e2df9d5550074f4a3"
# Minimum pairwise similarity within a cluster; the only threshold used for the clusters.
THRESHOLD = 0.45


def pid(s):
    """Return a 16-hex-digit ID hashed from whitespace-normalized problem text."""
    return hashlib.sha256(" ".join(s.split()).encode()).hexdigest()[:16]


flags = json.loads((ROOT / "data/skills/clustering_flags.json").read_text())
math500 = flags["math500_number"]
seen480 = set(flags["seen_skill_generation_480"])
seen475 = set(flags["seen_frozen_sft475"])
rows = []
byid = {}
duplicates = []
cache = Path.home() / ".cache/huggingface/datasets/EleutherAI___hendrycks_math"
for path in sorted(cache.glob(f"*/0.0.0/{rev}/*.arrow")):
    subject = path.parts[-4]
    split = path.stem.split("-")[-1]
    for line, r in enumerate(Dataset.from_file(str(path)), 1):
        id = pid(r["problem"])
        loc = f"{subject}/{split}#{line}"
        if id in byid:
            duplicates.append(
                {"problem_id": id, "duplicate_source": loc, "retained_source": byid[id]["source"]}
            )
            continue
        obj = dict(
            problem_id=id,
            source=loc,
            subject=subject,
            original_split=split,
            source_row=line,
            level=r["level"],
            problem=r["problem"],
            solution=r["solution"],
            math500_number=math500.get(id),
            seen_skill_generation_480=id in seen480,
            seen_frozen_sft475=id in seen475,
        )
        byid[id] = obj
        rows.append(obj)
if not rows:
    raise RuntimeError("Get the original hendrycks_math Arrow shards before running clustering.")


# Shared template flags are useful for reviewing near-duplicate transfer claims.
def norm(s):
    """Lowercase text, replace diagrams and numbers with placeholders, and collapse spaces."""
    s = re.sub(r"\[asy\].*?\[/asy\]", " DIAGRAM ", s, flags=re.S)
    s = re.sub(r"\d+(?:\.\d+)?", " NUM ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


templates = collections.Counter(norm(r["problem"]) for r in rows)
for r in rows:
    r["numeric_template_count"] = templates[norm(r["problem"])]
qvec = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.8,
    sublinear_tf=True,
    token_pattern=r"(?u)\b[a-zA-Z_]{2,}\b|[+*/^=<>]",
    max_features=65000,
)
svec = TfidfVectorizer(
    ngram_range=(1, 2), min_df=3, max_df=0.7, sublinear_tf=True, max_features=65000
)
Q = qvec.fit_transform([norm(r["problem"]) for r in rows])
S = svec.fit_transform([norm(r["solution"]) for r in rows])
X = hstack([math.sqrt(0.6) * Q, math.sqrt(0.4) * S], format="csr")
# Both blocks L2-normalized: combined dot product is .6 question + .4 solution.
nn = NearestNeighbors(n_neighbors=45, metric="cosine", algorithm="brute", n_jobs=2).fit(X)
dist, idx = nn.kneighbors(X)
sim = 1 - dist


# Restrict clustering to broad subject; all rows assigned, including singletons.
def cluster(threshold):
    """Greedily form same-subject groups of up to five rows, all pairs at or above threshold.

    Seeds are taken in order of how many neighbors reach the threshold; candidates come from
    the seed's 45 nearest neighbors, and rows left unmatched become singletons.
    """
    used = set()
    groups = []
    order = sorted(
        range(len(rows)), key=lambda i: (-sum(sim[i] >= threshold), rows[i]["problem_id"])
    )
    for i in order:
        if i in used:
            continue
        group = [i]
        for score, j in zip(sim[i], idx[i], strict=True):
            j = int(j)
            if score < threshold:
                break
            if j in used or j == i or rows[j]["subject"] != rows[i]["subject"]:
                continue
            if min(float(X[j].multiply(X[k]).sum()) for k in group) >= threshold:
                group.append(j)
            if len(group) == 5:
                break
        used.update(group)
        groups.append(group)
    return groups


chosen = cluster(THRESHOLD)
records = []
assign = []
for no, g in enumerate(chosen, 1):
    cid = f"C{no:04d}"
    terms = np.asarray(qvec.get_feature_names_out())
    mean = np.asarray(Q[g].mean(axis=0)).ravel()
    keywords = terms[mean.argsort()[-8:][::-1]].tolist()
    scores = [float(X[a].multiply(X[b]).sum()) for k, a in enumerate(g) for b in g[k + 1 :]]
    record = dict(
        cluster_id=cid,
        size=len(g),
        subject=rows[g[0]]["subject"],
        keywords=keywords,
        min_pair_similarity=min(scores) if scores else None,
        review_status="pending_mathematical_review",
        problem_ids=[rows[i]["problem_id"] for i in g],
        prior_exposure_count=sum(
            rows[i]["seen_skill_generation_480"] or rows[i]["seen_frozen_sft475"] for i in g
        ),
        numeric_template_only=len({norm(rows[i]["problem"]) for i in g}) == 1 and len(g) > 1,
    )
    records.append(record)
    for i in g:
        assign.append(dict(rows[i], cluster_id=cid, cluster_size=len(g)))
outputs = [
    ("assignments.jsonl", assign),
    ("clusters.jsonl", records),
    ("duplicates.jsonl", duplicates),
]
for name, data in outputs:
    (OUT / name).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in data))
summary = dict(
    raw_count=len(rows) + len(duplicates),
    unique_count=len(rows),
    duplicates=len(duplicates),
    math500_matched=sum(r["math500_number"] is not None for r in rows),
    source_counts=dict(collections.Counter(r["original_split"] for r in rows)),
    subject_counts=dict(collections.Counter(r["subject"] for r in rows)),
    selected_threshold=THRESHOLD,
    method=(
        "Curator-only question(.6)+reference-solution(.4) lexical TF-IDF; "
        "greedy complete-link minimum similarity; max5; no forced filling. "
        "Semantic and applicability review pending."
    ),
    split_status="No train/test assignment made; user selects 20% after cluster review.",
    validity=(
        "Solution text used only for dataset construction, never student prompts. "
        "These are in-family transfer candidates, not certified same-skill groups. "
        "Numeric-template duplicates flagged. Previously trained questions flagged."
    ),
)
(OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
with (OUT / "cluster_index.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "cluster",
            "size",
            "subject",
            "min_similarity",
            "prior_exposure",
            "numeric_template_only",
            "keywords",
            "problem_ids",
        ]
    )
    for r in records:
        w.writerow(
            [
                r["cluster_id"],
                r["size"],
                r["subject"],
                r["min_pair_similarity"],
                r["prior_exposure_count"],
                r["numeric_template_only"],
                "; ".join(r["keywords"]),
                "; ".join(r["problem_ids"]),
            ]
        )
assert len(assign) == len(rows) == len({r["problem_id"] for r in assign})
print(json.dumps(summary, ensure_ascii=False, indent=2))
