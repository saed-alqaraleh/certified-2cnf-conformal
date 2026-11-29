"""Pinned language-data preparation operators from the original research implementations."""
import csv
import hashlib
import json
import os
import platform
import random
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from .evaluation import _goe_bundle, _red_bundle, subset_bundle

TRAIN_URL = "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/train.tsv"
RAW_URLS = [f"https://storage.googleapis.com/gresearch/goemotions/data/full_dataset/goemotions_{i}.csv" for i in (1,2,3)]
README_URL = "https://github.com/google-research/google-research/blob/master/goemotions/README.md"
LABEL_NAMES = ("admiration amusement anger annoyance approval caring confusion curiosity desire disappointment disapproval disgust embarrassment excitement fear gratitude grief joy love nervousness optimism pride realization relief remorse sadness surprise neutral").split()
LOGFILE = None

def fetch_file(url, path, ctx):
    # Local files have been checked against frozen SHA-256 hashes by the entry point.
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p.name)
    return {"url":url,"sha256":sha_file(p),"bytes":p.stat().st_size,"cached":True}

class BudgetStop(RuntimeError):
    pass

def atomic_bytes(path, data):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    q = p.with_name(p.name + ".part")
    q.write_bytes(data)
    os.replace(q, p)

def write_json(p, x):
    atomic_bytes(p, json.dumps(x, ensure_ascii=False, indent=2, sort_keys=True, default=str).encode("utf8"))

def read_json(p):
    return json.loads(Path(p).read_text("utf8"))

def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()

def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), default=str)

def fingerprint(x):
    return sha_bytes(canonical(x).encode("utf8"))

def norm_text(s):
    return " ".join(unicodedata.normalize("NFKC", str(s)).casefold().split())

def tlog(msg):
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    line = f"[{stamp}] {msg}"
    print(line, flush=True)
    if LOGFILE is not None:
        with open(LOGFILE, "a", encoding="utf8") as h:
            h.write(line + "\n")

def bool_value(x):
    s = str(x).strip().lower()
    if s in ("1", "true", "t", "yes"):
        return 1
    if s in ("0", "false", "f", "no"):
        return 0
    raise ValueError(f"Invalid binary flag: {x!r}")

class Context:
    def __init__(self, cfg, work):
        self.cfg = cfg
        self.work = Path(work)
        self.output = self.work / "output"
        self.output.mkdir(parents=True, exist_ok=True)
        self.cache = self.work / "cache"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.start = time.monotonic()
        self.budget_file = self.output / "budget_elapsed.json"
        self.prior = float(read_json(self.budget_file).get("seconds", 0.0)) if self.budget_file.exists() else 0.0

    def used(self):
        return self.prior + time.monotonic() - self.start

    def remaining(self):
        return self.cfg["CPU_BUDGET_MINUTES"] * 60.0 - self.used()

    def guard(self, required=0.0):
        if self.remaining() < required:
            raise BudgetStop(f"CPU budget exhausted; {self.remaining():.1f}s remain, {required:.1f}s requested")

    def save_elapsed(self):
        write_json(
            self.budget_file,
            {"seconds": self.used(), "budget_seconds": self.cfg["CPU_BUDGET_MINUTES"] * 60.0},
        )

def load_source(ctx):
    import pandas as pd
    d = ctx.cache / "raw"
    d.mkdir(parents=True, exist_ok=True)
    files = [(TRAIN_URL, d / "train.tsv")] + list(
        zip(RAW_URLS, [d / f"goemotions_{i}.csv" for i in (1, 2, 3)])
    )
    checks = [fetch_file(u, p, ctx) for u, p in files]
    ids = set()
    with open(files[0][1], encoding="utf8", newline="") as f:
        for row in csv.reader(f, delimiter="\t"):
            if len(row) != 3:
                raise RuntimeError(f"Unexpected train.tsv row with {len(row)} fields")
            ids.add(row[2])
    if len(ids) != 43410:
        tlog(f"CAUTION: official training ID count changed from historical 43,410 to {len(ids)}")

    ratings = {}
    n_duplicated = 0
    agree_dups = 0
    expected_cols = set(["id", "text", "rater_id", "link_id", "example_very_unclear"]) | set(LABEL_NAMES)
    kept_unclear = 0

    for _, path in files[1:]:
        for chunk in pd.read_csv(path, dtype=str, keep_default_na=False, chunksize=25000):
            if not expected_cols.issubset(chunk.columns):
                raise RuntimeError("Missing GoEmotions fields: " + str(expected_cols - set(chunk.columns)))
            chunk = chunk.loc[chunk["id"].isin(ids)]
            for row in chunk.to_dict("records"):
                rid = str(row["id"])
                rater = str(row["rater_id"])
                unclear = bool_value(row["example_very_unclear"])
                key = (rid, rater)
                bits = tuple(bool_value(row[q]) for q in LABEL_NAMES)
                record = (row["text"], row["link_id"], unclear, bits)
                if key in ratings:
                    n_duplicated += 1
                    if ratings[key] != record:
                        raise RuntimeError(f"DUPLICATE_CONFLICT in raw (id, rater): {key}")
                    agree_dups += 1
                else:
                    ratings[key] = record
            ctx.guard()

    comments = {}
    for (rid, _), (txt, link, unclear, bits) in ratings.items():
        if unclear:
            kept_unclear += 1
            continue
        o = comments.setdefault(rid, {"id": rid, "text": txt, "link_id": str(link), "ratings": []})
        if o["text"] != txt or o["link_id"] != str(link):
            raise RuntimeError(f"Inconsistent text/thread for comment {rid}")
        o["ratings"].append(bits)

    for rid, o in comments.items():
        o["ratings"] = np.asarray(o["ratings"], dtype=np.int8)

    dist = Counter(len(o["ratings"]) for o in comments.values())
    multi_ratings = sum(int(np.sum(o["ratings"].sum(1) > 1)) for o in comments.values())
    co_docs = sum(bool(np.any(o["ratings"].sum(1) > 1)) for o in comments.values())
    audit = {
        "official_train_ids": len(ids),
        "usable_training_comments": len(comments),
        "usable_ratings": sum(map(len, [o["ratings"] for o in comments.values()])),
        "rating_count_distribution": dict(dist),
        "multilabel_ratings": multi_ratings,
        "comments_with_multilabel_ratings": co_docs,
        "unclear_excluded_rows": kept_unclear,
        "dedup_pairs": n_duplicated,
        "duplicate_consistent": agree_dups,
        "unmatched_train_ids": len(ids - set(comments)),
        "reference_training_ids": 43410,
        "reference_usable_ratings": 153510,
        "reference_multi_ratings": 27490,
        "reference_co_docs": 18566,
    }
    audit["historical_count_comparison"] = {
        k: ("MATCH" if audit[k] == v else "DIFFER")
        for k, v in [
            ("official_train_ids", 43410),
            ("usable_ratings", 153510),
            ("multilabel_ratings", 27490),
            ("comments_with_multilabel_ratings", 18566),
            ("dedup_pairs", 0),
        ]
    }
    write_json(
        ctx.output / "data_provenance.json",
        {
            "sources": checks,
            "schema": sorted(expected_cols),
            "labels": LABEL_NAMES,
            "audit": audit,
            "source_readme": README_URL,
            "official_dev_or_test_accessed": False,
        },
    )
    tlog("Data provenance check: " + canonical(audit["historical_count_comparison"]))
    if any(v == "DIFFER" for v in audit["historical_count_comparison"].values()):
        raise RuntimeError("PROVENANCE_BLOCK: source counts differ from historical audit")
    return comments

class DSU:
    def __init__(self, ids):
        self.parent = {x: x for x in ids}
        self.sz = {x: 1 for x in ids}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def merge(self, x, y):
        x = self.find(x)
        y = self.find(y)
        if x == y:
            return
        if self.sz[x] < self.sz[y]:
            x, y = y, x
        self.parent[y] = x
        self.sz[x] += self.sz[y]

def choose_splits(ctx, comments):
    cf = ctx.output / "splits.json"
    split_names = ["fit", "tune", "cal", "assess"]
    targets = ctx.cfg["SPLITS"]
    fp = fingerprint(
        {
            "group_policy": "NFKC_casefold_whitespace_text_and_link_id_connected_components_4way",
            "seed": ctx.cfg["SPLIT_SEED"],
            "targets": targets,
            "max": ctx.cfg["MAX_COMMENTS"],
            "all_ids": sorted(comments),
        }
    )
    if cf.exists():
        data = read_json(cf)
        if data["fingerprint"] != fp:
            raise RuntimeError("Existing split fingerprint conflict: use a fresh WORK_DIRECTORY_NAME")
        tlog("Reloaded frozen 4-way split manifest")
    else:
        dsu = DSU(comments)
        textseen = {}
        threadseen = {}
        for rid in sorted(comments):
            o = comments[rid]
            nt = norm_text(o["text"])
            li = str(o["link_id"]).strip()
            if nt in textseen:
                dsu.merge(rid, textseen[nt])
            else:
                textseen[nt] = rid
            if li:
                if li in threadseen:
                    dsu.merge(rid, threadseen[li])
                else:
                    threadseen[li] = rid

        groups = defaultdict(list)
        for rid in sorted(comments):
            groups[dsu.find(rid)].append(rid)
        gl = list(groups.values())
        random.Random(ctx.cfg["SPLIT_SEED"]).shuffle(gl)

        splits = {q: [] for q in split_names}
        gcount = {q: 0 for q in split_names}
        k = 0
        for gg in gl:
            remaining = ctx.cfg["MAX_COMMENTS"] - sum(map(len, splits.values()))
            if len(gg) > remaining:
                continue
            while k < len(split_names) - 1 and len(splits[split_names[k]]) >= targets[k]:
                k += 1
            sname = split_names[k]
            if len(gg) > max(100, ctx.cfg["MAX_COMMENTS"] // 4):
                continue
            splits[sname].extend(gg)
            gcount[sname] += 1
            if sum(map(len, splits.values())) >= ctx.cfg["MAX_COMMENTS"]:
                break

        for q in splits:
            splits[q].sort()
        gmap = {rid: dsu.find(rid) for q in splits for rid in splits[q]}
        dat = {
            "fingerprint": fp,
            "memberships": splits,
            "group_map": gmap,
            "group_counts": gcount,
            "sizes": {q: len(v) for q, v in splits.items()},
            "official_validation_or_test_used": False,
            "seed": ctx.cfg["SPLIT_SEED"],
        }
        write_json(cf, dat)
        tlog("Froze 4-way grouped splits: " + canonical(dat["sizes"]))

    data = read_json(cf)
    splits = data["memberships"]
    gmap = data["group_map"]
    for i, a in enumerate(split_names):
        for b in split_names[i + 1 :]:
            assert len(set(gmap[r] for r in splits[a]) & set(gmap[r] for r in splits[b])) == 0

    fitcounts = Counter()
    for rid in splits["fit"]:
        for j, c in enumerate(comments[rid]["ratings"].sum(axis=0)):
            fitcounts[LABEL_NAMES[j]] += int(c)
    top6_labels = sorted(LABEL_NAMES, key=lambda v: (-fitcounts[v], v))[:6]
    write_json(
        ctx.output / "labels.json",
        {"top6_labels": top6_labels, "all28_labels": LABEL_NAMES, "fit_vote_counts": dict(fitcounts)},
    )
    return splits, gmap, top6_labels

def build_split_arrays(comments, splits, label_subset, perm_seed=20261020):
    idx = [LABEL_NAMES.index(z) for z in label_subset]
    q = len(idx)
    rng = np.random.default_rng(perm_seed)
    out = {}
    for sname, ids in splits.items():
        votes = []
        ratings_list = []
        perm_ratings_list = []
        for rid in ids:
            y = comments[rid]["ratings"][:, idx].astype(np.float64)
            votes.append(y.mean(axis=0))
            ratings_list.append(y)
            y_perm = np.column_stack([rng.permutation(y[:, k]) for k in range(q)]).astype(np.float64)
            perm_ratings_list.append(y_perm)
        out[sname] = {
            "ids": ids,
            "vote_shares": np.asarray(votes, dtype=np.float64),
            "ratings_list": ratings_list,
            "perm_ratings_list": perm_ratings_list,
        }
    return out

def embedding_cache(ctx, comments, splits):
    from huggingface_hub import HfApi
    from sentence_transformers import SentenceTransformer

    ids = sorted(set(sum(splits.values(), [])))
    texts = [comments[r]["text"] for r in ids]
    modelname = ctx.cfg["ENCODER_MODEL"]
    lock = ctx.output / "environment_and_revision.json"
    if lock.exists():
        meta = read_json(lock)
        rev = meta["resolved_sha"]
    else:
        rev = HfApi().model_info(modelname).sha
        meta = {
            "model_id": modelname,
            "resolved_sha": rev,
            "numpy": np.__version__,
            "python": platform.python_version(),
            "cpu_only": True,
        }
        write_json(lock, meta)

    mfp = fingerprint(
        {
            "ids": ids,
            "text_sha256": sha_bytes("\n".join(texts).encode("utf8")),
            "encoder": modelname,
            "revision": rev,
            "max_seq_length": ctx.cfg["MAX_SEQUENCE_LENGTH"],
        }
    )
    mpath = ctx.cache / "embeddings.npy"
    progress = ctx.cache / "embeddings_progress.json"
    enc = SentenceTransformer(modelname, revision=rev, device="cpu", trust_remote_code=False)
    enc.max_seq_length = int(ctx.cfg["MAX_SEQUENCE_LENGTH"])
    dim = enc.get_sentence_embedding_dimension()
    n = len(texts)

    if mpath.exists() and progress.exists() and read_json(progress).get("fingerprint") == mfp:
        arr = np.load(mpath, mmap_mode="r+")
        done = int(read_json(progress)["done"])
    else:
        arr = np.lib.format.open_memmap(mpath, mode="w+", dtype=np.float32, shape=(n, dim))
        done = 0
        write_json(progress, {"fingerprint": mfp, "done": 0, "shape": [n, dim]})

    while done < n:
        ctx.guard()
        end = min(n, done + int(ctx.cfg["EMBED_BATCH_SIZE"]))
        z = enc.encode(
            texts[done:end],
            batch_size=int(ctx.cfg["EMBED_BATCH_SIZE"]),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
            device="cpu",
        )
        arr[done:end] = z
        arr.flush()
        done = end
        write_json(progress, {"fingerprint": mfp, "done": done, "shape": [n, dim]})
        if done % 512 == 0 or done == n:
            tlog(f"Embedding progress {done}/{n}")

    del enc
    id2idx = {rid: i for i, rid in enumerate(ids)}
    return {q: np.array(arr[[id2idx[r] for r in v]], dtype=np.float64) for q, v in splits.items()}, mfp

def doc_text_fingerprint(doc):
    raw_txt = " ".join(w for sent in doc["sents"] for w in sent)
    return sha_bytes(norm_text(raw_txt).encode("utf8"))

def choose_doc_splits(work_dir, docs, doc_splits, split_seed=20261021):
    out_dir = Path(work_dir) / "output"
    split_names = ["fit", "tune", "cal", "assess"]
    max_docs = sum(doc_splits)

    eligible_indices = []
    for idx, d in enumerate(docs):
        active_pairs = {tuple(sorted((int(lab["h"]), int(lab["t"])))) for lab in d["labels"] if int(lab["h"]) != int(lab["t"])}
        if len(active_pairs) >= 2:
            eligible_indices.append(idx)

    title_groups = defaultdict(list)
    for idx in eligible_indices:
        nt = norm_text(docs[idx].get("title", f"doc_{idx}"))
        title_groups[nt].append(idx)

    gl = [title_groups[k] for k in sorted(title_groups)]
    random.Random(split_seed).shuffle(gl)

    splits = {s: [] for s in split_names}
    k = 0
    for g in gl:
        while k < len(split_names) - 1 and len(splits[split_names[k]]) >= doc_splits[k]:
            k += 1
        splits[split_names[k]].extend(g)
        if sum(len(v) for v in splits.values()) >= max_docs:
            break

    for s in splits:
        splits[s].sort()

    rel_counter = Counter()
    for idx in splits["fit"]:
        for lab in docs[idx]["labels"]:
            rel_counter[lab["r"]] += 1

    top3_rels = [r for r, _ in sorted(rel_counter.items(), key=lambda x: (-x[1], x[0]))[:3]]
    top14_rels = [r for r, _ in sorted(rel_counter.items(), key=lambda x: (-x[1], x[0]))[:14]]

    manifest = {
        "sizes": {s: len(v) for s, v in splits.items()},
        "splits": splits,
        "top3_relations_q6": top3_rels,
        "top14_relations_q28": top14_rels,
        "fit_relation_counts": dict(rel_counter.most_common(30)),
        "seed": split_seed,
    }
    atomic_bytes(out_dir / "doc_splits.json", (json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf8"))
    return splits, top3_rels, top14_rels

def build_bidirectional_pair_dataset(docs, splits, doc_embs, rel_list, perm_seed=20261021):
    K = len(rel_list)
    q = 2 * K
    rel2slot = {r: k for k, r in enumerate(rel_list)}
    rng = np.random.default_rng(perm_seed)
    out = {}

    for sname, doc_indices in splits.items():
        X_docs, Y_docs, Y_perm_docs, doc_ids_kept = [], [], [], []
        for idx in doc_indices:
            d = docs[idx]
            E = doc_embs[idx]
            pair_labels = defaultdict(lambda: np.zeros(q, dtype=np.float64))
            for lab in d["labels"]:
                r = lab["r"]
                if r not in rel2slot:
                    continue
                h, t = int(lab["h"]), int(lab["t"])
                if h == t:
                    continue
                slot = rel2slot[r]
                if h < t:
                    pair_labels[(h, t)][slot] = 1.0
                else:
                    pair_labels[(t, h)][K + slot] = 1.0

            if len(pair_labels) < 2:
                continue

            x_list, y_list = [], []
            for (u, v) in sorted(pair_labels):
                y_vec = pair_labels[(u, v)]
                if y_vec.sum() == 0:
                    continue
                eu, ev = E[u].astype(np.float64), E[v].astype(np.float64)
                feat = np.concatenate([eu, ev, eu * ev, eu - ev])
                x_list.append(feat)
                y_list.append(y_vec)

            if len(y_list) < 2:
                continue

            x_mat = np.vstack(x_list)
            y_mat = np.vstack(y_list)
            y_perm = np.column_stack([rng.permutation(y_mat[:, k]) for k in range(q)]).astype(np.float64)

            X_docs.append(x_mat)
            Y_docs.append(y_mat)
            Y_perm_docs.append(y_perm)
            doc_ids_kept.append(f"doc_{idx}")

        out[sname] = {
            "doc_ids": doc_ids_kept,
            "X_docs": X_docs,
            "Y_docs": Y_docs,
            "Y_perm_docs": Y_perm_docs,
        }
    return out

def goemotions_test(cfgB, ctx, internal_comments, splits, labels, cfg):
    """Official test IDs joined to the raw rater archives with the same filters as load_source."""
    import csv as _csv
    import pandas as pd
    raw = ctx.cache / "raw"
    test_tsv = raw / "test.tsv"
    if not test_tsv.exists():
        fetch_file(cfgB["GOE_TEST_URL"], test_tsv, ctx)
    ids = []
    with open(test_tsv, encoding="utf8", newline="") as f:
        for row in _csv.reader(f, delimiter="\t"):
            ids.append(row[2])
    idset = set(ids)
    ratings = {}
    for i in (1, 2, 3):
        for chunk in pd.read_csv(raw / f"goemotions_{i}.csv", dtype=str, keep_default_na=False, chunksize=25000):
            chunk = chunk.loc[chunk["id"].isin(idset)]
            for row in chunk.to_dict("records"):
                key = (str(row["id"]), str(row["rater_id"]))
                rec = (row["text"], row["link_id"], bool_value(row["example_very_unclear"]), tuple(bool_value(row[n]) for n in LABEL_NAMES))
                if key in ratings and ratings[key] != rec:
                    raise RuntimeError(f"DUPLICATE_CONFLICT {key}")
                ratings[key] = rec
    comments = {}
    for (rid, _), (txt, link, unclear, bits) in sorted(ratings.items()):
        if unclear:
            continue
        o = comments.setdefault(rid, {"id": rid, "text": txt, "link_id": str(link), "ratings": []})
        o["ratings"].append(bits)
    for o in comments.values():
        o["ratings"] = np.asarray(o["ratings"], dtype=np.int8)
    pool = [r for s in splits.values() for r in s]
    pool_text = {norm_text(internal_comments[r]["text"]) for r in pool}
    pool_link = {str(internal_comments[r]["link_id"]).strip() for r in pool}
    test_ids = sorted(r for r in comments if len(comments[r]["ratings"]) >= 1)
    overlap = {r for r in test_ids if norm_text(comments[r]["text"]) in pool_text or str(comments[r]["link_id"]).strip() in pool_link}
    dsu = DSU(test_ids)
    seen_t, seen_l = {}, {}
    for r in test_ids:
        nt, li = norm_text(comments[r]["text"]), str(comments[r]["link_id"]).strip()
        if nt in seen_t:
            dsu.merge(r, seen_t[nt])
        else:
            seen_t[nt] = r
        if li:
            if li in seen_l:
                dsu.merge(r, seen_l[li])
            else:
                seen_l[li] = r
    X = encode_texts(cfg, ctx, [comments[r]["text"] for r in test_ids], device="cpu")
    out = {}
    for track, lab in (("GoE_q6", labels["top6_labels"]), ("GoE_q28", labels["all28_labels"])):
        idx = [LABEL_NAMES.index(z) for z in lab]
        rl = [comments[r]["ratings"][:, idx] for r in test_ids]
        allb = _goe_bundle(f"{track}:test_all", X, test_ids, rl, [dsu.find(r) for r in test_ids])
        keep = [i for i, r in enumerate(test_ids) if r not in overlap]
        out[track] = {"all": allb, "primary": subset_bundle(allb, keep, f"{track}:test")}
    meta = {"official_test_ids": len(ids), "test_comments_after_filters": len(test_ids), "excluded_for_text_or_thread_overlap_with_internal_pool": len(overlap),
            "test_tsv_sha256": sha_file(test_tsv)}
    return out, meta

def encode_texts(cfg, ctx, texts, device):
    from sentence_transformers import SentenceTransformer
    rev = read_json(ctx.output / "environment_and_revision.json")["resolved_sha"]
    enc = SentenceTransformer(cfg["ENCODER_MODEL"], revision=rev, device=device, trust_remote_code=False)
    enc.max_seq_length = int(cfg["MAX_SEQUENCE_LENGTH"])
    return enc.encode(texts, batch_size=int(cfg["EMBED_BATCH_SIZE"]), convert_to_numpy=True, normalize_embeddings=True,
                      show_progress_bar=True, device=device).astype(np.float64)

def encode_redocred_docs(cfg, docs, indices, rev):
    """Entity vectors for new documents with the logic of pro.extract_entity_pair_features (no cache reuse)."""
    import torch
    from sentence_transformers import SentenceTransformer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = SentenceTransformer(cfg["ENCODER_MODEL"], revision=rev, device=device, trust_remote_code=False)
    enc.max_seq_length = int(cfg["MAX_SEQUENCE_LENGTH"])
    flat, sl = [], {}
    for i in indices:
        lo = len(flat)
        flat += [" ".join(s) for s in docs[i]["sents"]]
        sl[i] = (lo, len(flat))
    E = enc.encode(flat, batch_size=int(cfg["EMBED_BATCH_SIZE"]), convert_to_numpy=True, normalize_embeddings=True,
                   show_progress_bar=True, device=device).astype(np.float32)
    out = {}
    for i in indices:
        S = E[sl[i][0]:sl[i][1]]
        vecs = []
        for mentions in docs[i]["vertexSet"]:
            sids = sorted({int(m["sent_id"]) for m in mentions if 0 <= int(m["sent_id"]) < len(S)}) or [0]
            v = S[sids].mean(0)
            n = np.linalg.norm(v)
            vecs.append(v / n if n > 1e-8 else v)
        out[i] = np.asarray(vecs, dtype=np.float32)
    return out
