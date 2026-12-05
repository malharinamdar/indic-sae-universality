"""Rebuild extract_real.py's exact token stream without running a model, and select
concept occurrences exactly like concept_probe.py. Shared by probe_fused.py and
corpus_cooc.py.

Stream: the corpus's stories, shuffled with random.Random(shuffle_seed), tokenized with
the Sarvam tokenizer (no special tokens), concatenated, cut into seq_len windows; each
window's first position is dropped; the first `target` rows are kept. Row r therefore
lives at window r // (seq_len - 1), position r % (seq_len - 1) + 1.
"""
import json
import os
import random

import numpy as np
from huggingface_hub import HfApi, hf_hub_download

from concept_probe import find_occurrences, load_concepts
from extract_real import dataset_of, iter_texts, lang_of, pick_text_col


def _iter_json_array(path, chunk=1 << 24):
    """Stream the objects of a top-level JSON array without loading the file."""
    dec = json.JSONDecoder()
    with open(path, encoding="utf-8") as f:
        buf = f.read(chunk)
        i = buf.index("[") + 1
        while True:
            while True:
                while i < len(buf) and buf[i] in " \t\r\n,":
                    i += 1
                if i < len(buf):
                    break
                more = f.read(chunk)
                if not more:
                    return
                buf, i = buf[i:] + more, 0
            if buf[i] == "]":
                return
            try:
                obj, j = dec.raw_decode(buf, i)
            except json.JSONDecodeError:
                more = f.read(chunk)
                if not more:
                    raise
                buf, i = buf[i:] + more, 0
                continue
            yield obj
            i = j
            if i > chunk:
                buf, i = buf[i:], 0


def _texts(path):
    """Same filtering as extract_real.iter_texts for a JSON-array file."""
    for row in _iter_json_array(path):
        tc = pick_text_col(row.keys())
        if row.get(tc):
            yield row[tc]


def _single_json_file(repo, cache_dir):
    files = HfApi().list_repo_files(repo, repo_type="dataset")
    parquet = [f for f in files if f.endswith(".parquet")]
    jsonls = [f for f in files if f.endswith((".jsonl", ".jsonl.gz"))]
    jsons = sorted(f for f in files if f.endswith((".json", ".json.gz"))
                   and "config" not in os.path.basename(f).lower())
    if parquet or jsonls or len(jsons) != 1 or jsons[0].endswith(".gz"):
        return None
    return hf_hub_download(repo, jsons[0], repo_type="dataset", cache_dir=cache_dir)


def shuffled_texts(corpus_model, shuffle_seed, cache_dir, K=160_000):
    """Yield the corpus's stories in exactly the order of
    `random.Random(seed).shuffle(list(iter_texts(...)))`, holding at most K stories in RAM
    (the permutation depends only on the story count). Used by extract_real.py."""
    repo = dataset_of(corpus_model)
    path = _single_json_file(repo, cache_dir)
    if path is None:
        stories = list(iter_texts(repo, cache_dir))
        random.Random(shuffle_seed).shuffle(stories)
        yield from stories
        return
    n = sum(1 for _ in _texts(path))
    order = list(range(n))
    random.Random(shuffle_seed).shuffle(order)
    print(f"[stream] {n:,} stories, seed {shuffle_seed}: streaming shuffled order", flush=True)
    for start in range(0, n, K):
        chunk = order[start:start + K]
        want = set(chunk)
        picked = {k: t for k, t in enumerate(_texts(path)) if k in want}
        for k in chunk:
            yield picked[k]
        del picked


def build_stream(corpus_model, shuffle_seed, cache_dir, tok, target=25_000_000, seq_len=512):
    """random.shuffle's permutation depends only on the list length, so shuffling the
    story indices and gathering just the stories that are needed reproduces
    `random.Random(seed).shuffle(list(iter_texts(...)))` exactly, without holding 2M
    stories in RAM."""
    repo = dataset_of(corpus_model)
    path = _single_json_file(repo, cache_dir)
    per = seq_len - 1
    n_win = -(-target // per)
    if path is None:                      # generic fallback: the original in-RAM path
        stories = list(iter_texts(repo, cache_dir))
        random.Random(shuffle_seed).shuffle(stories)
        get, n = (lambda k: stories[k]), len(stories)
        order = range(n)
    else:
        n = sum(1 for _ in _texts(path))
        order = list(range(n))
        random.Random(shuffle_seed).shuffle(order)
        K = min(n, 160_000)
        want = set(order[:K])
        picked = {k: t for k, t in enumerate(_texts(path)) if k in want}
        get = picked.__getitem__
        order = order[:K]
    windows = np.empty((n_win, seq_len), dtype=np.int32)
    w, buf, i, B = 0, [], 0, 512
    while w < n_win and i < len(order):
        batch = [get(k) for k in order[i:i + B]]
        for ids in tok(batch, add_special_tokens=False)["input_ids"]:
            buf.extend(ids)
            while len(buf) >= seq_len and w < n_win:
                windows[w] = buf[:seq_len]
                buf = buf[seq_len:]
                w += 1
        i += B
    if w < n_win:
        raise RuntimeError(f"only {w}/{n_win} windows from {i} stories (raise K in stream.build_stream)")
    toks = windows[:, 1:].reshape(-1)[:target]
    return windows, toks, i


def count_occurrences(toks, seq):
    L = len(seq)
    if L == 0:
        return 0
    m = toks[:len(toks) - L + 1] == seq[0]
    for j in range(1, L):
        m &= toks[j:len(toks) - L + 1 + j] == seq[j]
    return int(m.sum())


def select_occurrences(toks, tok, lang, lex_dir="lexicons", min_occ=60, fixed_occ=60, occ_seed=0):
    """Mirror concept_probe.main(): same concept order, same rng stream, same cap.
    Returns one dict per kept concept: id, word, L, pos (selected starts), rows (all
    subword rows, duplicates kept, as concept_probe averages them), n_total (uncapped
    count in the sample)."""
    rng = np.random.default_rng(occ_seed)
    out = []
    for cid, words in load_concepts(lex_dir):
        if lang not in words:
            continue
        seq = np.array(tok(words[lang], add_special_tokens=False)["input_ids"], dtype=np.int64)
        if seq.size == 0:
            continue
        pos, L = find_occurrences(toks, seq)
        if len(pos) < min_occ:
            continue
        if len(pos) > fixed_occ:
            pos = np.sort(rng.choice(pos, size=fixed_occ, replace=False))
        rows = np.sort(np.concatenate([pos + j for j in range(L)]))
        rows = rows[rows < len(toks)]
        out.append({"id": cid, "word": words[lang], "L": L, "pos": pos, "rows": rows,
                    "n_total": count_occurrences(toks, seq)})
    return out


def corpus_lang(corpus_model):
    return lang_of(corpus_model)
