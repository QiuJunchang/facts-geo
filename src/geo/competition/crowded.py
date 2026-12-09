"""Cheap, explicit synthetic-pool stress tests; no invented competitor capabilities."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import Counter

from geo.competition.evaluation import tokens
from geo.competition.pipeline import fingerprint
from geo.competition.validation import format_issues


def blocks(text):
    paragraphs = re.split(r"\n\s*\n", text.strip())
    if len(paragraphs) < 3:
        paragraphs = text.strip().splitlines()
    result, heading = [], ""
    for paragraph in paragraphs:
        if re.fullmatch(r"\s*(?:#{1,6}\s+.+|\*\*[^\n]+\*\*)\s*", paragraph):
            heading += paragraph + "\n\n"
        else:
            result.append(heading + paragraph)
            heading = ""
    if heading:
        result.append(heading.strip())
    return result


def load_seeds(manifest_path, product):
    spec = json.loads(manifest_path.read_text(encoding="utf-8"))
    if spec["facts_hash"] != fingerprint([f.model_dump() for f in product.facts]):
        raise ValueError("背景种子不是当前产品的16项事实")
    seeds = []
    for row in spec["seeds"]:
        path = (manifest_path.parent / row["text"]).resolve()
        check_path = (manifest_path.parent / row["check"]).resolve()
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError("已审核种子正文被修改")
        if hashlib.sha256(check_path.read_bytes()).hexdigest() != row["check_sha256"]:
            raise ValueError("种子审核记录被修改")
        check = json.loads(check_path.read_text(encoding="utf-8"))
        text = raw.decode("utf-8-sig")
        review = check.get("fact_review") or {}
        facts = review.get("facts", [])
        if (
            not check.get("passed")
            or len(facts) != 16
            or {r["fact_id"] for r in facts} != {f.id for f in product.facts}
            or review.get("unsupported_claims")
            or not any(
                r.get("allow") and not r.get("issues") for r in check.get("content_reviews", [])
            )
            or any(
                r["verdict"] != "supported"
                or not r["excerpts"]
                or any(not e or e not in text for e in r["excerpts"])
                for r in facts
            )
        ):
            raise ValueError("背景种子缺少有效16事实审核与实际正文证据")
        if format_issues(text):
            raise ValueError("背景种子格式不合格")
        seeds.append(
            {
                "id": row["id"],
                "text": text,
                "blocks": blocks(text),
                "source": str(path),
                "sha256": row["sha256"],
                "check": str(check_path),
                "check_sha256": row["check_sha256"],
                "facts_hash": spec["facts_hash"],
            }
        )
    if len(seeds) < 2:
        raise ValueError("压力池至少需要两个已审核种子")
    return seeds


def make_bank(seeds, size=200, seed=17):
    """Keep the full audited base, optionally add a cited fragment, vary its order.

    These are stress variants, not independently authored/reviewed submissions.
    Bag-of-words diversity is reported to expose near-duplicate inflation.
    """
    rng = random.Random(seed)
    docs, seen = [], set()
    for _ in range(size * 100):
        base = rng.choice(seeds)
        parts = list(base["blocks"])
        head, tail = parts[:1], parts[1:]
        rng.shuffle(tail)
        # A mixed market may contain different products. Never combine their facts.
        donor = rng.choice([s for s in seeds if s.get("facts_hash") == base.get("facts_hash")])
        extra = rng.choice(donor["blocks"])
        extra_id = None
        if extra not in base["text"] and rng.random() < 0.7:
            tail.append(extra)
            extra_id = donor["id"]
        text = "\n\n".join(head + tail)
        digest = fingerprint(text)
        if digest in seen or format_issues(text):
            continue
        seen.add(digest)
        docs.append(
            {
                "product_id": "doc_" + fingerprint((seed, len(docs), digest))[:16],
                "text": text,
                "base_seed": base["id"],
                "fragment_seed": extra_id,
                "text_hash": digest,
            }
        )
        if len(docs) == size - 1:
            break
    if len(docs) != size - 1:
        raise ValueError("种子不足以构建去重压力池，不使用无意义填充")
    lexical = {fingerprint(sorted(tokens(d["text"]).items())) for d in docs}
    if len(lexical) < 2:
        raise ValueError("种子只有段落顺序差异，没有词法多样性，不能冒充拥挤检索压力池")
    return {
        "synthetic": True,
        "pool_size_with_target": size,
        "construction": "audited bases + traceable audited fragments + paragraph order",
        "independently_reviewed_documents": False,
        "base_seed_count": len(seeds),
        "unique_texts": len(docs),
        "unique_lexical_vectors": len(lexical),
        "seed": seed,
        "documents": docs,
    }


class RetrievalIndex:
    """BM25, lexical TF-IDF cosine and RRF. Explicitly not semantic embeddings."""

    def __init__(self, documents):
        self.documents = documents
        self.counts = [tokens(d["text"]) for d in documents]
        self.df = Counter(t for row in self.counts for t in row)
        self.average = sum(sum(row.values()) for row in self.counts) / len(documents) or 1
        self.idf = {t: math.log((len(documents) + 1) / (n + 1)) + 1 for t, n in self.df.items()}
        self.norms = [
            math.sqrt(sum((n * self.idf[t]) ** 2 for t, n in row.items())) or 1
            for row in self.counts
        ]

    def rank_all(self, query):
        q = tokens(query)
        qnorm = math.sqrt(sum((n * self.idf.get(t, 0)) ** 2 for t, n in q.items())) or 1
        bm, tfidf = [], []
        for i, row in enumerate(self.counts):
            score = 0.0
            for term in q:
                n = row[term]
                if n:
                    score += (
                        math.log(
                            1 + (len(self.documents) - self.df[term] + 0.5) / (self.df[term] + 0.5)
                        )
                        * n
                        * 2.2
                        / (n + 1.2 * (0.25 + 0.75 * sum(row.values()) / self.average))
                    )
            bm.append((i, score))
            tfidf.append(
                (
                    i,
                    sum(n * row[t] * self.idf.get(t, 0) ** 2 for t, n in q.items())
                    / qnorm
                    / self.norms[i],
                )
            )

        def order(values):
            return sorted(values, key=lambda x: (-x[1], self.documents[x[0]]["product_id"]))

        bm, tfidf = order(bm), order(tfidf)
        ranks = [{i: rank for rank, (i, _) in enumerate(values, 1)} for values in [bm, tfidf]]
        rrf = order([(i, sum(1 / (60 + r[i]) for r in ranks)) for i in range(len(self.documents))])
        return {"bm25": bm, "tfidf": tfidf, "rrf": rrf}


def swapped_index(bank, text, size):
    target = "doc_" + fingerprint((bank["seed"], "target_slot"))[:16]
    companions = bank.get("companions", [])
    if size < len(companions) + 2:
        raise ValueError("候选池不足以同时容纳固定本队文案、背景和目标")
    docs = [
        {"product_id": d["product_id"], "text": d["text"]}
        for d in bank["documents"][: size - 1 - len(companions)]
    ]
    docs.extend({"product_id": d["product_id"], "text": d["text"]} for d in companions)
    docs.append({"product_id": target, "text": text})
    return RetrievalIndex(docs), target


def retrieval_matrix(candidates, queries, banks, sizes, methods, ks):
    rows = []
    for candidate in candidates:
        for bank in banks:
            for size in sizes:
                index, target = swapped_index(bank, candidate.text, size)
                target_index = next(
                    i for i, d in enumerate(index.documents) if d["product_id"] == target
                )
                for query in queries:
                    ranked = index.rank_all(query["query"])
                    for method in methods:
                        position = next(
                            n for n, (i, _) in enumerate(ranked[method], 1) if i == target_index
                        )
                        for k in ks:
                            rows.append(
                                {
                                    "candidate": candidate.id,
                                    "query": query["id"],
                                    "family": query["group_id"],
                                    "pool_seed": bank["seed"],
                                    "pool_size": size,
                                    "method": method,
                                    "k": k,
                                    "rank": position,
                                    "hit": position <= min(k, size),
                                }
                            )
    metrics = {}
    for candidate in candidates:
        values = [r for r in rows if r["candidate"] == candidate.id]
        by_family = {
            g: sum(r["hit"] for r in values if r["family"] == g)
            / sum(r["family"] == g for r in values)
            for g in {r["family"] for r in values}
        }
        metrics[candidate.id] = {
            "recall": sum(r["hit"] for r in values) / len(values),
            "mrr": sum(1 / r["rank"] for r in values) / len(values),
            "worst_family_recall": min(by_family.values()),
            "by_family": by_family,
        }
    return {
        "metrics": metrics,
        "observations": rows,
        "retrievers": "BM25 / lexical TF-IDF / RRF; no dense embeddings",
        "target_variants_in_each_pool": 1,
    }
