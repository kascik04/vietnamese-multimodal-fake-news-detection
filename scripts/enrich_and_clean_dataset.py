#!/usr/bin/env python3
"""
Clean, enrich, and re-split data/vmtf_candidates.csv using only the Python standard library.

Operations performed:
1. Strip UTF-8 BOM from the CSV header (`\ufeffsample_id` -> `sample_id`).
2. Filter out non-Vietnamese noise rows (e.g. English/Hindi/Russian/Spanish posts leaked from
   international keywords like 'covid' or 'vaccine'), saving dropped rows to
   `data/removed_foreign_rows.csv` for auditability, and normalize `language = 'vi'` on all
   retained Vietnamese posts.
3. Extract exact `image_1_width` and `image_1_height` from JPEG / PNG / WebP / GIF headers on disk
   and fill missing `image_1_sha256`.
4. Assign anti-leakage `duplicate_group` (Union-Find over identical image SHA-256, normalized full
   text, and normalized first-line headline >= 25 chars to catch multi-channel video re-uploads)
   and `claim_id` for multi-post stories.
5. Populate `data_quality` ('medium' for auto-labeled posts with image + text >= 30 chars,
   'low' if missing image or short text; 'high' reserved for human-reviewed rows with evidence_url).
6. Stratified group split 70/15/15 into `data/train.csv`, `data/val.csv`, `data/test.csv` with
   zero `duplicate_group` / `claim_id` / `image_1_sha256` leakage across splits.
"""

import argparse
import collections
import csv
import hashlib
import os
import random
import re
import struct
import sys
import unicodedata
from typing import Dict, List, Optional, Tuple

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

VI_DIAC = re.compile(
    r"[ăâđêôơưáàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]"
)
VI_WORDS = re.compile(
    r"\b(viet nam|nguoi|khong|nhung|duoc|chua|benh|lua dao|nghe si|su that|tin don|cong an|bo y te)\b"
)


def is_vietnamese(text: str, source: str = "") -> bool:
    s = unicodedata.normalize("NFC", f"{text or ''} {source or ''}").lower()
    if len(VI_DIAC.findall(s)) >= 2:
        return True
    if len(VI_WORDS.findall(s)) >= 2:
        return True
    return False


def compute_sha256(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def read_image_dimensions(filepath: str) -> Tuple[Optional[int], Optional[int]]:
    """Parse width and height from PNG, GIF, WebP, or JPEG binary headers (no Pillow required)."""
    try:
        with open(filepath, "rb") as f:
            head = f.read(64)
            if len(head) < 16:
                return None, None

            # PNG
            if head.startswith(b"\x89PNG\r\n\x1a\n") and head[12:16] == b"IHDR":
                w, h = struct.unpack(">II", head[16:24])
                return int(w), int(h)

            # GIF
            if head[:6] in (b"GIF87a", b"GIF89a"):
                w, h = struct.unpack("<HH", head[6:10])
                return int(w), int(h)

            # WebP
            if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
                chunk_type = head[12:16]
                if chunk_type == b"VP8 " and len(head) >= 30:
                    w, h = struct.unpack("<HH", head[26:30])
                    return int(w & 0x3FFF), int(h & 0x3FFF)
                if chunk_type == b"VP8L" and len(head) >= 25:
                    b0, b1, b2, b3 = head[21:25]
                    w = 1 + (((b1 & 0x3F) << 8) | b0)
                    h = 1 + (((b3 & 0xF) << 10) | (b2 << 2) | ((b1 & 0xC0) >> 6))
                    return int(w), int(h)
                if chunk_type == b"VP8X" and len(head) >= 30:
                    w = 1 + int.from_bytes(head[24:27], "little")
                    h = 1 + int.from_bytes(head[27:30], "little")
                    return int(w), int(h)

            # JPEG
            if head[:2] == b"\xff\xd8":
                f.seek(2)
                sof_markers = {
                    0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
                    0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF,
                }
                while True:
                    b = f.read(1)
                    if not b:
                        break
                    if b != b"\xff":
                        continue
                    while b == b"\xff":
                        b = f.read(1)
                    if not b:
                        break
                    marker = b[0]
                    if marker in (0xD8, 0xD9) or (0xD0 <= marker <= 0xD7) or marker == 0x01:
                        continue
                    seg_len_bytes = f.read(2)
                    if len(seg_len_bytes) < 2:
                        break
                    seg_len = struct.unpack(">H", seg_len_bytes)[0]
                    if seg_len < 2:
                        break
                    if marker in sof_markers:
                        sof_data = f.read(5)
                        if len(sof_data) == 5:
                            _, h, w = struct.unpack(">BHH", sof_data)
                            return int(w), int(h)
                        break
                    f.seek(seg_len - 2, 1)
    except Exception:
        return None, None
    return None, None


def normalize_text(text: str) -> str:
    t = unicodedata.normalize("NFC", text or "").lower()
    t = re.sub(r"https?://\S+|www\.\S+", " ", t)
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def headline_key(text: str) -> Optional[str]:
    first_line = (text or "").splitlines()[0] if (text or "").strip() else ""
    # Strip trailing channel suffix after '|' if headline is still long enough
    if "|" in first_line:
        parts = [p.strip() for p in first_line.split("|") if len(p.strip()) >= 20]
        if parts:
            first_line = max(parts, key=len)
    norm = normalize_text(first_line)
    return norm if len(norm) >= 25 else None


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra
            return True
        return False


def assign_groups_and_claims(rows: List[Dict[str, str]]) -> Dict[str, int]:
    n = len(rows)
    uf = UnionFind(n)
    merges = {"sha256": 0, "full_text": 0, "headline": 0}

    by_sha: Dict[str, int] = {}
    by_txt: Dict[str, int] = {}
    by_hdl: Dict[str, int] = {}

    for i, r in enumerate(rows):
        sha = (r.get("image_1_sha256") or "").strip().lower()
        if sha:
            if sha in by_sha:
                if uf.union(by_sha[sha], i):
                    merges["sha256"] += 1
            else:
                by_sha[sha] = i

        nt = normalize_text(r.get("text", ""))
        if len(nt) >= 20:
            if nt in by_txt:
                if uf.union(by_txt[nt], i):
                    merges["full_text"] += 1
            else:
                by_txt[nt] = i

        hk = headline_key(r.get("text", ""))
        if hk:
            if hk in by_hdl:
                if uf.union(by_hdl[hk], i):
                    merges["headline"] += 1
            else:
                by_hdl[hk] = i

    comp_members: Dict[int, List[int]] = collections.defaultdict(list)
    for i in range(n):
        comp_members[uf.find(i)].append(i)

    multi_clusters = 0
    for root, idxs in comp_members.items():
        root_id = rows[root]["sample_id"]
        grp_id = f"G_{root_id}"
        clm_id = f"CLM_{hashlib.md5(root_id.encode('utf-8')).hexdigest()[:8].upper()}" if len(idxs) > 1 else ""
        if len(idxs) > 1:
            multi_clusters += 1
        for idx in idxs:
            rows[idx]["duplicate_group"] = grp_id
            if not (rows[idx].get("claim_id") or "").strip() and clm_id:
                rows[idx]["claim_id"] = clm_id

    merges["unique_groups"] = len(comp_members)
    merges["multi_post_claims"] = multi_clusters
    return merges


def stratified_group_split(
    rows: List[Dict[str, str]], seed: int = 42
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], List[Dict[str, str]]]:
    groups: Dict[str, List[Dict[str, str]]] = collections.defaultdict(list)
    for r in rows:
        groups[r["duplicate_group"]].append(r)

    by_label: Dict[str, List[List[Dict[str, str]]]] = {"0": [], "1": []}
    for g_rows in groups.values():
        maj = "1" if sum(1 for r in g_rows if str(r["label"]) == "1") * 2 >= len(g_rows) else "0"
        by_label[maj].append(g_rows)

    rng = random.Random(seed)
    train, val, test = [], [], []
    for lbl, g_list in by_label.items():
        rng.shuffle(g_list)
        n_total = sum(len(g) for g in g_list)
        n_train_target = int(round(n_total * 0.70))
        n_val_target = int(round(n_total * 0.15))
        c_train, c_val = 0, 0
        for g in g_list:
            if c_train < n_train_target:
                train.extend(g)
                c_train += len(g)
            elif c_val < n_val_target:
                val.extend(g)
                c_val += len(g)
            else:
                test.extend(g)
    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def verify_zero_leakage(
    train: List[Dict[str, str]], val: List[Dict[str, str]], test: List[Dict[str, str]]
) -> None:
    splits = {"train": train, "val": val, "test": test}
    for col in ("sample_id", "duplicate_group", "claim_id", "image_1_sha256"):
        sets = {
            k: {r[col] for r in v if (r.get(col) or "").strip()}
            for k, v in splits.items()
        }
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            overlap = sets[a] & sets[b]
            if overlap:
                raise RuntimeError(f"Leakage detected on {col} between {a} and {b}: {len(overlap)} items")


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean BOM/foreign rows, enrich image metadata, and split dataset")
    parser.add_argument("--input", default="data/vmtf_candidates.csv")
    parser.add_argument("--output", default="data/vmtf_candidates.csv")
    parser.add_argument("--removed_csv", default="data/removed_foreign_rows.csv")
    parser.add_argument("--image_dir", default="data/images")
    parser.add_argument("--split_dir", default="data")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = [c.lstrip("\ufeff").strip() for c in (reader.fieldnames or [])]
        raw_rows = []
        for r in reader:
            clean_r = {k.lstrip("\ufeff").strip(): v for k, v in r.items() if k is not None}
            raw_rows.append(clean_r)

    kept_rows: List[Dict[str, str]] = []
    removed_rows: List[Dict[str, str]] = []
    retagged_vi = 0

    for r in raw_rows:
        if is_vietnamese(r.get("text", ""), r.get("source", "")):
            if r.get("language") != "vi":
                retagged_vi += 1
                r["language"] = "vi"
            kept_rows.append(r)
        else:
            removed_rows.append(r)

    # Deduplicate sample_id if any
    seen_ids = set()
    dedup_rows = []
    for r in kept_rows:
        sid = r["sample_id"].strip()
        if sid not in seen_ids:
            seen_ids.add(sid)
            dedup_rows.append(r)
    kept_rows = dedup_rows

    # Image metadata & data_quality
    dims_filled = 0
    img_found = 0
    quality_counts = collections.Counter()

    for r in kept_rows:
        rel = (r.get("image_1_local_path") or "").strip()
        has_img = False
        if rel:
            img_path = rel if os.path.isabs(rel) and os.path.exists(rel) else os.path.join(args.image_dir, rel)
            if os.path.exists(img_path):
                has_img = True
                img_found += 1
                if not (r.get("image_1_sha256") or "").strip():
                    r["image_1_sha256"] = compute_sha256(img_path)
                w, h = read_image_dimensions(img_path)
                if w and h:
                    r["image_1_width"] = str(w)
                    r["image_1_height"] = str(h)
                    dims_filled += 1
            else:
                r["image_1_local_path"] = ""
                r["image_1_sha256"] = ""

        txt_len = len((r.get("text") or "").strip())
        is_human_verified = (
            (r.get("annotation_status") or "").strip().lower() in ("reviewed", "verified")
            and bool((r.get("evidence_url") or "").strip())
        )
        if is_human_verified and has_img and txt_len >= 30:
            q = "high"
        elif has_img and txt_len >= 30:
            q = "medium"
        else:
            q = "low"
        r["data_quality"] = q
        quality_counts[q] += 1

    group_stats = assign_groups_and_claims(kept_rows)

    # Write cleaned master CSV (UTF-8 without BOM)
    with open(args.output, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(kept_rows)

    if removed_rows and args.removed_csv:
        with open(args.removed_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(removed_rows)

    lbl_counts = collections.Counter(r["label"] for r in kept_rows)
    print(f"[OK] Input rows: {len(raw_rows)}")
    print(f"  -> Removed foreign/non-VN rows: {len(removed_rows)} (archived to {args.removed_csv})")
    print(f"  -> Rescued mis-tagged VN rows (language -> 'vi'): {retagged_vi}")
    print(f"  -> Clean Vietnamese rows saved to {args.output}: {len(kept_rows)} (0/real: {lbl_counts['0']}, 1/fake: {lbl_counts['1']})")
    print(f"  -> Images verified on disk: {img_found}/{len(kept_rows)} | width/height extracted: {dims_filled}")
    print(f"  -> Anti-leakage grouping: {group_stats}")
    print(f"  -> data_quality distribution: {dict(quality_counts)}")

    if args.split_dir:
        os.makedirs(args.split_dir, exist_ok=True)
        train, val, test = stratified_group_split(kept_rows, seed=args.seed)
        verify_zero_leakage(train, val, test)
        for name, split_rows in (("train", train), ("val", val), ("test", test)):
            out_path = os.path.join(args.split_dir, f"{name}.csv")
            with open(out_path, "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(split_rows)
            c = collections.Counter(r["label"] for r in split_rows)
            print(f"  -> {out_path}: {len(split_rows)} rows (0/real: {c['0']}, 1/fake: {c['1']})")
        print("[OK] Zero-leakage check passed across train / val / test (sample_id, duplicate_group, claim_id, image_1_sha256).")


if __name__ == "__main__":
    main()
