#!/usr/bin/env python3
"""
Download and preprocess public NCBI GEO methylation datasets for the trio proof-of-concept:
  - GPL13534: Illumina HumanMethylation450 hg19 manifest
  - GSE114753: Bulk human sperm 450K beta matrix (N = 154 QC-passed: 77 smokers, 77 controls)
  - GSE133855: Maternal-origin parthenogenetic (PG) single-embryo scBS-seq (n = 10 libraries)

Usage:
    python scripts/fetch_and_prepare_geo.py --data-dir ./data
"""

from __future__ import annotations

import argparse
import gzip
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

GPL_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL13nnn/GPL13534/suppl/"
    "GPL13534_HumanMethylation450_15017482_v.1.1.csv.gz"
)
GSE114753_MATRIX_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE114nnn/GSE114753/matrix/"
    "GSE114753_series_matrix.txt.gz"
)
GSE114753_BETA_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE114nnn/GSE114753/suppl/"
    "GSE114753_matrix_processed.txt.gz"
)

# Maternal-origin parthenogenetic (PG) scBS-seq libraries from GSE133855 (Leng et al., 2019)
GSE133855_PG_SAMPLES = [
    ("GSM3928658", "PG_2C_M1"),
    ("GSM3928659", "PG_2C_M2"),
    ("GSM3928660", "PG_2C_M3"),
    ("GSM3928661", "PG_2C_M4"),
    ("GSM3928662", "PG_4C_M1"),
    ("GSM3928663", "PG_4C_M2"),
    ("GSM3928664", "PG_4C_M3"),
    ("GSM3928665", "PG_4C_M4"),
    ("GSM3928668", "PG_8C_M1"),
    ("GSM3928669", "PG_8C_M2"),
]


def download_if_missing(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [skip] {dest.name} already downloaded")
        return dest
    print(f"  [get]  {dest.name}")
    urllib.request.urlretrieve(url, dest)
    return dest


def load_450k_manifest(manifest_gz: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[int]]]:
    """Parse autosomal probes and CpG Island ± 2 kb shore windows (>=3 probes) from GPL13534."""
    autosomes = {str(c) for c in range(1, 23)}
    probe_ids, probe_chr, probe_pos, probe_gene = [], [], [], []
    cgi_probe_map: dict[str, list[int]] = {}

    with gzip.open(manifest_gz, "rt", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if i <= 7:
                continue  # skip Illumina header lines
            parts = line.rstrip("\n").split(",")
            if len(parts) < 26:
                continue
            pid, ch, pos_str = parts[1].strip(), parts[11].strip(), parts[12].strip()
            if ch not in autosomes or not pos_str.isdigit():
                continue

            gene = parts[21].split(";")[0].strip() if parts[21] else ""
            cgi_field = parts[24].strip()
            idx = len(probe_ids)

            probe_ids.append(pid)
            probe_chr.append(int(ch))
            probe_pos.append(int(pos_str))
            probe_gene.append(gene)

            for c in cgi_field.split(";"):
                c = c.strip()
                if c.startswith("chr"):
                    cgi_probe_map.setdefault(c, []).append(idx)

    probes_df = pd.DataFrame({
        "probe_id": probe_ids,
        "chr_num": np.array(probe_chr, dtype=np.int32),
        "pos": np.array(probe_pos, dtype=np.int64),
        "gene": probe_gene,
    })

    cgi_rows = []
    valid_cgi_probes: dict[str, list[int]] = {}
    for cname, pidxs in cgi_probe_map.items():
        if len(pidxs) < 3 or ":" not in cname or "-" not in cname:
            continue
        ch_str, se = cname.split(":", 1)
        if not ch_str.startswith("chr") or not ch_str[3:].isdigit():
            continue
        ch_num = int(ch_str[3:])
        if not (1 <= ch_num <= 22):
            continue
        start_s, end_s = se.split("-", 1)
        start, end = int(start_s), int(end_s)
        genes = [probe_gene[k] for k in pidxs if probe_gene[k]]
        top_gene = max(set(genes), key=genes.count) if genes else ""
        cgi_rows.append({
            "cgi_name": cname,
            "chr_num": ch_num,
            "start": start,
            "end": end,
            "shore_start": max(1, start - 2000),
            "shore_end": end + 2000,
            "gene": top_gene,
        })
        valid_cgi_probes[cname] = pidxs

    cgi_df = pd.DataFrame(cgi_rows).sort_values(["chr_num", "start"]).reset_index(drop=True)
    return probes_df, cgi_df, valid_cgi_probes


def build_paternal_cache(data_dir: Path, probes_df: pd.DataFrame, cgi_df: pd.DataFrame, cgi_probe_map: dict[str, list[int]]) -> Path:
    out_npz = data_dir / "gse114753_cache.npz"
    if out_npz.exists():
        print(f"  [skip] {out_npz.name} already built")
        return out_npz

    series_gz = download_if_missing(GSE114753_MATRIX_URL, data_dir / "GSE114753_series_matrix.txt.gz")
    beta_gz = download_if_missing(GSE114753_BETA_URL, data_dir / "GSE114753_matrix_processed.txt.gz")

    by_key: dict[str, list[list[str]]] = {}
    with gzip.open(series_gz, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("!Sample_"):
                parts = [p.strip('"') for p in line.rstrip("\n").split("\t")]
                by_key.setdefault(parts[0], []).append(parts[1:])

    descs = by_key["!Sample_description"]
    titles = by_key["!Sample_title"][0]
    gsms = by_key["!Sample_geo_accession"][0]

    # Exclude samples flagged as QC-failed in GEO sample metadata
    meta_rows = []
    for i, gsm in enumerate(gsms):
        if "failed" in descs[0][i].lower():
            continue
        meta_rows.append({
            "gsm_id": gsm,
            "orig_id": descs[1][i].strip(),
            "smoking_status": 1 if "smoke" in titles[i].lower() else 0,
        })
    meta = pd.DataFrame(meta_rows)
    n_samp = len(meta)

    probe_to_idx = {pid: idx for idx, pid in enumerate(probes_df["probe_id"])}
    beta_mat = np.full((n_samp, len(probes_df)), np.nan, dtype=np.float32)

    with gzip.open(beta_gz, "rt", encoding="utf-8", errors="replace") as f:
        header = f.readline().strip().split()
        col_map = {col: idx for idx, col in enumerate(header)}
        target_cols = [col_map[sid] for sid in meta["orig_id"]]
        for line in f:
            parts = line.split()
            if not parts:
                continue
            p_idx = probe_to_idx.get(parts[0])
            if p_idx is None:
                continue
            beta_mat[:, p_idx] = [np.nan if parts[ci] == "NA" else float(parts[ci]) for ci in target_cols]

    keep_probe = np.isnan(beta_mat).mean(axis=0) <= 0.05
    sub = beta_mat[:, keep_probe]
    medians = np.nanmedian(sub, axis=0)
    nr, nc = np.where(np.isnan(sub))
    if len(nr):
        sub[nr, nc] = medians[nc]
    beta_mat[:, keep_probe] = np.clip(sub, 1e-4, 1.0 - 1e-4)

    cgi_beta = np.full((n_samp, len(cgi_df)), np.nan, dtype=np.float32)
    keep_cgi = np.zeros(len(cgi_df), dtype=bool)
    for ci, cname in enumerate(cgi_df["cgi_name"]):
        pidxs = [idx for idx in cgi_probe_map[cname] if keep_probe[idx]]
        if len(pidxs) >= 3:
            cgi_beta[:, ci] = np.mean(beta_mat[:, pidxs], axis=1)
            keep_cgi[ci] = True

    probes_valid = probes_df[keep_probe].reset_index(drop=True)
    cgi_valid = cgi_df[keep_cgi].reset_index(drop=True)

    np.savez_compressed(
        out_npz,
        probe_beta=beta_mat[:, keep_probe],
        probe_ids=probes_valid["probe_id"].values,
        probe_chr=probes_valid["chr_num"].values,
        probe_pos=probes_valid["pos"].values,
        probe_gene=probes_valid["gene"].values,
        cgi_beta=cgi_beta[:, keep_cgi],
        cgi_names=cgi_valid["cgi_name"].values,
        cgi_chr=cgi_valid["chr_num"].values,
        cgi_shore_start=cgi_valid["shore_start"].values,
        cgi_shore_end=cgi_valid["shore_end"].values,
        smoking_status=meta["smoking_status"].values,
        gsm_id=meta["gsm_id"].values,
    )
    print(f"  [done] Saved {out_npz.name}: {n_samp} samples, {len(cgi_valid):,} CGIs")
    return out_npz


def build_maternal_cache(data_dir: Path, pat_npz: Path) -> Path:
    out_npz = data_dir / "gse133855_pg_cache.npz"
    if out_npz.exists():
        print(f"  [skip] {out_npz.name} already built")
        return out_npz

    raw_dir = data_dir / "gse133855_raw"
    pat = np.load(pat_npz, allow_pickle=True)
    probe_keys = pat["probe_chr"].astype(np.int64) * 1_000_000_000 + pat["probe_pos"].astype(np.int64)
    p_order = np.argsort(probe_keys)
    sorted_pkeys = probe_keys[p_order]

    cgi_chr = pat["cgi_chr"]
    cgi_s_start, cgi_s_end = pat["cgi_shore_start"], pat["cgi_shore_end"]
    cgi_by_chr = {
        ch: (np.where(cgi_chr == ch)[0], cgi_s_start[cgi_chr == ch], cgi_s_end[cgi_chr == ch])
        for ch in range(1, 23)
    }

    n_mat, n_probes, n_cgis = len(GSE133855_PG_SAMPLES), len(probe_keys), len(cgi_s_start)
    mat_cgi_m = np.zeros((n_mat, n_cgis), dtype=np.int32)
    mat_cgi_n = np.zeros((n_mat, n_cgis), dtype=np.int32)
    mat_probe_m = np.zeros((n_mat, n_probes), dtype=np.int16)
    mat_probe_n = np.zeros((n_mat, n_probes), dtype=np.int16)

    sample_ids, stages = [], []
    probe_cov_1x, probe_cov_5x, cgi_cov_1x, cgi_cov_5x = [], [], [], []
    valid_chrs = {f"chr{c}": c for c in range(1, 23)}

    for si, (gsm, label) in enumerate(GSE133855_PG_SAMPLES):
        fname = f"{gsm}_{label}.cout.txt.gz"
        url = f"https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM3928nnn/{gsm}/suppl/{fname}"
        gz_path = download_if_missing(url, raw_dir / fname)

        sample_ids.append(f"{gsm}_{label}")
        stages.append(label.split("_")[1])

        # Read canonical autosomal CG sites and collapse +/- strands onto the forward C coordinate
        keys_list, m_list, u_list = [], [], []
        with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 7 or parts[3] != "CG":
                    continue
                ch_num = valid_chrs.get(parts[0])
                if ch_num is None:
                    continue
                mc, uc = int(parts[5]), int(parts[6])
                if mc + uc == 0:
                    continue
                pos = int(parts[1])
                cpg_pos = pos - 1 if parts[2] == "-" else pos
                keys_list.append(ch_num * 1_000_000_000 + cpg_pos)
                m_list.append(mc)
                u_list.append(uc)

        keys = np.array(keys_list, dtype=np.int64)
        m_vals = np.array(m_list, dtype=np.int32)
        u_vals = np.array(u_list, dtype=np.int32)

        order = np.argsort(keys)
        s_keys, s_m, s_u = keys[order], m_vals[order], u_vals[order]
        uniq = np.empty(len(s_keys), dtype=bool)
        uniq[0], uniq[1:] = True, s_keys[1:] != s_keys[:-1]
        starts = np.where(uniq)[0]

        u_keys = s_keys[starts]
        u_m = np.add.reduceat(s_m, starts)
        u_n = u_m + np.add.reduceat(s_u, starts)
        u_chr = (u_keys // 1_000_000_000).astype(np.int32)
        u_pos = (u_keys % 1_000_000_000).astype(np.int64)

        pos_in_u = np.searchsorted(u_keys, sorted_pkeys)
        valid = pos_in_u < len(u_keys)
        matched = np.where(valid)[0]
        exact = u_keys[pos_in_u[matched]] == sorted_pkeys[matched]
        hit_p = matched[exact]
        hit_u = pos_in_u[hit_p]
        orig_p = p_order[hit_p]
        mat_probe_m[si, orig_p] = np.clip(u_m[hit_u], 0, 32000).astype(np.int16)
        mat_probe_n[si, orig_p] = np.clip(u_n[hit_u], 0, 32000).astype(np.int16)

        probe_cov_1x.append(float((mat_probe_n[si] >= 1).mean()))
        probe_cov_5x.append(float((mat_probe_n[si] >= 5).mean()))

        for ch in range(1, 23):
            c_idx, s_arr, e_arr = cgi_by_chr[ch]
            if len(c_idx) == 0:
                continue
            cl, cr = np.searchsorted(u_chr, ch, side="left"), np.searchsorted(u_chr, ch, side="right")
            if cr <= cl:
                continue
            cp = u_pos[cl:cr]
            cm = np.concatenate(([0], np.cumsum(u_m[cl:cr], dtype=np.int64)))
            cn = np.concatenate(([0], np.cumsum(u_n[cl:cr], dtype=np.int64)))
            li, ri = np.searchsorted(cp, s_arr, side="left"), np.searchsorted(cp, e_arr, side="right")
            mat_cgi_m[si, c_idx] = (cm[ri] - cm[li]).astype(np.int32)
            mat_cgi_n[si, c_idx] = (cn[ri] - cn[li]).astype(np.int32)

        cgi_cov_1x.append(float((mat_cgi_n[si] >= 1).mean()))
        cgi_cov_5x.append(float((mat_cgi_n[si] >= 5).mean()))
        print(f"  [{si+1:2d}/{n_mat}] {label}: 450K >=5x={probe_cov_5x[-1]*100:.1f}% -> CGI >=5x={cgi_cov_5x[-1]*100:.1f}%")

    np.savez_compressed(
        out_npz,
        sample_ids=np.array(sample_ids),
        stages=np.array(stages),
        cgi_m=mat_cgi_m,
        cgi_n=mat_cgi_n,
        probe_m=mat_probe_m,
        probe_n=mat_probe_n,
        probe_cov_1x=np.array(probe_cov_1x),
        probe_cov_5x=np.array(probe_cov_5x),
        cgi_cov_1x=np.array(cgi_cov_1x),
        cgi_cov_5x=np.array(cgi_cov_5x),
    )
    print(f"  [done] Saved {out_npz.name}")
    return out_npz


def main():
    parser = argparse.ArgumentParser(description="Download and prepare GEO data for gamete methylation proof-of-concept.")
    parser.add_argument("--data-dir", type=Path, default=Path("./data"), help="Target directory for downloaded and cached files.")
    args = parser.parse_args()

    args.data_dir.mkdir(parents=True, exist_ok=True)
    manifest_gz = download_if_missing(GPL_URL, args.data_dir / "GPL13534_manifest.csv.gz")
    probes_df, cgi_df, cgi_probe_map = load_450k_manifest(manifest_gz)
    pat_npz = build_paternal_cache(args.data_dir, probes_df, cgi_df, cgi_probe_map)
    build_maternal_cache(args.data_dir, pat_npz)


if __name__ == "__main__":
    main()
