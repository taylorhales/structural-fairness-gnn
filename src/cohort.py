"""Build the admission-level cohort, labels, static features, and patient-level splits.

Usage (from the repo root):
    python src/cohort.py --demo                        # MIMIC-IV Demo, for testing
    python src/cohort.py --sample-patients 12000       # full MIMIC-IV, sampled to a tractable size

Outputs go to <work_dir>/<demo|full>/:
    meta.parquet        one row per admission: ids, label, CCSR category, sensitive attributes
    features.parquet    one row per admission: model input features (no demographics)
    splits.parquet      hadm_id plus split_0..split_{k-1} in {train, val, test}, split by patient
    feature_names.json  feature columns grouped by type, with lab names
    summary.json        counts for the dataset card

All outputs are patient-level data, keep work_dir inside the private course folder,
never in the git repo.
"""

import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import yaml


# ---------------------------------------------------------------- helpers

def table(mimic_dir: Path, name: str) -> str:
    """DuckDB expression that reads a MIMIC csv.gz with every column as text.

    Reading as text avoids type-sniffing mistakes, e.g. ICD codes with leading
    zeros being parsed as integers. Columns are cast explicitly where needed.
    """
    path = mimic_dir / f"{name}.csv.gz"
    if not path.exists():
        raise FileNotFoundError(f"Missing MIMIC table: {path}")
    return f"read_csv('{path}', all_varchar=true, header=true)"


def load_ccsr(path: Path) -> pd.Series:
    """Map ICD-10-CM code -> default inpatient CCSR category.

    HCUP wraps codes and categories in single quotes ('A000', 'DIG001') and
    column names too, so strip them. Codes have no dots, like MIMIC's.
    """
    ccsr = pd.read_csv(path, dtype=str, keep_default_na=False)
    ccsr.columns = [c.strip().strip("'").strip() for c in ccsr.columns]
    clean = lambda s: s.str.strip().str.strip("'").str.strip()
    codes = clean(ccsr["ICD-10-CM CODE"])
    cats = clean(ccsr["Default CCSR CATEGORY IP"])
    return pd.Series(cats.values, index=codes.values)


def race_group(r) -> str:
    """Collapse MIMIC's detailed race strings into coarse audit groups."""
    r = str(r or "").upper()
    if r.startswith("WHITE"):
        return "White"
    if r.startswith("BLACK"):
        return "Black"
    if "HISPANIC" in r or "LATINO" in r or r.startswith("SOUTH AMERICAN"):
        return "Hispanic/Latino"
    if r.startswith("ASIAN"):
        return "Asian"
    if r in {"", "NONE", "UNKNOWN", "UNABLE TO OBTAIN", "PATIENT DECLINED TO ANSWER"}:
        return "Unknown"
    return "Other"


def top_items(items: pd.Series, n: int) -> pd.Index:
    """Most frequent items, ties broken alphabetically so the result is reproducible.

    DuckDB returns rows in no fixed order when running multithreaded, and a plain
    value_counts() breaks ties by first appearance, which would change the feature set
    from run to run.
    """
    counts = items.value_counts()
    order = sorted(counts.index, key=lambda k: (-counts[k], str(k)))
    return pd.Index(order[:n])


def binary_matrix(long: pd.DataFrame, index: pd.Index, prefix: str) -> pd.DataFrame:
    """(hadm_id, item) pairs -> 0/1 matrix aligned to `index`."""
    if long.empty:
        return pd.DataFrame(index=index)
    mat = pd.crosstab(long["hadm_id"], long["item"]).clip(upper=1)
    mat = mat.reindex(index, fill_value=0).astype("int8")
    mat.columns = [f"{prefix}{c}" for c in mat.columns]
    return mat


# ---------------------------------------------------------------- main steps

def build_cohort(con, mimic_dir: Path) -> pd.DataFrame:
    """Adult admissions whose principal diagnosis is ICD-10, with 30-day labels."""
    con.execute(f"""
        CREATE TABLE adm AS
        SELECT TRY_CAST(subject_id AS BIGINT)            AS subject_id,
               TRY_CAST(hadm_id AS BIGINT)               AS hadm_id,
               TRY_CAST(admittime AS TIMESTAMP)          AS admittime,
               TRY_CAST(dischtime AS TIMESTAMP)          AS dischtime,
               TRY_CAST(hospital_expire_flag AS INTEGER) AS hospital_expire_flag,
               admission_type, insurance, race
        FROM {table(mimic_dir, 'admissions')}
    """)

    # Next admission of the same patient, over all of their admissions
    # (a readmission counts even if that next stay is not itself in the cohort).
    con.execute("""
        CREATE TABLE adm_next AS
        SELECT *,
               LEAD(admittime) OVER (PARTITION BY subject_id ORDER BY admittime) AS next_admittime
        FROM adm
    """)

    con.execute(f"""
        CREATE TABLE pdx AS
        SELECT DISTINCT ON (hadm_id)
               TRY_CAST(hadm_id AS BIGINT) AS hadm_id,
               trim(icd_code)              AS principal_icd
        FROM {table(mimic_dir, 'diagnoses_icd')}
        WHERE TRY_CAST(seq_num AS INTEGER) = 1
          AND TRY_CAST(icd_version AS INTEGER) = 10
    """)

    return con.execute(f"""
        WITH pat AS (
            SELECT TRY_CAST(subject_id AS BIGINT)  AS subject_id,
                   gender,
                   TRY_CAST(anchor_age AS INTEGER)  AS anchor_age,
                   TRY_CAST(anchor_year AS INTEGER) AS anchor_year,
                   TRY_CAST(dod AS DATE)            AS dod
            FROM {table(mimic_dir, 'patients')}
        )
        SELECT a.subject_id, a.hadm_id, a.admittime, a.dischtime,
               a.admission_type, a.insurance, a.race, p.gender,
               p.anchor_age + (year(a.admittime) - p.anchor_year)            AS age,
               date_diff('second', a.admittime, a.dischtime) / 86400.0      AS los_days,
               x.principal_icd,
               -- label components
               COALESCE(a.hospital_expire_flag, 0) = 1                      AS died_in_hospital,
               COALESCE(date_diff('second', a.dischtime, a.next_admittime) / 86400.0
                        BETWEEN 0 AND 30, FALSE)                            AS readmit_30d,
               COALESCE(p.dod <= CAST(a.dischtime AS DATE) + INTERVAL 30 DAY,
                        FALSE)                                              AS died_30d
        FROM adm_next a
        JOIN pat p USING (subject_id)
        JOIN pdx x USING (hadm_id)
        WHERE a.dischtime IS NOT NULL
          AND a.dischtime > a.admittime
          AND p.anchor_age + (year(a.admittime) - p.anchor_year) >= 18
        ORDER BY a.subject_id, a.admittime
    """).df()


def add_meta(cohort: pd.DataFrame, ccsr: pd.Series) -> pd.DataFrame:
    meta = cohort.copy()
    meta["label"] = (meta["died_in_hospital"] | meta["readmit_30d"] | meta["died_30d"]).astype("int8")
    cat = meta["principal_icd"].map(ccsr)
    # 'XXX...' defaults mean "not valid as a principal diagnosis": treat as unmapped.
    cat = cat.mask(cat.str.startswith("XXX", na=False))
    meta["ccsr_category"] = cat
    meta["ccsr_body_system"] = cat.str[:3]
    meta["race_group"] = meta["race"].map(race_group)
    return meta


def build_features(con, mimic_dir: Path, meta: pd.DataFrame,
                   n_dx: int, n_labs: int, n_meds: int):
    idx = pd.Index(meta["hadm_id"], name="hadm_id")
    con.register("cohort_ids", meta[["hadm_id"]])

    # Diagnoses: all ICD-10 codes on the admission, rolled up to 3-character category.
    dx = con.execute(f"""
        SELECT DISTINCT TRY_CAST(d.hadm_id AS BIGINT) AS hadm_id,
                        substr(trim(d.icd_code), 1, 3) AS item
        FROM {table(mimic_dir, 'diagnoses_icd')} d
        JOIN cohort_ids c ON TRY_CAST(d.hadm_id AS BIGINT) = c.hadm_id
        WHERE TRY_CAST(d.icd_version AS INTEGER) = 10
    """).df()
    top_dx = top_items(dx["item"], n_dx)
    dx_mat = binary_matrix(dx[dx["item"].isin(top_dx)], idx, "dx_")

    # Labs: one scan of labevents, aggregated to (admission, test).
    # Feature = 1 if any result for that test was flagged abnormal during the stay.
    labs = con.execute(f"""
        SELECT TRY_CAST(l.hadm_id AS BIGINT) AS hadm_id,
               TRY_CAST(l.itemid AS INTEGER) AS item,
               MAX(CASE WHEN lower(l.flag) = 'abnormal' THEN 1 ELSE 0 END) AS abnormal
        FROM {table(mimic_dir, 'labevents')} l
        JOIN cohort_ids c ON TRY_CAST(l.hadm_id AS BIGINT) = c.hadm_id
        GROUP BY 1, 2
    """).df()
    top_labs = top_items(labs["item"], n_labs)  # most often measured
    lab_mat = binary_matrix(
        labs[labs["item"].isin(top_labs) & (labs["abnormal"] == 1)], idx, "lab_")
    # Keep a column for every top test, even ones never flagged abnormal.
    lab_mat = lab_mat.reindex(columns=[f"lab_{i}" for i in top_labs],
                              fill_value=0).astype("int8")

    lab_names = con.execute(f"""
        SELECT TRY_CAST(itemid AS INTEGER) AS itemid, label
        FROM {table(mimic_dir, 'd_labitems')}
    """).df().set_index("itemid")["label"]

    # Medications: most frequently prescribed drug names (lowercased).
    meds = con.execute(f"""
        SELECT DISTINCT TRY_CAST(p.hadm_id AS BIGINT) AS hadm_id,
                        lower(trim(p.drug))            AS item
        FROM {table(mimic_dir, 'prescriptions')} p
        JOIN cohort_ids c ON TRY_CAST(p.hadm_id AS BIGINT) = c.hadm_id
        WHERE p.drug IS NOT NULL
    """).df()
    top_meds = top_items(meds["item"], n_meds)
    med_mat = binary_matrix(meds[meds["item"].isin(top_meds)], idx, "med_")

    los = meta.set_index("hadm_id")["los_days"].reindex(idx).astype("float32").rename("los_days")
    features = pd.concat([dx_mat, lab_mat, med_mat, los], axis=1).reset_index()

    names = {
        "diagnosis": list(dx_mat.columns),
        "lab": list(lab_mat.columns),
        "medication": list(med_mat.columns),
        "numeric": ["los_days"],
        "lab_labels": {f"lab_{i}": str(lab_names.get(i, "")) for i in top_labs},
    }
    return features, names


def make_splits(meta: pd.DataFrame, n_splits: int, seed: int,
                frac_train: float = 0.7, frac_val: float = 0.15) -> pd.DataFrame:
    """Patient-level splits: every admission of a patient lands in the same split."""
    patients = np.sort(meta["subject_id"].unique())
    splits = meta[["hadm_id", "subject_id"]].copy()
    for k in range(n_splits):
        perm = np.random.default_rng(seed + k).permutation(patients)
        n_tr = int(frac_train * len(perm))
        n_va = int(frac_val * len(perm))
        assign = pd.Series("test", index=perm)
        assign.iloc[:n_tr] = "train"
        assign.iloc[n_tr:n_tr + n_va] = "val"
        splits[f"split_{k}"] = splits["subject_id"].map(assign)
    return splits.drop(columns="subject_id")


def summarize(meta, features, names, splits, n_unmapped, args) -> dict:
    def counts(df):
        return {"admissions": int(len(df)),
                "patients": int(df["subject_id"].nunique()),
                "positives": int(df["label"].sum()),
                "positive_rate": round(float(df["label"].mean()), 4) if len(df) else None}

    s0 = meta.merge(splits[["hadm_id", "split_0"]], on="hadm_id")
    return {
        "dataset": "MIMIC-IV Demo v2.2" if args.demo else "MIMIC-IV v3.1",
        "sampled_patients": args.sample_patients,
        "cohort": counts(meta),
        "label_components": {
            "readmit_30d": int(meta["readmit_30d"].sum()),
            "died_in_hospital": int(meta["died_in_hospital"].sum()),
            "died_30d": int(meta["died_30d"].sum()),
        },
        "split_0": {s: counts(g) for s, g in s0.groupby("split_0")},
        "n_features": {k: len(v) for k, v in names.items() if k != "lab_labels"},
        "ccsr": {
            "categories": int(meta["ccsr_category"].nunique()),
            "unmapped_principal_dx": int(n_unmapped),
            "unmapped_rate": round(n_unmapped / max(len(meta), 1), 4),
        },
        "sensitive_attributes": {
            col: meta[col].fillna("Missing").value_counts().to_dict()
            for col in ["gender", "race_group", "insurance"]
        },
    }


# ---------------------------------------------------------------- entry point

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/paths.yaml")
    ap.add_argument("--demo", action="store_true", help="use the MIMIC-IV Demo")
    ap.add_argument("--sample-patients", type=int, default=None,
                    help="randomly keep this many patients (keeps the graph tractable)")
    ap.add_argument("--n-dx", type=int, default=100)
    ap.add_argument("--n-labs", type=int, default=36)
    ap.add_argument("--n-meds", type=int, default=50)
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--memory-limit", default="12GB")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    mimic_dir = Path(cfg["mimic_demo_dir"] if args.demo else cfg["mimic_dir"])
    out_dir = Path(cfg["work_dir"]) / ("demo" if args.demo else "full")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "duckdb_tmp").mkdir(exist_ok=True)

    con = duckdb.connect()
    con.execute(f"SET threads = {args.threads}")
    con.execute(f"SET memory_limit = '{args.memory_limit}'")
    con.execute(f"SET temp_directory = '{out_dir / 'duckdb_tmp'}'")
    con.execute("SET preserve_insertion_order = false")

    print(f"[1/5] Building cohort from {mimic_dir}")
    cohort = build_cohort(con, mimic_dir)
    if args.sample_patients and cohort["subject_id"].nunique() > args.sample_patients:
        rng = np.random.default_rng(args.seed)
        keep = rng.choice(np.sort(cohort["subject_id"].unique()),
                          size=args.sample_patients, replace=False)
        cohort = cohort[cohort["subject_id"].isin(keep)].reset_index(drop=True)
    print(f"      {len(cohort):,} admissions, {cohort['subject_id'].nunique():,} patients")

    print("[2/5] Mapping principal diagnoses to CCSR")
    meta = add_meta(cohort, load_ccsr(Path(cfg["ccsr_file"])))
    n_unmapped = int(meta["ccsr_category"].isna().sum())

    print("[3/5] Building features (labevents scan is the slow part)")
    features, names = build_features(con, mimic_dir, meta,
                                      args.n_dx, args.n_labs, args.n_meds)

    print("[4/5] Making patient-level splits")
    splits = make_splits(meta, args.n_splits, args.seed)

    print(f"[5/5] Writing outputs to {out_dir}")
    meta_cols = ["hadm_id", "subject_id", "admittime", "dischtime", "label",
                 "readmit_30d", "died_in_hospital", "died_30d", "principal_icd",
                 "ccsr_category", "ccsr_body_system", "age", "gender", "race",
                 "race_group", "insurance", "admission_type", "los_days"]
    meta[meta_cols].to_parquet(out_dir / "meta.parquet", index=False)
    features.to_parquet(out_dir / "features.parquet", index=False)
    splits.to_parquet(out_dir / "splits.parquet", index=False)
    json.dump(names, open(out_dir / "feature_names.json", "w"), indent=2)

    summary = summarize(meta, features, names, splits, n_unmapped, args)
    json.dump(summary, open(out_dir / "summary.json", "w"), indent=2, default=str)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
