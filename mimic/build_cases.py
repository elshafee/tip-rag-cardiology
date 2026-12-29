"""Build the 600 templated MIMIC-IV cases. Needs your own credentialed copy of MIMIC-IV v3.1.

    python mimic/build_cases.py --mimic /path/to/mimic-iv-3.1 --out private/cases.jsonl

The output is patient-level data under the PhysioNet Data Use Agreement. Keep it on your computer:
`private/` is ignored by git, and the script refuses to write inside the repository anywhere else.
The diagnosis defines the label and is never written into the text.
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tiprag.data import ROOT, write_jsonl  # noqa: E402

GROUPS = {"nstemi_suspected": 149, "nstemi_high_risk": 226, "nstemi_low_risk": 225}  # 149 = every eligible patient
TROPONIN_ITEMS = "51002, 51003, 52642"


def safe_output(path):
    path = Path(path).resolve()
    if ROOT in path.parents and (ROOT / "private") not in path.parents:
        sys.exit("Patient-level output must go to private/ or outside the repository.")
    return path


def main():
    import duckdb
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mimic", required=True)
    ap.add_argument("--out", default="private/cases.jsonl")
    args = ap.parse_args()
    out, hosp = safe_output(args.out), Path(args.mimic) / "hosp"
    db = duckdb.connect()
    db.execute(f"create table dx as select * from read_csv('{hosp}/diagnoses_icd.csv.gz', all_varchar=true)")
    # principal diagnosis: NSTEMI, unstable angina, or non-specific chest pain (ICD-9 and ICD-10)
    rows = db.execute("""
        select subject_id::bigint, hadm_id::bigint h,
               case when icd_code like '4107%' or icd_code = 'I214' then 'nstemi_high_risk'
                    when icd_code in ('4111', 'I200') then 'nstemi_suspected' else 'nstemi_low_risk' end
        from dx
        where seq_num = '1'
          and ((icd_version = '9' and (icd_code like '4107%' or icd_code = '4111' or icd_code like '7865%'))
            or (icd_version = '10' and (icd_code in ('I214', 'I200') or icd_code like 'R07%')))
        order by h""").fetchall()
    random.Random(20261225).shuffle(rows)
    seen, picked = set(), []
    for node, size in GROUPS.items():  # one admission per patient
        taken = 0
        for subject, admission, label in rows:
            if label == node and subject not in seen and taken < size:
                seen.add(subject)
                picked.append((subject, admission, node))
                taken += 1
    db.execute("create table pick(s bigint, h bigint, n varchar)")
    db.executemany("insert into pick values (?, ?, ?)", picked)
    cases = db.execute(f"""
        with a as (select p.*, ad.admittime::timestamp t from pick p
                   join read_csv('{hosp}/admissions.csv.gz') ad on ad.hadm_id = p.h),
             l as (select a.h, count(*) k, sum((l.flag = 'abnormal')::int) raised from a
                   join read_csv('{hosp}/labevents.csv.gz') l
                     on l.subject_id = a.s and l.itemid in ({TROPONIN_ITEMS})
                    and l.charttime between a.t - interval 24 hour and a.t + interval 24 hour group by 1)
        select a.n, pt.gender, pt.anchor_age + year(a.t) - pt.anchor_year, coalesce(l.k, 0), coalesce(l.raised, 0),
               exists(select 1 from dx where dx.hadm_id::bigint = a.h
                      and (icd_code like '250%' or icd_code like 'E10%' or icd_code like 'E11%')),
               exists(select 1 from dx where dx.hadm_id::bigint = a.h and icd_code in ('Z992', 'V4511'))
        from a join read_csv('{hosp}/patients.csv.gz') pt on pt.subject_id = a.s left join l on l.h = a.h
        order by a.n, a.h""").fetchall()
    records = []
    for i, (node, sex, age, tests, raised, diabetes, dialysis) in enumerate(cases):
        text = f"{age} year old {'man' if sex == 'M' else 'woman'} with chest pain."
        text += " Diabetic." * bool(diabetes) + " On dialysis." * bool(dialysis)
        text += (" Troponin elevated." if raised else
                 f" Troponin normal on {tests} test{'s' if tests > 1 else ''}." if tests else " No lab results yet.")
        records.append({"id": f"m{i:03d}", "node": node, "text": text})
    write_jsonl(out, records)
    print(len(records), "cases written to", out)


if __name__ == "__main__":
    main()
