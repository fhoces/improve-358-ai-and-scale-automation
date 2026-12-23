"""O*NET tasks and OEWS May 2023: which occupations each industry pays for, and the national wage of each occupation.
Inputs: inputs/onet/ts_<release>.txt (Task Statements) and occupations_<release>.txt (Occupation Data), inputs/oesm23in4/nat4d_M2023_dl.xlsx, out/firms_by_industry.csv.
Outputs: out/tasks.csv (one line per task item), out/wagebill.csv (industry, O*NET occupation, share), out/industries.csv."""
import os, re, sys, numpy as np, pandas as pd
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
p = lambda *a: os.path.join(HERE, *a)
RELEASE = "29_1"                     # the release in force at the first draft (March 2025)
TOP = 239200                         # May 2023 top code of the annual wage ("#" in the file)
# OEWS codes that hold several detailed occupations (the file's own combinations)
COMBINED = {"13-1020": "13-102[1-3]", "13-2020": "13-202[23]", "21-1018": "21-101[14]", "25-2052": "25-205[56]",
            "25-9045": "25-904[239]", "29-2010": "29-201[12]", "31-1120": "31-112[12]", "39-7010": "39-701[12]",
            "47-4090": "47-409[0-9]", "51-2028": "51-202[238]", "51-2090": "51-209[29]", "53-1047": "53-104[23479]"}
# 2022 NAICS of the OEWS to the 2017 NAICS of the BDS, where the code or its content changed
TO_2017 = {"4491": "4421", "4492": "4431", "4550": "4522 4523", "4561": "4461", "4571": "4471", "4581": "4481", "4582": "4482",
           "4583": "4483", "4591": "4511", "4592": "4512", "4593": "4531", "4599": "4539", "4590": "4532 4533", "5131": "5111",
           "5132": "5112", "5161": "5151", "5162": "5152", "5170": "5173 5174 5179", "5192": "5191"}


def bds_codes(naics, title, known):
    m = re.search(r"\(([\d, and]+) only\)", title)
    if naics[:4] in TO_2017:
        return TO_2017[naics[:4]].split()
    if m:
        return re.findall(r"\d{4}", m.group(1))
    return [k for k in known if k.startswith(naics[:4].rstrip("0"))]


def main():
    t = pd.read_csv(p("inputs", "onet", f"ts_{RELEASE}.txt"), sep="\t")
    t = t.rename(columns={"O*NET-SOC Code": "onet", "Task ID": "task_id", "Task": "task"})
    d = pd.read_excel(p("inputs", "oesm23in4", "nat4d_M2023_dl.xlsx"), dtype=str)
    tot = d[d.O_GROUP == "total"].copy(); x = d[d.O_GROUP == "detailed"].copy()
    assert not x.duplicated(["NAICS", "OCC_CODE"]).any()
    x["emp"] = pd.to_numeric(x.TOT_EMP, errors="coerce")
    x["wage"] = pd.to_numeric(x.A_MEAN.where(x.A_MEAN != "#", str(TOP)), errors="coerce")
    x["wage"] = x.wage.fillna(pd.to_numeric(x.H_MEAN, errors="coerce")*2080)
    cover = x.groupby("NAICS").emp.sum()/tot.set_index("NAICS").TOT_EMP.astype(float); cells = x.emp.isna()
    x = x.dropna(subset=["emp"])
    nat = x.dropna(subset=["wage"]).groupby("OCC_CODE").apply(lambda g: np.average(g.wage, weights=g.emp), include_groups=False)
    x["wage"] = x.wage.fillna(x.OCC_CODE.map(nat)); x = x.dropna(subset=["wage"]); x["bill"] = x.emp*x.wage
    rows, occ = [], sorted(t.onet.unique())
    link = []
    for c in x.OCC_CODE.unique():
        hit = [o for o in occ if re.match(COMBINED.get(c, re.escape(c)), o)]
        link += [(c, o, 1/len(hit)) for o in hit]          # equal split between the O*NET occupations of one code
    link = pd.DataFrame(link, columns=["OCC_CODE", "onet", "part"])
    w = x.merge(link, on="OCC_CODE"); w["bill_o"] = w.bill*w.part
    share = w.groupby(["NAICS", "onet"]).bill_o.sum().reset_index()
    kept = share.groupby("NAICS").bill_o.sum()/x.groupby("NAICS").bill.sum()
    share["share"] = share.bill_o/share.groupby("NAICS").bill_o.transform("sum")
    share[["NAICS", "onet", "share"]].to_csv(p("out", "wagebill.csv"), index=False)
    t["wage"] = t.onet.map(link.assign(w=link.OCC_CODE.map(nat)).groupby("onet").w.mean())
    names = pd.read_csv(p("inputs", "onet", f"occupations_{RELEASE}.txt"), sep="\t").set_index("O*NET-SOC Code").Title
    t["occupation"] = t.onet.map(names)
    t[["task_id", "onet", "occupation", "task", "wage"]].to_csv(p("out", "tasks.csv"), index=False)
    f = pd.read_csv(p("out", "firms_by_industry.csv"), dtype={"vcnaics4": str}).set_index("vcnaics4")
    ind = tot[["NAICS", "NAICS_TITLE"]].copy(); ind["emp"] = tot.TOT_EMP.astype(float); ind["wage"] = tot.A_MEAN.astype(float)
    n = []
    for a, b in zip(ind.NAICS, ind.NAICS_TITLE):
        k = [q for q in bds_codes(a, b, list(f.index)) if q in f.index]
        n.append(f.firms[k].sum() if k and a[:3] != "999" else np.nan)
    ind["firms"] = n; ind["firms_from"] = np.where(ind.firms.isna(), "median employees per firm", "BDS 2022")
    ind["firms"] = ind.firms.fillna(ind.emp/(ind.emp/ind.firms).median()).round().clip(lower=1)
    ind["kept_wagebill"] = ind.NAICS.map(kept)
    ind.to_csv(p("out", "industries.csv"), index=False)
    o = [f"industries in OEWS May 2023 at 4 digits: {len(ind)} (printed 247)",
         f"O*NET {RELEASE.replace('_', '.')}: {len(t)} task items, {t.onet.nunique()} occupations (printed 18,939 and 924)"]
    for q in sorted(os.listdir(p("inputs", "onet"))):
        if q.startswith("ts_"):
            z = pd.read_csv(p("inputs", "onet", q), sep="\t"); o.append(f"   release {q[3:-4].replace('_', '.')}: {len(z)} task items, {z['O*NET-SOC Code'].nunique()} occupations")
    o += [f"industries with firm counts from the BDS: {(ind.firms_from == 'BDS 2022').sum()}; the others: {', '.join(ind.NAICS[ind.firms_from != 'BDS 2022'])}",
          f"share of the wage bill in occupations that have O*NET tasks: median {kept.median():.3f}, lowest {kept.min():.3f}",
          f"occupation cells of the OEWS with no published employment, left out: {cells.sum()} of {len(cells)}; employment covered by the others: median {cover.median():.3f}, lowest {cover.min():.3f}",
          f"tasks whose occupation has no OEWS wage: {int(t.wage.isna().sum())}"]
    open(p("out", "public_side.txt"), "w").write("\n".join(o) + "\n"); print("\n".join(o))


if __name__ == "__main__":
    main()
