"""Assemble table_check.csv: every table entry of draft 4 beside the value recomputed by verify.py."""
import json, csv, pathlib
D = pathlib.Path(__file__).resolve().parent / "data"
L = lambda n: json.load(open(D / f"verify_{n}.json"))
rows = []
def add(table, row, column, old, new, note=""):
    diff = "" if old is None or new is None else f"{new - old:+.4g}"
    rows.append(dict(table=table, row=row, column=column, draft4=old, recomputed=new, difference=diff, note=note))

# Table: short-wave onset
old = {("B", 2.05): (0.3155, 4.715, 0.869, 0.0285, 0.0696), ("B", 2.30): (0.3262, 3.909, 0.744, 0.0115, 0.0145),
       ("B", 2.50): (0.3220, 3.639, 0.702, 0.0075, 0.0084), ("C", 1.20): (0.5522, 4.546, 0.618, 0.0062, 0.0064),
       ("C", 1.50): (0.5058, 4.344, 0.569, 0.0019, 0.0019), ("C", 2.00): (0.4333, 4.192, 0.542, 0.0006, 0.0006)}
for o in L("onset"):
    k = (o["model"], o["a"])
    for col, key, v in zip(["tau*", "xi*", "w_g", "dtau computed", "dtau predicted"],
                           ["tstar", "xistar", "wg", "dtau_computed", "dtau_predicted"], old[k]):
        add("onset (tab:onset)", f"{k[0]} a={k[1]}", col, v, round(o[key], 4))

# Table: class counts
oldc = {"A_0.0": (1316, 230, 434, 260, 0), "A_0.25": (984, 239, 694, 323, 0), "A_0.5": (803, 127, 873, 437, 0),
        "B_0.25": (1316, 185, 464, 275, 0), "B_0.5": (955, 49, 846, 315, 75),
        "C_0.25": (1552, 131, 329, 228, 0), "C_0.5": (1356, 70, 573, 217, 24)}
if (D / "verify_counts.json").exists():
    c = L("counts")
    for k, v in oldc.items():
        for col, ov in zip(["stable", "cuu", "au", "cdu", "local"], v):
            add("class counts (tab:counts)", "tau=0" if k == "A_0.0" else k.replace("_", ", tau="), col, ov, c[k][col],
                f"{c[k]['err']} classification errors" if c[k]["err"] else "")

# Table: validation
oldv = [(-0.7713, -0.7717), (0.2425, 0.2386), (0.0898, 0.0902), (-0.0094, -0.0096), (0.4174, 0.4147),
        (-0.1434, -0.1454), (0.0019, -0.0011)]
for i, o in enumerate(L("validation")):
    r = f"{o['model']} he={o['he']} a={o['a']} tau={o['tau']}"
    ot, os_ = oldv[i] if i < 7 else (None, None)
    note = "" if i < 7 else "new row (case of Fig. 1)"
    add("validation (tab:validation)", r, "G(c) theory", ot, round(o["Gc"], 4), note)
    add("validation (tab:validation)", r, "G(c) simulation", os_, round(o["sim"], 4),
        note or "draft 4: forward Euler on the nonlinear model; now Heun on eq. (2)")

# Table: IDM
oldi = [(0.0010, -0.0091, -0.0103), (0.0026, -0.1121, -0.1128), (0.1096, 0.0962, 0.0949), (0.0444, -0.1630, -0.1629),
        (0.0116, -0.0251, -0.0265)]
for o, ov in zip(L("idm"), oldi):
    r = f"{o['delays']} rho={o['rho']} tau={o['tau']}"
    for col, key, v in zip(["sigma", "G(c)", "simulation"], ["sigma", "Gc", "sim"], ov):
        add("IDM (tab:idm)", r, col, v, round(o[key], 4), "fit window now 250-500 s" if key == "sim" else "")

# Table: beta
for o, ov in zip(L("beta"), [(0.20, 0.42), (0.96, 1.00), (1.73, 0.42), (1.93, 0.07)]):
    add("beta (tab:beta)", f"he={o['he']}", "v_e", ov[0], round(o["ve"], 2))
    add("beta (tab:beta)", f"he={o['he']}", "beta", ov[1], round(o["beta"], 2))

# Table: saddle vs min-max vs simulation
oldp = [(0.0083, 0.734, -0.0572, -0.0572, -0.0481), (0.0251, 0.715, -0.0328, -0.0328, -0.0481),
        (0.0505, 0.689, 0.0027, 0.0027, 0.0112), (0.0844, 0.659, 0.0477, 0.0477, 0.0392),
        (0.0058, 0.566, 0.0003, 0.0003, 0.0054), (0.0173, 0.561, 0.0124, 0.0124, 0.0054),
        (0.0343, 0.554, 0.0301, 0.0301, 0.0349), (0.0563, 0.546, 0.0531, 0.0531, 0.0492)]
for o, ov in zip(L("pinch"), oldp):
    r = f"{o['model']} a={o['a']} tau-tau*={o['dtau']}"
    for col, key, v in zip(["eps", "w_g", "saddle", "min-max", "simulation"], ["eps", "wg", "saddle", "minmax", "sim"], ov):
        note = ("draft 4 used dt=0.005, which rounded tau*+0.002 and tau*+0.006 to the same delay; "
                "now dt divides tau exactly") if key == "sim" else ""
        add("pinch (tab:pinch)", r, col, v, round(o[key], 4), note)

# Table: convergence
oldg = [0.1206372, 0.2898574, 0.4173795, 0.2451699]
olds = {0.02: [0.11655, 0.28554, 0.41330, None], 0.005: [0.11657, 0.28535, 0.41265, None],
        0.0025: [0.11657, 0.28534, 0.41262, None]}
for i, o in enumerate(L("conv")):
    r = "{} he={} a={} tau={}".format(*o["case"])
    for key in ["N8", "N30", "nxi12", "nxi192"]:
        add("convergence (tab:conv)", r, f"G(c) {key}", oldg[i], round(o[key], 7))
    for dt in (0.02, 0.01, 0.005, 0.0025):
        add("convergence (tab:conv)", r, f"simulation dt={dt}", olds.get(dt, [None] * 4)[i], round(o[f"sim{dt}"], 5),
            "draft 4: forward Euler on the nonlinear model; now Heun on eq. (2)")

# Remark: (P1)/(P2) check
p = L("p1"); gaps = [o["gap"] for o in p if o["gap"] is not None]
add("remark (P1) check", "all models, h_e=2", "string-unstable points", 698, len(p), "grid tau 0.05-0.9, a 0.2-2.5, 18x18 per model")
add("remark (P1) check", "all models, h_e=2", "min gap to competing maximum", 0.087, round(min(gaps), 3))
add("remark (P1) check", "all models, h_e=2", "min root separation", 0.019, round(min(o["sep"] for o in p), 4))

out = D.parent / "table_check.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), "rows ->", out)
