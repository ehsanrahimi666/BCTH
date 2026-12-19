#!/usr/bin/env python3
# =============================================================================
#  Phylogenetic regressions for the niche-breadth / range-size analysis
#  Rahimi & Jung
# =============================================================================
#  Fits phylogenetic generalized least squares models of breadth effect size on
#  log10 range area, within each taxon.
#
#  Topologies are retrieved from the Open Tree of Life via its taxonomic name
#  resolution and induced-subtree services, so no manual tree download is
#  needed. The synthetic tree carries no branch lengths, so Grafen (1989)
#  lengths are applied, as in ape::compute.brlen. Pagel's lambda is estimated
#  by maximum likelihood alongside the regression, so that in the absence of
#  phylogenetic signal the model reduces to ordinary least squares.
#
#  Three levels of control, best available used, all reported:
#    1. PGLS on a dated tree supplied by the user (--trees taxon=path.nwk)
#    2. PGLS on the Open Tree topology with Grafen lengths (automatic)
#    3. Genus-level taxonomic model, requiring no tree at all
#
#  USAGE
#      python bcth_pgls.py --dir <results folder> --null reloc_lat
#      python bcth_pgls.py --dir <results folder> --no-otl
#
#  Requires numpy, scipy, pandas; requests for level 2; statsmodels (optional)
#  for level 3, which otherwise falls back to cluster-robust standard errors.
# =============================================================================

import os, re, sys, json, time, argparse
import numpy as np
import pandas as pd

OTL = "https://api.opentreeoflife.org/v3"
# Valid Open Tree TNRS contexts only. There is NO "Reptiles" context (the
# ANIMALS list is Animals/Birds/Tetrapods/Mammals/Amphibians/Vertebrates/...),
# and passing an invalid name makes match_names fail for the whole taxon --
# which is exactly why reptiles came back empty on the first attempt.
CONTEXT = {"birds": "Birds", "mammals": "Mammals", "amphibians": "Amphibians",
           "reptiles": "Tetrapods", "plants": "Land plants"}
METRICS = ["EV", "TD", "CHA", "MAD", "EA"]


# ------------------------------------------------------------------ Newick ---
class Node:
    __slots__ = ("name", "children", "parent", "age", "tips")

    def __init__(self, name=None):
        self.name, self.children, self.parent = name, [], None
        self.age, self.tips = 0.0, 0


def _read_label(s, i):
    """Read a (possibly quoted) node label. Open Tree quotes labels that
    contain parentheses, e.g. 'Malacothrix (genus in Opisthokonta) ott600707',
    so quoting must be respected or the tree parse derails."""
    n = len(s)
    while i < n and s[i] in " \t\n\r":
        i += 1
    if i < n and s[i] in "'\"":
        q = s[i]; i += 1; buf = []
        while i < n:
            if s[i] == q:
                if i + 1 < n and s[i + 1] == q:      # '' escape
                    buf.append(q); i += 2; continue
                i += 1
                break
            buf.append(s[i]); i += 1
        return "".join(buf).strip(), i
    st = i
    while i < n and s[i] not in "(),:;":
        i += 1
    return s[st:i].strip(), i


def _skip_brlen(s, i):
    n = len(s)
    while i < n and s[i] in " \t\n\r":
        i += 1
    if i < n and s[i] == ":":
        i += 1
        while i < n and (s[i].isdigit() or s[i] in ".eE+-"):
            i += 1
    return i


def parse_newick(s):
    """Iterative Newick parser. A recursive parser can exhaust the interpreter
    stack on deeply nested Open Tree topologies, and raising the thread stack
    size is not portable across operating systems."""
    s = s.strip()
    if s.endswith(";"):
        s = s[:-1]
    root = Node()
    cur = root
    stack = []
    i, n = 0, len(s)
    while i < n:
        c = s[i]
        if c == "(":
            child = Node(); child.parent = cur; cur.children.append(child)
            stack.append(cur); cur = child; i += 1
        elif c == ",":
            parent = stack[-1] if stack else root
            child = Node(); child.parent = parent; parent.children.append(child)
            cur = child; i += 1
        elif c == ")":
            cur = stack.pop() if stack else root
            i += 1
            lab, i = _read_label(s, i)
            if lab:
                cur.name = lab
            i = _skip_brlen(s, i)
        elif c == ":":
            i = _skip_brlen(s, i)
        elif c in " \t\n\r":
            i += 1
        else:
            lab, i = _read_label(s, i)
            if lab:
                cur.name = lab
            i = _skip_brlen(s, i)
    return root


def postorder(root):
    """Iterative post-order traversal (children always before their parent)."""
    out, stack = [], [(root, False)]
    while stack:
        nd, seen = stack.pop()
        if seen:
            out.append(nd)
        else:
            stack.append((nd, True))
            for ch in nd.children:
                stack.append((ch, False))
    return out


def tree_tips(root):
    """All tip labels, normalized. Iterative."""
    out = []
    stack = [root]
    while stack:
        nd = stack.pop()
        if not nd.children:
            c = clean_tip(nd.name)
            if c:
                out.append(c)
        else:
            stack.extend(nd.children)
    return out


def clean_tip(nm):
    """Normalize an Open Tree tip label to 'genus species'.

    Handles both 'Turdus_migratorius_ott12345' and the quoted form
    'Malacothrix (genus in Opisthokonta) ott600707'. Labels that resolve to a
    genus or higher rank return None so they are simply not matched."""
    if not nm:
        return None
    nm = nm.strip().strip("'\"")
    nm = re.sub(r"\([^)]*\)", " ", nm)          # drop '(genus in ...)' qualifiers
    nm = re.sub(r"[_\s]ott\d+\s*$", "", nm)
    nm = nm.replace("_", " ")
    nm = re.sub(r"\s+", " ", nm).strip()
    p = nm.split()
    if len(p) < 2 or not p[0][:1].isalpha():
        return None
    if p[1].lower() in ("sp", "sp.", "cf", "cf.", "aff", "aff."):
        return None
    return f"{p[0]} {p[1]}".lower()


def grafen_vcv(root, tip_names, rho=1.0):
    """Grafen (1989) branch lengths -> phylogenetic variance-covariance matrix.

    Node age = ((n_descendant_tips - 1)/(n_total_tips - 1))**rho, so tips sit at
    0 and the root at 1; VCV[i,j] = 1 - age(MRCA(i,j)) is the shared path from
    the root. Equivalent to ape::compute.brlen(method='Grafen'). Fully
    iterative, so tree depth cannot exhaust the stack."""
    order = postorder(root)
    idx = {nm: i for i, nm in enumerate(tip_names)}

    for nd in order:
        if not nd.children:
            nm = clean_tip(nd.name)
            nd.tips = 1 if nm in idx else 0
        else:
            nd.tips = sum(c.tips for c in nd.children)
    N = root.tips
    if N < 3:
        return None, None
    for nd in order:
        nd.age = 0.0 if not nd.children else ((nd.tips - 1) / (N - 1)) ** rho

    V = np.zeros((len(tip_names), len(tip_names)))
    groups = {}
    for nd in order:
        if not nd.children:
            nm = clean_tip(nd.name)
            groups[id(nd)] = [idx[nm]] if nm in idx else []
            continue
        gs_ = [groups.pop(id(c), []) for c in nd.children]
        shared = 1.0 - nd.age
        for i in range(len(gs_)):
            if not gs_[i]:
                continue
            for j in range(i + 1, len(gs_)):
                if gs_[j]:
                    V[np.ix_(gs_[i], gs_[j])] = shared
                    V[np.ix_(gs_[j], gs_[i])] = shared
        groups[id(nd)] = [x for sub in gs_ for x in sub]
    np.fill_diagonal(V, 1.0)
    return V, tip_names


# -------------------------------------------------------------------- PGLS ---
def pgls(y, x, V, lam_grid=25):
    """GLS with Pagel's lambda estimated by ML. Returns slope, SE, t, p, lambda."""
    from scipy.optimize import minimize_scalar
    from scipy import stats
    n = len(y)
    X = np.column_stack([np.ones(n), x])
    d = np.diag(V).copy()

    def neg_ll(lam):
        C = lam * V + (1 - lam) * np.diag(d)
        try:
            L = np.linalg.cholesky(C + 1e-10 * np.eye(n))
        except np.linalg.LinAlgError:
            return 1e12
        Xs = _tri(L, X)
        ys = _tri(L, y)
        b, *_ = np.linalg.lstsq(Xs, ys, rcond=None)
        r = ys - Xs @ b
        s2 = float(r @ r) / n
        if s2 <= 0:
            return 1e12
        return 0.5 * (n * np.log(2 * np.pi * s2) + n) + np.log(np.diag(L)).sum()

    res = minimize_scalar(neg_ll, bounds=(0.0, 1.0), method="bounded",
                          options=dict(xatol=1e-3, maxiter=lam_grid))
    lam = float(res.x)
    C = lam * V + (1 - lam) * np.diag(d)
    L = np.linalg.cholesky(C + 1e-10 * np.eye(n))
    Xs, ys = _tri(L, X), _tri(L, y)
    b, *_ = np.linalg.lstsq(Xs, ys, rcond=None)
    r = ys - Xs @ b
    dof = n - 2
    s2 = float(r @ r) / dof
    cov = s2 * np.linalg.inv(Xs.T @ Xs)
    se = float(np.sqrt(cov[1, 1]))
    t = float(b[1]) / se if se > 0 else np.nan
    return dict(slope=float(b[1]), se=se, t=t,
                p=float(2 * stats.t.sf(abs(t), dof)) if np.isfinite(t) else np.nan,
                lam=lam, n=n)


def _tri(L, B):
    from scipy.linalg import solve_triangular
    return solve_triangular(L, B, lower=True)


# --------------------------------------------------------- Open Tree of Life --
def otl_trees(names, taxon, cache_dir, chunk=250, pause=0.4):
    """Match names to OTT ids, then pull the induced subtree. Cached."""
    import requests
    os.makedirs(cache_dir, exist_ok=True)
    nwk_f = os.path.join(cache_dir, f"otl_{taxon}.nwk")
    map_f = os.path.join(cache_dir, f"otl_{taxon}_map.json")
    if os.path.exists(nwk_f):
        return open(nwk_f, encoding="utf-8").read(), json.load(open(map_f))

    ctx = CONTEXT.get(taxon)
    ott, matched = [], {}
    ctx_ok = True
    for i in range(0, len(names), chunk):
        batch = names[i:i + chunk]
        body = {"names": batch, "do_approximate_matching": False}
        if ctx and ctx_ok:
            body["context_name"] = ctx
        for attempt in range(4):
            try:
                r = requests.post(f"{OTL}/tnrs/match_names", json=body, timeout=120)
                r.raise_for_status()
                for res in r.json().get("results", []):
                    ms = res.get("matches") or []
                    if ms:
                        oid = ms[0]["taxon"]["ott_id"]
                        ott.append(oid)
                        matched[res["name"].lower()] = oid
                break
            except Exception as e:
                if ctx_ok and "context" in str(e).lower():
                    print(f"   context '{ctx}' rejected; retrying without it")
                    ctx_ok = False
                    body.pop("context_name", None)
                    continue
                if attempt == 3:
                    print(f"   TNRS failed on batch {i}: {e}")
                    if ctx_ok:
                        ctx_ok = False       # last resort: drop the context
                        body.pop("context_name", None)
                time.sleep(2 * (attempt + 1))
        print(f"   TNRS {min(i+chunk,len(names))}/{len(names)} -> {len(ott)} ids", end="\r")
        time.sleep(pause)
    print()
    if len(ott) < 10:
        return None, {}

    ott = sorted(set(ott))
    nwk = None
    for attempt in range(6):
        try:
            r = requests.post(f"{OTL}/tree_of_life/induced_subtree",
                              json={"ott_ids": ott}, timeout=300)
            if r.status_code == 400:      # drop ids not in the synthetic tree
                j = r.json()
                bad = set()
                for key in ("unknown", "node_ids_not_in_tree", "unknown_ids"):
                    v = j.get(key) or (j.get("bad_ott_ids") if key == "unknown" else None)
                    if isinstance(v, dict):
                        bad |= {int(str(k).replace("ott", "")) for k in v}
                    elif isinstance(v, list):
                        bad |= {int(str(k).replace("ott", "")) for k in v}
                msg = json.dumps(j)
                bad |= {int(m) for m in re.findall(r"ott(\d+)", msg)}
                if not bad:
                    print("   induced_subtree 400 with no parsable bad ids"); break
                ott = [o for o in ott if o not in bad]
                print(f"   dropped {len(bad)} ids not in synthesis tree -> {len(ott)}")
                if len(ott) < 10:
                    break
                continue
            r.raise_for_status()
            nwk = r.json()["newick"]
            break
        except Exception as e:
            print(f"   induced_subtree attempt {attempt+1}: {e}")
            time.sleep(3 * (attempt + 1))
    if not nwk:
        return None, {}
    open(nwk_f, "w", encoding="utf-8").write(nwk)
    json.dump(matched, open(map_f, "w"))
    return nwk, matched


# ------------------------------------------------------- taxonomic fallback ---
def cluster_robust_ols(y, x, groups):
    """OLS slope with cluster-robust (CR1) standard errors, clustered by genus.

    Dependency-free fallback for the genus mixed model. It targets exactly the
    central problem -- residuals are correlated within clades, which
    shrinks standard errors and inflates significance -- by letting residuals
    covary freely inside each genus."""
    from scipy import stats
    n = len(y)
    X = np.column_stack([np.ones(n), x])
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ (X.T @ y)
    e = y - X @ b
    meat = np.zeros((2, 2))
    uq = pd.unique(groups)
    for g in uq:
        m = groups == g
        Xg, eg = X[m], e[m]
        s = Xg.T @ eg
        meat += np.outer(s, s)
    G = len(uq)
    if G < 3:
        return None
    c = (G / (G - 1)) * ((n - 1) / (n - 2))
    V = XtX_inv @ meat @ XtX_inv * c
    se = float(np.sqrt(max(V[1, 1], 0)))
    t = float(b[1]) / se if se > 0 else np.nan
    return dict(slope=float(b[1]), se=se, t=t,
                p=float(2 * stats.t.sf(abs(t), G - 1)) if np.isfinite(t) else np.nan,
                n=n, n_genus=G)


def taxonomic_mixed(df, yvar, xvar):
    """Genus random intercept (statsmodels), or genus-clustered robust SEs if
    statsmodels is unavailable. No tree needed: genus comes from the binomial."""
    d = df[[yvar, xvar]].copy()
    d["genus"] = df["species"].astype(str).str.replace("_", " ", regex=False) \
                              .str.split().str[0].str.lower()
    d = d.replace([np.inf, -np.inf], np.nan).dropna()
    if len(d) < 50 or d["genus"].nunique() < 5:
        return None
    d.columns = ["y", "x", "genus"]
    try:
        import statsmodels.formula.api as smf
        m = smf.mixedlm("y ~ x", d, groups=d["genus"]).fit(method="lbfgs")
        return dict(slope=float(m.params["x"]), se=float(m.bse["x"]),
                    t=float(m.tvalues["x"]), p=float(m.pvalues["x"]),
                    n=len(d), n_genus=int(d["genus"].nunique()))
    except ImportError:
        return cluster_robust_ols(d["y"].values, d["x"].values, d["genus"].values)
    except Exception as e:
        print("   mixedlm failed, using cluster-robust SEs:", e)
        return cluster_robust_ols(d["y"].values, d["x"].values, d["genus"].values)


# ------------------------------------------------------------------- driver ---
def load(dirp, taxon, null):
    o = pd.read_csv(os.path.join(dirp, f"obs_{taxon}.csv"))
    o = o[o.kept == True]
    f = os.path.join(dirp, f"null_{taxon}_{null}.csv")
    if not os.path.exists(f):
        return None
    n = pd.read_csv(f)
    d = o.merge(n, on="species", how="inner", suffixes=("", "_n"))
    d["logarea"] = np.log10(d["range_area_km2"])

    # A few species have a degenerate null (too few successful relocations, or
    # zero null SD), which makes SES infinite or absurdly large and can wreck a
    # regression. Blank those cells rather than letting them dominate.
    bad_rows = (d["n_null"] < 100).values
    for m in METRICS:
        sd = d.get(f"{m}_null_sd")
        bad = bad_rows | (~np.isfinite(d[f"{m}_SES"].values))
        if sd is not None:
            bad = bad | (sd.values <= 0)
        for col in (f"{m}_SES", f"{m}_logratio"):
            if col in d:
                v = d[col].values.astype(float)
                v[bad | ~np.isfinite(v)] = np.nan
                d[col] = v
    return d


# Default results folder, so the script can be run without arguments.
DEFAULT_DIR = os.environ.get("BCTH_OUT_DIR", "output")


def _check_deps():
    missing = []
    for mod, pipname in [("numpy", "numpy"), ("pandas", "pandas"),
                         ("scipy", "scipy"), ("requests", "requests")]:
        try:
            __import__(mod)
        except ImportError:
            missing.append(pipname)
    if missing:
        print("Missing packages:", ", ".join(missing))
        print("Install them with:")
        print(f"   {sys.executable} -m pip install " + " ".join(missing))
        sys.exit(1)


def main():
    _check_deps()
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=DEFAULT_DIR,
                    help="folder holding the null-model output (default: $BCTH_OUT_DIR or ./output)")
    ap.add_argument("--null", default="reloc_lat",
                    help="which null's SES to test (spatial/nonspatial/reloc/reloc_lat)")
    ap.add_argument("--taxa", nargs="*",
                    default=["amphibians", "birds", "mammals", "plants", "reptiles"])
    ap.add_argument("--trees", nargs="*", default=[],
                    help="optional dated trees, e.g. birds=birdtree.nwk")
    ap.add_argument("--no-otl", action="store_true", help="skip Open Tree download")
    ap.add_argument("--max-tips", type=int, default=2000,
                    help="subsample size per PGLS fit (VCV Cholesky is O(n^3))")
    ap.add_argument("--reps", type=int, default=5, help="subsample replicates")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    if not os.path.isdir(a.dir):
        print(f"Results folder not found:\n   {a.dir}\n"
              "Edit DEFAULT_DIR near the bottom of this file, or pass --dir <path>.")
        sys.exit(1)
    print(f"Reading results from: {a.dir}")
    print(f"Null model for SES:   {a.null}\n")

    supplied = {}
    for t in a.trees:
        k, _, v = t.partition("=")
        supplied[k.strip()] = v.strip()

    rows = []
    for taxon in a.taxa:
        d = load(a.dir, taxon, a.null)
        if d is None or not len(d):
            print(f"[{taxon}] no data for null='{a.null}', skipping")
            continue
        print(f"\n=== {taxon} ({len(d)} species) ===")

        # ---- level 3 first: always works, gives a baseline -------------------
        for m in METRICS:
            for resp, lab in ((f"{m}_SES", "SES"), (f"{m}_logratio", "logratio")):
                if resp not in d:
                    continue
                r = taxonomic_mixed(d, resp, "logarea")
                if r:
                    rows.append(dict(taxon=taxon, metric=m, response=lab,
                                     model="genus_mixed", null=a.null, **r))
            r = taxonomic_mixed(d.assign(**{f"sq_{m}": np.sqrt(np.clip(d[f"obs_{m}"], 0, None))}),
                                f"sq_{m}", "logarea")
            if r:
                rows.append(dict(taxon=taxon, metric=m, response="observed",
                                 model="genus_mixed", null=a.null, **r))
        print("  genus mixed models done")

        # ---- levels 1/2: a real tree ----------------------------------------
        nwk = None
        if taxon in supplied and os.path.exists(supplied[taxon]):
            nwk = open(supplied[taxon], encoding="utf-8").read()
            src = "dated_tree"
            print("  using supplied tree:", supplied[taxon])
        elif not a.no_otl:
            print("  querying Open Tree of Life ...")
            names = sorted(set(d["species"].astype(str)))
            nwk, _ = otl_trees(names, taxon, os.path.join(a.dir, "trees"))
            src = "otl_grafen"
        if not nwk:
            print("  no tree available; genus mixed model stands for this taxon")
            continue

        root = parse_newick(nwk)
        tips = tree_tips(root)
        tipset = set(tips)
        d["key"] = d["species"].astype(str).str.lower().str.replace("_", " ", regex=False)
        dd = d[d["key"].isin(tipset)].drop_duplicates("key")
        print(f"  matched {len(dd)}/{len(d)} species to tree tips")
        if len(dd) < 50:
            print("  too few matches for PGLS")
            continue

        rng = np.random.default_rng(11)
        for rep in range(a.reps):
            sub = dd if len(dd) <= a.max_tips else dd.iloc[
                rng.choice(len(dd), a.max_tips, replace=False)]
            V, order = grafen_vcv(root, list(sub["key"].values))
            if V is None:
                break
            x = sub["logarea"].values
            for m in METRICS:
                for resp, lab in ((f"{m}_SES", "SES"), (f"{m}_logratio", "logratio")):
                    if resp not in sub:
                        continue
                    y = sub[resp].values
                    ok = np.isfinite(y) & np.isfinite(x)
                    if ok.sum() < 50:
                        continue
                    try:
                        r = pgls(y[ok], x[ok], V[np.ix_(ok, ok)])
                        rows.append(dict(taxon=taxon, metric=m, response=lab,
                                         model=src, null=a.null, rep=rep, **r))
                    except Exception as e:
                        print(f"   pgls {m}/{lab} rep{rep}: {e}")
            print(f"  PGLS rep {rep+1}/{a.reps} done (n={len(sub)})")

    out = a.out or os.path.join(a.dir, f"pgls_results_{a.null}.csv")
    res = pd.DataFrame(rows)
    res.to_csv(out, index=False)

    if len(res):
        print("\n================ SUMMARY: SES ~ log10 range area ================")
        s = res[res.response == "SES"]
        agg = s.groupby(["taxon", "metric", "model"]).agg(
            slope=("slope", "mean"), p=("p", "median"),
            lam=("lam", "mean") if "lam" in s else ("slope", "size")).reset_index()
        print(agg.round(4).to_string(index=False))
    print("\nSaved ->", out)


if __name__ == "__main__":
    main()
