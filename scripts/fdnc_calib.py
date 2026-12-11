"""Planning numbers for the seventh FDNC run from its calibration run (docs/kalai/run-7-calibration.md), blind to lam.

uv run python scripts/fdnc_calib.py RUN.json [SECONDS_PER_CIRCUIT]

For the twirled witness and its untwirled copies: <zx> per k, the error of lam from the jackknife over instances
and from shot noise alone (their ratio is what the twirl's instance spread adds), its degrees of freedom and the
one-sided 80% upper bound of the jackknife error. Then the plan's rule (docs/kalai/run-7-calibration.md): the rounds, and the number of twirled
instances per k and preparation that brings the error of lam to TARGET, with the circuits and the time that takes.
lam itself and y_k are never printed: the rule reads the noise only.
"""

import math
import sys

from scipy.stats import chi2, norm

from qlab import experiments as X
from qlab import fdnc as F

TARGET = 0.00014  # error of lam: lam = 0.0008 (the fifth run) then reads EXCESS (>= 5 sigma) about 80% of the time
LAM5 = 0.0008
ZX_MIN_K8 = 0.15  # k = 8 is kept only if <zx> there is at least this in both families
N_MIN, N_MAX, N_STEP = 32, 128, 8
POWER_MIN = 0.5  # below this chance of EXCESS at lam = LAM5 the run is not worth its hours
COPIES, SHOTS = 16, 8192


def curves(settings, bits, preps, window, ks):
    spam, _ = F._family(settings, bits, "spam", window)
    out = {}
    for v, need in (("twirled", F.TWIRL_MIN), ("mediated-barrier", F.COPIES_MIN)):
        by, _ = F._family(settings, bits, v, window)
        out[v] = F._mixture_curve({**by, **spam}, preps, [0, *ks], v, need)
    return out


def shot_only(cur, ks) -> float:
    c = F._slope_coeffs(ks, cur.shot_se)
    return math.sqrt(sum((c[k] * cur.shot_se[k]) ** 2 for k in ks))


def upper(se: float, dof: float) -> float:
    """One-sided 80% upper bound of an error estimated with dof degrees of freedom."""
    return se * math.sqrt(dof / chi2.ppf(0.20, dof))


def main(path: str, seconds: float) -> None:
    settings, bits, triple, run = F.load_run(path)
    keys = {F._prep_key(sa, sb): (sa, sb) for sa in (0, 1) for sb in (0, 1)}
    preps = [keys[p] for p in run["meta"]["preps"]]
    window = run["meta"]["window"]
    n_cal = run["meta"]["twirl"]["instances"]
    have = sorted({s.rounds for s in settings if s.variant == "twirled"})
    print(f"calibration {path}: triple {triple}, preps {run['meta']['preps']}, k {have}, {n_cal} instances, "
          f"{run['meta']['twirl']['copies']} copies, window {window}"
          + (f", A's Paulis in M's window {run['meta']['twirl']['window_a']}" if "window_a" in run["meta"]["twirl"] else ""))

    spam, _ = F._family(settings, bits, "spam", window)
    zx8 = {}
    for v in ("twirled", "mediated-barrier"):
        by, _ = F._family(settings, bits, v, window)
        zx = {k: F._mixture_point([(spam if k == 0 else by)[(k, *p)] for p in preps])[1] for k in [0, *have]}
        print(f"  {v}: <zx> " + ", ".join(f"k={k} {z:.3f}" for k, z in zx.items()))
        zx8[v] = zx.get(8, 0.0)
    ks = [1, 2, 4, 8] if 8 in have and min(zx8.values()) >= ZX_MIN_K8 else [1, 2, 4]
    print(f"rule: k = {ks} (k = 8 needs <zx> >= {ZX_MIN_K8} in both families; "
          f"twirled {zx8.get('twirled', 0):.3f}, copies {zx8.get('mediated-barrier', 0):.3f})")

    fits = [[1, 2, 4, 8]] if 8 in have and min(zx8.values()) > 0.05 else []  # 0.05: where the analysis stops
    for sub in [*fits, [1, 2, 4]]:
        cur = curves(settings, bits, preps, window, sub)
        print(f"k = {sub}{'  <- the rule' if sub == ks else ''}")
        for v, m in cur.items():
            so = shot_only(m, sub)
            print(f"  {v}: error of lam {m.lam_se:.5f} (jackknife, nu {m.dof:.0f}; 80% upper {upper(m.lam_se, m.dof):.5f}),"
                  f" shot noise alone {so:.5f}, ratio {m.fit.slope_se / so:.2f}")
        if sub != ks:
            continue
        up = upper(cur["twirled"].lam_se, cur["twirled"].dof)
        need = n_cal * (up / TARGET) ** 2
        n7 = min(N_MAX, max(N_MIN, N_STEP * math.ceil(need / N_STEP)))
        se7 = up * math.sqrt(n_cal / n7)
        exp = X.fdnc(tuple(triple), ks, window, preps=tuple(preps), phase_bell=True, twirl=n7, copies=COPIES,
                     twirl_window_a=run["meta"]["twirl"].get("window_a", "IXYZ"))
        print(f"rule: instances = {n_cal} * ({up:.5f} / {TARGET})^2 = {need:.0f} -> {n7} "
              f"(multiple of {N_STEP}, {N_MIN}..{N_MAX}); copies {COPIES}, {SHOTS} shots")
        print(f"  expected error of lam {se7:.5f} (from the 80% upper bound; from the estimate itself "
              f"{cur['twirled'].lam_se * math.sqrt(n_cal / n7):.5f})")
        power = norm.sf(5 - LAM5 / se7)
        print(f"  if lam = {LAM5}: P(>= 5 sigma) about {power:.2f} (normal approximation)")
        print(f"  {len(exp.circuits)} circuits, about {len(exp.circuits) * seconds / 3600:.1f} h at {seconds:.0f} s "
              "per circuit")
        print("rule: " + ("go: run the seventh run with these numbers" if power >= POWER_MIN else
                          f"stop: below {POWER_MIN:.0%} even with {N_MAX} instances; no seventh run on this design"))


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 16.0)
