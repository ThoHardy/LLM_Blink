"""Power analysis for the commitment-curve probe (route 2).

Two generative models for the martingale p_hat(t), matched on p0 and endpoint law:
  IGNITION : plateau at p0, then a single jump to 0 or 1 at a random time
  DIFFUSION: bounded martingale (Wright-Fisher-like) absorbed at 0/1
Both satisfy E[p(t+1)|p(t)] = p(t)  =>  total quadratic variation = p0(1-p0) in BOTH.
So the discriminating information is the SHAPE of the increment law, never its variance.
We then add binomial estimation noise (m forks per grid point) and ask which statistic
still separates, as a function of m and grid density.
"""
import numpy as np
from scipy.stats import mannwhitneyu

rng = np.random.default_rng(11)
P0, NSTEP = 0.42, 256          # NSTEP = "true" token resolution


def ignition(n, p0=P0, T=NSTEP):
    out = np.full((n, T + 1), p0)
    tau = rng.integers(int(.10 * T), int(.90 * T), n)
    up = rng.random(n) < p0
    for i in range(n):
        out[i, tau[i]:] = 1.0 if up[i] else 0.0
    return out


def diffusion(n, p0=P0, T=NSTEP, sigma=0.09):
    p = np.full((n, T + 1), p0)
    cur = np.full(n, p0)
    for t in range(1, T + 1):
        live = (cur > 1e-9) & (cur < 1 - 1e-9)
        step = sigma * np.sqrt(np.maximum(cur * (1 - cur), 0)) * rng.normal(size=n)
        cur = np.where(live, np.clip(cur + step, 0, 1), cur)
        cur = np.where(cur < .02, 0., cur); cur = np.where(cur > .98, 1., cur)
        p[:, t] = cur
    p[:, -1] = (p[:, -1] > .5).astype(float)      # force absorption
    return p


def observe(paths, n_grid, m):
    """Sample the path at n_grid+1 equally spaced forks, with m Bernoulli draws each."""
    T = paths.shape[1] - 1
    idx = np.linspace(0, T, n_grid + 1).astype(int)
    truth = paths[:, idx]
    if m is None:
        return truth
    return rng.binomial(m, truth) / m


def stats(obs, m):
    """Per-trajectory statistics, debiased for binomial noise where possible."""
    d = np.diff(obs, axis=1)
    v = obs * (1 - obs) / max(m - 1, 1) if m else np.zeros_like(obs)
    corr = v[:, 1:] + v[:, :-1]                        # noise contribution to each d^2
    d2 = np.maximum(d ** 2 - corr, 0)                  # debiased squared increments
    qv = d2.sum(1) + 1e-12
    top1 = d2.max(1) / qv                              # share of QV in the single biggest step
    pr = (qv ** 2) / (np.sum(d2 ** 2, axis=1) + 1e-15)  # participation ratio ~ n effective steps
    # 4th cumulant of increments is INVARIANT to additive Gaussian noise; only var inflates
    var_deb = np.maximum(d.var(1) - corr.mean(1), 1e-6)
    mu = d.mean(1, keepdims=True); c = d - mu
    k4 = (c ** 4).mean(1) - 3 * (c ** 2).mean(1) ** 2
    kurt = k4 / var_deb ** 2
    mid = obs.shape[1] // 2
    still = np.abs(obs[:, mid] - obs[:, 0])            # displacement at mid-CoT
    return dict(top1=top1, PR=pr, kurt=kurt, mid_disp=still)


def auc(a, b):
    u = mannwhitneyu(a, b, alternative="two-sided").statistic
    return max(u, len(a) * len(b) - u) / (len(a) * len(b))


N = 4000
Pi, Pd = ignition(N), diffusion(N)
print("QV check (must be ~equal, = p0(1-p0) = %.4f):" % (P0 * (1 - P0)))
for nm, P in [("ignition", Pi), ("diffusion", Pd)]:
    print("   %-9s QV=%.4f   endpoint mean=%.3f" %
          (nm, (np.diff(P, axis=1) ** 2).sum(1).mean(), P[:, -1].mean()))

print("\nAUC de séparation ignition vs diffusion, par trajectoire (0.5 = nul, 1 = parfait)")
print(f"{'grille':>7} {'m':>5} | {'top1':>6} {'PR':>6} {'kurt':>6} {'|Δ| mi-CoT':>11}")
for n_grid in (8, 16, 32):
    for m in (10, 20, 40, None):
        si, sd = stats(observe(Pi, n_grid, m), m or 10**6), stats(observe(Pd, n_grid, m), m or 10**6)
        row = [auc(si[k], sd[k]) for k in ("top1", "PR", "kurt", "mid_disp")]
        print(f"{n_grid:>7} {str(m or 'inf'):>5} | " + " ".join(f"{r:>6.3f}" for r in row[:3])
              + f" {row[3]:>11.3f}")

# ---------------------------------------------------------------- n needed
print("\nNombre de trajectoires nécessaires pour séparer les deux hypothèses")
print("(test sur la MOYENNE de la statistique, alpha=.001 bilatéral, puissance 90%)")
def n_needed(a, b, z_a=3.29, z_b=1.28):
    d = abs(a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)
    return int(np.ceil(2 * ((z_a + z_b) / max(d, 1e-6)) ** 2)), d
print(f"{'grille':>7} {'m':>4} {'coût/traj':>10} | {'top1 (n, d)':>16} {'kurt (n, d)':>16}")
for n_grid in (8, 16, 32):
    for m in (20, 40, 60):
        si, sd = stats(observe(Pi, n_grid, m), m), stats(observe(Pd, n_grid, m), m)
        n1, d1 = n_needed(si["top1"], sd["top1"]); n2, d2 = n_needed(si["kurt"], sd["kurt"])
        print(f"{n_grid:>7} {m:>4} {n_grid*m:>10} | {f'{n1}  (d={d1:.2f})':>16} {f'{n2}  (d={d2:.2f})':>16}")

# --------------------------------------------- the distributional signature
print("\nSignature distributionnelle à mi-CoT (grille=16, m=40)")
oi, od = observe(Pi, 16, 40), observe(Pd, 16, 40)
mid = oi.shape[1] // 2
for nm, o in [("ignition", oi), ("diffusion", od)]:
    x = o[:, mid]
    spike = np.mean(np.abs(x - o[:, 0]) < .10)
    ext = np.mean((x < .06) | (x > .94))
    print(f"  {nm:>9}: masse au pic p0 (±.10) = {spike:.3f} | masse aux extrêmes = {ext:.3f}"
          f" | var = {x.var():.4f}")
# absorption check
print("\nfraction de trajectoires diffusion absorbées avant la fin : %.2f"
      % np.mean((Pd[:, -2] < 1e-9) | (Pd[:, -2] > 1 - 1e-9)))
