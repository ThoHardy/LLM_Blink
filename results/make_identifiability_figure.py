import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.special import betaln
from scipy.stats import binom

BLUE, ORANGE, GREY = "#4C78A8", "#F58518", "#8C8C8C"
INK, MUTED = "#2b2b2b", "#6b6b6b"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#cccccc",
                     "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "grid.color": "#e8e8e8", "grid.linewidth": .8})
rng = np.random.default_rng(7)

# ---------------- data ----------------
R = "/mnt/user-data/uploads/LLM_AB/LLM_Blink/results/"
d = pd.read_csv(R + "probe_gemma2_2b.csv")
d = d[(d.regime == "cot") & d.access_s.notna()]
s_obs = d.access_s.values.astype(int); K = 20
n = len(s_obs)

# fit beta-binomial to the STIMULUS-level rate distribution
def nll(th):
    a, b = np.exp(th)
    return -(betaln(s_obs + a, K - s_obs + b) - betaln(a, b)).sum()
a, b = np.exp(minimize(nll, [1., 1.], method="Nelder-Mead").x)
print("beta-binom fit: a=%.2f b=%.2f  (mean %.3f)" % (a, b, a/(a+b)))

N = 300_000
p_trial = rng.beta(a, b, N)
# reading 1 - GRADED: each of the K rollouts is Bern(p_trial)
sA = rng.binomial(K, p_trial)
# reading 2 - ALL-OR-NONE PER ROLLOUT: each rollout independently enters a hi/lo
# state, then emits with p_lo/p_hi. Marginal per-rollout rate identical by construction.
p_lo, p_hi = 0.02, 0.98
w = (p_trial - p_lo) / (p_hi - p_lo)
z = rng.random((N, K)) < w[:, None]
sB = (rng.random((N, K)) < np.where(z, p_hi, p_lo)).sum(1)
hA = np.bincount(sA, minlength=K+1)/N; hB = np.bincount(sB, minlength=K+1)/N
hO = np.bincount(s_obs, minlength=K+1)/n
print("max |hA-hB| = %.4f" % np.abs(hA-hB).max())

nes = pd.read_csv(R + "nested_gemma2_2b.csv")

# ---------------- figure ----------------
fig, ax = plt.subplots(2, 2, figsize=(11.2, 7.4))
fig.suptitle("Pourquoi le probe d'accès actuel ne peut pas trancher — et ce qui le pourrait",
             fontsize=13, y=.985, x=.5)

# --- A : the degeneracy ---
A = ax[0, 0]
A.bar(np.arange(K+1), hO, color="#e0e0e0", edgecolor="#bdbdbd", lw=.7, width=.85,
       label="observé (gemma2:2b, n=124 essais)", zorder=1)
A.plot(np.arange(K+1), hA, "-o", color=BLUE, ms=4.5, lw=2, zorder=3,
       label="modèle GRADUÉ  (chaque CoT ~ Bern(p))")
A.plot(np.arange(K+1), hB, "--s", color=ORANGE, ms=4.5, lw=2, mfc="none", zorder=4,
       label="modèle TOUT-OU-RIEN par CoT\n(état hi/lo tiré à chaque CoT, p=.02/.98)")
A.set_xlabel("succès s sur k = 20 CoT resamplés"); A.set_ylabel("fraction d'essais")
A.set_title("A. Les deux hypothèses prédisent la MÊME distribution\n"
            f"(simulé N=300 000 par modèle ; écart max {np.abs(hA-hB).max():.4f})", loc="left", fontsize=10)
h_, l_ = A.get_legend_handles_labels()
A.legend([h_[-1]]+h_[:-1], [l_[-1]]+l_[:-1], frameon=False, fontsize=7.4, loc="upper right"); A.grid(axis="y", zorder=0)
A.set_xticks(range(0, 21, 5))

# --- B : nested reanalysis ---
B = ax[0, 1]
g = nes[nes.t1_load == "trivial"]
kk = 6
for v, col, lab in [(0, BLUE, "passphrase ABSENTE du CoT échantillonné"),
                    (1, ORANGE, "passphrase PRÉSENTE dans le CoT")]:
    gg = g[g.t2_in_this_cot == v]
    h = np.bincount(gg.s.values, minlength=kk+1)/len(gg)
    B.bar(np.arange(kk+1) + (v-.5)*.4, h, width=.38, color=col, zorder=2,
          label=f"{lab}  (n={len(gg)} CoT)")
B.set_xlabel("reports contenant la passphrase, sur k = 6 (par CoT échantillonné)")
B.set_ylabel("fraction des CoT")
B.set_title("B. Le « U » du report = un régresseur binaire\n"
            "(nested probe, gemma2:2b, charge triviale)", loc="left", fontsize=10)
B.legend(frameon=False, fontsize=7.6, loc="upper center"); B.grid(axis="y", zorder=0)
B.annotate("mais 19 % des CoT « sans passphrase »\nla reportent 6/6 → faux négatif du matcher,\nou seconde route ?",
           xy=(5.82, .185), xytext=(2.0, .52), fontsize=7.3, color=MUTED,
           arrowprops=dict(arrowstyle="->", color=MUTED, lw=.9))

# --- C : proposed measure, predicted trajectories ---
C = ax[1, 0]
T = 60; t = np.arange(T+1)/T
def diffusion(p0, T, rng, sd=.075):
    p = [p0]
    for _ in range(T):
        x = p[-1] + rng.normal(0, sd)
        p.append(min(max(x, 0), 1))
    p[-1] = 1. if p[-1] > .5 else 0.
    return np.array(p)
def jump(p0, T, rng):
    tj = rng.integers(int(.25*T), int(.8*T))
    end = 1. if rng.random() < p0 else 0.
    p = np.full(T+1, p0) + rng.normal(0, .012, T+1)
    p[tj:] = end
    return np.clip(p, 0, 1)
for i in range(7):
    C.plot(t, diffusion(.42, T, rng), color=BLUE, lw=1.1, alpha=.75)
    C.plot(t, jump(.42, T, rng), color=ORANGE, lw=1.1, alpha=.75)
C.axvline(.5, color=GREY, ls=":", lw=1)
C.text(.505, .04, "coupe à mi-CoT\n(avant l'émission)", fontsize=7.2, color=MUTED)
C.set_xlabel("position du fork t dans le CoT (fraction de tokens)")
C.set_ylabel(r"$\hat{p}(t)$  (fraction de m continuations)")
C.set_title("C. La mesure qui identifie : la courbe d'engagement (simulée)\n"
            "diffusion graduelle (bleu) vs saut d'ignition (orange)", loc="left", fontsize=10)
C.set_ylim(-.03, 1.03); C.grid(axis="y")

# --- D : its discriminative prediction ---
D = ax[1, 1]
half = int(.5*T)
dif = np.array([diffusion(.42, T, rng)[half] for _ in range(4000)])
jmp = np.array([jump(.42, T, rng)[half] for _ in range(4000)])
bins = np.linspace(0, 1, 21)
D.hist(dif, bins=bins, color=BLUE, alpha=.8, density=True, label="prédiction si GRADUÉ")
D.hist(jmp, bins=bins, color=ORANGE, alpha=.75, density=True, label="prédiction si TOUT-OU-RIEN")
D.set_xlabel(r"$\hat{p}$ à mi-CoT  (une valeur par rollout — mesure continue)")
D.set_ylabel("densité")
D.set_title("D. À mi-CoT les deux hypothèses divergent enfin\n"
            "(test du creux de Hartigan ; puis π vs μ à travers les charges)", loc="left", fontsize=10)
D.legend(frameon=False, fontsize=7.6, loc="upper right")
D.text(.43, 9.0, "pas encore\nengagés", fontsize=7.2, color=MUTED, ha="left")
D.text(.02, 6.0, "déjà\néteints", fontsize=7.2, color=MUTED)
D.text(.86, 4.6, "déjà\nallumés", fontsize=7.2, color=MUTED); D.grid(axis="y")

fig.text(.008, .012,
         "A, B : données réelles du repo (probe_gemma2_2b.csv, nested_gemma2_2b.csv). "
         "C, D : simulations illustrant le design proposé, pas des données.",
         fontsize=7.2, color=MUTED)
fig.tight_layout(rect=[0, .03, 1, .965])
fig.savefig("fig_identifiabilite_acces.png", dpi=190)
print("saved")
