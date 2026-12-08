import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import norm
BLUE, ORANGE, GREY, INK, MUTED = "#4C78A8", "#F58518", "#8C8C8C", "#2b2b2b", "#6b6b6b"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#cccccc", "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "grid.color": "#e8e8e8", "grid.linewidth": .8})
rng = np.random.default_rng(11); P0, T = 0.42, 256

def ignition(n):
    out = np.full((n, T+1), P0); tau = rng.integers(int(.10*T), int(.90*T), n)
    up = rng.random(n) < P0
    for i in range(n): out[i, tau[i]:] = float(up[i])
    return out
def diffusion(n, sigma=.09):
    p = np.full((n, T+1), P0); cur = np.full(n, P0)
    for t in range(1, T+1):
        live = (cur > 1e-9) & (cur < 1-1e-9)
        cur = np.where(live, np.clip(cur + sigma*np.sqrt(np.maximum(cur*(1-cur),0))*rng.normal(size=n),0,1), cur)
        cur = np.where(cur < .02, 0., cur); cur = np.where(cur > .98, 1., cur); p[:, t] = cur
    p[:, -1] = (p[:, -1] > .5).astype(float); return p

Pi, Pd = ignition(20000), diffusion(20000)
fig, ax = plt.subplots(2, 2, figsize=(11.2, 7.6))
fig.suptitle("Route 2 — courbe d'engagement $\\hat{p}(t)$ : ce qu'on observe, et ce que chaque hypothèse prédit",
             fontsize=12.5, y=.985)

# A trajectories
A = ax[0,0]; tt = np.arange(T+1)/T
for i in range(9):
    A.plot(tt, Pd[i], color=BLUE, lw=1.05, alpha=.8)
    A.plot(tt, Pi[i], color=ORANGE, lw=1.05, alpha=.8)
A.axhline(P0, color=GREY, ls=":", lw=1); A.text(.86, P0+.04, "$\\hat p(0)=p_x$", fontsize=7.5, color=MUTED, ha="right")
A.set_xlabel("profondeur du fork t (fraction du CoT)"); A.set_ylabel("$\\hat p(t)$")
A.set_title("A. Les deux processus, à variation quadratique ÉGALE\n"
            f"$\\Sigma_t\\,E[\\Delta_t^2] = p_x(1-p_x) = {P0*(1-P0):.3f}$ dans les deux cas",
            loc="left", fontsize=10)
A.set_ylim(-.03,1.03); A.grid(axis="y")
A.plot([],[], color=ORANGE, lw=2, label="tout-ou-rien (saut)"); A.plot([],[], color=BLUE, lw=2, label="gradué (diffusion)")
A.legend(frameon=False, fontsize=8, loc="lower right")

# B distribution at mid depth, realistic noise
B = ax[0,1]; mid = (T+1)//2; k0, m = 20, 40
b = np.linspace(-.02,1.02,26)
for nm,P,c in [("gradué",Pd,BLUE),("tout-ou-rien",Pi,ORANGE)]:
    p0h = rng.binomial(k0, P[:,0])/k0; pm = rng.binomial(m, P[:,mid])/m
    B.hist(pm, bins=b, density=True, color=c, alpha=.72,
           label=f"prédiction si {nm}   (pic à $p_x$ : {np.mean(np.abs(pm-p0h)<.12):.2f})")
B.axvline(P0, color=GREY, ls=":", lw=1.2)
B.annotate("les rollouts PAS ENCORE engagés\nrestent exactement à $\\hat p(0)$", xy=(P0,2.0),
           xytext=(.55,2.6), fontsize=7.6, color=MUTED,
           arrowprops=dict(arrowstyle="->", color=MUTED, lw=.9))
B.set_xlabel("$\\hat p$ à mi-CoT (bruit réaliste : $k_0$=20, m=40)"); B.set_ylabel("densité")
B.set_title("B. La signature : trimodalité, avec un pic\nà une valeur MESURÉE indépendamment", loc="left", fontsize=10)
B.legend(frameon=False, fontsize=7.3, loc="upper center", bbox_to_anchor=(.5,1.02)); B.grid(axis="y")

# C exit-time scaling
C = ax[1,0]; deltas = np.array([.12,.16,.20,.25,.30,.35])
def tau(P, d):
    out=[]
    for row in P[:3000]:
        idx = np.where(np.abs(row-P0) > d)[0]
        out.append(idx[0]/T if len(idx) else 1.0)
    return np.median(out)
for nm,P,c,mk in [("gradué",Pd,BLUE,"o"),("tout-ou-rien",Pi,ORANGE,"s")]:
    y = np.array([tau(P,d) for d in deltas])
    sl = np.polyfit(np.log(deltas), np.log(y), 1)[0]
    C.plot(deltas, y, mk+"-", color=c, ms=5.5, lw=1.8, label=f"{nm}  (pente {sl:+.2f})")
C.set_xscale("log"); C.set_yscale("log")
C.set_xlabel("largeur de bande $\\delta$"); C.set_ylabel(r"médiane de $\tau(\delta)$  (fraction du CoT)")
C.set_title("C. Contrôle invariant d'échelle : temps de sortie\nde la bande $[p_x\\pm\\delta]$ — pente 0 vs 2",
            loc="left", fontsize=10)
C.legend(frameon=False, fontsize=8); C.grid(which="both")

# D power
D = ax[1,1]
# (design, n requis, générations par essai)
designs = [("3 pts\n$k_0$20/m20", 128, 40), ("3 pts\n$k_0$20/m40", 101, 60),
           ("3 pts\n$k_0$60/m40", 61, 100), ("courbe\ng8/m20", 78, 160),
           ("courbe\ng8/m40", 25, 320), ("courbe\ng16/m40", 18, 640)]
lab=[d[0] for d in designs]; nn=[d[1] for d in designs]; cost=[d[2] for d in designs]
tot=[a*b/1000 for a,b in zip(nn,cost)]
cols=[ORANGE]*3+[BLUE]*3
D.bar(range(len(designs)), tot, color=cols, width=.68)
for i,(t_,n_) in enumerate(zip(tot,nn)):
    D.text(i, t_+.5, f"{t_:.1f}k\nn={n_}", ha="center", fontsize=7.3, color=MUTED)
D.set_xticks(range(len(designs))); D.set_xticklabels(lab, fontsize=7.3)
D.set_ylabel("générations totales par cellule (milliers)"); D.set_ylim(0,28)
D.set_title("D. Coût pour trancher ($\\alpha$=.001, puissance 90 %)\n"
            "orange = version 3 points ; bleu = courbe complète", loc="left", fontsize=10)
D.grid(axis="y")
D.annotate("m = 40 est le seuil :\ndoubler m coûte moins cher\nque densifier la grille",
           xy=(3.35,12.6), xytext=(0.9,20.5), fontsize=7.3, color=MUTED,
           arrowprops=dict(arrowstyle="->", color=MUTED, lw=.9))
fig.text(.008,.022,"Simulations. Les deux processus sont des martingales de même $p_x$ et de même loi terminale,"
         " donc de même variance totale : seule la RÉPARTITION de cette variance les sépare.",
         fontsize=7.3, color=MUTED)
fig.text(.008,.004,"La diffusion est calée sur la MÊME échelle de temps que le saut (médiane d'absorption ≈ mi-CoT) — le cas le plus défavorable pour la détection.",
         fontsize=7.3, color=MUTED)
fig.tight_layout(rect=[0,.045,1,.955]); fig.savefig("fig_route2_predictions.png", dpi=190)
print("ok")
