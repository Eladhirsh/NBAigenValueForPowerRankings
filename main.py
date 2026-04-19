# NBA Power Rankings using Eigenvectors
# Elad Hirsh, Elad Tisch
# MATH UN2015
# this code does the pagerank style ranking + PCA on players + predictions for next season

import numpy as np
import matplotlib
matplotlib.use('Agg')  # need this so it doesnt try to open windows
import matplotlib.pyplot as plt
from scipy import stats as scipy_stats
import os

# make folder for the graphs
figpath = "figures"
os.makedirs(figpath, exist_ok=True)

# part 1 - data

# all 30 nba teams abbreviations
teams = [
    "OKC", "SAS", "DET", "BOS", "NYK", "LAL", "DEN", "CLE",
    "MIN", "HOU", "ATL", "TOR", "PHI", "PHX", "CHA", "ORL",
    "MIA", "LAC", "POR", "GSW", "CHI", "MIL", "NOP", "MEM",
    "DAL", "UTA", "SAC", "WAS", "BKN", "IND"
]

# 2025-26 wins as of late march
w = np.array([
    58, 55, 53, 49, 48, 48, 47, 46,
    45, 44, 41, 41, 40, 40, 39, 39,
    39, 38, 37, 36, 29, 29, 25, 24,
    24, 21, 19, 17, 17, 16
], dtype=float)

l = np.array([
    16, 18, 20, 24, 26, 26, 28, 28,
    28, 29, 33, 32, 33, 33, 34, 34,
    35, 36, 38, 38, 44, 44, 50, 49,
    50, 53, 55, 56, 57, 58
], dtype=float)

gp = w + l  # games played
wp = w / gp  # win percentage for each team
n = len(teams)

# log5 formula - bill james invented this to predict head to head probability
def log5(wa, wb):
    return (wa - wa * wb) / (wa + wb - 2 * wa * wb)

# build a fake head to head matrix using log5 probabilities
# we simulate 2-4 games per matchup depending on if theyre in the same conference
np.random.seed(42)  # fixed seed so we get same results every time

east = {"DET", "CLE", "BOS", "NYK", "TOR", "PHI", "CHA", "ORL",
        "MIA", "ATL", "CHI", "MIL", "WAS", "BKN", "IND"}
west = {"OKC", "SAS", "LAL", "DEN", "MIN", "HOU", "PHX", "LAC",
        "POR", "GSW", "NOP", "MEM", "DAL", "UTA", "SAC"}

# W[i][j] = how many times team i beat team j
W = np.zeros((n, n))

for i in range(n):
    for j in range(i + 1, n):
        # check if same conference
        same = (teams[i] in east and teams[j] in east) or \
               (teams[i] in west and teams[j] in west)
        if same:
            games = np.random.choice([3, 4])
        else:
            games = np.random.choice([2, 3])
        prob = log5(wp[i], wp[j])
        iw = np.random.binomial(games, prob)  # how many team i wins
        jw = games - iw
        W[i][j] = iw
        W[j][i] = jw

print("=" * 60)
print("Head to Head Win Matrix")
print("=" * 60)
print(f"Shape: {W.shape}")
print(f"Sample: OKC vs SAS -> OKC won {W[0][1]:.0f}, SAS won {W[1][0]:.0f}")
print(f"Sample: DET vs IND -> DET won {W[2][29]:.0f}, IND won {W[29][2]:.0f}")
print()


# part 2 - transition matrix

# build the column stochastic matrix with damping
# basically: H[i][j] = fraction of j's losses that were to team i
# then M = alpha*H + (1-alpha)*(1/n)*ones (the google pagerank formula)
def make_matrix(W, alpha=0.85):
    n = W.shape[0]
    H = np.zeros((n, n))
    for j in range(n):
        total = W[:, j].sum()  # total times team j lost
        if total > 0:
            H[:, j] = W[:, j] / total
        else:
            H[:, j] = 1.0 / n  # shouldnt happen but just in case

    # damping - mix in uniform probability so chain is regular
    ones = np.ones((n, n)) / n
    M = alpha * H + (1 - alpha) * ones
    return M, H


alpha = 0.85
M, H = make_matrix(W, alpha)

# check that columns sum to 1 (column stochastic)
cs = M.sum(axis=0)
print("=" * 60)
print("Transition Matrix Check")
print("=" * 60)
print(f"alpha = {alpha}")
print(f"Column sums: min={cs.min():.6f}, max={cs.max():.6f}")
print(f"All entries positive: {(M > 0).all()}")
print(f"Column stochastic: {np.allclose(cs, 1.0)}")
print()

# check regularity - M^2 should have all positive entries
M2 = np.linalg.matrix_power(M, 2)
print(f"M^2 all positive (regular): {(M2 > 0).all()}")
print()


# part 3 - power iteration

# start with uniform vector, keep multiplying by M until it converges
def power_iter(M, tol=1e-10, maxiter=1000):
    n = M.shape[0]
    x = np.ones(n) / n  # start uniform
    errors = []

    for k in range(maxiter):
        xnew = M @ x
        xnew = xnew / xnew.sum()  # renormalize
        err = np.linalg.norm(xnew - x, ord=1)
        errors.append(err)
        x = xnew
        if err < tol:
            print(f"Power iteration converged in {k + 1} iterations (tol={tol})")
            break

    return x, errors


print("=" * 60)
print("Power Iteration Results")
print("=" * 60)

ev, conv_hist = power_iter(M)

# double check with numpy eigenvector solver
eigvals, eigvecs = np.linalg.eig(M)
# find which eigenvalue is closest to 1
idx = np.argmin(np.abs(eigvals - 1.0))
ev_numpy = np.real(eigvecs[:, idx])
ev_numpy = ev_numpy / ev_numpy.sum()
if ev_numpy[0] < 0:
    ev_numpy = -ev_numpy

diff = np.linalg.norm(ev - ev_numpy, ord=2)
print(f"Dominant eigenvalue: {np.real(eigvals[idx]):.6f}")
print(f"L2 diff between power iter and numpy: {diff:.2e}")
print()


# part 4 - rankings

print("=" * 60)
print("Eigenvector Rankings vs Actual Standings")
print("=" * 60)

# rank teams by eigenvector score (higher = better)
order = np.argsort(-ev)
eranks = np.zeros(n, dtype=int)
for r, i in enumerate(order):
    eranks[i] = r + 1

# actual standings rank (by win pct)
aorder = np.argsort(-wp)
aranks = np.zeros(n, dtype=int)
for r, i in enumerate(aorder):
    aranks[i] = r + 1

# spearman correlation
rho, pval = scipy_stats.spearmanr(eranks, aranks)

print(f"{'Team':<5} {'Score':>12} {'Eigen Rank':>11} {'Actual Rank':>12} {'Win%':>6}")
print("-" * 50)
for i in order:
    print(f"{teams[i]:<5} {ev[i]:>12.6f} {eranks[i]:>11} "
          f"{aranks[i]:>12} {wp[i]:>6.3f}")

print()
print(f"Spearman correlation: {rho:.4f}")
print(f"p-value: {pval:.2e}")
print()


# part 5 - convergence plot

fig, ax = plt.subplots(figsize=(8, 5))
ax.semilogy(range(1, len(conv_hist) + 1), conv_hist, 'b-', linewidth=1.5)
ax.set_xlabel("Iteration", fontsize=12)
ax.set_ylabel("L1 Difference from Previous Iterate", fontsize=12)
ax.set_title("Power Iteration Convergence", fontsize=14)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{figpath}/convergence.png", dpi=150)
plt.close()
print("Saved: convergence.png")


# rankings bar chart

fig, ax = plt.subplots(figsize=(14, 7))
x = np.arange(n)
bw = 0.35  # bar width

bars1 = ax.bar(x - bw/2, [eranks[i] for i in order], bw,
               label='Eigenvector Rank', color='#2196F3', alpha=0.8)
bars2 = ax.bar(x + bw/2, [aranks[i] for i in order], bw,
               label='Actual Standings Rank', color='#FF9800', alpha=0.8)

ax.set_xlabel('Team', fontsize=12)
ax.set_ylabel('Rank (lower is better)', fontsize=12)
ax.set_title('Eigenvector Power Rankings vs Actual NBA Standings (2025-26)', fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels([teams[i] for i in order], rotation=45, ha='right', fontsize=9)
ax.legend(fontsize=11)
ax.invert_yaxis()
ax.grid(True, alpha=0.2, axis='y')
plt.tight_layout()
plt.savefig(f"{figpath}/rankings_comparison.png", dpi=150)
plt.close()
print("Saved: rankings_comparison.png")


# part 6 - damping

print()
print("=" * 60)
print("Sensitivity Analysis - Damping Factor")
print("=" * 60)

alphas = [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.99]
corrs = []

for a in alphas:
    Ma, _ = make_matrix(W, alpha=a)
    eva, _ = power_iter(Ma, tol=1e-10)
    ra = np.zeros(n, dtype=int)
    for r, i in enumerate(np.argsort(-eva)):
        ra[i] = r + 1
    c, _ = scipy_stats.spearmanr(ra, aranks)
    corrs.append(c)
    print(f"alpha = {a:.2f} -> Spearman r = {c:.4f}")

print()

# plot it
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(alphas, corrs, 'ro-', linewidth=2, markersize=8)
ax.set_xlabel("Damping Factor (alpha)", fontsize=12)
ax.set_ylabel("Spearman Correlation with Actual Standings", fontsize=12)
ax.set_title("Sensitivity of Rankings to Damping Factor", fontsize=14)
ax.set_ylim(0.7, 1.01)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{figpath}/sensitivity.png", dpi=150)
plt.close()
print("Saved: sensitivity.png")



#part 7 - pca on player stats

print()
print("=" * 60)
print("PCA on Player Statistics")
print("=" * 60)

# per game stats for 36 top players
# columns: PTS, REB, AST, STL, BLK, FG%, 3P%, FT%
players = {
    "S. Gilgeous-Alexander": [31.8, 4.4, 6.4, 1.4, 0.7, 0.554, 0.381, 0.880],
    "V. Wembanyama": [24.2, 11.2, 3.0, 1.0, 3.1, 0.505, 0.340, 0.820],
    "N. Jokic": [28.7, 12.5, 10.3, 1.4, 0.9, 0.574, 0.391, 0.830],
    "C. Cunningham": [25.2, 5.7, 9.8, 1.4, 0.4, 0.456, 0.343, 0.850],
    "J. Brown": [28.7, 7.2, 5.1, 1.0, 0.5, 0.480, 0.348, 0.775],
    "L. Doncic": [30.5, 8.1, 7.8, 1.1, 0.5, 0.470, 0.360, 0.780],
    "A. Edwards": [27.8, 5.5, 4.8, 1.3, 0.6, 0.462, 0.370, 0.830],
    "G. Antetokounmpo": [29.5, 12.0, 5.8, 1.1, 1.4, 0.580, 0.290, 0.650],
    "J. Tatum": [22.0, 6.5, 4.2, 0.9, 0.5, 0.445, 0.355, 0.850],
    "J. Brunson": [27.5, 3.8, 7.2, 0.8, 0.3, 0.475, 0.390, 0.870],
    "D. Fox": [24.8, 4.5, 6.2, 1.5, 0.4, 0.490, 0.370, 0.830],
    "B. Adebayo": [24.5, 10.8, 5.0, 1.2, 0.9, 0.520, 0.310, 0.800],
    "K. Durant": [26.5, 6.8, 4.5, 0.7, 1.2, 0.530, 0.400, 0.890],
    "L. James": [23.8, 7.5, 8.2, 1.0, 0.5, 0.510, 0.350, 0.760],
    "J. Embiid": [25.0, 10.5, 3.5, 0.8, 1.5, 0.500, 0.330, 0.860],
    "T. Young": [25.8, 3.5, 10.5, 1.0, 0.2, 0.440, 0.370, 0.880],
    "D. Mitchell": [26.2, 4.8, 5.5, 1.5, 0.4, 0.465, 0.375, 0.850],
    "A. Davis": [24.0, 11.5, 3.2, 1.3, 2.2, 0.540, 0.280, 0.790],
    "J. Harden": [21.5, 5.5, 9.0, 1.1, 0.4, 0.440, 0.360, 0.870],
    "S. Curry": [22.8, 4.2, 5.8, 0.8, 0.3, 0.450, 0.410, 0.920],
    "C. Flagg": [22.5, 7.0, 3.8, 1.2, 1.0, 0.470, 0.340, 0.800],
    "J. Williams": [20.5, 5.8, 5.2, 1.5, 0.7, 0.495, 0.350, 0.780],
    "P. Siakam": [22.0, 7.5, 4.0, 0.8, 0.5, 0.485, 0.330, 0.780],
    "T. Maxey": [26.0, 3.8, 6.5, 1.0, 0.3, 0.460, 0.385, 0.870],
    "J. Morant": [23.5, 5.0, 7.5, 1.0, 0.3, 0.470, 0.320, 0.750],
    "L. Ball": [20.5, 5.5, 7.8, 1.5, 0.4, 0.440, 0.365, 0.830],
    "D. Murray": [21.0, 5.0, 6.5, 1.6, 0.4, 0.455, 0.340, 0.810],
    "S. Barnes": [22.5, 7.8, 6.2, 1.3, 1.0, 0.490, 0.340, 0.770],
    "E. Mobley": [20.0, 9.5, 3.5, 0.8, 1.5, 0.510, 0.350, 0.780],
    "K. Towns": [25.5, 11.0, 3.0, 0.6, 0.7, 0.510, 0.390, 0.860],
    "N. Powell": [23.5, 3.5, 3.2, 1.2, 0.3, 0.490, 0.410, 0.870],
    "J. Holiday": [16.0, 4.5, 6.0, 1.4, 0.5, 0.465, 0.380, 0.840],
    "D. Booker": [25.0, 4.5, 6.8, 1.0, 0.3, 0.480, 0.370, 0.880],
    "R. Sheppard": [17.5, 3.5, 5.0, 1.3, 0.3, 0.440, 0.395, 0.850],
    "K. Knueppel": [17.0, 4.0, 3.5, 0.9, 0.4, 0.455, 0.400, 0.840],
    "S. Castle": [14.5, 4.8, 4.5, 1.2, 0.6, 0.465, 0.345, 0.780],
}

pnames = list(players.keys())
stats = ["PTS", "REB", "AST", "STL", "BLK", "FG%", "3P%", "FT%"]
X = np.array(list(players.values()))

# standardize - subtract mean divide by std dev
mu = X.mean(axis=0)
sigma = X.std(axis=0)
Xstd = (X - mu) / sigma

# covariance matrix
C = np.cov(Xstd, rowvar=False)

print(f"Data shape: {X.shape} ({X.shape[0]} players x {X.shape[1]} stats)")
print(f"Cov matrix shape: {C.shape}")
print()

# eigendecomposition of covariance matrix
vals, vecs = np.linalg.eigh(C)

# sort descending
sidx = np.argsort(-vals)
vals = vals[sidx]
vecs = vecs[:, sidx]

# how much variance each PC explains
explained = vals / vals.sum()
cumulative = np.cumsum(explained)

print("Principal Components:")
for i in range(len(vals)):
    print(f"  PC{i+1}: eigenvalue = {vals[i]:.4f}, "
          f"explained = {explained[i]*100:.1f}%, "
          f"cumulative = {cumulative[i]*100:.1f}%")
print()

# look at pc1 loadings - which stats contribute most
pc1 = vecs[:, 0]
print("PC1 Loadings:")
for s, loading in zip(stats, pc1):
    print(f"  {s}: {loading:+.4f}")
print()

# project each player onto pc1 for a single score
scores = Xstd @ vecs[:, 0]

# flip sign if needed - we want higher to be better
# pts should load positive ideally
if pc1[stats.index("PTS")] < 0:
    scores = -scores
    pc1 = -pc1

# rank players
porder = np.argsort(-scores)

print("Top 20 Players by PCA Composite Score (PC1):")
print(f"{'Rank':<6} {'Player':<25} {'PC1 Score':>10} {'PTS':>6} {'REB':>5} {'AST':>5}")
print("-" * 60)
for r, i in enumerate(porder[:20]):
    print(f"{r+1:<6} {pnames[i]:<25} {scores[i]:>10.3f} "
          f"{X[i, 0]:>6.1f} {X[i, 1]:>5.1f} {X[i, 2]:>5.1f}")
print()


# pca plots

# scree plot
fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(range(1, len(vals)+1), explained*100, color='#2196F3', alpha=0.7)
ax.plot(range(1, len(vals)+1), cumulative*100, 'ro-', linewidth=2, markersize=6)
ax.set_xlabel("Principal Component", fontsize=12)
ax.set_ylabel("Variance Explained (%)", fontsize=12)
ax.set_title("PCA Scree Plot - Player Statistics", fontsize=14)
ax.legend(["Cumulative", "Individual"], fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{figpath}/scree_plot.png", dpi=150)
plt.close()
print("Saved: scree_plot.png")

# loading plot (pc1 vs pc2)
fig, ax = plt.subplots(figsize=(8, 6))
pc2 = vecs[:, 1]
for i, s in enumerate(stats):
    ax.annotate(s, (pc1[i], pc2[i]), fontsize=11, fontweight='bold',
                ha='center', va='bottom')
    ax.arrow(0, 0, pc1[i]*0.95, pc2[i]*0.95,
             head_width=0.02, head_length=0.01, fc='#2196F3', ec='#2196F3', alpha=0.7)
circle = plt.Circle((0, 0), 1, fill=False, color='gray', linestyle='--', alpha=0.5)
ax.add_patch(circle)
ax.set_xlim(-1.1, 1.1)
ax.set_ylim(-1.1, 1.1)
ax.set_xlabel(f"PC1 ({explained[0]*100:.1f}% variance)", fontsize=12)
ax.set_ylabel(f"PC2 ({explained[1]*100:.1f}% variance)", fontsize=12)
ax.set_title("PCA Loading Plot - Player Statistics", fontsize=14)
ax.axhline(0, color='gray', linewidth=0.5)
ax.axvline(0, color='gray', linewidth=0.5)
ax.set_aspect('equal')
ax.grid(True, alpha=0.2)
plt.tight_layout()
plt.savefig(f"{figpath}/loading_plot.png", dpi=150)
plt.close()
print("Saved: loading_plot.png")

# player scatter pc1 vs pc2
scores2 = Xstd @ vecs[:, 1]
fig, ax = plt.subplots(figsize=(12, 8))
ax.scatter(scores, scores2, s=80, c='#2196F3', alpha=0.7, edgecolors='black', linewidth=0.5)
for i, name in enumerate(pnames):
    short = name.split(". ")[-1] if ". " in name else name
    ax.annotate(short, (scores[i], scores2[i]), fontsize=8,
                xytext=(5, 5), textcoords='offset points')
ax.set_xlabel(f"PC1 Score - {explained[0]*100:.1f}% var", fontsize=12)
ax.set_ylabel(f"PC2 Score - {explained[1]*100:.1f}% var", fontsize=12)
ax.set_title("NBA Players in PCA Space (2025-26)", fontsize=14)
ax.axhline(0, color='gray', linewidth=0.5)
ax.axvline(0, color='gray', linewidth=0.5)
ax.grid(True, alpha=0.2)
plt.tight_layout()
plt.savefig(f"{figpath}/pca_players.png", dpi=150)
plt.close()
print("Saved: pca_players.png")

# top players bar chart
fig, ax = plt.subplots(figsize=(10, 8))
top = 20
tplayers = [pnames[i] for i in porder[:top]]
tscores = [scores[i] for i in porder[:top]]
colors = ['#FF5722' if s > 2 else '#FF9800' if s > 1 else '#FFC107' if s > 0 else '#8BC34A'
          for s in tscores]

ypos = np.arange(top)
ax.barh(ypos, tscores[::-1], color=colors[::-1], alpha=0.8, edgecolor='black', linewidth=0.5)
ax.set_yticks(ypos)
ax.set_yticklabels(tplayers[::-1], fontsize=10)
ax.set_xlabel("PC1 Composite Score", fontsize=12)
ax.set_title("Top 20 NBA Players by PCA Composite Score (2025-26)", fontsize=14)
ax.grid(True, alpha=0.2, axis='x')
plt.tight_layout()
plt.savefig(f"{figpath}/top_players_pca.png", dpi=150)
plt.close()
print("Saved: top_players_pca.png")


# part 8 - predicted 26-27 rankings

print()
print("=" * 60)
print("Predicted 2026-27 Rankings")
print("=" * 60)

# injured players coming back next season:
# Haliburton (IND) - torn achilles in 2025 finals, missed whole season
# Lillard (POR) - torn achilles 2025 playoffs
# Tatum (BOS) - coming back to full health
# VanVleet (HOU) - torn ACL
# Kessler (UTA) - torn labrum
# Beal (LAC) - hip surgery

# we adjust win percentage based on how good the returning player is
# using their pca score as a rough measure of impact
tidx = {t: i for i, t in enumerate(teams)}

# start with current win pct
adjwp = wp.copy()

# boost for each team getting their guy back
boosts = {
    "IND": 0.15,  # haliburton was their whole offense, they went from finals to worst team
    "POR": 0.06,  # lillard is 36 tho and achilles is tough
    "BOS": 0.03,  # tatum already played some games late
    "HOU": 0.05,  # vanvleet is solid
    "UTA": 0.03,  # kessler is young and good
    "LAC": 0.04,  # beal if healthy
}

# regression to mean - everyone gets pulled 5% toward .500
reg = 0.05
avg = 0.500

for i in range(n):
    t = teams[i]
    if t in boosts:
        adjwp[i] += boosts[t]
    # regress toward mean
    adjwp[i] = adjwp[i] + reg * (avg - adjwp[i])
    adjwp[i] = np.clip(adjwp[i], 0.15, 0.85)  # keep it reasonable

# redo the whole process with adjusted win pcts
np.random.seed(123)
W2 = np.zeros((n, n))
for i in range(n):
    for j in range(i + 1, n):
        same = (teams[i] in east and teams[j] in east) or \
               (teams[i] in west and teams[j] in west)
        if same:
            games = np.random.choice([3, 4])
        else:
            games = np.random.choice([2, 3])
        prob = log5(adjwp[i], adjwp[j])
        iw = np.random.binomial(games, prob)
        jw = games - iw
        W2[i][j] = iw
        W2[j][i] = jw

M2_pred, _ = make_matrix(W2, alpha=alpha)
ev2, _ = power_iter(M2_pred, tol=1e-10)

porder2 = np.argsort(-ev2)
pranks = np.zeros(n, dtype=int)
for r, i in enumerate(porder2):
    pranks[i] = r + 1

# print comparison table
print(f"\n{'Rank':<6} {'Team':<5} {'2025-26':>13} {'Pred 2026-27':>13} {'Change':>8} {'Note':<30}")
print("-" * 80)
for r, i in enumerate(porder2):
    change = aranks[i] - pranks[i]
    if change > 0:
        cstr = f"+{change}"
    else:
        cstr = str(change)
    note = ""
    t = teams[i]
    if t in boosts:
        notes = {
            "IND": "Haliburton returns",
            "POR": "Lillard returns",
            "BOS": "Tatum full health",
            "HOU": "VanVleet returns",
            "UTA": "Kessler returns",
            "LAC": "Beal healthy",
        }
        note = notes.get(t, "")
    print(f"{r+1:<6} {t:<5} {aranks[i]:>13} {pranks[i]:>13} "
          f"{cstr:>8} {note:<30}")

# predicted rankings chart
fig, ax = plt.subplots(figsize=(14, 8))
x = np.arange(n)
bw = 0.35

bars1 = ax.bar(x - bw/2, [aranks[i] for i in porder2], bw,
               label='2025-26 Actual', color='#9E9E9E', alpha=0.7)
bars2 = ax.bar(x + bw/2, [pranks[i] for i in porder2], bw,
               label='Predicted 2026-27', color='#4CAF50', alpha=0.8)

# highlight injury return teams in orange
for xi, i in enumerate(porder2):
    if teams[i] in boosts:
        ax.bar(xi + bw/2, pranks[i], bw, color='#FF5722', alpha=0.9)

ax.set_xlabel('Team', fontsize=12)
ax.set_ylabel('Rank (lower is better)', fontsize=12)
ax.set_title('Predicted 2026-27 NBA Power Rankings\n(Eigenvector Method + Injury Adjustments)', fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels([teams[i] for i in porder2], rotation=45, ha='right', fontsize=9)

from matplotlib.patches import Patch
legend_stuff = [Patch(facecolor='#9E9E9E', alpha=0.7, label='2025-26 Actual'),
                Patch(facecolor='#4CAF50', alpha=0.8, label='Predicted 2026-27'),
                Patch(facecolor='#FF5722', alpha=0.9, label='Injury Return Boost')]
ax.legend(handles=legend_stuff, fontsize=10)
ax.invert_yaxis()
ax.grid(True, alpha=0.2, axis='y')
plt.tight_layout()
plt.savefig(f"{figpath}/predicted_2026_27.png", dpi=150)
plt.close()
print("\nSaved: predicted_2026_27.png")


# extra plots

# eigenvector score distribution
fig, ax = plt.subplots(figsize=(12, 6))
sorted_ev = [ev[i] for i in order]
sorted_teams = [teams[i] for i in order]
cmap = plt.cm.RdYlGn(np.linspace(0.9, 0.1, n))
ax.bar(range(n), sorted_ev, color=cmap, edgecolor='black', linewidth=0.5)
ax.set_xticks(range(n))
ax.set_xticklabels(sorted_teams, rotation=45, ha='right', fontsize=9)
ax.set_ylabel("Eigenvector Score (Steady-State Probability)", fontsize=12)
ax.set_title("2025-26 NBA Eigenvector Power Scores", fontsize=14)
ax.grid(True, alpha=0.2, axis='y')
plt.tight_layout()
plt.savefig(f"{figpath}/eigen_scores.png", dpi=150)
plt.close()
print("Saved: eigen_scores.png")

# transition matrix heatmap
fig, ax = plt.subplots(figsize=(14, 12))
im = ax.imshow(H, cmap='YlOrRd', aspect='auto')
ax.set_xticks(range(n))
ax.set_yticks(range(n))
ax.set_xticklabels(teams, rotation=90, fontsize=8)
ax.set_yticklabels(teams, fontsize=8)
ax.set_title("Raw Transition Matrix H (before damping)", fontsize=14)
ax.set_xlabel("Loser (column)", fontsize=11)
ax.set_ylabel("Winner (row)", fontsize=11)
plt.colorbar(im, ax=ax, shrink=0.8, label='Transition Probability')
plt.tight_layout()
plt.savefig(f"{figpath}/transition_heatmap.png", dpi=150)
plt.close()
print("Saved: transition_heatmap.png")

print()
print("=" * 60)
print("DONE - all figures saved to figures/")
print("=" * 60)
