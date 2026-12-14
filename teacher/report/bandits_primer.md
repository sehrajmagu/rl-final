# From multi-armed bandits to LinUCB: a primer

Notation follows Lattimore & Szepesvári (2020), *Bandit Algorithms* (LS20).
Relevant chapters: 7 (UCB), 11 (Exp3), 18 (contextual bandits),
19–20 (stochastic linear bandits, confidence sets), 31 (non-stationary bandits).

---

## 1. The stochastic multi-armed bandit

**Protocol.** There are $K$ arms with unknown reward distributions $P_1,\dots,P_K$ and means $\mu_1,\dots,\mu_K$.
In each round $t = 1,\dots,T$ the learner picks $A_t \in [K]$ using only the past $(A_1,X_1,\dots,A_{t-1},X_{t-1})$,
and observes $X_t \sim P_{A_t}$. It sees only the reward of the arm it played (*bandit feedback*).

**Regret.** With $\mu^* = \max_a \mu_a$ and gaps $\Delta_a = \mu^* - \mu_a$,
$$
R_T \;=\; T\mu^* - \mathbb{E}\Big[\sum_{t=1}^T X_t\Big] \;=\; \sum_{a} \Delta_a\, \mathbb{E}[N_a(T)],
$$
where $N_a(T)$ counts the plays of arm $a$. Sublinear regret ($R_T/T \to 0$) means the learner eventually plays like someone who knew the best arm.

**The dilemma.** To keep regret low you must *exploit* (play the empirically best arm) but also *explore*: an arm you stop playing can never be shown to be better than it looked.

**Optimism in the face of uncertainty (OFU).** Act as if the world is as good as it plausibly could be. UCB1 plays
$$
A_t = \arg\max_a \; \hat\mu_a(t-1) + \sqrt{\frac{2\log t}{N_a(t-1)}} .
$$
By Hoeffding, the bonus makes the index an upper confidence bound with high probability. A suboptimal arm is played only while its bonus exceeds roughly $\Delta_a$, i.e. $O(\log T/\Delta_a^2)$ times. Hence
$R_T = O\big(\sum_{a:\Delta_a>0} \log T/\Delta_a\big)$, and in the worst case over instances $R_T = O(\sqrt{KT\log T})$.
The minimax lower bound is $\Omega(\sqrt{KT})$ (LS20, ch. 15).

Why optimism works: if you are wrong about an arm being good, you play it and the data corrects you. If you are wrong about an arm being *bad*, you would never find out. Optimism makes only the first kind of mistake.

**Assumptions used.** (i) Rewards are i.i.d. per arm, so the means are **fixed over time**. (ii) The noise is sub-Gaussian (e.g. bounded).

---

## 2. Adversarial bandits and EXP3

Drop the stochastic assumption. An adversary fixes reward vectors $x_t \in [0,1]^K$, and the learner sees only $x_{t,A_t}$. Regret is measured against the best **fixed** arm in hindsight:
$$
R_T = \max_{a} \sum_{t} x_{t,a} - \mathbb{E}\Big[\sum_t x_{t,A_t}\Big].
$$
A deterministic learner can be exploited (the adversary knows what it will play), so the learner must **randomise**.

**EXP3** (Auer, Cesa-Bianchi, Freund & Schapire 2002) runs exponential weights on *importance-weighted* reward estimates:
$$
p_t(a) = (1-\gamma)\frac{w_t(a)}{\sum_b w_t(b)} + \frac{\gamma}{K},\qquad
\hat x_{t,a} = \frac{x_{t,a}\,\mathbb{1}\{A_t=a\}}{p_t(a)},\qquad
w_{t+1}(a) = w_t(a)\, e^{\gamma \hat x_{t,a}/K}.
$$
$\hat x_t$ is unbiased: $\mathbb{E}_{A_t\sim p_t}[\hat x_{t,a}] = x_{t,a}$. With tuned $\gamma$, against an oblivious adversary,
$\mathbb{E}[R_T] \le 2\sqrt{e-1}\,\sqrt{TK\ln K}$ (Auer et al. 2002, Cor. 3.2). This matches the stochastic rate, but nothing was assumed about how rewards are generated.

**EXP3.S** (same paper) adds a "fixed share" step $w_{t+1}(a) \mathrel{+}= \frac{e\alpha}{K}\sum_b w_t(b)$, so no arm's weight can collapse. It competes with the best **sequence** of arms that switches at most $S$ times, with regret $O(\sqrt{KTS\log(KT)})$. Graves et al. (2017) use EXP3.S as their curriculum teacher for exactly this reason.

**EXP4** (also in Auer et al. 2002) is the adversarial *contextual* algorithm: it mixes $N$ "experts" (policies that map a context to an arm) and has regret $O(\sqrt{TK\log N})$ against the best expert.

---

## 3. Contextual bandits

**Protocol.** In each round:
1. the environment reveals a context $x_t \in \mathcal{X}$;
2. the learner picks $A_t \in [K]$;
3. the learner observes $r_t$, with $\mathbb{E}[r_t \mid x_t, A_t=a, \text{past}] = f^*(x_t, a)$.

The best action now *depends on the context*. The benchmark is the best *policy* $\pi:\mathcal{X}\to[K]$, not the best arm. In the realisable case this is the greedy policy $\pi^*(x) = \arg\max_a f^*(x,a)$:
$$
R_T = \sum_{t=1}^T \Big(\max_a f^*(x_t,a) - f^*(x_t,A_t)\Big).
$$

Where it sits between the problems you already know:

|                         | observes a state? | does the action change the next state? |
|-------------------------|-------------------|-----------------------------------------|
| multi-armed bandit      | no                | –                                       |
| **contextual bandit**   | **yes**           | **not modelled**: $x_{t+1}$ is generated independently of the learner, or by an adversary |
| MDP / RL                | yes               | yes, $s_{t+1}\sim P(\cdot\mid s_t,a_t)$ |

A contextual bandit is an MDP with horizon 1 in every round: there is no credit assignment through time. This is the crux for the curriculum problem (see the theory section).

**Why not run one bandit per context?** Contexts are continuous ($[0,1]^9$ for us), so you would never see the same context twice. We need **generalisation across contexts**, so we assume a model for $f^*$.

---

## 4. Linear contextual bandits

**Model.** A known feature map $\phi:\mathcal{X}\times[K]\to\mathbb{R}^d$ and an unknown $\theta^*\in\mathbb{R}^d$ with
$$
r_t = \langle \theta^*, \phi_t\rangle + \eta_t,\qquad \phi_t := \phi(x_t,A_t),
$$
where $\eta_t$ is conditionally $\sigma$-sub-Gaussian given the past and $\|\theta^*\|_2\le S$, $\|\phi\|_2 \le L$.

There are two standard choices of $\phi$:
- **disjoint** (Li et al. 2010): $\phi(x,a) = e_a \otimes x$, i.e. a separate $\theta_a$ per arm. The dimension is $d = K\cdot\dim(x)$, which is 90 for us (with a bias term).
- **shared**: arm-dependent features feed one $\theta$. Arms that look alike share statistical strength and $d$ can be small. In our code `curriculum_features` uses $d=6$.

**Estimation: ridge regression.**
$$
V_t = \lambda I + \sum_{s\le t}\phi_s\phi_s^\top,\qquad b_t = \sum_{s\le t} r_s\phi_s,\qquad \hat\theta_t = V_t^{-1}b_t .
$$

**Confidence ellipsoid** (Abbasi-Yadkori, Pál & Szepesvári 2011, Thm 2; LS20 ch. 20). With probability at least $1-\delta$, simultaneously for all $t$,
$$
\|\hat\theta_t - \theta^*\|_{V_t} \le \beta_t(\delta) := \sqrt{\lambda}\,S + \sigma\sqrt{2\log\tfrac1\delta + \log\tfrac{\det V_t}{\lambda^d}},
\qquad \log\tfrac{\det V_t}{\lambda^d} \le d\log\!\Big(1+\tfrac{tL^2}{\lambda d}\Big).
$$
This is a *self-normalised martingale* bound. It holds even though the $\phi_s$ were chosen adaptively by the learner, which is the key technical point.

**From ellipsoid to index (one line).** For $\theta$ in the ellipsoid $\mathcal{C}_t$, Cauchy–Schwarz in the $V_t$ geometry gives
$$
\max_{\theta\in\mathcal C_t}\langle\theta,\phi\rangle
= \langle\hat\theta_t,\phi\rangle + \max_{\|u\|_{V_t}\le\beta_t}\langle u,\phi\rangle
= \langle\hat\theta_t,\phi\rangle + \beta_t\,\|\phi\|_{V_t^{-1}} .
$$

**LinUCB / OFUL.** Play $A_t = \arg\max_a\ \langle\hat\theta_{t-1},\phi(x_t,a)\rangle + \beta_{t-1}\|\phi(x_t,a)\|_{V_{t-1}^{-1}}$.
The first term exploits. The second is large in directions of feature space that have rarely been explored.

**Regret proof sketch (OFUL).** On the good event:
1. *Optimism*: the index of the chosen arm is at least $f^*(x_t, \pi^*(x_t))$. Hence the instantaneous regret is at most $2\beta_{t-1}\|\phi_t\|_{V_{t-1}^{-1}}$ (and at most $2$ if rewards lie in $[-1,1]$).
2. *Cauchy–Schwarz over time*: $R_T \le 2\beta_T\sqrt{T\sum_t \min(1,\|\phi_t\|^2_{V_{t-1}^{-1}})}$.
3. *Elliptical potential lemma*: $\sum_t \min(1,\|\phi_t\|^2_{V_{t-1}^{-1}}) \le 2\log\frac{\det V_T}{\lambda^d} \le 2d\log(1+\frac{TL^2}{\lambda d})$. Every observation shrinks the ellipsoid, and its volume can only shrink so far.

Since $\beta_T = \tilde O(\sqrt d)$, this gives
$$
\boxed{R_T = \tilde O\big(d\sqrt T\big)}
$$
(Abbasi-Yadkori et al. 2011, Thm 3). This is optimal up to logs for large action sets: Dani, Hayes & Kakade (2008) prove $\Omega(d\sqrt T)$. For finitely many arms, SupLinUCB (Chu et al. 2011) achieves $\tilde O(\sqrt{dT\log K})$.

**Caveats for citation.**
- Li et al. (2010) introduced LinUCB but **did not prove a regret bound for it**. The adaptive data reuse makes that hard. The proofs are for SupLinUCB (Chu et al. 2011) and OFUL (Abbasi-Yadkori et al. 2011). In the report, say "LinUCB/OFUL" and cite the bound to Abbasi-Yadkori et al.
- In practice $\beta_t$ is replaced by a tuned constant $\alpha$, because the theoretical value explores far too much. Our code supports both (`alpha=None` uses the formula).

**What the assumptions are, precisely:**
1. **Realisability**: $\mathbb{E}[r\mid x,a] = \langle\theta^*,\phi(x,a)\rangle$ exactly.
2. **Stationarity**: $\theta^*$ does not depend on $t$.
3. **Sub-Gaussian noise** given the past (bounded rewards suffice).
4. **Boundedness**: $\|\theta^*\|\le S$, $\|\phi\|\le L$.

Notably **not** assumed: that contexts are i.i.d. The sequence $x_t$ may be chosen by an adversary and may even depend on the learner's past actions. The bound still holds. What changes in a curriculum is which comparator this makes meaningful (see the theory section).

---

## 5. Non-stationary versions in one paragraph

If the means drift, $\mu_t(a)$ or $\theta_t$, compare against the best arm *at each time* (dynamic regret) and quantify the drift:
- the **number of switches** $\Gamma_T$, handled by discounted or sliding-window UCB (Garivier & Moulines 2011);
- a **variation budget** $V_T=\sum_t\max_a|\mu_{t+1}(a)-\mu_t(a)|$ (Besbes et al. 2014);
- a **parameter path length** $B_T=\sum_t\|\theta_{t+1}-\theta_t\|_2$ (Russac et al. 2019).

These algorithms forget old data, either by discounting it with $\gamma^{t-s}$ or by keeping a window. That trades **bias** (stale data describes an old problem) against **variance** (less data). D-LinUCB is LinUCB with discounted ridge regression. Its confidence width uses $\|\phi\|_{V_t^{-1}\tilde V_tV_t^{-1}}$, where $\tilde V_t$ discounts with $\gamma^{2(t-s)}$, because the discounted noise sum has a different variance than the discounted design. Details and the correct regret rates are in the theory section.
