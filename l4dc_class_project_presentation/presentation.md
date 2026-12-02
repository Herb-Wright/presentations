---
title: "A PAC-Bayesian Theory of Behavior Cloning under Contraction"
subtitle: ""
date: 2026 December 03
author: Herbie Wright
theme: default
colortheme: seagull
fonttheme: professionalfonts
classoption: t
mainfont: "Roboto"
sansfont: "EB Garamond"
fontsize: 10pt
---

# Behavior Cloning

$$ x_{t+1} = f(x_t, \pi^*(x_t)), \qquad x_1 \sim P(x_1) $$

# Mystery 1: Many Parameters, Few Demos

Manipulation policies with 4.39M parameters acheive high success on only a few hundred demos.

![.](image-1.png)


# Mystery 2: Horizon-independent Regret

We often see horizon-independent time-averaged regret (not compounding errors):

![.](image-2.png)

# Solution: PAC-Bayesian Learning

$$ J(Q) - \hat J({Q}) \leq \sqrt{\frac{\textcolor{blue}{D_{KL}(Q \| P)} + \ln \frac{1}{\delta}}{2N}} $$

This complexity can scale nicely with parameters:

![.](image-3.png){width=50%}

# Assumptions (Bounded, Lipshitz, E$\delta$ISS)

**Assumption 1.** *(Bounded and Lipschitz)* Assume that $\|\xi\| \leq B_\xi$ and $\|x_1\| \leq B_{x_1}$ hold almost surely. Additionally, we assume all $\pi \in \Pi \bigcup \{\pi^*\}$ are $L_\pi$-Lipschitz:
$$ \|\pi(x) - \pi(x') \| \leq L_\pi \|x - x'\|, \qquad \forall x, x' $$
Additionally, we assume the loss $l$ is bounded in $[0, 1]$ and $L_l$-lipschitz 

**Assumption 2.** *(Contraction)* Assume the closed loop expert is E$\delta$ISS:
$$ \|x_t - x'_t\| \leq C_{ISS} \rho^{t-1} \|x_1 - x_1'\| + C_{ISS}\sum_{k=1}^{t-1} \rho^{t - k - 1} \|\xi_k - \xi_k'\| $$

# Bound 1: PAC-Bayesian Bound

**Theorem 1.** Let Assumptions 1, 2 hold. Fix $\lambda \leq NT/C_*$. For
$$ C_* := 4 B_{x_1} L_x \frac{C_{ISS}}{1 - \rho} + 4 B_\xi L_x \frac{{C_{ISS}}}{(1 - \sqrt \rho)^2} $$
Then, with probability at least $1 - \delta$, the following holds uniformly over posterior distributions $Q \in \Delta^\Pi$:
$$ J(Q) \leq \frac{\hat J(Q)}{1 - C_* \lambda / (2NT)}+ \frac{D_{KL}(Q \| P) + \ln \frac{1}{\delta}}{\lambda - C_* \lambda^2 / (2NT)} $$

We can get bounds on $J(Q)$ by picking different $\lambda$.

# Interpretable Forms

**Corollary 1.** *(union bound over $\lambda$'s)* With probability at least $1-\delta$,
$$ {J(Q) \leq \hat J(Q) + \textcolor{blue}{\underbrace{\textcolor{black}{1.5 \sqrt{C_* \hat J(Q)\frac{ K_\nu}{NT}}}}_\text{Slow rate with $\hat J$}} + \underbrace{2.25 C_* \frac{K_\nu}{NT}}_\text{Fast rate},} $$
where $K_\nu := D_{KL}(Q \| P) + \ln \frac{\nu}{\delta}$, and $\nu \in \mathcal O_*(\ln (NT))$

**Corollary 2.** *($\lambda=NT/C_*$)* With probability at least $1-\delta$,
$$ J(Q) \leq 2 \hat J(Q) + 2 C_* \frac{D_{KL}(Q \| P) + \ln \frac{1}{\delta}}{NT} $$

# Results on Toy System

Toy system defined by randomly generated neural network $h$:
$$ x_{t+1} = \rho\, x_t + (1-\rho)\bigl(h(x_t) + u_t + \xi_t\bigr), \quad u_t = -h(x_t) \in \mathbb R^{10}$$

![.](image.png)

# Regret Bound

**Assumption 3.**

**Theorem 2.** Let Assumptions 1, 2, 3 hold. Then, given small enough error, with probability at least $1-\delta$,
$$ \textsc{Regret}(Q) \leq \textcolor{red}{\underbrace{\textcolor{black}{\mathcal O_*(T) \hat J(Q)}}_\text{$\mathcal O_*(T)$ Misspecification error}} + \textcolor{blue}{\underbrace{\textcolor{black}{\mathcal O_*(1) \frac{D_{KL}(Q \| P) + \ln \frac{1}{\delta}}{N}}}_\text{$\mathcal O_*(1)$ Compression/Complexity }}  $$
