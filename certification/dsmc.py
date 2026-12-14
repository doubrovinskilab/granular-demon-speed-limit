"""
DSMC of the two-compartment granular gas (the 'full model' F).

Per time step dt:
  1. collisions inside each compartment: Maxwell-type, each particle collides at rate lam*n_c,
     n_c = N_c/(N/2); disjoint random pairs; random impact direction; restitution alpha
  2. Ornstein-Uhlenbeck heat bath (exact update), temperature Tb, relaxation time tau_b
  3. exchange: particles with E = v^2/2 > Es switch compartment with probability 1 - exp(-nu dt)
"""
import numpy as np

class DSMC:
    def __init__(self, N, p, Tb, rng):
        self.N, self.p, self.Tb, self.rng = N, p, Tb, rng
        self.v = np.zeros((N, 2)); self.c = np.zeros(N, dtype=np.int8)

    def lift(self, eps, TA, TB):
        """eps = n_A - 1 = (N_A - N_B)/N; Maxwellian velocities at the given temperatures"""
        N = self.N; NA = int(round(N * (1 + eps) / 2))
        self.c[:] = 1; self.c[:NA] = 0
        T = np.where(self.c == 0, TA, TB)
        self.v = self.rng.standard_normal((N, 2)) * np.sqrt(T)[:, None]   # <E> = T in 2D

    def collide(self, dt):
        p, rng = self.p, self.rng
        for comp in (0, 1):
            idx = np.flatnonzero(self.c == comp)
            Nc = idx.size
            if Nc < 2: continue
            n = Nc / (self.N / 2)
            M = rng.poisson(Nc * p.lam * n * dt / 2)
            M = min(M, Nc // 2)
            if M == 0: continue
            sel = rng.permutation(idx)[:2 * M]
            i, j = sel[:M], sel[M:]
            th = rng.uniform(0, 2 * np.pi, M)
            e = np.stack([np.cos(th), np.sin(th)], 1)
            g = self.v[i] - self.v[j]
            gn = (g * e).sum(1)
            dv = ((1 + p.alpha) / 2 * gn)[:, None] * e
            self.v[i] -= dv; self.v[j] += dv

    def bath(self, dt):
        p = self.p
        f = np.exp(-dt / p.tau_b)
        self.v = self.v * f + np.sqrt(self.Tb * (1 - f * f)) * self.rng.standard_normal(self.v.shape)

    def exchange(self, dt):
        p = self.p
        E = 0.5 * (self.v**2).sum(1)
        # parity=True: a hot particle crosses Poisson(nu dt) times in the step; only the parity matters
        prob = 0.5 * (1 - np.exp(-2 * p.nu * dt)) if getattr(self, 'parity', False) else 1 - np.exp(-p.nu * dt)
        hop = (E > p.Es) & (self.rng.random(self.N) < prob)
        self.c[hop] ^= 1

    def step(self, dt, nsteps=1):
        for _ in range(nsteps):
            self.collide(dt); self.bath(dt); self.exchange(dt)

    def eps(self):
        NA = (self.c == 0).sum()
        return (2 * NA - self.N) / self.N

    def temps(self):
        E = 0.5 * (self.v**2).sum(1)
        return E[self.c == 0].mean(), E[self.c == 1].mean()
