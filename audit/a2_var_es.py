"""Auditor's independent VaR_0.999 / ES_0.999 of annual S (lambda=200, mu=1) for A=Par(uA,alpha), B=Par(2/3,3).
Hybrid exact sampling: losses < tau (exact compound Poisson pool) + losses > tau (exact big-jump sampling).
ES via Rockafellar-Uryasev: ES = v + (E[S]-E[min(S,v)])/(1-p), E[S]=lambda*mu known exactly -> NO truncation bias
(a plain sample-average ES over 1e6 years truncates the tail beyond the 1-1e-6 quantile)."""
import numpy as np, sys
lam, mu, p = 200.0, 1.0, 0.999
def par_small(rng, nyears, lam_, u, a, tau, pool=True):
    # compound Poisson of Par truncated to [u,tau]
    q = (u/tau)**a
    N = rng.poisson(lam_*(1-q), nyears)
    tot = N.sum(); U = rng.random(tot)
    x = u*(1 - U*(1-q))**(-1.0/a)
    out = np.bincount(np.repeat(np.arange(nyears), N), weights=x, minlength=nyears)
    return out
def sampleA(rng, alpha, nyears, tau=20.0, poolsize=300000):
    u = mu*(alpha-1)/alpha
    pool = par_small(rng, poolsize, lam, u, alpha, tau)
    Lb = lam*(u/tau)**alpha
    S = np.empty(nyears); ch=2_000_000
    for s in range(0, nyears, ch):
        k = min(ch, nyears-s)
        J = rng.poisson(Lb, k); tot=J.sum()
        big = tau*rng.random(tot)**(-1.0/alpha)
        bs = np.bincount(np.repeat(np.arange(k), J), weights=big, minlength=k)
        S[s:s+k] = bs + pool[rng.integers(0, poolsize, k)]
    return S
def sampleB(rng, nyears):
    uB = 2*mu/3; S=np.empty(nyears); ch=20000
    for s in range(0, nyears, ch):
        k=min(ch,nyears-s); N=rng.poisson(lam,k); x=uB*rng.random(N.sum())**(-1/3.0)
        idx=np.concatenate(([0],np.cumsum(N)[:-1])); S[s:s+k]=np.add.reduceat(x,idx)
    return S
def var_es(S):
    n=len(S); k=int(np.ceil((1-p)*n))
    v = np.partition(S, n-k)[n-k]
    es = v + (lam*mu - np.minimum(S, v).mean())/(1-p)
    return v, es
if __name__=="__main__":
    rng = np.random.default_rng(424242)
    SB = sampleB(rng, 3_000_000); vB, eB = var_es(SB)
    print(f"B: VaR={vB:.1f} ES={eB:.1f} (3e6 yrs)", flush=True)
    for a in [1.01,1.05,1.1,1.2,1.33,1.5,1.8]:
        SA = sampleA(rng, a, 30_000_000); vA, eA = var_es(SA)
        # naive ES (sample mean beyond VaR) for comparison with 1e6 years, as author did
        sub = SA[:1_000_000]; vv=np.quantile(sub,p); naive=sub[sub>=vv].mean()
        print(f"alpha={a}: VaR_A={vA:.1f} ES_A(RU)={eA:.0f} | VaR ratio={vA/vB:.1f} ES ratio={eA/eB:.0f} | naive-1e6yr ES_A={naive:.0f} naive ES ratio={naive/eB:.0f}",flush=True)
