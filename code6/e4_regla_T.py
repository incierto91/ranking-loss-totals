"""v6 e4: regla T (ec. T, SIN el termino S-barra). 
(1) Cobertura exacta en el limite de la clase: P(c0 X_(k+1) phi(k)^{1/amin} >= q_p) = P(N_exc >= k+1), N_exc | W ~ Poi(W k c0^a) (Poisson mixto).
    c0 para 95% con Poisson y con fragilidad gamma (forma r) comun a la ventana; cobertura del c0 de Poisson bajo fragilidad.
(2) Version robusta: si P(W>=w0)>=1-eta, cobertura >= (1-eta) P(Poi(w0 k c0^a)>=k+1); c0 robusto para w0 = cuantil eta de la gamma.
(3) Inversion en el par de Pareto (n=10): ec. T pura (= orden por X_(k+1)) y SMA, 20,000 ventanas."""
import numpy as np, json
from scipy.stats import poisson, nbinom, gamma as Gam
from scipy.optimize import brentq
SEED=20261201; R={'c0':{},'robust':{},'pairs':{}}; amin=1.1; eps=0.05
def cov(c,k,r=None,a=amin):
    mu=k*c**a
    if r is None: return poisson.sf(k,mu)
    return nbinom.sf(k,r,r/(r+mu))   # Poisson-gamma(forma r, media 1) = binomial negativa
def c0(k,r=None,target=1-eps): return brentq(lambda c:cov(c,k,r)-target,1e-3,1e4)
for k in [1,20]:
    cP=c0(k); d={'poisson':cP}
    for r in [20,4,1]:
        d[f'gamma{r}']=c0(k,r); d[f'cov_poissonc0_under_gamma{r}']=cov(cP,k,r)
    R['c0'][str(k)]=d; print('k',k,d)
    for r in [4,1]:
        for eta in [0.01,0.02]:
            w0=Gam.ppf(eta,r,scale=1/r); t=(1-eps)/(1-eta)
            c=brentq(lambda c:poisson.sf(k,w0*k*c**amin)-t,1e-3,1e5)
            R['robust'][f'{k}|gamma{r}|eta{eta}']={'w0':w0,'c0_robust':c,'exact_cov':cov(c,k,r)}
            print(' robust',k,r,eta,R['robust'][f'{k}|gamma{r}|eta{eta}'])
# MC check of (1) under gamma4 frailty, k=1 and 20, alpha=1.1, lambda=200
rng=np.random.default_rng([SEED,67]); n=10; p=0.999; a=1.1; lam=200; m=n*lam; u=(a-1)/a; q=u*(lam/(1-p))**(1/a)
for k in [1,20]:
    cP=R['c0'][str(k)]['poisson']; hit=0; reps=20000
    for _ in range(reps):
        N=rng.poisson(m*rng.gamma(4,1/4))
        if N>k:
            X=u*(1-rng.random(N))**(-1/a); hit+= cP*np.partition(X,-(k+1))[-(k+1)]*(k/(n*(1-p)))**(1/amin)>=q
    R['c0'][str(k)]['mc_cov_gamma4']=hit/reps; print('mc',k,hit/reps)
# (3) pares
for al in [1.1,1.3,1.5]:
    for lam in [20,200]:
        uA=(al-1)/al; uB=2/3; reps=20000; inv={'SMA (mean)':0,'eq. T, k=1':0,'eq. T, k=20':0}; r=np.random.default_rng([SEED,68,int(al*10),lam])
        for _ in range(reps):
            NA=r.poisson(lam*n); NB=r.poisson(lam*n)
            xa=uA*(1-r.random(NA))**(-1/al); xb=uB*(1-r.random(NB))**(-1/3)
            inv['SMA (mean)']+=xa.sum()<xb.sum()
            for k in [1,20]:
                ta=np.partition(xa,-(k+1))[-(k+1)] if NA>k else 0; tb=np.partition(xb,-(k+1))[-(k+1)] if NB>k else 0
                inv[f'eq. T, k={k}']+=ta<tb
        R['pairs'][f'{al}|{lam}']={kk:v/reps for kk,v in inv.items()}; print(al,lam,R['pairs'][f'{al}|{lam}'],flush=True)
json.dump(R,open('../results/e4_regla_T.json','w'),indent=1,default=float)
