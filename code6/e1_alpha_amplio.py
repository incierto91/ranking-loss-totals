"""v6 e1: alpha in (0,2). Ancla de mediana (A=Par(u_A,alpha), B=Par(u_B,3), misma mediana 1) y ancla de media (alpha>1).
Limite unificado del Teorema P: P(C_A<C_B) ~ P(psi(Z) < kappa_lambda), kappa=(lambda mu_B - b_lambda)/a_lambda,
a_lambda=u_A lambda^{1/alpha}, b_lambda=lambda mu_A (alpha>1) o 0 (alpha<1). Comparacion con Monte Carlo compuesto Poisson.
Reglas de periodo (n=10): media (SMA), peor ano, 2o mayor total. Reglas de eventos: X_(2) (T, k=1) y aditiva estrictamente convexa phi(x)=sqrt(1+x^2)-1.
Parte B: apisonadora con multiplicador de media infinita (alpha'=0.8)."""
import numpy as np, json
from scipy.stats import levy_stable, binom
from scipy.special import gamma
SEED=20261201; n=10; R={'A':{},'B':{}}
def sig(a): return (gamma(1-a)*np.cos(np.pi*a/2))**(1/a)
def G(x,a): return float(levy_stable.cdf(x,a,1,scale=sig(a)))
def pred(a,lam,muA,muB,uA):
    aL=uA*lam**(1/a); b=lam*muA if a>1 else 0.0; k=(lam*muB-b)/aL
    pm=float(levy_stable.cdf(k,a,1,scale=sig(a)*n**(1/a-1)))   # media de n
    g=G(k,a); return k,{'mean':pm,'max':g**n,'2nd':float(binom.sf(n-2,n,g))}
def annual(r,lam,reps,u,a):
    N=r.poisson(lam,(reps,n)); X=u*(1-r.random(N.sum()))**(-1/a); idx=np.repeat(np.arange(reps*n),N.ravel())
    S=np.bincount(idx,weights=X,minlength=reps*n).reshape(reps,n)
    # estadisticos de eventos por ventana
    w=np.repeat(np.arange(reps),N.sum(1)); order=np.lexsort((-X,w)); Xs=X[order]; start=np.r_[0,np.cumsum(N.sum(1))[:-1]]
    x2=np.where(N.sum(1)>=2,Xs[np.minimum(start+1,len(Xs)-1)],0.0)
    ph=np.bincount(w,weights=np.sqrt(1+X**2)-1,minlength=reps)
    return S,x2,ph
def run(a,anchor,lams):
    if anchor=='median': uA=2**(-1/a); uB=2**(-1/3)
    else: uA=(a-1)/a; uB=2/3
    muA=uA*a/(a-1) if a>1 else np.inf; muB=1.5*uB; out={}
    for lam in lams:
        reps=4000 if lam<=200 else 1500; r=np.random.default_rng([SEED,61,int(a*100),lam,anchor=='median'])
        SA,x2A,phA=annual(r,lam,reps,uA,a); SB,x2B,phB=annual(r,lam,reps,uB,3.0)
        srt=lambda S:np.sort(S,1)
        mc={'mean':float(np.mean(SA.mean(1)<SB.mean(1))),'max':float(np.mean(SA.max(1)<SB.max(1))),'2nd':float(np.mean(srt(SA)[:,-2]<srt(SB)[:,-2])),
            'T k=1 (X_(2))':float(np.mean(x2A<x2B)),'strictly convex additive':float(np.mean(phA<phB))}
        k,p=pred(a,lam,muA if np.isfinite(muA) else 0,muB,uA)
        out[str(lam)]={'kappa':float(k),'pred':p,'mc':mc}
        print(anchor,a,lam,'kappa',round(k,3),'pred',{q:round(v,3) for q,v in p.items()},'mc',{q:round(v,3) for q,v in mc.items()},flush=True)
    return out
for a in [0.6,0.7,0.8,0.9,0.95,1.05,1.1,1.3,1.5,1.9]:
    R['A'][f'median|{a}']=run(a,'median',[20,200,2000])
for a in [1.05,1.1,1.3,1.5,1.9]:
    R['A'][f'mean|{a}']=run(a,'mean',[20,200,2000])
# B: apisonadora con alpha'=0.8 (G de media infinita), F=Par(2/3,3)
r=np.random.default_rng([SEED,62]); lam=200; reps=20000; eps=1e-6; d=0.9
def sampG(s):
    X=(2/3)*(1-r.random(s))**(-1/3); M=np.full(s,1-d); big=r.random(s)<eps; P=(1-r.random(big.sum()))**(-1/0.8); M[big]=(1-d)+d*P/eps; return X*M
def ann(sampler):
    N=r.poisson(lam,(reps,n)); X=sampler(N.sum()); idx=np.repeat(np.arange(reps*n),N.ravel()); return np.bincount(idx,weights=X,minlength=reps*n).reshape(reps,n)
SF=ann(lambda s:(2/3)*(1-r.random(s))**(-1/3)); SG=ann(sampG)
R['B']={'alpha_prime':0.8,'mean':float(np.mean(SG.mean(1)<SF.mean(1))),'max':float(np.mean(SG.max(1)<SF.max(1))),'bound':1-n*lam*eps}
print('steamroller alpha=0.8',R['B'])
json.dump(R,open('../results/e1_alpha_amplio.json','w'),indent=1)
