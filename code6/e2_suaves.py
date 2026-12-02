"""v6 e2: reglas de periodo (n=10) con lambda=200 y 2000, par de Pareto con ancla de media (A=Par(u_A,alpha), B=Par(2/3,3)).
Reglas suaves (diferenciables en la diagonal): media, media cuadratica, media geometrica, log-sum-exp con temperatura lambda*mu/2 -> limite 1/alpha.
No suaves: media+gamma*sd (gamma=1,2), sd sola (no monotona). Par de varianza finita (A=Par(.,4.5), B=Par(.,8), misma media):
ninguna regla de periodo ordena con prob -> 1 a n fijo (limite gaussiano)."""
import numpy as np, json
SEED=20261201; n=10; R={}
def annual(r,lam,reps,u,a):
    N=r.poisson(lam,(reps,n)); X=u*(1-r.random(N.sum()))**(-1/a); idx=np.repeat(np.arange(reps*n),N.ravel())
    return np.bincount(idx,weights=X,minlength=reps*n).reshape(reps,n)
def rules(S,lam,mu=1.0):
    t=lam*mu/2; sd=S.std(1,ddof=1)
    return {'mean':S.mean(1),'quadratic mean':np.sqrt((S**2).mean(1)),'geometric mean':np.exp(np.log(np.maximum(S,1e-12)).mean(1)),
            'log-sum-exp':t*np.log(np.exp((S-S.max(1,keepdims=True))/t).sum(1))+S.max(1),
            'mean+1 sd':S.mean(1)+sd,'mean+2 sd':S.mean(1)+2*sd,'sd alone':sd}
for a,b in [(1.1,3.0),(1.5,3.0),(4.5,8.0)]:
    for lam in [200,2000]:
        reps=6000 if lam==200 else 2000; r=np.random.default_rng([SEED,63,int(a*10),lam])
        uA=(a-1)/a; uB=(b-1)/b
        RA=rules(annual(r,lam,reps,uA,a),lam); RB=rules(annual(r,lam,reps,uB,b),lam)
        R[f'{a}|{b}|{lam}']={k:float(np.mean(RA[k]<RB[k])) for k in RA}
        print(a,b,lam,{k:round(v,3) for k,v in R[f'{a}|{b}|{lam}'].items()},flush=True)
json.dump(R,open('../results/e2_suaves.json','w'),indent=1)
