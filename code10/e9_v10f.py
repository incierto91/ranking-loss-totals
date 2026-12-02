"""v10 final: datos de eventos frente a totales. Regla de eventos (Proposicion 4): C = d_K(Fhat, F_B) - d_K(Fhat, F_A),
con Fhat la f.d. empirica de todas las severidades de los n periodos (C=0 si no hay perdidas).
Cota probada: P(inversion) <= 4 exp(-n lam (1 - exp(-delta^2/2))), delta = sup|F_A - F_B|.
Pares: (i) Par(4.5) vs Par(8), medias 1; (ii) Levy: X_B = 1/N^2, X_A = 1.1 X_B. n=10. Semilla 20261201.
Salida ../results/e9_v10f.json"""
import numpy as np, json, math
from scipy.stats import norm
rng=np.random.default_rng(20261201); n=10
def par(a):
    xm=(a-1)/a
    return (lambda x: np.where(x<xm,0.0,1-(xm/np.maximum(x,xm))**a)), (lambda k: xm*rng.random(k)**(-1/a))
FA_p,sA_p=par(4.5); FB_p,sB_p=par(8.0)
FB_l=lambda x: 2*norm.sf(1/np.sqrt(np.maximum(x,1e-300))); FA_l=lambda x: FB_l(x/1.1)
sB_l=lambda k: 1/rng.standard_normal(k)**2; sA_l=lambda k: 1.1/rng.standard_normal(k)**2
def dK(s,F):
    k=len(s)
    if k==0: return None
    s=np.sort(s); u=F(s); i=np.arange(1,k+1)
    return max(np.max(i/k-u),np.max(u-(i-1)/k))
def C(s,FA,FB):
    if len(s)==0: return 0.0
    return dK(s,FB)-dK(s,FA)
def delta(FA,FB,lo,hi):   # cota inferior de sup|F_A-F_B| evaluando en una rejilla (cota inferior valida de delta)
    x=np.geomspace(lo,hi,2_000_001); return float(np.max(np.abs(FA(x)-FB(x))))
out={}
for name,FA,FB,sA,sB,lams,lo,hi in [('par',FA_p,FB_p,sA_p,sB_p,[1,2,5,20],0.5,1e4),('levy',FA_l,FB_l,sA_l,sB_l,[10,100,1000],1e-4,1e8)]:
    d=delta(FA,FB,lo,hi); out[name]={'delta_lower':d}
    for lam in lams:
        R=20000 if lam<1000 else 5000; err=0
        for _ in range(R):
            kA=rng.poisson(n*lam); kB=rng.poisson(n*lam)
            err+= C(sA(kA),FA,FB)<=C(sB(kB),FA,FB)
        e=err/R; b=4*math.exp(-n*lam*(1-math.exp(-d*d/2)))
        out[name][str(lam)]={'event_rule':e,'se':math.sqrt(max(e*(1-e),1/R)/R),'bound':min(b,1.0),'reps':R}
        print(name,lam,out[name][str(lam)],flush=True)
json.dump(out,open('../results/e9_v10f.json','w'),indent=1)
