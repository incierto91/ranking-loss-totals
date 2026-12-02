"""v7 e6 (semilla 20261201):
(1) Caso alpha<1, tabla corregida (auditoria v6, correccion 8): mu_B* por SIMULACION de la mediana de T_A (A=Par(1,alpha), n=10 anos, Poisson lambda),
    mu_B*_sim = mediana(T_A)/(n lambda); se compara con la prediccion estable y se simula la reversion en mu_B*_sim para media, peor ano, X_(2), aditiva phi_1.
(2) Ancla de mediana: reversion de la MEDIANA de los totales (alpha=1.9 y 1.5, lambda=20,200), regla no incluida en v6.
(3) Cota de variacion total del Teorema 3 para el par de varianza finita Par(.,4.5) vs Par(.,8) de media 1: TV exacta entre N(0,s_A^2)^n y N(0,s_B^2)^n, n=10, y cota 1/2-TV."""
import numpy as np, json
from scipy.stats import levy_stable, chi2
from scipy.special import gamma
SEED=20261201; n=10; R={'inf':{},'median_anchor':{},'tv':{}}
def sig(a): return (gamma(1-a)*np.cos(np.pi*a/2))**(1/a)
def totals(r,lam,reps,u,a):
    N=r.poisson(lam,(reps,n)); X=u*(1-r.random(N.sum()))**(-1/a); idx=np.repeat(np.arange(reps*n),N.ravel())
    return np.bincount(idx,weights=X,minlength=reps*n).reshape(reps,n), X, N
for a in [0.7,0.8,0.9,0.95]:
    for lam in [20,200,2000]:
        r=np.random.default_rng([SEED,81,int(a*100),lam])
        reps=20000 if lam<2000 else 4000
        T=np.empty(reps); B=1000
        for i in range(0,reps,B):
            S,_,_=totals(r,lam,B,1.0,a); T[i:i+B]=S.sum(1)
        mu_sim=float(np.median(T)/(n*lam))
        med=float(levy_stable.ppf(0.5,a,1,scale=sig(a)*n**(1/a-1))); mu_st=lam**(1/a-1)*med
        uB=2*mu_sim/3; reps2=3000 if lam<2000 else 800; c={'mean':0,'worst year':0,'X_(2)':0,'phi additive':0}
        for _ in range(reps2):
            NA=r.poisson(lam,n); NB=r.poisson(lam,n)
            xa=(1-r.random(NA.sum()))**(-1/a); xb=uB*(1-r.random(NB.sum()))**(-1/3)
            SA=np.bincount(np.repeat(np.arange(n),NA),weights=xa,minlength=n); SB=np.bincount(np.repeat(np.arange(n),NB),weights=xb,minlength=n)
            c['mean']+=SA.sum()<SB.sum(); c['worst year']+=SA.max()<SB.max()
            c['X_(2)']+=np.partition(xa,-2)[-2]<np.partition(xb,-2)[-2]
            c['phi additive']+=(np.sqrt(1+xa*xa)-1).sum()<(np.sqrt(1+xb*xb)-1).sum()
        R['inf'][f'{a}|{lam}']={'muB_stable':mu_st,'muB_sim':mu_sim,'ratio_to_medianA':mu_sim/2**(1/a),**{k:v/reps2 for k,v in c.items()}}
        print(a,lam,R['inf'][f'{a}|{lam}'],flush=True)
for a in [1.5,1.9]:
    for lam in [20,200]:
        r=np.random.default_rng([SEED,82,int(a*10),lam]); reps=20000
        SA,_,_=totals(r,lam,reps,2**(-1/a),a); SB,_,_=totals(r,lam,reps,2**(-1/3),3.0)
        R['median_anchor'][f'{a}|{lam}']={'median of totals':float(np.mean(np.median(SA,1)<np.median(SB,1))),'mean':float(np.mean(SA.mean(1)<SB.mean(1)))}
        print('median anchor',a,lam,R['median_anchor'][f'{a}|{lam}'])
def m2(a): u=(a-1)/a; return u*u*a/(a-2)
sA,sB=np.sqrt(m2(4.5)),np.sqrt(m2(8.0)); c=n*np.log(sA**2/sB**2)/(1/sB**2-1/sA**2)
tv=float(chi2.cdf(c/sB**2,n)-chi2.cdf(c/sA**2,n)); kl=n*0.5*((sB/sA)**2-1-np.log((sB/sA)**2))
R['tv']={'sA2':sA**2,'sB2':sB**2,'rho':sB/sA,'TV_exact':tv,'pinsker':float(np.sqrt(kl/2)),'lower_bound':0.5-tv}
print('tv',R['tv'])
json.dump(R,open('../results/e6_v7.json','w'),indent=1)
