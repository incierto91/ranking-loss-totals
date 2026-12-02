"""v10: par de Levy (alpha=1/2), X_A = 1.1 X_B, X_B ~ Levy estandar (1/N^2). Con saltos de Levy,
S(lambda) = K^2 * L exactamente (K ~ Poisson(lambda), L ~ Levy), porque la suma de K Levy iid es K^2 L.
Probabilidad de inversion P(C(S^A) <= C(S^B)) (empates = error) para n=10 periodos y varias reglas.
Semilla 20261201. Salida: ../results/e8_v10.json"""
import numpy as np, json
rng=np.random.default_rng(20261201); n=10; c=1.1; R=200_000; out={}
def tot(lam,scale):
    K=rng.poisson(lam,(R,n)); L=1/rng.standard_normal((R,n))**2
    return scale*K.astype(float)**2*L
for lam in [1,10,100,1000]:
    A=tot(lam,c); B=tot(lam,1.0)
    with np.errstate(divide='ignore'):
        hA=-np.sum(1/A,axis=1); hB=-np.sum(1/B,axis=1)   # -sum 1/S: regla optima en el limite (creciente en cada total)
    res={'harmonic':float(np.mean(hA<=hB)),'mean':float(np.mean(A.mean(1)<=B.mean(1))),'max':float(np.mean(A.max(1)<=B.max(1))),
         'median':float(np.mean(np.median(A,1)<=np.median(B,1)))}
    res['se']=float(np.sqrt(0.25/R)); out[str(lam)]=res; print(lam,res)
json.dump(out,open('../results/e8_v10.json','w'),indent=1)
