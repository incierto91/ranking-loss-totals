"""v11: validacion NUMERICA independiente (no forma parte de la prueba) de la Proposicion explicita:
(1) formulas cerradas A, B (Gamma) frente a cuadratura mpmath de |u phi'|^2 y |(u phi')'|^2;
(2) Plancherel: int h'^2 con h = x g(x), g = densidad de scipy levy_stable (S1, beta=1), frente a A;
(3) g(0) frente a scipy; (4) TV(Z, rho^{-1/a} Z) <= kappa log rho y solapamiento >= omega, por cuadratura.
Escribe ../results/num11.json."""
import numpy as np, json, math
from scipy.stats import levy_stable
import mpmath as mp
from k11_bounds import C, omega
T=np.trapezoid; out={}
for a in [1.5,1.9]:
    kap,g0,L,_=C(str(a)); kap=float(kap.mid()); g0=float(g0.mid())
    t=math.tan(math.pi*a/2); s=1+t*t
    Aq=mp.quad(lambda u: a**2*s*u**(2*a)*mp.e**(-2*u**a),[0,1,mp.inf])/mp.pi
    Bq=mp.quad(lambda u: a**4*s*u**(2*a-2)*mp.e**(-2*u**a)*((1-u**a)**2+t*t*u**(2*a)),[0,1,mp.inf])/mp.pi
    tt=mp.tan(mp.pi*a/2); ss=1+tt**2; I=lambda k: mp.gamma((k+1)/a)/(a*2**((k+1)/a))
    A=a**2*ss*I(2*a)/mp.pi; B=a**4*ss*(ss*I(4*a-2)-2*I(3*a-2)+I(2*a-2))/mp.pi
    x=np.concatenate([np.linspace(-12,40,26001),np.geomspace(40.01,1e4,6000)])
    gx=levy_stable.pdf(x,a,1); h=x*gx; dh=np.gradient(h,x)
    r={'A_closed':float(A),'A_quad':float(Aq),'B_closed':float(B),'B_quad':float(Bq),'int_hp2_grid':float(T(dh**2,x)),
       'int_abs_hp_grid':float(T(abs(dh),x)),'V_bound':float(2*a*kap),'g0':g0,'g0_scipy':float(levy_stable.pdf(0.0,a,1)),'rho':{}}
    for rho in [1.1,1.5,3,10]:
        c=rho**(-1/a); gc=levy_stable.pdf(x/c,a,1)/c; ne,fa=omega(str(a),str(rho))
        r['rho'][str(rho)]={'TV':float(0.5*T(abs(gx-gc),x)),'bound':kap*math.log(rho),'overlap':float(T(np.minimum(gx,gc),x)),
                            'omega':max(float(ne.mid()),float(fa.mid()))}
    out[str(a)]=r; print(a,json.dumps(r),flush=True)
json.dump(out,open('../results/num11.json','w'),indent=1)
