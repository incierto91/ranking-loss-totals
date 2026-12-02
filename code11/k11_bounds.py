"""v11: constantes CERTIFICADAS (aritmetica de bolas, python-flint/arb, 200 bits) de la Proposicion explicita para alpha in (1,2):
  kappa_a = sqrt(2 pi)(A B)^{1/4}/(2 alpha),  A = a^2 s I(2a)/pi,  B = a^4 s [s I(4a-2) - 2 I(3a-2) + I(2a-2)]/pi,
  s = 1+t^2, t = tan(pi a/2), I(k) = Gamma((k+1)/a)/(a 2^{(k+1)/a}) = int_0^inf u^k e^{-2u^a} du;
  g0 = Gamma(1+1/a)|cos(pi a/2)|^{1/a} sin(pi/a)/pi,  L = Gamma(2/a)/(pi a);
  omega(a,rho) = max(1 - kappa log rho, 2 g0^2/(L(1+rho^{1/a})));  phi_{n,a}(rho) >= omega^{2n}/2.
Certifica: (i) no monotonia a traves de alpha=1: 1/2 - kappa_{1.9} log rho* > 1-(2/pi)atan rho* = phi_1(rho*);
(ii) periodos necesarios N (phi<=eps exige n>=N) en una malla (alpha, rho), eps=0.05.
Escribe ../results/k11.json y ../paper/numbers_v11.tex (macros K*). Cada cifra impresa se compara con la bola (redondeo seguro)."""
from flint import arb, ctx
import json, math
ctx.prec=200
pi=arb.pi()
def C(a):
    a=arb(a); t=(pi*a/2).tan(); s=1+t*t
    I=lambda k: ((k+1)/a).gamma()/(a*arb(2)**((k+1)/a))
    A=a**2*s*I(2*a)/pi; B=a**4*s*(s*I(4*a-2)-2*I(3*a-2)+I(2*a-2))/pi
    assert A>0 and B>0
    kap=(2*pi).sqrt()*(A*B)**(arb(1)/4)/(2*a)
    g0=(1+1/a).gamma()*abs((pi*a/2).cos())**(1/a)*(pi/a).sin()/pi; L=(2/a).gamma()/(pi*a)
    return kap,g0,L,a
def omega(a,rho):
    kap,g0,L,a=C(a); rho=arb(rho); near=1-kap*rho.log(); far=2*g0**2/(L*(1+rho**(1/a)))
    return near,far
def up(x,d):   # cadena decimal >= x con d decimales, certificada
    v=math.ceil(float(x.mid())*10**d)/10**d
    while not arb(repr(v))>x: v+=10**-d
    return f'{v:.{d}f}'
def down(x,d):
    v=math.floor(float(x.mid())*10**d)/10**d
    while not arb(repr(v))<x: v-=10**-d
    return f'{v:.{d}f}'
def main():
    out={'kappa':{},'g0':{},'L':{}}; N={}
    for a in ['1.1','1.3','1.5','1.7','1.9']:
        kap,g0,L,_=C(a); out['kappa'][a]=str(kap); out['g0'][a]=str(g0); out['L'][a]=str(L)
    N['KkapOneFive']=up(C('1.5')[0],3); N['KkapOneNine']=up(C('1.9')[0],3)
    assert arb(N['KkapOneNine'])<1/pi            # kappa_{1.9} < 1/pi
    # (i) no monotonia: rho* = 1.25, alpha = 1.9, n = 1
    rs='1.25'; kap=C('1.9')[0]; lhs=arb('0.5')-kap*arb(rs).log(); rhs=1-2/pi*arb(rs).atan()
    assert lhs>rhs, (lhs,rhs)
    out['nonmono']={'alpha':'1.9','rho':rs,'lower_phi_1_19':str(lhs),'phi_1':str(rhs),'margin':str(lhs-rhs)}
    N['KnmRho']=rs; N['KnmLow']=down(lhs,4); N['KnmPhi']=up(rhs,4)
    assert arb(N['KnmLow'])>arb(N['KnmPhi'])
    # (ii) periodos necesarios: N = 1 + max{n : omega^{2n}/2 > eps certificado}; eps = 0.05
    eps=arb('0.05'); out['years']={}
    for a in ['1.5','1.9']:
        for rho in ['1.1','1.25','1.5','2']:
            near,far=omega(a,rho); w=near if near>far else far
            assert (near>far) or (far>near)
            n=0
            while (w**(2*(n+1)))/2>eps: n+=1
            assert not ((w**(2*(n+1)))/2>eps) and (n==0 or (w**(2*n))/2>eps)
            # certificado: para todo m<=n, omega^{2m}/2 > eps  (omega<1 => monotono); N=n+1 es necesario
            out['years'][f'{a}|{rho}']={'omega_lower':str(w),'N':n+1,'which':'near' if near>far else 'far'}
    for a,nm in [('1.5','OneFive'),('1.9','OneNine')]:
        N[f'Kyr{nm}']=str(out['years'][f'{a}|1.1']['N'])
    json.dump(out,open('../results/k11.json','w'),indent=1)
    open('../paper/numbers_v11.tex','w').write('\n'.join(f'\\newcommand{{\\{k}}}{{{v}}}' for k,v in N.items())+'\n')
    print(N); print(json.dumps(out['years'],indent=0)); print(out['nonmono'])
if __name__=='__main__': main()
