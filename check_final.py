"""Final check for "Ranking risks from loss totals: the optimal error under heavy tails".
Run after run_all.sh (or alone, on the shipped results). Prints TODO OK ("all OK") if every check passes.
(1) every result file is byte-identical to the reference output (SHA-256 below), i.e. the simulations reproduce exactly;
(2) make_numbers.py regenerates all 44 number macros and each equals the value typed in paper/main.tex;
(3) independent recomputations: Table 1 (scipy.stats.f), event-rule bounds and deltas, constants of Proposition 3 by mpmath
    quadrature (vs ball arithmetic), non-monotonicity chain, periods needed, numerical TV/overlap vs the bounds;
(4) Theorem 1(a) (exact infimum with atoms) by brute force over all rules on discrete examples."""
import re, sys, json, math, hashlib, itertools, subprocess
import numpy as np, mpmath as mp
from scipy import stats
REF={'a2_var_es.out':'bcb9a47d685ae189c79bcc2af98a799bbce39f87412f78ccf69c893e8efd24b6',
 'e1_alpha_amplio.json':'0c8c16cf2c3f24022bf645cc07d2f6ed4eaae0be64bc01f3e7b94a48c7a39a22',
 'e2_suaves.json':'c30607fe5a2d347a2522d2b35594320b5909d560479fe750798148509acd265d',
 'e4_regla_T.json':'53c4ac3a30987ace33046ab61e77ab93d9e11d4e8a901943bbd571d0bb9450d4',
 'e6_v7.json':'813cf89cbad28abf6a3d4c2ebd25e65ffa3038e6107a34beefaaf5ad5daf1ff1',
 'e8_v10.json':'8333e90bad483763460339a3916972daffb827275c188901f054258a7320ce84',
 'e9_v10f.json':'8d672a0f043dd865ae932a049487792952bd1f21c039fd2c7a236475e1b96a36',
 'k11.json':'ed10455ab04295f82d381c4c9d6d1b77631cdc16b3fd23b0d7c80657f4bdb2dd',
 'num11.json':'54bc30d295fde421770214991e64a409aa8b70e19ab05fb301c99009fed450ff'}
ok=True
def rep(name,cond,msg=''):
    global ok; ok&=bool(cond); print(('ok    ' if cond else 'FAIL  ')+name+(': '+msg if msg else ''),flush=True)
h=lambda f: hashlib.sha256(open(f,'rb').read()).hexdigest()
# (1)
for f,v in REF.items(): rep('reference output '+f, h('results/'+f)==v)
# (2)
subprocess.run([sys.executable,'make_numbers.py'],check=True,capture_output=True)
gen=dict(re.findall(r'\\newcommand\{\\(\w+)\}\{(.*)\}',open('paper/numbers_generated.tex').read()))
tex=open('paper/main.tex').read(); typed=dict(re.findall(r'\\newcommand\{\\(\w+)\}\{(.*)\}',tex))
num=[k for k in typed if re.match(r'(Rev|V|W|Y|Z|K)[A-Za-z]+$',k) and not k.startswith('VaR')]
bad=[k for k in num if gen.get(k)!=typed[k]]
rep(f'{len(num)} number macros in paper/main.tex equal regenerated values',len(num)==44 and not bad,str(bad))
undefined=[k for k in set(re.findall(r'\\((?:Rev|V|W|Y|Z|K)[A-Za-z]+)',tex)) if k not in typed and not k.startswith('VaR')]
rep('no undefined number macro in the text',not undefined,str(undefined))
# (3a) Table 1
phi=lambda n,s: stats.f.sf(max(s,1/s)**2,n,n)
rows=[]
for s in [1.05,1.1,1.25,1.5,2,3]:
    r=[]
    for e in [0.25,0.10,0.05]:
        n=1
        while phi(n,s)>e: n+=1
        r.append(f'{n:,}'.replace(',','{,}'))
    rows.append(f'{s:g} & '+' & '.join(r)+r'\\')
rep('Table 1 recomputed with scipy.stats.f matches the text',all(row in tex for row in rows))
# (3b) event rule
e9=json.load(open('results/e9_v10f.json')); dpar=1-(8/9)**4.5
rep('Pareto delta: exact 1-(8/9)^4.5 >= grid value >= printed value',0<=dpar-e9['par']['delta_lower']<1e-5 and float(typed['ZevParDelta'])<=e9['par']['delta_lower'])
from scipy.optimize import minimize_scalar
FB=lambda x:2*stats.norm.sf(1/np.sqrt(x)); FA=lambda x:FB(x/1.1)
dl=-minimize_scalar(lambda l:-(FB(np.exp(l))-FA(np.exp(l))),bounds=(-5,5),method='bounded').fun
rep('Levy delta: optimisation = grid, printed value is a lower bound',abs(dl-e9['levy']['delta_lower'])<1e-8 and float(typed['ZevLevyDelta'])<=dl)
for key,nm in [('par','Par'),('levy','Levy')]:
    d=float(typed[f'Zev{nm}Delta']); nl=int(typed[f'Zev{nm}Nl'].replace('{,}','')); b=lambda x:4*math.exp(-x*(1-math.exp(-d*d/2)))
    rep(f'event rule {nm}: n*lambda={nl} is the least integer with bound <= 5%',b(nl)<=0.05<b(nl-1))
    for lam,v in e9[key].items():
        if lam=='delta_lower': continue
        bb=min(1,4*math.exp(-10*float(lam)*(1-math.exp(-e9[key]['delta_lower']**2/2))))
        rep(f'event rule {nm}, lambda={lam}: simulated error <= proven bound',v['event_rule']<=bb,f'{v["event_rule"]:.5f} <= {bb:.3g}')
# (3c) Proposition 3: independent mpmath quadrature vs ball arithmetic
mp.mp.dps=50
def K(a):
    a=mp.mpf(a); t=mp.tan(mp.pi*a/2); s=1+t*t
    A=mp.quad(lambda u: a**2*s*u**(2*a)*mp.e**(-2*u**a),[0,1,mp.inf])/mp.pi
    B=mp.quad(lambda u: a**4*s*u**(2*a-2)*mp.e**(-2*u**a)*((1-u**a)**2+t*t*u**(2*a)),[0,1,mp.inf])/mp.pi
    return (mp.sqrt(2*mp.pi)*(A*B)**0.25/(2*a), mp.quad(lambda u: mp.e**(-u**a)*mp.cos(t*u**a),[0,1,mp.inf])/mp.pi,
            mp.quad(lambda u: u*mp.e**(-u**a),[0,mp.inf])/mp.pi)
k11=json.load(open('results/k11.json')); mid=lambda x: mp.mpf(x.split('+/-')[0].strip('[ '))
for a in ['1.1','1.3','1.5','1.7','1.9']:
    kap,g0,L=K(a)
    rep(f'alpha={a}: kappa, g0, L (ball arithmetic) = mpmath quadrature',abs(kap-mid(k11['kappa'][a]))<1e-12 and abs(g0-mid(k11['g0'][a]))<1e-12 and abs(L-mid(k11['L'][a]))<1e-12)
k15=K('1.5')[0]; k19=K('1.9')[0]
rep('kappa_1.5 < printed, kappa_1.9 < printed < 1/pi',k15<mp.mpf(typed['KkapOneFive']) and k19<mp.mpf(typed['KkapOneNine'])<1/mp.pi)
rho=mp.mpf(typed['KnmRho']); low=0.5-k19*mp.log(rho); ph=1-2/mp.pi*mp.atan(rho)
rep('non-monotonicity: 1/2 - kappa ln rho > KnmLow > KnmPhi > phi_1(rho)',low>mp.mpf(typed['KnmLow'])>mp.mpf(typed['KnmPhi'])>ph and abs(ph-phi(1,float(rho)))<1e-12)
for a,kk,nm in [('1.5',k15,'OneFive'),('1.9',k19,'OneNine')]:
    w=1-kk*mp.log(mp.mpf('1.1')); N=int(typed['Kyr'+nm])
    rep(f'periods needed, alpha={a}, rho=1.1: n >= {N}',w**(2*(N-1))/2>0.05>=w**(2*N)/2)
nu=json.load(open('results/num11.json'))
for a,r in nu.items():
    rep(f'alpha={a}: closed forms = quadrature; Plancherel; g0 = scipy',abs(r['A_closed']-r['A_quad'])<1e-12 and abs(r['B_closed']-r['B_quad'])<1e-12 and abs(r['int_hp2_grid']/r['A_closed']-1)<1e-4 and abs(r['g0']-r['g0_scipy'])<1e-9)
    for rr,v in r['rho'].items():
        rep(f'alpha={a}, rho={rr}: numerical TV <= kappa ln rho, overlap >= omega',v['TV']<=v['bound'] and v['overlap']>=v['omega'])
# (4) Theorem 1(a)
def thm1(p,q):
    k=len(p); rs=0.5*(1-0.5*np.abs(np.outer(p,q)-np.outer(q,p)).sum())
    r=lambda C: sum(p[i]*q[j] for i in range(k) for j in range(k) if C[i]<=C[j])
    best=min(r(C) for C in itertools.product(range(k),repeat=k)); tv=0.5*np.abs(p-q).sum()
    return abs(best-(rs+0.5*float(p@q)))<1e-12 and rs>=0.5*(1-tv)**2-1e-12
rng=np.random.default_rng(1)
ex=[(np.array([.1,.2,.3,.4]),np.array([.4,.3,.2,.1])),(np.array([.5,.5,0,0,0]),np.array([0,.2,.3,.5,0])),(np.array([.2]*5),np.array([.2]*5))]
ex+=[(lambda a,b:(a/a.sum(),b/b.sum()))(rng.random(5)*(rng.random(5)<.8),rng.random(5)) for _ in range(20)]
rep(f'Theorem 1(a): inf_C r = r* + (1/2) sum P(x)Q(x), brute force on {len(ex)} examples',all(thm1(p,q) for p,q in ex))
print('TODO OK (all checks passed)' if ok else 'THERE ARE DIFFERENCES'); sys.exit(0 if ok else 1)
