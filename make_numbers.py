"""Generate paper/numbers_generated.tex: every number macro used in paper/main.tex, from results/*.json,
results/a2_var_es.out and paper/numbers_v11.tex (written by code11/k11_bounds.py). Same formulas as the
original generators (code7/t17, code8/t18, code10/t20, code10/t21 of the working repository). No hand-typed numbers."""
import json, math, re
from scipy import special
L=lambda f: json.load(open('results/'+f))
e1=L('e1_alpha_amplio.json'); e2=L('e2_suaves.json'); e4=L('e4_regla_T.json'); e6=L('e6_v7.json'); e8=L('e8_v10.json'); e9=L('e9_v10f.json')
f2=lambda x:f'{x:.2f}'; f3=lambda x:f'{x:.3f}'; big=lambda m:f'{m:,}'.replace(',','{,}'); N={}
# VaR/ES ratios (independent audit, alpha=1.1, lambda=200)
m=re.search(r'alpha=1.1: .*VaR ratio=([\d.]+) ES ratio=(\d+)',open('results/a2_var_es.out').read())
N['RevVaRA']=str(round(float(m.group(1)))); N['RevESA']=m.group(2)
# numbers_v7 (subset)
ratios=[d['ratio_to_medianA'] for d in e6['inf'].values()]
N['VinfRatioMin']=f"{min(ratios):.0f}"; N['VinfRatioMax']=f"{max(ratios):.0f}"
N['VPairSMAa']=f2(e4['pairs']['1.1|200']['SMA (mean)']); N['VPairSMAc']=f2(e4['pairs']['1.5|200']['SMA (mean)'])
mx=max(v['mc'][r] for k,d in e1['A'].items() if k.startswith('median') for v in d.values() for r in v['mc'])
mx=max(mx,max(v['median of totals'] for v in e6['median_anchor'].values())); N['VmedianMax']=f2(mx)
bg=max([v['mc'][r] for k,d in e1['A'].items() if k.startswith('median') for lam,v in d.items() if lam!='20' for r in v['mc']]+[v['median of totals'] for k,v in e6['median_anchor'].items() if not k.endswith('|20')])
N['VmedianMaxBig']=f3(bg)
# numbers_v8 (subset)
inf=e6['inf']
N['WinfMeanLo']=f2(min(d['mean'] for d in inf.values())); N['WinfMeanHi']=f2(max(d['mean'] for d in inf.values()))
N['WinfOver']=f"{max(d['muB_stable']/d['muB_sim'] for d in inf.values()):.1f}"
# numbers_v10
phi=lambda n,s: special.betainc(n/2,n/2,1/(1+max(s,1/s)**2))
def nmin(s,eps=0.05):
    k=1
    while phi(k,s)>eps: k+=1
    return k
aA,aB=4.5,8.0; s=math.sqrt((((aA-1)/aA)**2*aA/(aA-2))/(((aB-1)/aB)**2*aB/(aB-2)))
N['YparS']=f3(s); N['YparPhi']=f3(phi(10,s)); N['YparSdLim']=f3(phi(9,s)); N['YparN']=big(nmin(s))
cols=['4.5|8.0|200','4.5|8.0|2000']; oth=['mean','quadratic mean','geometric mean','log-sum-exp','mean+1 sd','mean+2 sd']
N['YparSdLo']=f3(min(e2[c]['sd alone'] for c in cols)); N['YparSdHi']=f3(max(e2[c]['sd alone'] for c in cols))
N['YparOthLo']=f2(min(e2[c][k] for c in cols for k in oth)); N['YparOthHi']=f2(max(e2[c][k] for c in cols for k in oth))
rl=math.sqrt(1.1)
N['YlevyPhi']=f3(phi(10,rl)); N['YlevyN']=big(nmin(rl)); N['YlevyMeanLim']=f3(2/math.pi*math.atan(1/math.sqrt(1.1)))
N['YlevyHarmBig']=f3(e8['1000']['harmonic']); N['YlevyHarmTen']=f3(e8['10']['harmonic'])
N['YlevySimMin']=f3(min(v for lam,d in e8.items() for k,v in d.items() if k!='se'))
N['YsmaSdA']=f2(e2['1.1|3.0|200']['sd alone']); N['YsmaSdB']=f2(e2['1.1|3.0|2000']['sd alone'])
# numbers_v10f (event rule; delta rounded DOWN since it is a lower bound; n*lambda from the printed delta)
for key,nm in [('par','Par'),('levy','Levy')]:
    d=e9[key]['delta_lower']; k=3 if key=='par' else 4; dd=math.floor(d*10**k)/10**k
    N[f'Zev{nm}Delta']=f'{dd:.{k}f}'; N[f'Zev{nm}Nl']=big(math.ceil(math.log(80)/(1-math.exp(-dd*dd/2))))
N['ZevParOne']=f3(e9['par']['1']['event_rule']); N['ZevParFiveReps']=big(e9['par']['5']['reps'])
assert e9['par']['5']['event_rule']==0 and e9['par']['20']['event_rule']==0 and e9['levy']['1000']['event_rule']==0
N['ZevLevyHundred']=f3(e9['levy']['100']['event_rule']); N['ZevLevyThousandReps']=big(e9['levy']['1000']['reps'])
N['ZmaxOneOne']=f2(1.1**-10); N['ZmaxOneFive']=f'{1.5**-10:.3f}'
# numbers_v11 (ball arithmetic, code11/k11_bounds.py)
for k,v in re.findall(r'\\newcommand\{\\(\w+)\}\{(.*)\}',open('paper/numbers_v11.tex').read()): N[k]=v
open('paper/numbers_generated.tex','w').write('\n'.join(f'\\newcommand{{\\{k}}}{{{v}}}' for k,v in N.items())+'\n')
print(len(N),'macros written to paper/numbers_generated.tex')
