"""Fixed-family final analysis; refuses incomplete/failed registered cohorts.

Run in the college GPU workspace only after all165 final identities pass.
No tuning, fitting, alternate endpoints or partial-seed inference.
"""
from pathlib import Path
import itertools
import json
import math

import torch

from scripts import journal_author_matched_features_20261022 as C
from scripts import journal_author_matched_primary_20261022 as P

ENDPOINTS = ['final_all_frame_accuracy', 'final_macro_category_accuracy',
             'mean_stage_seen_accuracy', 'mean_historical_forgetting']
PAIRS = [(1,0),(2,1),(3,2),(5,4),(5,1),(5,3)]
T_975_DF14 = 2.1447866879169273


def summary(values):
    x=torch.tensor(values,dtype=torch.float64,device='cuda')
    assert len(x)==15 and torch.isfinite(x).all()
    mean=x.mean().item(); sd=x.std(unbiased=True).item(); width=T_975_DF14*sd/math.sqrt(15)
    return {'n':15,'mean':mean,'sd':sd,'ci95_t_seed_variation':[mean-width,mean+width],
            'range':[x.min().item(),x.max().item()], 'constant_seed_values': bool(x.max()==x.min()),
            'seed_values':values}


def holm(rows):
    order=sorted(range(len(rows)),key=lambda k: rows[k]['exact_signflip_p_two_sided'])
    running=0.
    for position,index in enumerate(order):
        adjusted=min(1.,rows[index]['exact_signflip_p_two_sided']*(len(rows)-position))
        running=max(running,adjusted)
        rows[index]['holm_p_two_sided']=running
        rows[index]['supported_after_holm']=running<.05


def exact_p(signs, delta):
    target=delta.sum().abs()
    tolerance=32*torch.finfo(torch.float64).eps*max(1.,target.item())
    p=((signs@delta).abs()>=target-tolerance).double().mean().item()
    return p,tolerance


def software_check():
    assert torch.cuda.is_available()
    signs=torch.tensor(list(itertools.product([-1.,1.],repeat=15)),dtype=torch.float64,device='cuda')
    assert exact_p(signs,torch.zeros(15,dtype=torch.float64,device='cuda'))[0]==1.
    assert exact_p(signs,torch.ones(15,dtype=torch.float64,device='cuda'))[0]==2/32768
    assert exact_p(signs,torch.tensor([1.]*7+[-1.]*7+[0.],dtype=torch.float64,device='cuda'))[0]==1.
    cases=[{'exact_signflip_p_two_sided':p} for p in [.01,.02,.5]];holm(cases)
    assert [x['holm_p_two_sided'] for x in cases]==[.03,.04,.5]
    assert summary([0.]*15)['ci95_t_seed_variation']==[0.,0.]
    out=P.ROOT/'analysis_software_v1';out.mkdir(parents=True,exist_ok=False)
    C.atomic_json(out/'VERIFICATION.json',{'state':'PASSED','analysis_source_sha256':C.sha(__file__),
                  'checks':['all-zero p1','all-one exact2/32768','zero-sum p1','Holm known three-test values','constant zero seed interval'],
                  'actual_final_data_read':False})
    print(json.dumps({'state':'PASSED','scope':'synthetic statistical software checks only'}))


def main():
    assert torch.cuda.is_available()
    check=json.loads((P.ROOT/'analysis_software_v1/VERIFICATION.json').read_text())
    assert check['state']=='PASSED' and check['analysis_source_sha256']==C.sha(__file__)
    status=json.loads((P.ROOT/'final/status.json').read_text())
    assert status['state']=='COMPLETE' and status['completed']==status['expected']==165
    assert status['failures']==0 and status['final_inference_permitted'] is True
    registration=json.loads((P.ROOT/'final/REGISTRATION.json').read_text())
    assert registration['source_sha256']==P.source_gate()
    selection=json.loads((P.ROOT/'development/SELECTED_RATES.json').read_text())
    assert C.sha(P.ROOT/'development/SELECTED_RATES.json')==registration['selection_sha256']
    cohorts={}; receipt={}
    for arm,budget in P.CONFIGS:
        rate=selection['rates'][f'A{arm}_B{budget}']; cases=[]
        for seed in range(15):
            identity=f'A{arm}_B{budget}_lr{rate:g}_s{seed}'
            path=P.ROOT/'final'/(identity+'.json'); case=json.loads(path.read_text())
            assert all(case[k]==v for k,v in [('state','PASSED'),('arm',arm),('budget',budget),('seed',seed),('lr',rate)])
            assert case['metrics']['split']=='test'
            checkpoint=P.ROOT/'final'/(identity+'.pt')
            assert C.sha(checkpoint)==case['checkpoint_sha256']
            receipt[str(path)]=C.sha(path); receipt[str(checkpoint)]=case['checkpoint_sha256']
            cases.append(case)
        cohorts[(arm,budget)]=cases
    assert sum(len(x) for x in cohorts.values())==165
    for seed in range(15):
        assert len({cases[seed]['initial_model_sha256'] for cases in cohorts.values()})==1
        assert len({json.dumps(cases[seed]['metrics']['task_categories']) for cases in cohorts.values()})==1
    output=P.ROOT/'analysis_v1'; output.mkdir(parents=True,exist_ok=False)
    C.atomic_json(output/'REGISTRATION.json',{'analysis_source_sha256':C.sha(__file__),
                  'fixed_endpoints':ENDPOINTS,'contrasts':PAIRS,'budgets':[20,200],
                  'primary_family':12,'secondary_family':36,'sources':registration,
                  'case_and_checkpoint_sha256':receipt})
    signs=torch.tensor(list(itertools.product([-1.,1.],repeat=15)),dtype=torch.float64,device='cuda')
    families={'primary':[],'secondary':[]}; tables={}
    for (arm,budget),cases in cohorts.items():
        tables[f'A{arm}_B{budget}']={ep:summary([c['metrics'][ep] for c in cases]) for ep in ENDPOINTS}
    for budget in [20,200]:
        for arm,ref in PAIRS:
            left=cohorts[(arm,budget)]; right=cohorts[(ref,0 if ref==0 else budget)]
            for endpoint in ENDPOINTS:
                diffs=[a['metrics'][endpoint]-b['metrics'][endpoint] for a,b in zip(left,right)]
                delta=torch.tensor(diffs,dtype=torch.float64,device='cuda')
                p,tolerance=exact_p(signs,delta)
                row={'budget':budget,'contrast':f'A{arm}_minus_A{ref}','endpoint':endpoint,
                     'paired_difference':summary(diffs),'exact_signflip_p_two_sided':p,
                     'favorable_difference_direction':'negative' if endpoint=='mean_historical_forgetting' else 'positive',
                     'enumerated_sign_patterns':32768,'floating_comparison_tolerance':tolerance}
                families['primary' if endpoint==ENDPOINTS[0] else 'secondary'].append(row)
    assert len(families['primary'])==12 and len(families['secondary'])==36
    for rows in families.values(): holm(rows)
    C.atomic_json(output/'FINAL_ANALYSIS.json',{'state':'PASSED','identities':165,'tables':tables,'families':families,
                  'source_sha256':registration['source_sha256'],'analysis_source_sha256':C.sha(__file__),
                  'limits':['fixed-data supervised cached-feature adapters, not native image reproduction',
                            'sign-flip inference assumes exchangeability/symmetry of paired seed differences under null',
                            'paired t intervals are descriptive seed uncertainty, not simultaneous/population coverage',
                            'A0 same15 fits referenced at both capacities, not independent repeats',
                            'constant differences are retained; zero difference gives sign-flip p=1',
                            'no anomaly AUC, person/video privacy, physical deployment or universal SOTA inference']})
    print(json.dumps({'state':'PASSED','identities':165,'primary_family':12,'secondary_family':36}))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--software-check',action='store_true');args=parser.parse_args()
    if args.software_check:software_check()
    else:main()
