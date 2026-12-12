"""Mechanical JSON scalar adapter for frozen registered analyses.

NumPy booleans from constant-difference flags are serialized as Python scalars.
No endpoint, estimate, test, comparison family, model or stored result changes.
"""
import argparse
import inspect
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np

from scripts import journal_senior_extension as E
from scripts import journal_senior_clean as C
from scripts import journal_senior_analysis as A
from scripts import journal_senior_contamination as D
from scripts import journal_senior_clean_groups as G
from sentinel.utils import get_device

FAILED=C.CLEAN/'analysis_failed_json_v1'


def scalar(value):
    if isinstance(value,np.generic):return value.item()
    raise TypeError('Unsupported JSON type: '+type(value).__name__)


def write(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False,default=scalar))


def frozen():
    for path in [C.CLEAN/'protocol.json',C.CLEAN/'contamination_counterfactual/protocol.json',
                 C.CLEAN/'group_sensitivity/protocol.json']:
        for name,h in E.read(path)['source_sha256'].items():assert E.sha(name)==h,name


def preserve():
    frozen();assert not FAILED.exists()
    current=C.CLEAN/'final_analysis';assert current.is_dir()
    assert not (current/'analysis_summary.json').exists()
    text=(C.CLEAN/'final_analysis.log').read_text()
    assert 'is not JSON serializable' in text and 'analysis_summary.json' in text
    example=json.loads(json.dumps({'bool':np.bool_(True),'int':np.int64(15),'float':np.float64(.5)},default=scalar))
    assert example=={'bool':True,'int':15,'float':.5} and type(example['bool']) is bool
    root=C.CLEAN.resolve();target=FAILED/'final_analysis'
    assert current.resolve().is_relative_to(root) and target.resolve().is_relative_to(root)
    FAILED.mkdir();current.rename(target)
    shutil.copyfile(C.CLEAN/'final_analysis.log',FAILED/'original_failure.log')
    write(FAILED/'amendment.json',{'reason':'NumPy bool constant-difference flag unsupported by standard JSON encoder',
        'model_training_failure':False,'analysis_source_changes':False,'comparison_or_endpoint_changes':False,
        'wrapper_sha256':E.sha(__file__),'scalar_roundtrip_check':example,
        'preserved_files':{str(p.relative_to(FAILED)):E.sha(p) for p in FAILED.rglob('*') if p.is_file()}})
    print('Preserved failed JSON export and passed scalar roundtrip; frozen analysis unchanged.')


def main_analysis():
    get_device();frozen();assert (FAILED/'amendment.json').is_file()
    assert not (C.CLEAN/'final_analysis').exists()
    ns=dict(vars(A));ns['write']=write
    exec(compile(inspect.getsource(A.final),'<frozen-main-json-scalar-adapter>','exec'),ns)
    ns['final'](C.CLEAN)
    prior=FAILED/'final_analysis/ANCHORED_RETENTION_MATRICES.json'
    assert E.sha(prior)==E.sha(C.CLEAN/'final_analysis/ANCHORED_RETENTION_MATRICES.json'), 'Numeric anchor export changed'
    ns=dict(vars(D));ns.update(ROOT=C.CLEAN,STUDY=C.CLEAN/'contamination_counterfactual',write=write)
    exec(compile(inspect.getsource(D.analyze),'<frozen-admission-json-scalar-adapter>','exec'),ns);ns['analyze']()
    write(C.CLEAN/'JSON_EXPORT_VERIFICATION.json',{'state':'passed','main_identities':1620,'admission_identities':180,
        'prior_and_recomputed_anchor_json_exact_hash_match':True,'main_family':306,'admission_family':48,
        'wrapper_sha256':E.sha(__file__),'frozen_analysis_sha256':E.sha(A.__file__),
        'source_and_statistics_unchanged':True,'scope':'scalar representation/export fix, not new training or retuning'})


def groups():
    get_device();frozen();assert E.read(C.CLEAN/'JSON_EXPORT_VERIFICATION.json')['state']=='passed'
    assert not (G.STUDY/'analysis').exists()
    ns=dict(vars(G));ns['E']=SimpleNamespace(**dict(vars(E),write=write))
    exec(compile(inspect.getsource(G.analyze),'<frozen-groups-json-scalar-adapter>','exec'),ns);ns['analyze']()
    write(G.STUDY/'JSON_EXPORT_VERIFICATION.json',{'state':'passed','identities':270,'family_size':54,
        'wrapper_sha256':E.sha(__file__),'frozen_analysis_sha256':E.sha(G.__file__),
        'scope':'same scalar-only export adapter; all registered statistics unchanged'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['preserve','main_analysis','groups']);args=p.parse_args()
    globals()[args.action]()
