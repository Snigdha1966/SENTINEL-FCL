"""Exact clean retained-ID/client/probe registry, from complete saved evidence."""
from dataclasses import asdict
from pathlib import Path

import torch

from scripts import journal_senior_clean as C
from scripts import journal_senior_extension as E
from scripts.journal_senior_relocated import equal
from sentinel.utils import get_device


def main():
    get_device();root=C.CLEAN;out=root/'SETTING_REGISTRY.json';assert not out.exists()
    assert E.read(root/'primary/status.json')['state']=='complete'
    assert E.read(root/'final_analysis/analysis_summary.json')['verified_identities']==1620
    protocol=E.read(root/'protocol.json')
    mapping=E.read(root/'clean_data_units/DATA_UNIT_MAPPING.json');assert mapping['test']['verified']
    result={'source_sha256':E.sha(__file__),'protocol_sha256':E.sha(root/'protocol.json'),
        'input_correction':protocol['input_correction'],'seeds':protocol['seeds'],
        'privacy_settings':{'2':'protected deployment epsilon2','8':'protected deployment epsilon8',
                            '0':'explicitly nonprivate comparator, not zero-DP'},
        'public_block_size':128,'delta':1e-6,'virtual_clients':4,'periodic_control_period':protocol['period'],
        'method_configs':{m:asdict(E.S.config_for(m,protocol['period'])[0]) for m in protocol['methods']},
        'datasets':{},'limits':['retained custom cache, not a claim to use the complete official dataset',
                              'four simulated clients are not four independent physical cameras',
                              'known benchmark material; no new population-generalization evidence']}
    for dataset in protocol['datasets']:
        cache=Path('data/cache')/dataset/'resnet18'
        meta={s:torch.load(cache/(s+'_meta.pt'),map_location='cpu',weights_only=False) for s in ['train','test']}
        key='video' if 'video' in meta['test'] else 'clip'
        video={s:meta[s][key] for s in meta}
        ids={s:sorted(v.unique().tolist()) for s,v in video.items()}
        counts={s:{str(v):int((video[s]==v).sum()) for v in ids[s]} for s in video}
        partition=E.read(root/'primary'/(dataset+'_partition.json'))
        selected=partition['selected_test_video_ids']
        first=root/'primary'/f'{dataset}_s0_eps8/probe_partition.pt'
        audit=torch.load(first,map_location='cpu',weights_only=False)
        hashes={}
        for seed in protocol['seeds']:
            for eps in protocol['epsilons']:
                path=root/'primary'/f'{dataset}_s{seed}_eps{eps:g}'/'probe_partition.pt'
                equal(torch.load(path,map_location='cpu',weights_only=False),audit)
                hashes[str(path.relative_to(root))]=E.sha(path)
        adapt=set(audit['adapt_test_ids']);probe=set(audit['mixed_probe_test_ids'])
        assert not adapt.intersection(probe)
        actual=set(video['test'][torch.tensor(sorted(adapt|probe),dtype=torch.long)].tolist())
        assert actual==set(selected)
        assert len(adapt|probe)==sum(counts['test'][str(v)] for v in selected)
        if dataset=='shanghaitech':assert 122 not in actual and 141 in ids['train']
        original=E.read(E.PRIMARY/(dataset+'_partition.json'))
        shape={s:list(torch.load(cache/(s+'_emb.pt'),map_location='cpu',weights_only=False,mmap=True).shape) for s in video}
        phase={str(cid):{str(v):phase for v,phase in values.items()} for cid,values in audit['phase_by_client_video'].items()}
        client_scenes={}
        if dataset=='shanghaitech':
            for cid,values in phase.items():
                client_scenes[cid]=sorted({mapping['test']['mapping'][v]['scene_prefix'] for v in values})
        result['datasets'][dataset]={
            'cached_unique_train_videos':len(ids['train']),'cached_unique_test_videos':len(ids['test']),
            'cached_train_frames':len(video['train']),'cached_test_frames':len(video['test']),
            'cached_embedding_shapes':shape,'projected_dimension':16,
            'cached_video_ids':ids,'cached_frame_counts_by_video':counts,
            'clean_selected_evaluation_video_ids':selected,
            'original_selected_evaluation_video_ids':original['selected_test_video_ids'],
            'development_video_ids':ids['test'][::5],
            'clean_selected_video_count':len(selected),'adaptation_frames':len(adapt),
            'mixed_evaluation_only_frames':len(probe),'historical_normal_probe_frames':len(audit['normal_probe_train_ids']),
            'per_client_video_phase':phase,'actual_scene_prefixes_per_virtual_client':client_scenes,
            'normal_probe_vs_fit_overlap':audit['train_probe_fit_overlap'],
            'mixed_probe_vs_adaptation_overlap':audit['test_probe_adaptation_overlap'],
            'all45_noise_seed_probe_partitions_exactly_equal':True,'probe_partition_hashes':hashes,
            'raw_input_sha256':original['input_sha256'],'projection_sha256':original['projection_sha256']}
    E.write(out,result)
    print('Verified clean setting registry,45 equal probe partitions per dataset, exact coverage and IDs.')


if __name__=='__main__':main()
