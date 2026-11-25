"""Balanced multi-object queries; never split one subject into diversity variants."""
import itertools
import numpy as np
from .query_variants import subject_pools, separation_metrics

CONTRACT = {
    'version': 'multi-object-query-diversity-v1',
    'query_count': 16, 'points_per_object': '3 to 8 points per object; no object exceeds half of the 16 queries', 'minimum_objects_per_set': 2,
    'maximum_sets': 2, 'minimum_visible_fraction_per_point': .70,
    'within_set_point_distance_analysis_pixels': 8,
    'minimum_occupied_4x3_cells': 3,
    'minimum_bbox_diagonal_analysis_pixels': 160,
    'maximum_shared_objects_between_sets': 0,
    'single_object_policy': 'exclude from this multi-object population; never split body parts to create diversity',
    'visibility_policy': 'publisher labels; temporary occlusion allowed; no interpolation',
}

def spread_subject(xy, mask, pool, count=8):
    pool=np.asarray(sorted(set(map(int,pool))),int)
    if len(pool)<count:return []
    p=xy[0,pool];center=np.median(p,axis=0)
    seeds=np.argsort(-np.linalg.norm(p-center,axis=1),kind='stable')[:min(12,len(pool))]
    best=None
    for seed in seeds:
        picked=[int(seed)];nearest=np.linalg.norm(p-p[seed],axis=1)
        for step in range(1,count):
            choices=np.flatnonzero(nearest>=8)
            if not len(choices):break
            coverage=mask[:,pool[picked]].sum(1)
            gain=(mask[:,pool[choices]]/(1+coverage[:,None])**2).mean(0)
            gain/=max(float(gain.max()),1e-9)
            spread=np.minimum(nearest[choices]/80,1)
            j=int(choices[np.argmax(.8*spread+.2*gain)])
            picked.append(j);nearest=np.minimum(nearest,np.linalg.norm(p-p[j],axis=1))
        if len(picked)!=count:continue
        ids=pool[picked].tolist();distance=np.linalg.norm(p[picked,None]-p[None,picked],axis=-1);np.fill_diagonal(distance,np.inf)
        score=(int(mask[:,ids].sum(1).min()),float(np.linalg.norm(np.ptp(p[picked],axis=0))),float(distance.min()),float(mask[:,ids].mean()))
        if best is None or score>best[0]:best=(score,ids)
    return [] if best is None else best[1]

def layout_metrics(xy,mask,ids):
    p=xy[0,ids];span=np.ptp(p,axis=0);cells=set(zip(np.clip((p[:,0]/160).astype(int),0,3),np.clip((p[:,1]/120).astype(int),0,2)))
    distance=np.linalg.norm(p[:,None]-p[None,:],axis=-1);np.fill_diagonal(distance,np.inf)
    return {'occupied_4x3_cells':len(cells),'bbox_diagonal_pixels':float(np.linalg.norm(span)),
        'bbox_width_pixels':float(span[0]),'bbox_height_pixels':float(span[1]),
        'minimum_point_distance_pixels':float(distance.min()),'minimum_visible_queries':int(mask[:,ids].sum(1).min())}

def choose_from_pools(xy,mask,pools):
    choices=[]
    cached={(name,q):spread_subject(xy,mask,pool,count=q) for name,pool in pools for q in range(3,9)}
    for n in range(2,min(4,len(pools))+1):
      quotas_all=sorted([q for q in itertools.product(range(3,9),repeat=n) if sum(q)==16],key=lambda q:(max(q)-min(q),q))
      for selected in itertools.combinations(pools,n):
       for quotas in quotas_all:
        groups=[cached[(name,q)] for (name,_),q in zip(selected,quotas)]
        if any(len(g)!=q for g,q in zip(groups,quotas)):continue
        ids=[i for g in groups for i in g];m=layout_metrics(xy,mask,ids)
        if len(set(ids))!=16 or m['minimum_point_distance_pixels']<8 or m['minimum_visible_queries']<8 or m['occupied_4x3_cells']<3 or m['bbox_diagonal_pixels']<160:continue
        choices.append({'object_names':[name for name,_ in selected],'object_counts':{name:q for (name,_),q in zip(selected,quotas)},'selected_publisher_ids':ids,'layout':m})
        break
    if not choices:return {'accepted':False,'variants':[],'reason':'no_complete_spread_multi_object_set','subject_pool_counts':{n:len(p) for n,p in pools}}
    pairs=[]
    for a,b in itertools.combinations(choices,2):
        if set(a['object_names'])&set(b['object_names']):continue
        check=separation_metrics(xy,mask,a['selected_publisher_ids'],b['selected_publisher_ids'])
        if check['passed']:
            score=min(a['layout']['bbox_diagonal_pixels'],b['layout']['bbox_diagonal_pixels'])
            pairs.append((score,a,b,check))
    if pairs:
        _,a,b,check=max(pairs,key=lambda x:x[0]);chosen=[a,b];checks=[check]
    else:chosen=[max(choices,key=lambda x:(len(x['object_names']),x['layout']['occupied_4x3_cells'],x['layout']['bbox_diagonal_pixels']))];checks=[]
    for i,v in enumerate(chosen,1):
        ids=v['selected_publisher_ids'];v.update(variant_index=i,selection_focus=' + '.join(v['object_names']),minimum_visible_queries=int(mask[:,ids].sum(1).min()),selected_visible_fraction=float(mask[:,ids].mean()),per_point_visible_frames=mask[:,ids].sum(0).tolist())
    return {'accepted':True,'variants':chosen,'variant_count':len(chosen),'reason':'different_object_compositions' if len(chosen)>1 else 'one_balanced_multi_object_set','pair_checks':checks,'subject_pool_counts':{n:len(p) for n,p in pools}}

def curate(native_xy,mask,size,*,candidate,world_xyz,first_intrinsics,first_extrinsics):
    xy=np.asarray(native_xy,float)*[640/size[0],360/size[1]]
    pools=subject_pools(xy,mask,size,candidate,world_xyz,first_intrinsics,first_extrinsics)
    d=choose_from_pools(xy,mask,pools)
    for v in d['variants']:
        assert min(v['per_point_visible_frames'])>=57
    return d
