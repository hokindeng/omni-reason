"""Boundary windows plus one documented-layout manifest edge case."""
from .config import FRAME_COUNT, SUBSETS, TASK_ID, TASK_NAME
from .identity import canonical_digest
from .geometry import native_size
def build_selection(census):
    if census["status"] != "PASS" or census["episode_count"] != 4000:
        raise ValueError("full frozen census must pass")
    by_key = {r["episode_key"]:r for r in census["episodes"]}
    records=[];choices=[]
    for subset in SUBSETS:
        for side in ("min","max"):
            key=sorted(census["subset_summary"][subset][f"length_{side}_episodes"])[0]
            choices.append((subset,side,key))
    missing=sorted(r['episode_key'] for r in census['episodes'] if r.get('pairing_basis')=='documented-layout')
    if missing:
        key=missing[0]
        if key not in {x[2] for x in choices}: choices.append((by_key[key]['subset'],'layout',key))
    for subset,side,key in choices:
            row=by_key[key]
            start=0 if side in ('min','layout') else row["num_frames"]-FRAME_COUNT
            record={"episode_key":key, "subset":subset, "start_frame":start,
                "frame_indices":list(range(start,start+FRAME_COUNT)),
                "hdf5_path":row["hdf5"]["path"], "hdf5_sha256":row["hdf5"]["sha256"],
                "hdf5_member":row["hdf5_member"], "hdf5_member_sha256":row["hdf5_member_sha256"],
                "pairing_basis":row.get('pairing_basis','explicit-camera-list'),
                "agent_video_path":row["streams"]["agentview_rgb"]["path"],
                "agent_video_sha256":row["streams"]["agentview_rgb"]["sha256"],
                "eye_video_path":row["streams"]["eye_in_hand_rgb"]["path"],
                "eye_video_sha256":row["streams"]["eye_in_hand_rgb"]["sha256"],
                "stream_lengths":{"hdf5":row["num_frames"],
                    "agentview_rgb":row["streams"]["agentview_rgb"]["frames"],
                    "eye_in_hand_rgb":row["streams"]["eye_in_hand_rgb"]["frames"]},
                "strata":[f"subset:{subset}",f"episode_length:{subset}:{side}" if side!='layout' else 'manifest:empty-camera-list',
                    'pairing:'+row.get('pairing_basis','explicit-camera-list'),
                    'input_geometry:'+str(native_size(subset,'agentview_rgb')[0])+'px',
                    "window:initial" if start==0 else "window:nonzero-offset"],
                "selection_reasons":[f"{subset} exact {side} episode length; {'initial' if side=='min' else 'ending'} 81-frame window" if side!='layout' else 'Publisher camera list is empty; validate documented task/demo-aligned packaging with a complete initial 81-frame example']}
            records.append(record)
    records.sort(key=lambda r:(r["episode_key"],r["start_frame"]))
    if len({(r["episode_key"],r["start_frame"]) for r in records})!=len(records):
        raise ValueError("boundary selection duplicates")
    for i,r in enumerate(records,1):
        r["sample_id"]=f"{TASK_ID}_{TASK_NAME}_{i:09d}"
        r["strata"].sort()
    result={"schema_version":"task413-view-selection/1", "task":{"id":TASK_ID,"name":TASK_NAME},
        "policy":"each-official-subset-shortest-start-longest-end-plus-documented-layout-edge",
        "census_digest":census["census_digest"],"sample_count":len(records),"samples":records}
    result["selection_digest"]=canonical_digest(result)
    return result
