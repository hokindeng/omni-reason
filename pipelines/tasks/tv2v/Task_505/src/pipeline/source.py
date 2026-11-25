"""Strict source admission and immutable archive/member identity."""
import collections
import hashlib
import json
from pathlib import Path
import zipfile
import numpy as np
from pycocotools import mask as mask_api
from . import config as C

def sha256(data):
    return hashlib.sha256(data).hexdigest()

def attributes(obj):
    return tuple(obj[k] for k in ("color", "material", "shape"))

def decode_mask(obj):
    rle = obj["mask"]
    if rle.get("size") != [C.HEIGHT, C.WIDTH]:
        raise ValueError("mask-dimensions")
    counts = rle["counts"]
    if not isinstance(counts, str) or not counts:
        raise ValueError("mask-counts")
    mask = mask_api.decode({"size": rle["size"], "counts": counts.encode("ascii")})
    if mask.shape != (C.HEIGHT, C.WIDTH):
        raise ValueError("decoded-mask-dimensions")
    return mask.astype(bool)

def active_objects(events):
    active = collections.defaultdict(dict)
    for event in events:
        collision_frame = event["frame_id"]
        for f in range(max(0, collision_frame-C.PRE_FRAMES), collision_frame+1):
            weight = 1.0 if f == collision_frame else (C.PRE_FRAMES-(collision_frame-f)+1)/(C.PRE_FRAMES+1)
            for oid in event["object_ids"]:
                previous = active[f].get(oid, (0.0, False))
                active[f][oid] = (max(weight, previous[0]), previous[1] or f == collision_frame)
    return dict(active)

def inspect_scene(annotation, proposal, *, retain_masks=False):
    sid = annotation["scene_index"]
    result = {"scene": sid, "split": "train" if sid < 10000 else "validation",
              "accepted": False, "reasons": []}
    try:
        if proposal["video_index"] != sid:
            raise ValueError("scene-id-mismatch")
        if annotation["video_filename"] != f"video_{sid:05d}.mp4":
            raise ValueError("video-name-mismatch")
        if [f["frame_id"] for f in annotation["motion_trajectory"]] != list(range(C.FRAMES)):
            raise ValueError("trajectory-frame-sequence")
        if [f["frame_index"] for f in proposal["frames"]] != list(range(C.FRAMES)):
            raise ValueError("proposal-frame-sequence")
        props = annotation["object_property"]
        identities = {o["object_id"]: attributes(o) for o in props}
        if len(identities) != len(props) or len(set(identities.values())) != len(props):
            raise ValueError("ambiguous-official-identity")
        if len(props) > len(C.RGB_COLORS) or any(not isinstance(o,int) or o<0 for o in identities):
            raise ValueError("unsupported-identity-set")
        events = annotation["collision"]
        signatures = []
        for event in events:
            f = event["frame_id"]
            pair = event["object_ids"]
            if type(f) is not int or not 0<=f<C.FRAMES:
                raise ValueError("event-frame")
            if len(pair)!=2 or len(set(pair))!=2 or any(o not in identities for o in pair):
                raise ValueError("event-identity")
            signatures.append((f, tuple(sorted(pair))))
        if len(signatures)!=len(set(signatures)):
            raise ValueError("duplicate-event")
        active = active_objects(events)
        frames = {f["frame_index"]: f for f in proposal["frames"]}
        masks = {}
        areas, scores, touches, overlap = [], [], 0, 0
        for f, objects in sorted(active.items()):
            used = np.zeros((C.HEIGHT,C.WIDTH), bool)
            by_attribute = collections.defaultdict(list)
            for obj in frames[f]["objects"]:
                by_attribute[attributes(obj)].append(obj)
            for oid in sorted(objects):
                matches = by_attribute[identities[oid]]
                if len(matches)!=1:
                    raise ValueError(f"missing-or-ambiguous-mask:{f}:{oid}:{len(matches)}")
                obj=matches[0]
                if obj["video_index"]!=sid or obj["frame_index"]!=f:
                    raise ValueError("mask-source-id")
                score=float(obj["score"])
                if not np.isfinite(score) or not C.MIN_SCORE<=score<=1.0:
                    raise ValueError(f"low-confidence-mask:{f}:{oid}")
                mask=decode_mask(obj)
                area=int(np.count_nonzero(mask))
                if area<C.MIN_MASK_AREA:
                    raise ValueError(f"tiny-or-empty-mask:{f}:{oid}")
                areas.append(area);scores.append(score)
                touches += int(mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any())
                overlap += int(np.count_nonzero(used & mask))
                used |= mask
                if retain_masks:masks[f,oid]=mask
        event_frames = [e["frame_id"] for e in events]
        frame_counts=collections.Counter(event_frames)
        pair_counts=collections.Counter(tuple(sorted(e["object_ids"])) for e in events)
        sorted_frames=sorted(set(event_frames))
        gaps=[b-a for a,b in zip(sorted_frames,sorted_frames[1:])]
        result.update(accepted=True, collision_count=len(events), object_count=len(props),
            earliest_collision=min(event_frames,default=None), latest_collision=max(event_frames,default=None),
            min_event_gap=min(gaps,default=None), simultaneous_events=max(frame_counts.values(),default=0)>1,
            repeated_pair=any(v>1 for v in pair_counts.values()),
            boundary_window=any(f<C.PRE_FRAMES for f in event_frames),
            minimum_mask_area=min(areas,default=0), minimum_score=min(scores,default=1.0),
            mask_edge_touches=touches, overlap_pixels=overlap,
            shapes=sorted({o["shape"] for o in props}), materials=sorted({o["material"] for o in props}),
            active_frames=sorted(active), exact_event_frames=event_frames)
        return result, masks
    except (ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
        result["reasons"]=[str(exc)]
        return result, {}

class Sources:
    def __init__(self, root):
        self.root=Path(root)
        self.archives={k:zipfile.ZipFile(self.root/name) for k,name in (
            ("train","annotation_train.zip"),("validation","annotation_validation.zip"),("proposals","derender_proposals.zip"))}
        self.members={}
        for k,z in self.archives.items():
            index={}
            for name in z.namelist():
                if not name.endswith(".json"):continue
                basename=Path(name).name
                if basename in index:raise ValueError("duplicate archive member basename")
                index[basename]=name
            self.members[k]=index
        if len(self.members["train"])!=10000 or len(self.members["validation"])!=5000:
            raise ValueError("unexpected label-bearing source population")
    def scene(self,sid):
        split="train" if sid<10000 else "validation"
        if not 0<=sid<15000:raise ValueError("unlabelled scene")
        values=[];identities=[]
        for k,base in ((split,f"annotation_{sid:05d}.json"),("proposals",f"proposal_{sid:05d}.json")):
            name=self.members[k][base];data=self.archives[k].read(name)
            values.append(json.loads(data))
            identities.append({"archive":Path(self.archives[k].filename).name,
                "member":name,"bytes":len(data),"sha256":sha256(data)})
        return *values, identities
