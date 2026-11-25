from __future__ import annotations
import shutil, subprocess, tempfile
from pathlib import Path
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .config import LABELS

WIDTH, HEIGHT, FPS = 1280, 720, 5
COLORS={1:(43,118,205),2:(224,167,32),3:(229,94,35),4:(190,49,61),5:(105,116,130),6:(126,68,164)}
DISPLAY={k:v.replace('_',' ').upper() for k,v in LABELS.items()}
def _font(size,bold=False):
    for name in ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf","arialbd.ttf" if bold else "arial.ttf"):
        try:return ImageFont.truetype(name,size)
        except OSError:pass
    raise RuntimeError('deterministic TrueType font unavailable')
def _normalize(a):
    lo,hi=float(a.min()),float(a.max()); b=a.astype(np.uint8) if hi<=lo else ((a-lo)*255/(hi-lo)).clip(0,255).astype(np.uint8)
    return Image.fromarray(b).convert('RGB')
def _planes(frame):return tuple(_normalize(frame[:,:,i]) for i in range(3))
def _fit(image,size):return image.resize(size,Image.Resampling.NEAREST)
def input_canvas(frame):
    left,center,right=_planes(frame); c=Image.new('RGB',(WIDTH,HEIGHT),(10,13,18)); d=ImageDraw.Draw(c)
    c.paste(_fit(center,(900,680)),(18,20));c.paste(_fit(left,(300,300)),(954,20));c.paste(_fit(right,(300,300)),(954,400));d.rectangle((18,20,918,700),outline=(225,230,238),width=2)
    for box,title in [((954,20,1254,320),'FOCAL PLANE 1'),((954,400,1254,700),'FOCAL PLANE 3')]:
        d.rectangle(box,outline=(115,126,143),width=2);d.rectangle((box[0],box[1],box[2],box[1]+34),fill=(8,10,14));d.text((box[0]+10,box[1]+7),title,font=_font(17,True),fill=(225,230,238))
    d.rectangle((18,20,252,57),fill=(8,10,14));d.text((30,28),'CENTER FOCAL PLANE',font=_font(18,True),fill='white');return c
def _runs(labels):
    out=[];start=0
    for i in range(1,len(labels)+1):
        if i==len(labels) or labels[i]!=labels[start]:out.append((start,i,labels[start]));start=i
    return out
def target_canvas(frame,labels,index):
    left,center,right=_planes(frame);c=Image.new('RGB',(WIDTH,HEIGHT),(12,15,20));d=ImageDraw.Draw(c)
    c.paste(_fit(center,(720,560)),(18,18));c.paste(_fit(left,(220,250)),(758,18));c.paste(_fit(right,(220,250)),(758,328))
    for box,title in [((18,18,738,578),'CENTER FOCAL PLANE'),((758,18,978,268),'FOCAL PLANE 1'),((758,328,978,578),'FOCAL PLANE 3')]:
        d.rectangle(box,outline=(225,230,238) if box[0]==18 else (115,126,143),width=2);d.rectangle((box[0],box[1],box[2],box[1]+32),fill=(8,10,14));d.text((box[0]+9,box[1]+7),title,font=_font(16,True),fill=(225,230,238))
    d.rectangle((996,18,1262,578),fill=(23,27,35));d.text((1020,54),'CURRENT STATE',font=_font(30,True),fill=(213,219,228));state=labels[index];name=DISPLAY[state]
    d.rounded_rectangle((1010,118,1248,268),radius=18,fill=COLORS[state]);font=_font(38,True);parts=name.split();heights=[]
    for part in parts: heights.append(d.textbbox((0,0),part,font=font))
    top=153 if len(parts)==1 else 135
    for n,(part,box) in enumerate(zip(parts,heights)):d.text((1129-(box[2]-box[0])//2,top+n*48),part,font=font,fill='white')
    if index>0 and labels[index-1]!=state:
        d.text((1018,328),'STATE TRANSITION',font=_font(19,True),fill=(213,219,228));d.text((1018,370),DISPLAY[labels[index-1]],font=_font(21,True),fill='white');d.text((1018,407),'TO',font=_font(17,True),fill=(166,176,190));d.text((1018,441),name,font=_font(21,True),fill='white')
    else:d.text((1018,366),'STATE CONTINUES',font=_font(20,True),fill=(166,176,190))
    d.text((28,606),'STATE HISTORY',font=_font(18,True),fill=(213,219,228))
    for start,end,code in _runs(labels):
        x0=28+round(start*1224/81);x1=28+round(end*1224/81);d.rectangle((x0,650,x1,695),fill=COLORS[code])
        if x1-x0>=95:
            short=DISPLAY[code].replace(' BUD','');box=d.textbbox((0,0),short,font=_font(15,True));d.text(((x0+x1-(box[2]-box[0]))//2,663),short,font=_font(15,True),fill='white')
    cursor=28+round((index+.5)*1224/81);d.polygon([(cursor,642),(cursor-8,630),(cursor+8,630)],fill='white');d.line((cursor,643,cursor,701),fill='white',width=3);return c
def _sharpness(image):
    a=np.asarray(image.convert('L'),dtype=np.float32);return float(np.mean(np.diff(a,axis=1)**2)+np.mean(np.diff(a,axis=0)**2))
def render_reference(path,exemplar_payloads,exemplar_frame_1based=None):
    exemplar_frame_1based=exemplar_frame_1based or {}
    image=Image.new('RGB',(1280,1040),(18,22,28));d=ImageDraw.Draw(image);d.text((34,20),'OFFICIAL MULTI-FOCAL STATE EXAMPLES',font=_font(32,True),fill='white');d.text((34,60),'Answer-free visual guide - all three views in each card are the same official frame',font=_font(18),fill=(200,207,217));provenance=[]
    for pos,code in enumerate(range(1,7)):
        vid,labels,source=exemplar_payloads[code];choices=[i for i,v in enumerate(labels) if v==code]
        if code in exemplar_frame_1based:
            index=exemplar_frame_1based[code]-1
            if index not in choices:raise ValueError(f'configured exemplar frame is not official label {code}')
            start=index
            while start>0 and labels[start-1]==code:start-=1
            end=index+1
            while end<len(labels) and labels[end]==code:end+=1
            selection_rule='fixed official frame selected from the interior of its official deep[t] segment for visual teaching clarity'
        else:
            index=max(((_sharpness(_normalize(vid[:,:,1,i])),-i,i) for i in choices))[2];start=end=None;selection_rule='fixed training lifespan; max center-plane adjacent-pixel gradient energy; earliest tie'
        planes=_planes(vid[:,:,:,index]);col,row=pos%2,pos//2;x,y=34+col*620,102+row*202
        d.rounded_rectangle((x,y,x+592,y+180),radius=12,fill=(25,30,38),outline=COLORS[code],width=3);image.paste(_fit(planes[1],(250,158)),(x+10,y+11));image.paste(_fit(planes[0],(132,73)),(x+272,y+11));image.paste(_fit(planes[2],(132,73)),(x+272,y+96))
        d.text((x+418,y+34),DISPLAY[code],font=_font(22,True),fill='white');d.text((x+418,y+78),'CENTER +',font=_font(15,True),fill=(185,195,208));d.text((x+418,y+102),'2 AUX PLANES',font=_font(15,True),fill=(185,195,208))
        record={**source,'official_label':code,'display_state':DISPLAY[code],'frame_index_1based':index+1,'deep_value_verified':labels[index],'plane_indices':[0,1,2],'center_plane_index':1,'auxiliary_plane_indices':[0,2],'same_lifespan_and_frame_for_all_planes':True,'selection_rule':selection_rule}
        if start is not None:record.update(official_segment_start_1based=start+1,official_segment_end_1based_inclusive=end,boundary_distance_frames=min(index-start,end-1-index))
        provenance.append(record)
    y=720;d.line((34,y,1246,y),fill=(74,84,98),width=2);d.text((34,y+18),'TARGET OUTPUT TEMPLATE',font=_font(28,True),fill='white');d.text((520,y+24),'GENERAL LAYOUT ONLY - NO SAMPLE ANSWER',font=_font(17,True),fill=(200,207,217))
    # Fixed answer-free schematic matching the Target composition. Placeholder
    # panels communicate output structure without using microscopy or labels.
    d.rounded_rectangle((34,y+66,1246,y+296),radius=12,fill=(12,15,20),outline=(115,126,143),width=2)
    d.rectangle((52,y+84,662,y+218),fill=(31,37,46),outline=(225,230,238),width=2);d.text((226,y+134),'CENTER FOCAL PLANE',font=_font(22,True),fill=(180,190,203))
    for top,title in ((84,'AUXILIARY FOCAL PLANE 1'),(155,'AUXILIARY FOCAL PLANE 3')):
        d.rectangle((680,y+top,866,y+top+63),fill=(31,37,46),outline=(115,126,143),width=2);d.text((692,y+top+20),title,font=_font(11,True),fill=(180,190,203))
    d.rectangle((884,y+84,1228,y+218),fill=(23,27,35));d.text((902,y+96),'CURRENT STATE: [STATE]',font=_font(19,True),fill='white');d.text((902,y+138),'STATE CONTINUES',font=_font(15,True),fill=(210,216,225));d.text((902,y+164),'OR STATE TRANSITION:',font=_font(15,True),fill=(210,216,225));d.text((902,y+190),'[FROM] TO [TO]',font=_font(15,True),fill=(166,176,190))
    d.text((52,y+226),'STATE HISTORY',font=_font(15,True),fill=(210,216,225));d.rectangle((52,y+252,1228,y+282),fill=(31,37,46),outline=(115,126,143),width=2);timeline_box=d.textbbox((0,0),'[TIMELINE]',font=_font(15,True));d.text(((1280-(timeline_box[2]-timeline_box[0]))//2,y+258),'[TIMELINE]',font=_font(15,True),fill=(180,190,203))
    path.parent.mkdir(parents=True,exist_ok=True);image.save(path);return provenance
def _encode(directory,destination):subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-framerate',str(FPS),'-i',str(directory/'%03d.png'),'-c:v','libx264','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(destination)],check=True)
def render_pair(vid,labels,input_video,target_video):
    if vid.shape!=(60,59,3,81) or len(labels)!=81 or any(x not in LABELS for x in labels):raise ValueError('aligned 60x59x3x81 input and official labels required')
    root=Path(tempfile.mkdtemp(prefix='task410-v3-'));(root/'input').mkdir();(root/'target').mkdir()
    try:
        for i in range(81):input_canvas(vid[:,:,:,i]).save(root/'input'/f'{i:03d}.png');target_canvas(vid[:,:,:,i],labels,i).save(root/'target'/f'{i:03d}.png')
        _encode(root/'input',input_video);_encode(root/'target',target_video)
    finally:shutil.rmtree(root,ignore_errors=True)
def decoded_pair_audit(input_video,target_video,vid,labels):
    def decode(path):
        stream=imageio_ffmpeg.read_frames(str(path),pix_fmt='rgb24');meta=next(stream);frames=[np.frombuffer(x,np.uint8).reshape(meta['size'][1],meta['size'][0],3).copy() for x in stream];stream.close();return meta,frames
    im,inputs=decode(input_video);tm,targets=decode(target_video);errors=[]
    plane_errors=[]
    for a,b in zip(inputs,targets):
        pairs=[((18,20,918,700),(18,18,738,578)),((954,20,1254,320),(758,18,978,268)),((954,400,1254,700),(758,328,978,578))]
        current=[]
        for source_box,target_box in pairs:
            x=np.asarray(Image.fromarray(a).crop(source_box).resize((180,180),Image.Resampling.NEAREST),dtype=np.int16);y=np.asarray(Image.fromarray(b).crop(target_box).resize((180,180),Image.Resampling.NEAREST),dtype=np.int16);current.append(float(np.abs(x-y).mean()))
        plane_errors.append(current);errors.append(max(current))
    if tuple(im['size'])!=(WIDTH,HEIGHT) or im['size']!=tm['size'] or len(inputs)!=81 or len(targets)!=81:raise ValueError('decoded alignment audit failed')
    # Reproduce the expected encoded streams from the exact official source
    # slice and deterministic renderer, then compare decoded frames exactly.
    # This checks order, every focal plane, and source/target temporal identity
    # without a similarity threshold, cross-frame nearest match, uniqueness or
    # motion assumption. Stable and duplicate source frames are valid.
    expected_root=Path(tempfile.mkdtemp(prefix='task410-audit-expected-'))
    try:
        expected_input=expected_root/'input.mp4';expected_target=expected_root/'target.mp4'
        render_pair(vid,labels,expected_input,expected_target)
        _,expected_inputs=decode(expected_input);_,expected_targets=decode(expected_target)
    finally:shutil.rmtree(expected_root,ignore_errors=True)
    for index,target_frame in enumerate(targets):
        expected_code=labels[index]
        observed=np.median(target_frame[125:135,1020:1030],axis=(0,1))
        observed_code=min(COLORS,key=lambda code:float(np.abs(observed-np.asarray(COLORS[code])).sum()))
        if observed_code!=expected_code:raise ValueError(f'decoded state overlay mismatch at frame {index}')
        # The timeline is an official deep[0:81] rendering.  Check every state
        # segment independently of the CURRENT STATE panel.  The current-frame
        # cursor covers one sample point, so that point is checked on another
        # decoded frame below rather than treated as a label pixel.
        for timeline_index,timeline_code in enumerate(labels):
            if timeline_index==index:continue
            x=28+round((timeline_index+.5)*1224/81)
            pixel=np.median(target_frame[684:692,max(28,x-2):min(1252,x+3)],axis=(0,1))
            decoded_code=min(COLORS,key=lambda code:float(np.abs(pixel-np.asarray(COLORS[code])).sum()))
            if decoded_code!=timeline_code:raise ValueError(f'decoded timeline overlay mismatch at frame {index}, state position {timeline_index}')
    for index,(input_frame,target_frame,expected_input_frame,expected_target_frame) in enumerate(zip(inputs,targets,expected_inputs,expected_targets)):
        if not np.array_equal(input_frame,expected_input_frame):
            raise ValueError(f'decoded Input temporal identity mismatch at frame {index}')
        if not np.array_equal(target_frame,expected_target_frame):
            raise ValueError(f'decoded Target temporal identity mismatch at frame {index}')
    return {'decoded_frames':81,'max_all_plane_view_mean_abs_error':max(errors),'per_plane_max_mean_abs_error':[max(row[i] for row in plane_errors) for i in range(3)],'all_three_focal_planes_preserved':True,'deterministic_decoded_reproduction':True,'microscopy_region_temporal_alignment':True,'stable_frame_ties_allowed':True,'current_state_matches_official_deep':True,'timeline_matches_official_deep':True,'official_transition_rule':'deep[t-1] -> deep[t] only','status':'PASS'}
