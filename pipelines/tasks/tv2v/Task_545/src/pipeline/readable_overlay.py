"""Bounded compact tables and collision-free ID badges for native sports frames."""
import math
import colorsys
from PIL import Image, ImageDraw, ImageFont
import numpy as np

FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'

def display_action(label):
    return label.removeprefix('volleyball ')

def intersects(a,b):
    return a[0]<b[2] and a[2]>b[0] and a[1]<b[3] and a[3]>b[1]

def text_size(draw,text,font):
    box=draw.textbbox((0,0),text,font=font,anchor='lt',stroke_width=1)
    return box[2]-box[0],box[3]-box[1]

def wrap_text(draw,text,font,width):
    lines=[];line=''
    for word in text.split():
        trial=(line+' '+word).strip()
        if line and text_size(draw,trial,font)[0]>width:
            lines.append(line);line=word
        else:line=trial
    if line:lines.append(line)
    if any(text_size(draw,x,font)[0]>width for x in lines):
        raise ValueError('An annotation word exceeds its fixed text cell')
    return lines or ['']

def layout(width,height,count):
    scale=height/720
    body=max(5,round(20*scale));actor=max(6,round(28*scale));action=max(5,round(24*scale))
    gap=max(1,round(6*scale));columns=max(1,math.ceil(count/4))
    return dict(body=body,actor=actor,action=action,gap=gap,columns=columns,
                rows=math.ceil(count/columns),row_height=max(body+gap,round(28*scale)),
                axis_height=max(body+gap,round(26*scale)))

def badge_rect(box,size,bounds,occupied,actor_boxes,gap):
    """Choose an actually available slot, including canvas-edge fallback slots."""
    w,h=size;x1,y1,x2,y2=box;left,top,right,bottom=bounds
    candidates=[(x1,y1-h-gap),(x2-w,y1-h-gap),(x1-w-gap,y1),
                (x2+gap,y1),(x1,y2+gap),(x2-w,y2+gap)]
    for y in range(top,max(top,bottom-h)+1,max(1,h+gap)):
        candidates.extend([(left,y),(right-w,y)])
    candidates.extend((x,y) for y in range(top,max(top,bottom-h)+1,max(1,h+gap))
                      for x in range(left,max(left,right-w)+1,max(1,w+gap)))
    valid=[]
    for x,y in candidates:
        rect=(round(x),round(y),round(x+w),round(y+h))
        if rect[0]<left or rect[1]<top or rect[2]>right or rect[3]>bottom:continue
        expanded=(rect[0]-gap,rect[1]-gap,rect[2]+gap,rect[3]+gap)
        if any(intersects(expanded,r) for r in occupied+actor_boxes):continue
        distance=(x+w/2-(x1+x2)/2)**2+(y+h/2-y1)**2
        valid.append((distance,rect))
    if not valid:raise ValueError('No non-overlapping ID badge slot remains')
    return min(valid,key=lambda x:(x[0],x[1]))[1]

def render(frames,groups,start,fps,palette,audit=None):
    width,height=frames[0].shape[1],frames[0].shape[0]
    grid=layout(width,height,len(groups));gap=grid['gap']
    timeline_font=ImageFont.truetype(FONT,grid['body'])
    id_font=ImageFont.truetype(FONT,grid['actor'])
    action_font=ImageFont.truetype(FONT,grid['action'])
    measure=ImageDraw.Draw(Image.new('RGBA',(1,1)))
    colors=[(*palette[j],255) if j<len(palette) else
            (*tuple(round(c*255) for c in colorsys.hsv_to_rgb((.14+(j-len(palette))*.618)%1,.65,.95)),255)
            for j in range(len(groups))]
    panel_height=grid['axis_height']+grid['rows']*grid['row_height']+2*gap
    panel_top=height-panel_height
    if panel_height>height*.23:raise ValueError('Timeline exceeds the footage-preservation budget')
    line_height=grid['action']+gap
    badge_sizes=[]
    for j,group in enumerate(groups):
        labels=set()
        for i in range(len(frames)):
            current=sorted({display_action(t['label']) for t in group if start+i in t['boxes']})
            if current:labels.add(' + '.join(current))
        wrapped=[wrap_text(measure,label,action_font,max(20,round(width*.25))) for label in labels]
        tw=max([text_size(measure,f'P{j+1:02d}',id_font)[0],
                *[text_size(measure,line,action_font)[0] for ls in wrapped for line in ls]])
        lines=max([len(v) for v in wrapped],default=1)
        badge_sizes.append((tw+2*gap,grid['actor']+lines*line_height+3*gap))
    result=[];previous={}
    def put_text(draw,xy,text,font,color,region,rects):
        tw,th=text_size(draw,text,font);box=(xy[0],xy[1],xy[0]+tw,xy[1]+th)
        if box[0]<region[0] or box[1]<region[1] or box[2]>region[2] or box[3]>region[3]:raise ValueError('Text exceeds its cell')
        if any(intersects(box,r) for r in rects):raise ValueError('Text overlaps another label')
        offset=draw.textbbox((0,0),text,font=font,anchor='lt',stroke_width=1)
        draw.text((xy[0]-offset[0],xy[1]-offset[1]),text,font=font,fill=color,anchor='lt',stroke_width=1,stroke_fill='black');rects.append(box)
    for i,frame in enumerate(frames):
        f=start+i;overlay=Image.new('RGBA',(width,height),(0,0,0,0));draw=ImageDraw.Draw(overlay)
        text_rects=[];badges=[];active=[]
        for j,group in enumerate(groups):
            current=[t for t in group if f in t['boxes']]
            if not current:continue
            x1,y1,x2,y2=[round(x) for x in current[0]['boxes'][f]]
            box=(max(0,x1),max(0,y1),min(width-1,x2),min(height-1,y2))
            labels=' + '.join(sorted({display_action(t['label']) for t in current}))
            active.append((j,current,box,labels))
        boxes=[v[2] for v in active];placements=[]
        for j,current,box,labels in active:
            size=badge_sizes[j];old=previous.get(j)
            if old is not None and old[0]>=gap and old[1]>=gap and old[2]<=width-gap and old[3]<=panel_top-gap and not any(intersects((old[0]-gap,old[1]-gap,old[2]+gap,old[3]+gap),b) for b in boxes+badges):badge=old
            else:badge=badge_rect(box,size,(gap,gap,width-gap,panel_top-gap),badges,boxes,gap)
            previous[j]=badge;badges.append(badge);placements.append((j,box,badge,labels))
        for j,box,badge,labels in placements:
            bx,by,right,bottom=badge;center=((bx+right)/2,(by+bottom)/2)
            point=(min(max(center[0],box[0]),box[2]),min(max(center[1],box[1]),box[3]))
            draw.line((*center,*point),fill=colors[j],width=max(1,round(height/360)))
        for j,box,badge,labels in placements:
            bx,by,right,bottom=badge
            draw.rectangle(box,outline=colors[j],width=max(1,round(height/240)))
            draw.rectangle(badge,fill=(0,0,0,225),outline=colors[j],width=max(1,round(height/360)))
            put_text(draw,(bx+gap,by+gap),f'P{j+1:02d}',id_font,'white',badge,text_rects)
            lines=wrap_text(draw,labels,action_font,right-bx-2*gap)
            for n,line in enumerate(lines):put_text(draw,(bx+gap,by+grid['actor']+2*gap+n*line_height),line,action_font,'white',badge,text_rects)
        draw.rectangle((0,panel_top,width-1,height-1),fill=(0,0,0,140))
        columns=grid['columns'];col_width=width/columns
        for col in range(columns):
            left=round(col*col_width)+gap;right=round((col+1)*col_width)-gap
            label_width=text_size(draw,'P00',timeline_font)[0]+gap
            begin=left+label_width;end=right
            if end-begin<grid['body']*4:raise ValueError('Timeline column too narrow')
            for fraction in (0.,.5,1.):
                title=f'{fraction*len(frames)/fps:.2f}s';tw,th=text_size(draw,title,timeline_font)
                x=max(begin,min(round(begin+fraction*(end-begin)-tw/2),end-tw))
                put_text(draw,(x,panel_top+gap),title,timeline_font,'white',(left,panel_top,right,panel_top+grid['axis_height']+gap),text_rects)
            if col:draw.line((round(col*col_width),panel_top,round(col*col_width),height),fill=(160,170,180,100),width=1)
        for j,group in enumerate(groups):
            col,row=divmod(j,grid['rows']);left=round(col*col_width)+gap;right=round((col+1)*col_width)-gap
            y=panel_top+grid['axis_height']+gap+row*grid['row_height'];cell=(left,y,right,y+grid['row_height']);color=colors[j]
            put_text(draw,(left,y),f'P{j+1:02d}',timeline_font,color,cell,text_rects)
            begin=left+text_size(draw,'P00',timeline_font)[0]+gap;bar_y=round(y+grid['body']/2)
            draw.line((begin,bar_y,right,bar_y),fill=(140,150,160,180),width=1)
            for tube in group:
                lo=max(start,tube['start']);hi=min(start+len(frames)-1,tube['end'])
                if hi<lo:continue
                xa=round(begin+(lo-start)/len(frames)*(right-begin));xb=round(begin+(hi-start+1)/len(frames)*(right-begin))
                draw.line((xa,bar_y,max(xa,xb-1),bar_y),fill=color,width=max(2,round(height/180)))
            cursor=round(begin+(i+.5)/len(frames)*(right-begin));dy=max(2,round(height/120))
            draw.line((cursor,bar_y-dy,cursor,bar_y+dy),fill='white',width=max(1,round(height/360)))
        if audit is not None:audit.append(dict(frame=i,text_rects=text_rects,badge_rects=badges,actor_boxes=boxes,header_height=0,panel_top=panel_top,panel_height=panel_height,active_label_count=len(active)))
        result.append(np.asarray(Image.alpha_composite(Image.fromarray(frame).convert('RGBA'),overlay).convert('RGB')))
    return result
