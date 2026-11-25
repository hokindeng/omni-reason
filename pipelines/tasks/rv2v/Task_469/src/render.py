"""Task469 visible target and frame-0 Reference renderer."""
from PIL import Image, ImageDraw
COLORS={'left':(37,99,235),'right':(220,38,38),None:(117,117,117)}
PITCH=(225,64,1695,1016); X0,Y0,X1,Y1=PITCH

def pitch_xy(x,y):
    # SoccerNet bbox_pitch is 105m x 68m in the official field coordinate.
    px=round(X0+(float(x)+52.5)*(X1-X0)/105.0)
    py=round(Y0+(float(y)+34.0)*(Y1-Y0)/68.0)
    return max(X0,min(X1,px)),max(Y0,min(Y1,py))

def target_frame(rows,size=(1920,1080)):
    im=Image.new('RGB',size,(8,18,28)); d=ImageDraw.Draw(im)
    d.rectangle(PITCH,fill=(32,112,64),outline=(245,245,245),width=4)
    d.line(((X0+X1)//2,Y0,(X0+X1)//2,Y1),fill=(245,245,245),width=3)
    d.ellipse(((X0+X1)//2-128,(Y0+Y1)//2-128,(X0+X1)//2+128,(Y0+Y1)//2+128),outline=(245,245,245),width=3)
    for row in rows:
        x,y=pitch_xy(row['x_pitch'],row['y_pitch']); c=COLORS[row['team']]
        d.ellipse((x-12,y-12,x+12,y+12),fill=c,outline=(255,255,255),width=2)
    return im

def reference_frame(input_frame, rows):
    target=target_frame(rows)
    left=input_frame.convert('RGB').resize((960,540),getattr(Image,"Resampling",Image).LANCZOS)
    right=target.resize((960,540),getattr(Image,"Resampling",Image).LANCZOS)
    out=Image.new('RGB',(1920,540),(17,24,39));out.paste(left,(0,0));out.paste(right,(960,0))
    d=ImageDraw.Draw(out)
    # Only frame-0 team markers; no future positions or trajectories.
    sx,sy=960/1920,540/1080
    for row in rows:
        b=row.get('bbox_image') or {}; x=float(b.get('x',0))*sx;y=float(b.get('y',0))*sy
        w=float(b.get('w',0))*sx;h=float(b.get('h',0))*sy
        if w>0 and h>0:d.rectangle((x,y,x+w,y+h),outline=COLORS[row['team']],width=3)
    return out
