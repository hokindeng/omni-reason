"""Pinned high-fidelity normalization; full decoded timing is authoritative."""
import hashlib,re,subprocess
from fractions import Fraction
POLICY='h264-crf10-medium-yuv420p-threads2-passthrough-v2'
def descriptor(path):
    text=subprocess.check_output(['ffmpeg','-v','error','-xerror','-threads','1','-i',str(path),'-map','0:v:0','-an','-fps_mode','passthrough','-enc_time_base','-1','-f','framemd5','-'],text=True)
    tb=Fraction(re.search(r'#tb 0: (\S+)',text).group(1)); rows=[s.split(',') for s in text.splitlines() if s and not s.startswith('#')]
    times=[float(int(x[2])*tb) for x in rows];times=[t-times[0] for t in times]
    return [x[-1].strip() for x in rows],times

def normalize(source,target):
    subprocess.run(['ffmpeg','-v','error','-nostdin','-threads','2','-i',str(source),'-map','0:v:0','-an','-map_metadata','-1','-c:v','libx264','-crf','10','-preset','medium','-pix_fmt','yuv420p','-threads','2','-fps_mode','passthrough','-enc_time_base','-1','-movflags','+faststart',str(target)],check=True,capture_output=True)

def quality(source,target):
    p=subprocess.run(['ffmpeg','-hide_banner','-threads','1','-i',str(source),'-threads','1','-i',str(target),'-filter_complex_threads','1','-filter_complex','[0:v]setpts=PTS-STARTPTS[a];[1:v]setpts=PTS-STARTPTS[b];[a][b]psnr[v]','-map','[v]','-an','-f','null','-'],check=True,capture_output=True,text=True)
    line=[s for s in p.stderr.splitlines() if 'PSNR' in s][-1]
    return {k:float(re.search(k+r':([\d.]+|inf)',line).group(1)) for k in ['average','min']}

def alignment(a,b):
    if len(a)!=len(b):return None
    return max(abs(x-y) for x,y in zip(a,b))
