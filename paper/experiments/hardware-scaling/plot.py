"""Reproduce the separate E.2 scaling and E.3 Trainium/GPU comparisons."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

p=argparse.ArgumentParser()
p.add_argument('--summary',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
summary=json.loads(a.summary.read_text())
t=summary['trainium'];g=summary['gpu']
assert all(g['pilot'][mode][case]['n']==5 for mode in ['standard'] for case in ['robot-25','colorization-49','robot-97'])
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'axes.labelsize':7.5,
                    'axes.titlesize':8,'xtick.labelsize':7,'ytick.labelsize':7,
                    'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,
                    'svg.fonttype':'none','svg.hashsalt':'omni-reason-hardware'})

def save_figure(figure, stem):
    for suffix in ['pdf','png','svg']:
        target=stem.with_suffix('.'+suffix)
        assert not target.exists(),target
        metadata={'Date':None} if suffix=='svg' else None
        figure.savefig(target,dpi=240,facecolor='white',metadata=metadata)
        if suffix=='svg':
            target.write_text('\n'.join(line.rstrip() for line in target.read_text().splitlines())+'\n')
fig,axes=plt.subplots(1,3,figsize=(7.6,2.85),gridspec_kw={'width_ratios':[1.85,1,1]})
fig.subplots_adjust(left=.06,right=.99,bottom=.25,top=.80,wspace=.42)
chips=[1,2,4,8,16]
cases=[('robot-25','25 frames','#b37023','^'),
       ('colorization-49','49 frames + ref.','#277c70','s'),
       ('robot-97','97 frames','#6042b7','o')]
ax=axes[0]
maximum=0
for case,label,color,marker in cases:
    rows=[next(r for r in t['pilot'] if r['chips']==n and r['case']==case)['warm'] for n in chips]
    values=[r['mean'] for r in rows]
    ax.errorbar(np.arange(5),values,yerr=[r['sd'] for r in rows],marker=marker,
                color=color,lw=1.2,markersize=3.7,capsize=2,label=label)
    maximum=max(maximum,*values)
ax.set_xlim(-.25,4.25)
ax.set_ylim(0,maximum*1.17)
ax.set_xticks(range(5),labels=['1','2','4','8','16'])
ax.set_xlabel('Trainium2 chips per request')
ax.set_ylabel('Sampling latency (s)',labelpad=3)
ax.set_title('(a) Latency vs. chips',loc='left',pad=7)
handles,labels=ax.get_legend_handles_labels()
fig.legend(handles,labels,loc='upper left',bbox_to_anchor=(.055,.995),ncol=3,
           frameon=False,fontsize=7,handlelength=1.6,columnspacing=1.4)

colors=['#a698dd','#8571cc','#644bb1','#402984']
x=np.arange(4)
rows=[next(r for r in t['concurrency'] if r['chips_per_replica']==n and r['case']=='robot-97') for n in [2,4,8,16]]
values=[r['observed_videos_minute'] for r in rows]
bars=axes[1].bar(x,values,color=colors,width=.65)
for bar,v in zip(bars,values):axes[1].text(bar.get_x()+bar.get_width()/2,v+.45,f'{v:.2f}',ha='center',fontsize=6.8)
axes[1].set_xticks(x,labels=['8×2','4×4','2×8','1×16'])
axes[1].set_ylim(0,21)
axes[1].set_xlabel('Workers × chips\n(16 Trainium2 chips total)',linespacing=1.4)
axes[1].set_ylabel('97-frame videos / min',labelpad=3)
axes[1].set_title('(b) Trainium throughput',loc='left',pad=7)

rows=sorted(t['repeated_97'],key=lambda r:r['chips'])
values=[r['chip_seconds'] for r in rows]
bars=axes[2].bar(x,values,color=colors,width=.65)
for bar,v in zip(bars,values):axes[2].text(bar.get_x()+bar.get_width()/2,v+3,f'{v:.1f}',ha='center',fontsize=6.8)
axes[2].set_xticks(x,labels=[2,4,8,16])
axes[2].set_ylim(0,125)
axes[2].set_xlabel('Trainium2 chips per request')
axes[2].set_ylabel('Chip-seconds / 97-frame video',labelpad=3)
axes[2].set_title('(c) Trainium compute use',loc='left',pad=7)
for ax in axes:
    ax.grid(axis='y',color='#e8e7ed',lw=.55)
    ax.set_axisbelow(True)
    ax.tick_params(length=3,width=.6)
    for spine in ax.spines.values():spine.set_linewidth(.6)
save_figure(fig,a.output)

# E.3 compares an entire 16-chip Trainium2 host with one GPU, using
# the same five-warm-run observations as E.2 (not the separate n=20 runs).
comparison,ax=plt.subplots(figsize=(6.4,3.7))
comparison.subplots_adjust(left=.13,right=.98,bottom=.18,top=.78)
x=np.arange(len(cases));width=.32
gpu=[g['pilot']['standard'][case]['mean'] for case,_,_,_ in cases]
trainium=[next(r['warm']['mean'] for r in t['pilot'] if r['chips']==16 and r['case']==case)
          for case,_,_,_ in cases]
for offset,values,color,label in [(-width/2,gpu,'#bcb8c6','One RTX PRO 6000 Blackwell GPU'),
                                  (width/2,trainium,'#402984','One Trainium2 host · 16 chips')]:
    bars=ax.bar(x+offset,values,width,color=color,label=label)
    for bar,value in zip(bars,values):
        ax.text(bar.get_x()+bar.get_width()/2,value+.65,f'{value:.1f} s',ha='center',fontsize=9)
for i,(gpu_value,trn_value) in enumerate(zip(gpu,trainium)):
    ax.text(i,gpu_value+4,f'{gpu_value/trn_value:.1f}× faster',ha='center',
            fontsize=10,color='#402984',fontweight='bold')
ax.set_xticks(x,labels=[label for _,label,_,_ in cases],fontsize=9)
ax.set_ylim(0,max(gpu)*1.28)
ax.set_ylabel('Sampling latency per video (s)',fontsize=9)
ax.legend(loc='lower left',bbox_to_anchor=(0,1.01),frameon=False,fontsize=9)
ax.grid(axis='y',color='#e8e7ed',lw=.55);ax.set_axisbelow(True)
save_figure(comparison,a.output.with_name('trainium-vs-gpu'))
