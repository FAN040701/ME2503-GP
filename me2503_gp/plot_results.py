"""Render the released comparisons directly from per-seed metric records."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from .config import PROJECT

BLUE='#33658A';TEAL='#008875';GRAY='#8997A5';DARK='#203447'

def main():
    p=argparse.ArgumentParser();p.add_argument('--font-file',type=Path);a=p.parse_args()
    family='DejaVu Sans'
    if a.font_file:
        font_manager.fontManager.addfont(str(a.font_file))
        family=font_manager.FontProperties(fname=str(a.font_file)).get_name()
    elif any(f.name=='Arial' for f in font_manager.fontManager.ttflist):family='Arial'
    plt.rcParams.update({'font.family':family,'font.size':10,'axes.titlesize':12,
                         'axes.labelcolor':DARK,'text.color':DARK,'xtick.color':DARK,
                         'ytick.color':DARK,'pdf.fonttype':42,'ps.fonttype':42})
    rows=json.loads((PROJECT/'results/test_metrics.json').read_text())['records']
    def stats(model,k=64,recipe='cell_noise'):
        v=np.array([r['macro_accuracy']for r in rows if r['model']==model and r['budget']==k and r['recipe']==recipe])*100
        assert len(v)==3
        return v.mean(),v.std(ddof=1)
    fig,axes=plt.subplots(2,2,figsize=(13.6,9),layout='constrained')
    for ax in axes.flat:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',color='#E8EDF2',linewidth=.7)
        ax.set_axisbelow(True)
    ax=axes[0,0]
    names=['PointNet · 64','PointNet++ kNN · 64','DGCNN XYZ · 64','DGCNN XYZ · 128',
           'Compact geometry · 64','DGCNN + geometry · 64']
    specs=[('pointnet_full',64,'cell_noise'),('pointnet2_knn',64,'noise'),('dgcnn_xyz',64,'noise'),
           ('dgcnn_xyz',128,'noise'),('tri_ppf_local',64,'cell_noise'),('dgcnn_tri_ppf',64,'cell_noise')]
    values=np.array([stats(*s)for s in specs]);y=np.arange(len(names))
    ax.barh(y,values[:,0],xerr=values[:,1],color=[GRAY]*4+[TEAL,BLUE],height=.65,capsize=3)
    for i,(v,s) in enumerate(values):ax.text(v+s+.7,i,f'{v:.2f}',va='center',fontsize=10)
    ax.set(yticks=y,yticklabels=names,xlim=(0,87),xlabel='Test macro accuracy (%)')
    ax.invert_yaxis();ax.grid(False);ax.grid(axis='x',color='#E8EDF2')
    ax.set_title('A   Competitive architecture controls',loc='left',pad=14)
    ax=axes[0,1]
    for model,color,label in [('xyz_local',GRAY,'Compact XYZ'),('tri_ppf_local',TEAL,'Compact geometry')]:
        v=np.array([stats(model,k)for k in [32,64,128]])
        ax.errorbar([32,64,128],v[:,0],yerr=v[:,1],fmt='o-',color=color,lw=2.2,capsize=4,label=label)
        for k,(m,s)in zip([32,64,128],v):ax.annotate(f'{m:.2f}',(k,m),xytext=(0,10 if model=='tri_ppf_local'else -17),textcoords='offset points',ha='center',fontsize=9)
    ax.set(xticks=[32,64,128],xlim=(24,136),ylim=(60,81),xlabel='Observed input points',ylabel='Test macro accuracy (%)')
    ax.legend(loc='lower right',frameon=False)
    ax.set_title('B   Accuracy across point budgets',loc='left',pad=14)
    ax=axes[1,0]
    pairs=[('xyz_local','tri_ppf_local'),('dgcnn_xyz','dgcnn_tri_ppf')]
    x=np.arange(2);w=.28
    for i,(idx,color,label)in enumerate([(0,GRAY,'XYZ'),(1,TEAL,'Geometry')]):
        vals=np.array([stats(pair[idx])for pair in pairs]);pos=x+(i-.5)*w
        ax.bar(pos,vals[:,0],width=w,yerr=vals[:,1],color=color,capsize=4,label=label)
        for at,(v,s) in zip(pos,vals):ax.text(at,v+s+1.2,f'{v:.2f}',ha='center',fontsize=10)
    ax.set(xticks=x,xticklabels=['Compact EdgeConv','Full-width DGCNN'],ylim=(0,97),ylabel='Test macro accuracy (%)')
    ax.legend(loc='upper left',frameon=False,ncol=2,fontsize=9)
    ax.set_title('C   Transferable geometry module · 64 points',loc='left',pad=14)
    for i,pair in enumerate(pairs):
        gain=stats(pair[1])[0]-stats(pair[0])[0]
        ax.text(i,87,f'+{gain:.2f} pp',ha='center',color=TEAL,fontsize=11)
    ax=axes[1,1]
    specs=['xyz_local','tri_local','ppf_local','tri_ppf_local']
    vals=np.array([stats(s)for s in specs]);x=np.arange(4)
    ax.bar(x,vals[:,0],yerr=vals[:,1],color=[GRAY,BLUE,'#48A395',TEAL],capsize=4,width=.62)
    for at,(v,s)in zip(x,vals):ax.text(at,v+s+1.2,f'{v:.2f}',ha='center',fontsize=10)
    ax.set(xticks=x,xticklabels=['XYZ','Triangles','Lengths +\nnormals','Triangles +\nnormals'],ylim=(0,90),ylabel='Test macro accuracy (%)')
    ax.set_title('D   Geometric feature comparison · 64 points',loc='left',pad=14)
    fig.suptitle('Sparse industrial-part recognition on T-LESS',fontsize=19,color=DARK)
    fig.supxlabel('30 classes · 6,398 test instances · mean ± sample SD across 3 seeds\nA: validation-selected control recipes. B–D: matched coverage-cell training.',fontsize=10)
    dest=PROJECT/'figures';dest.mkdir(exist_ok=True)
    for suffix in ['png','pdf']:fig.savefig(dest/f'comparisons.{suffix}',dpi=180)
    plt.close(fig)
    print('Created figures/comparisons.png and .pdf')

if __name__=='__main__':main()
