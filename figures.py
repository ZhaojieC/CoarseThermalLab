"""Vector figures. All points are derived from the named CSVs or exact laws."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from summarize import read
from audit_gate import phase, channel, CUTS
from lesson import event_probability_bounds, bounded_energy_bounds

OUT=Path('figures')
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':8.8,'font.family':'DejaVu Sans','pdf.fonttype':42,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'axes.labelcolor':'#15293B','axes.edgecolor':'#537082',
                     'text.color':'#15293B','xtick.color':'#293D4D',
                     'ytick.color':'#293D4D','axes.titleweight':'bold',
                     'legend.frameon':False,'axes.linewidth':.7,
                     'axes.axisbelow':True,'lines.linewidth':1.6})
blue='#195587'
orange='#BD4C20'
green='#05816B'
violet='#7256A3'
grey='#75828C'


def row(titles,height=2.5):
    fig,axes=plt.subplots(1,len(titles),figsize=(7.05,height),layout='constrained')
    for label,ax,title in zip('abcd',axes,titles):
        ax.set_title(label+'   '+title,loc='left',pad=8,fontsize=9.3)
        ax.grid(axis='y',color='#DBE2E4',linewidth=.55)
        ax.tick_params(length=3)
    return fig,axes


def finish(fig,name):
    fig.savefig(OUT/(name+'.pdf'),metadata={'CreationDate':None})
    fig.savefig(OUT/(name+'.png'),dpi=170)
    plt.close(fig)


def ambiguity():
    fig,(a,b)=row(['Equal first two moments','Sharp transfer interval'])
    j=np.arange(4)
    a.bar(j-.16,[.25,0,.75,0],.32,label='Law +',color=blue)
    a.bar(j+.16,[0,.75,0,.25],.32,label='Law −',color=orange)
    a.set(xticks=j,xlabel='Energy',ylabel='Reference mass',ylim=(0,1.02))
    a.legend(ncol=2,loc='upper center')
    delta=np.linspace(0,1.6,150)
    p=[]
    for d in delta:
        l,h=bounded_energy_bounds(0,3,1.5,3,d)
        p.append(event_probability_bounds([.5]*2,[l]*2,[h]*2,[1,0]))
    l,h=np.array(p).T
    b.fill_between(delta,l,h,color='#CCE5E1')
    b.plot(delta,h,color=blue)
    b.plot(delta,l,color=orange)
    b.axhline(.5,color=grey,ls=':')
    b.plot([np.log(2)]*2,[13/27,14/27],'o',color=green,ms=4)
    b.annotate('14/27',(.69,14/27),xytext=(.22,.557),
               arrowprops=dict(arrowstyle='-',color=grey))
    b.annotate('13/27',(.69,13/27),xytext=(.22,.42),
               arrowprops=dict(arrowstyle='-',color=grey))
    b.set(xlabel=r'Inverse temperature change $\Delta\beta$',ylabel='Target probability of A')
    finish(fig,'ambiguity')


def points():
    data=read('point_means')
    fig,axes=row(['Bend count, 18 beads','Terminal contact, 17 beads'],2.78)
    for ax,system in zip(axes,['bend1','bridge']):
        for j,(m,col) in enumerate([('Direct',blue),('Energy',grey),('Cumulant',green),
                                     ('Spectrum',orange),('Bridge',violet)]):
            r=data[(data.n==4096)&(data.system==system)&(data.method==m)]
            if not len(r): continue
            ax.errorbar(np.arange(4)+(j-1.7)*.115,r.mae,yerr=r.se,
                        label=m,color=col,fmt='o',capsize=1.8,ms=4)
        ax.set(xticks=range(4),xticklabels=r.beta.tolist(),yscale='log',
               xlabel=r'Target $\beta$',ylim=(.00045,.36))
    axes[0].set_ylabel('Mean absolute error')
    axes[0].legend(loc='upper right',ncol=2,fontsize=7,handletextpad=.2,columnspacing=.6)
    axes[1].legend(loc='lower center',ncol=3,fontsize=7,handletextpad=.2,columnspacing=.6)
    finish(fig,'points')


def bounds():
    frame=read('bound_means')
    fig,axes=row(['Heating to β = 0.20','Cooling to β = 1.20'],2.5)
    for ax,b in zip(axes,[.2,1.2]):
        for j,(kind,col) in enumerate([('Pop',blue),('PopLocal',green)]):
            r=frame[(frame.kind==kind)&(frame.n==4096)&(frame.beta==b)]
            v=r.set_index('method').loc[['None','Random','Count','Linear','Spectrum','Full']]
            ax.barh(np.arange(6)+(j-.5)*.34,v.width,.32,color=col,
                    label=['Common support','Cell support'][j])
        ax.set(yticks=range(6),yticklabels=['Event only','Random','Count','Linear','Spectrum','Full'],
               xlabel='Probability interval width',xlim=(0,.8))
        ax.invert_yaxis()
        ax.axvline(.1,color=orange,ls='--',lw=1.1)
        ax.grid(False)
    axes[1].legend(fontsize=7,loc='lower right')
    finish(fig,'bounds')


def excitation():
    fig,(a,b)=row(['Observed residuals','Transfer with a hidden excitation'],2.78)
    v=channel()
    x=np.arange(len(v[0]))
    for j,col in enumerate([blue,orange]):
        a.plot(x,v[j],marker='o',ms=3,color=col,label='B = '+str(j))
    a.set(xticks=[1,5,9,13,17],xticklabels=['10','18','26','34','42'],
          xlabel='Residual energy bin (left edge)',ylabel='Probability per bin')
    a.legend(loc='upper right',fontsize=7)
    r=read('gate_means')
    for j,(beta,col) in enumerate([(.55,orange),(1.55,blue)]):
        g=r[(r.law=='switch')&(r.n==4096)&(r.beta==beta)].set_index('method')
        s=g.loc[['Direct','Linear','Mean','WrongBath','Binned','Cubic','Tanh','Oracle']]
        b.errorbar(s.mae,np.arange(len(s))+(j-.5)*.3,xerr=s.se,fmt='o',ms=4,
                   color=col,label='β = '+str(beta),capsize=2)
    b.set(yticks=np.arange(len(s)),yticklabels=['Direct','Linear','Mean','Wrong bath',
          'Binned','Cubic','Neural','Oracle'],xscale='log',xlabel='Mean absolute error')
    b.invert_yaxis()
    b.legend(loc='lower right',fontsize=7)
    finish(fig,'excitation')


def calibration():
    fig,(a,b)=row(['Uncertainty after independent calibration','Transfer across chain lengths'],2.65)
    data=read('cal_means')
    for j,size in enumerate([8192,16384]):
        s=data[(data.law=='switch')&(data.method=='Tanh')&(data.n==4096)&(data['size']==size)]
        a.bar(np.arange(4)+(j-.5)*.36,s.width,.34,color=[blue,green][j],label=f'{size:,}')
    a.set(xticks=range(4),xticklabels=s.beta.tolist(),xlabel='Target β',ylabel='Mean interval width')
    a.axhline(.1,color=orange,ls='--',lw=1.2)
    a.legend(title='Audit draws',loc='upper right',fontsize=7,title_fontsize=8)
    d=read('lengths')
    for method,col in [('Direct',orange),('Tanh',blue),('Oracle',green)]:
        s=d[(d.method==method)&(d.beta==1.55)].groupby('bonds').error
        b.errorbar([8,16,32],s.mean(),yerr=s.sem(),marker='o',color=col,capsize=2,
                   label='Neural' if method=='Tanh' else method,ms=4)
    b.set(xticks=[8,16,32],xlabel='Number of bonds',ylabel='Mean absolute error',yscale='log')
    b.legend(loc='upper left',fontsize=7)
    finish(fig,'calibration')


if __name__=='__main__':
    for plot in [ambiguity,points,bounds,excitation,calibration]:
        plot()
