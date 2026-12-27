"""Read only the supplementary tables. No training or simulation."""
import pandas as pd
from figures import row, finish, blue, orange, green, violet, grey

def plot():
    diag=pd.read_csv('results/trimer_diagnostics.csv')
    truth=pd.read_csv('results/trimer_truth.csv').set_index('beta').sort_index()
    scores=pd.read_csv('results/trimer_scores.csv')
    fig,(a,b)=row(['Independent trajectories','Transfer from β = 1'],height=2.85)
    a.axhline(0,color=grey,ls='--',lw=1)
    for i,(step,col) in enumerate([(.025,blue),(.0125,orange)]):
        g=diag[diag.dt==step].set_index('beta').sort_index()
        a.errorbar([k+(i-.5)*.2 for k in range(5)],1000*(g.event_mean-truth.event),
                   yerr=1000*g.event_sem,marker=['o','s'][i],ls='none',color=col,
                   capsize=3,ms=4,label=f'Step {step}')
    a.set(xticks=range(5),xticklabels=[f'{x:g}' for x in truth.index],
          xlabel='Inverse temperature β',ylabel='Event frequency minus integral (× 10⁻³)')
    a.margins(y=.32)
    a.legend(loc='upper left',fontsize=7.5,ncol=2)
    for i,(name,col) in enumerate([('Direct',blue),('Mean',green),('Cubic',violet),('Tanh',orange)]):
        g=scores[scores.method==name].sort_values('beta')
        b.errorbar([k+(i-1.5)*.15 for k in range(4)],g.event_mae,yerr=g.event_se,
                   marker='os^D'[i],color=col,ms=4,ls='none',capsize=2,label=name)
    b.set(xticks=range(4),xticklabels=g.beta,yscale='log',xlabel='Target inverse temperature β',
          ylabel='Mean absolute event error',ylim=(.003,.66))
    b.legend(loc='upper center',fontsize=7.5,ncol=2)
    finish(fig,'trimer')

if __name__=='__main__':
    plot()
