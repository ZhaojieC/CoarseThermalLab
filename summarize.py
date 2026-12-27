"""Reduce raw rows to replicate-level comparisons. No frames as replicates."""
import numpy as np
import pandas as pd
from scipy.stats import t
from study import RESULTS


def read(key):
    return pd.read_csv(RESULTS/(key+'.csv'),keep_default_na=False)


def write(table,name):
    table.to_csv(RESULTS/(name+'.csv'),index=False)


def paired(frame,groups,a,bs,var='error'):
    out=[]
    for values,g in frame.groupby(groups):
        w=g.pivot(index='seed',columns='method',values=var)
        for b in bs:
            if b not in w: continue
            z=w[a]-w[b]
            assert len(z)==24 and not z.isna().any()
            h=t.ppf(.975,len(z)-1)*z.sem()
            out.append(dict(zip(groups,values),first=a,other=b,n_pairs=len(z),
                            diff=z.mean(),lo=z.mean()-h,hi=z.mean()+h,
                            wins=int((z<0).sum())))
    return pd.DataFrame(out)


def main():
    p,g,b,c,v,l,o,i=[read(key) for key in
                     ('points','gates','bounds','calibration','larger_cal',
                      'lengths','optimizer','independent')]
    assert list(map(len,(p,g,b,c,v,l,o,i)))==[5952,3456,3088,1152,192,432,60,96]
    assert (b[b.kind!='Sample'].covers==1).all()
    assert ((b.width>=0)&(b.width<=1)).all()
    for df,key,name,primary,others in [
        (p,'system','point','Spectrum',['Direct','Linear','Query','Cumulant','Bridge']),
        (g,'law','gate','Tanh',['Direct','Cubic','Binned','Mean','Linear','WrongBath'])]:
        keys=[key,'n','beta','method']
        assert (df.groupby(keys).size()==24).all()
        assert np.allclose(df.error,abs(df.pred-df.truth))
        assert df.groupby(keys[:-1]).truth.nunique().max()==1
        df['within05']=(df.error<=.05).astype(int)
        avg=df.groupby(keys,as_index=False).agg(
            mae=('error','mean'),se=('error','sem'),truth=('truth','mean'),
            tv=('tv','mean'),ess=('ess','mean'),passed=('within05','sum'),
            stops=('cap','sum'))
        write(avg,name+'_means')
        write(paired(df,keys[:-1],primary,others),name+'_paired')
    w=p.pivot(index=['system','n','beta','seed'],columns='method',values='pred')
    assert np.max(abs(w.Direct-w.Histogram))<1.e-12
    write(b.groupby(['kind','n','beta','method'],as_index=False)[
        ['groups','width','covers','accepts']].mean(),'bound_means')
    write(i.groupby('beta',as_index=False).agg(truth=('truth','mean'),
        sampled=('sampled','mean'),se=('sampled','sem'),hidden=('hidden','mean'),
        expected=('expected','mean')),'target_means')
    v['n']=4096
    v['law']='switch'
    c['size']=8192
    v['size']=16384
    together=pd.concat([c,v])
    model=g[g.method=='Tanh'][['law','seed','n','beta','pred']]
    data=together.merge(model,on=['law','seed','n','beta'],validate='many_to_one')
    data['risk']=np.maximum(abs(data.pred-data.lo),abs(data.pred-data.hi))
    data['cert_pred']=data.risk<=.05
    data['bad_accept']=data.cert_pred & (abs(data.pred-data.truth)>.05)
    write(data.groupby(['law','n','size','beta','method'],as_index=False).agg(
        coverage=('covers','sum'),width=('width','mean'),midpoint=('accepts','sum'),
        pred_ok=('cert_pred','sum'),bad=('bad_accept','sum')),'cal_means')
    write(paired(c,['law','n','beta'],'Tanh',['Half'],'scorevar'),'variance_paired')
    write(l.groupby(['bonds','beta','method'],as_index=False)[
        ['truth','error','ess']].mean(),'length_means')
    original=pd.concat([p,g.rename(columns={'law':'system'})])
    matched=o.merge(original[original.n==4096],on=['system','seed','method','beta'],
                    suffixes=('_long','_short'),validate='one_to_one')
    assert len(matched)==len(o)
    write(matched.groupby(['system','method','beta'],as_index=False)[
        ['error_long','error_short','cap_long','cap_short']].mean(),'cap_means')
    print('Verified row counts, shared truths, histogram identity and population coverage.')


if __name__=='__main__':
    main()
