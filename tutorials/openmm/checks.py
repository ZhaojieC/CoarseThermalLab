"""Offline checks. New code under MIT. Run with python checks.py [--notebook]."""
import argparse
import importlib.metadata
import math
from pathlib import Path
import sys
import subprocess
import tempfile
from lesson import (ANCHOR, GRID, REST, ENERGY, calibrate, context_for, experiment,
                    metrics, models, mm, unit)

if not __debug__:
    raise RuntimeError("Checks require assertions")
def close(x,y,tol=1e-9):
    assert math.isclose(float(x),float(y),abs_tol=tol,rel_tol=0), (x,y,tol)

def derivative(ctx,r,i):
    # Independent bit mask and energy-only queries. No force values enter.
    def energy(x):
        ctx.setPositions([mm.Vec3(0,0,0),mm.Vec3(x,0,0)]*unit.nanometer)
        state=ctx.getState(energy=True,groups=1<<i)
        return state.getPotentialEnergy().value_in_unit(ENERGY)
    h=1e-4
    return (energy(r+2*h)-8*energy(r+h)+8*energy(r-h)-energy(r-2*h))/(12*h)

def audit(bias):
    raw,summary=experiment(bias)
    assert len(raw)==195 and len(summary)==65
    errors=[0.,0.,0.]
    table={(row['case'],row['r_nm']):row for row in summary}
    for case,(ks,c) in models(bias).items():
        ctx=context_for(ks,c)
        assert ctx.getPlatform().getName()=='Reference'
        for row in raw:
            if row['case']!=case:continue
            r=row['r_nm'];d=r-.20;i=row['group']
            extra=30*(i==2 and case in ('one','one_plus_common'))
            k=100+extra+(bias if case in ('common','one_plus_common','curved') else 0)
            gamma=1000 if case=='curved' else 0
            # Expanded polynomial independent of the expression given to OpenMM.
            U=k*d*d/2+gamma*(d**4/4-.005*d*d+.000025)
            F=(.01*gamma-k)*d-gamma*d**3
            numeric=derivative(ctx,r,i)
            close(U,row['energy']);close(F,row['right_x']);close(-F,row['left_x'])
            close(row['left_x']+row['right_x'],0)
            for key in ('left_y','left_z','right_y','right_z'):close(row[key],0)
            close(numeric,row['right_x'],1e-7)
            for j,err in enumerate([abs(U-row['energy']),abs(F-row['right_x']),abs(numeric-row['right_x'])]):
                errors[j]=max(errors[j],err)
        del ctx
    for r in GRID:
        d=r-.20
        ref=table['exact',r];one=table['one',r];both=table['one_plus_common',r]
        common=table['common',r];curve=table['curved',r]
        close(ref['error'],0);close(common['error'],abs(bias*d))
        close(common['spread'],0);close(curve['spread'],0)
        close(one['spread'],10*math.sqrt(2)*abs(d))
        close(both['spread'],one['spread']);close(both['mean']-one['mean'],-bias*d)
        for v in (ref,one,both,common):close(v['residual'],0)
        close(curve['residual'],abs(1000*d*(d*d-.01)))
        if r==REST:
            for v in (ref,one,both,common,curve):close(v['mean'],0)
    close(table['curved',.4]['residual'],6)
    if bias==30:
        for case,mean in zip(models(bias),(-10,-11,-14,-13,-13)):
            close(table[case,.3]['mean'],mean)
        close(table['curved',.3]['residual'],0)
    print('bias %g | 195 groups | max deviations (energy, force, five-point):'%bias,
          *(f'{e:.3g}' for e in errors))

def notebook():
    from nbclient import NotebookClient
    import nbformat
    doc=nbformat.read('lesson.ipynb',as_version=4)
    nbformat.validate(doc)
    NotebookClient(doc,kernel_name='python3',timeout=120,allow_errors=False).execute()
    # Notebook creates both runs by calling the same public API as the CLI.
    for directory,bias in [('notebook_default',30),('notebook_changed',-15)]:
        with tempfile.TemporaryDirectory(dir='.') as tmp:
            subprocess.run([sys.executable, "lesson.py", "--bias", str(bias), "--output", tmp], check=True)
            for f in ('forces.csv','summary.csv','forces.png'):
                assert (Path(directory)/f).read_bytes()==(Path(tmp)/f).read_bytes(),f
    print('Notebook executed. Two CSV pairs and plots match the CLI exactly.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--notebook',action='store_true')
    flags=p.parse_args()
    print('Python',sys.version.split()[0],'OpenMM',importlib.metadata.version('openmm'),'Reference')
    for b in (30,0,-15):audit(b)
    for call in (lambda: calibrate(.2,0,0),lambda: metrics([0,1],0),
                 lambda: experiment(0,[.2]),lambda: models(-100)):
        try:call()
        except ValueError:pass
        else:raise AssertionError('Bad input accepted')
    _,custom=experiment(30,[.22,.30,.35])
    assert len(custom)==15
    if flags.notebook:notebook()
    print('PASS')
