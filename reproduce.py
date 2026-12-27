"""One-command CPU reproduction. Run in a disposable copy to preserve old outputs."""
import os
import sys
import subprocess
from pathlib import Path

if __name__=='__main__':
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key]='1'
    root=Path(__file__).resolve().parent
    (root/'results').mkdir(exist_ok=True)
    for name in ('lesson','classroom','test_controls','study','audit_gate','stress','transfer',
                 'anharmonic','summarize','figures','trimer_plot'):
        print('Running',name,flush=True)
        cmd=[sys.executable,name+'.py']
        if name in ('lesson','classroom'):
            run=subprocess.run(cmd,cwd=root,check=True,stdout=subprocess.PIPE,text=True)
            (root/'results'/(name+'.txt')).write_text(run.stdout,encoding='utf-8')
        else:
            subprocess.run(cmd,cwd=root,check=True)
