"""Execute a clean copy with the active interpreter. Exits on first cell error."""
import os
from pathlib import Path
import sys
import json
from tempfile import TemporaryDirectory

root=Path.cwd()
with TemporaryDirectory(dir=root) as temp:
    work=Path(temp)
    for key in ('IPYTHONDIR','JUPYTER_CONFIG_DIR','JUPYTER_RUNTIME_DIR','MPLCONFIGDIR'):
        os.environ[key]=str(work/key)
    os.environ['JUPYTER_PATH']=str(work)
    os.environ['MPLBACKEND']='module://matplotlib_inline.backend_inline'
    spec=work/'kernels'/'teaching'
    spec.mkdir(parents=True)
    (spec/'kernel.json').write_text(json.dumps({
        'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],
        'display_name':'Teaching','language':'python'}), encoding='utf-8')
    import nbformat
    from nbclient import NotebookClient
    doc=nbformat.read('Temperature_lab.ipynb',as_version=4)
    nbformat.validate(doc)
    NotebookClient(doc,kernel_name='teaching',timeout=120,
                   allow_errors=False).execute(cwd=str(root))
    code=[c for c in doc.cells if c.cell_type=='code']
    assert all(c.execution_count==i+1 for i,c in enumerate(code))
    assert any('image/png' in o.get('data',{}) for c in code for o in c.outputs)
    for c in code:
        for o in c.outputs:
            if o.output_type=='stream':
                print(o.text.strip())
    print('PASS',len(code),'ordered code cells, inline figure and answers')
