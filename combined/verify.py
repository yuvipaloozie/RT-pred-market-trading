"""Offline integrity check for the published pairs and execution evidence."""
import json,base64,re
from pathlib import Path
from scripts.research_layout import notebook_path,report_path
from scripts.check_notebooks import check_links
from combined.data import ROOT
def verify():
    doc=ROOT/'README.md'
    check_links(doc,doc.read_text(encoding='utf8'))
    for i in range(1,6):
        k='MN'+str(i)
        nb=json.loads((ROOT.parent/notebook_path(k)).read_bytes())
        html=(ROOT.parent/report_path(k)).read_text(encoding='utf8')
        cells=nb['cells']
        figures=[]
        for pos,cell in enumerate(cells):
            if cell['cell_type']!='code':continue
            code=''.join(cell['source'])
            compile(code,k,'exec')
            assert cell['execution_count'] and cell['outputs']
            for output in cell['outputs']:
                d=output['data']
                if 'text/html' in d:
                    assert d['text/html'] in html
                if 'image/png' in d:
                    png=d['image/png']
                    assert base64.b64decode(png)[:8]==b'\x89PNG\r\n\x1a\n'
                    figures.append(png)
        assert len(figures)>=7
        assert figures==re.findall('src="data:image/png;base64,([^"]+)"',html)
        for ident in re.findall('href="#([^"]+)"',html):assert 'id="'+ident+'"' in html
        print(k,len(figures),'identical embedded charts and all HTML cell outputs verified')
if __name__=='__main__':verify()
