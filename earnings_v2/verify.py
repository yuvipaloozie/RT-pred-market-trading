"""Compare published notebook outputs with HTML exports."""
import json,base64,re
from pathlib import Path
from scripts.research_layout import notebook_path,report_path
from scripts.check_notebooks import check_links
def verify():
    for i in range(1,4):
        name='EB'+str(i)
        nb=json.loads(notebook_path(name).read_bytes())
        page=report_path(name).read_text(encoding='utf8')
        charts=[]
        for c in nb['cells']:
            if c['cell_type']!='code':continue
            compile(''.join(c['source']),name,'exec')
            assert c['outputs'] and c['execution_count']
            for o in c['outputs']:
                d=o['data']
                if 'text/html' in d:assert d['text/html'] in page
                if 'image/png' in d:
                    png=d['image/png']
                    assert base64.b64decode(png).startswith(b'\x89PNG')
                    charts.append(png)
        assert len(charts)>=6
        assert charts==re.findall('src="data:image/png;base64,([^"]+)"',page)
        for anchor in re.findall('href="#([^"]+)"',page):assert 'id="'+anchor+'"' in page
        print(name,len(charts),'charts verified')
    for name in ['README.md','DESIGN.md']:
        p=Path('earnings_v2')/name
        check_links(p,p.read_text(encoding='utf8'))
if __name__=='__main__':verify()
