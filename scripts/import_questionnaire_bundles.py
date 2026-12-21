"""Freeze A/C/E Excel pairings without changing their order (stdlib XLSX reader)."""
import hashlib, json, re, sys, zipfile
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
import xml.etree.ElementTree as ET
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from user_study.release_catalog import read_catalog, entry_keys
from user_study.maintained_catalog import DATA_ROOT

def extract(path):
    ns={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(path) as z:
        root=ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
        strings=[]
        if 'xl/sharedStrings.xml' in z.namelist():
            strings=[''.join(x.itertext()) for x in ET.fromstring(z.read('xl/sharedStrings.xml'))]
        result=[]
        for row in root.findall('m:sheetData/m:row',ns)[1:]:
            cells={re.sub(r'\d+','',c.attrib['r']):c for c in row}
            a=cells['A'];pid=a.findtext('m:v',namespaces=ns)
            if a.get('t')=='s':pid=strings[int(pid)]
            pair=[]
            for col in ('C','E'):
                formula=cells[col].findtext('m:f',namespaces=ns)
                url=re.fullmatch(r'HYPERLINK\("([^"]+)".*',formula).group(1)
                q=parse_qs(urlsplit(url).query);scene=q['scene'][0]
                pair.append({'group_id':scene.split('_')[0]+'/'+scene,'image_id':q['image'][0]})
            result.append({'bundle_id':pid,'rounds':pair})
        return {'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'bundles':result}

if __name__=='__main__':
    data=extract(Path(sys.argv[1]));allowed=set(entry_keys(read_catalog(DATA_ROOT/'manifest.json')))
    assert [b['bundle_id'] for b in data['bundles']]==[f'P{i:03}' for i in range(1,219)]
    assert all(len(b['rounds'])==2 and len({r['group_id'] for r in b['rounds']})==2 and all((r['group_id'],r['image_id']) in allowed for r in b['rounds']) for b in data['bundles'])
    out=Path('src/user_study/participant_bundles.json');out.write_text(json.dumps(data,indent=2)+'\n');print('Frozen',len(data['bundles']),'pairs',data['source_sha256'])
