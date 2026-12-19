"""Read the original Excel values without recalculating the workbook."""
import zipfile, re, ast
from collections import Counter
from lxml import etree as ET
import numpy as np
NS={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
def read_sheet(path, sheet):
    with zipfile.ZipFile(path) as z:
        strings=[''.join(t.itertext()) for t in ET.fromstring(z.read('xl/sharedStrings.xml'))]
        root=ET.fromstring(z.read(f'xl/worksheets/sheet{sheet}.xml'))
        rows=[]
        for row in root.findall('m:sheetData/m:row',NS):
            record={}
            for c in row.findall('m:c',NS):
                v=c.findtext('m:v',namespaces=NS); col=re.match('[A-Z]+',c.get('r')).group()
                if v is None: continue
                if c.get('t')=='s': v=strings[int(v)]
                elif c.get('t')=='inlineStr': v=''.join(c.itertext())
                elif c.get('t') not in ('str','e'): 
                    try: v=float(v)
                    except ValueError: pass
                record[col]=v
            rows.append(record)
        return rows

def load(path):
    rows=read_sheet(path,2)[1:]; annual=[r for r in rows if isinstance(r.get('C'),str) and len(ast.literal_eval(r['C']))==12]
    cols=list('DEFGHIJKLNOPQ'); valid=[r for r in annual if all(isinstance(r.get(c),(float,int)) and np.isfinite(r[c]) for c in cols) and r['H']>0 and r['I']>0 and 0<=r['Q']<=1]
    periods={}
    for r in rows:
        if not isinstance(r.get('C'),str): continue
        try: r=dict(r); r['H']=float(r['H']); assert r['H']>0
        except (ValueError,TypeError,KeyError,AssertionError): continue
        m=ast.literal_eval(r['C'])
        if len(m)==2: periods.setdefault(tuple(m),[]).append(r)
    return rows,annual,valid,periods
