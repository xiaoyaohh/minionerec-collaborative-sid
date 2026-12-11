"""Check public-export syntax, links, provenance and accidental private assets."""
from pathlib import Path
import argparse,ast,hashlib,json,re
ROOT=Path(__file__).resolve().parents[1]

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report',type=Path);a=p.parse_args()
 errors=[];files=[]
 for path in ROOT.rglob('*'):
  rel=path.relative_to(ROOT)
  if any(part in {'.git','__pycache__','.venv'} for part in rel.parts) or not path.is_file():continue
  files.append(path)
  if path.stat().st_size>1024**2:errors.append('Unexpected large public file: '+str(rel))
  if path.suffix.lower() in {'.pt','.safetensors','.npy','.npz','.whl','.pem','.key','.bin'}:errors.append('Private/binary asset: '+str(rel))
  if path.name in {'ARCHIVE_CATALOG.json','PROJECT_STATUS.json','connection.json','authorization.json'}:errors.append('Private operational record: '+str(rel))
  text=path.read_text(encoding='utf-8')
  if path.suffix=='.py':ast.parse(text,filename=str(rel))
  if path.name!='check_release.py':
   for pattern in (r'(?i)\b[a-z]:[\\/]',r'/root/',r'connect\.[a-z0-9.]+\.seetacloud\.com',r'\bgh[pousr]_[A-Za-z0-9]{30,}',r'github_pat_[A-Za-z0-9_]{30,}',r'(?m)^-----BEGIN (?:OPENSSH|RSA|EC) PRIVATE KEY-----'):
    if re.search(pattern,text):errors.append('Private path/credential marker: '+str(rel));break
  if path.suffix=='.md':
   for link in re.findall(r'\]\(([^)]+)\)',text):
    if '://' in link or link.startswith('#'):continue
    if not (path.parent/link.split('#')[0]).exists():errors.append('Broken link: '+str(rel)+' -> '+link)
 provenance=json.loads((ROOT/'provenance/source_export.json').read_text(encoding='utf-8'))
 for name,row in provenance['files'].items():
  if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=row['published_sha256']:errors.append('Export fingerprint changed: '+name)
 report={'status':'failed' if errors else 'passed','files':len(files),'bytes':sum(p.stat().st_size for p in files),'errors':errors}
 if a.report:a.report.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print(json.dumps(report,ensure_ascii=False,indent=2))
 if errors:raise SystemExit(1)

if __name__=='__main__':main()
