"""Download, checksum and safely extract the versioned research archive."""
import argparse, hashlib, json, shutil, urllib.request, zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--local-archive',type=Path,help='Use an already downloaded ZIP')
    ap.add_argument('--destination',type=Path,default=ROOT)
    a=ap.parse_args();spec=json.loads((ROOT/'archive_manifest.json').read_text())
    p=a.local_archive
    if p is None:
        folder=ROOT/'downloads';folder.mkdir(exist_ok=True);p=folder/spec['filename']
        if not p.exists() or sha(p)!=spec['sha256']:
            tmp=p.with_suffix('.download')
            with tmp.open('wb') as out:
                for part in spec.get('parts',[spec]):
                    local=folder/part['filename']
                    if not local.exists() or sha(local)!=part['sha256']:
                        req=urllib.request.Request(part['url'],headers={'User-Agent':'PriceRisk-Storage/1.0.2'})
                        with urllib.request.urlopen(req,timeout=120) as response,local.open('wb') as stream:shutil.copyfileobj(response,stream,1024*1024)
                    if sha(local)!=part['sha256']:raise ValueError('Part checksum mismatch: '+local.name)
                    with local.open('rb') as stream:shutil.copyfileobj(stream,out,1024*1024)
                    print('Verified '+local.name,flush=True)
            if sha(tmp)!=spec['sha256']:raise ValueError('Archive checksum mismatch')
            tmp.replace(p)
    if sha(p)!=spec['sha256']:raise ValueError('Archive checksum mismatch')
    dest=a.destination.resolve();dest.mkdir(parents=True,exist_ok=True)
    files={r['path']:r['sha256'] for r in json.loads((ROOT/'reference/research_files.json').read_text())}
    with zipfile.ZipFile(p) as z:
        assert set(z.namelist())==set(files),'Unexpected archive members'
        for name in z.namelist():
            target=(dest/name).resolve()
            if not target.is_relative_to(dest):raise ValueError('Unsafe archive member')
            if target.exists():
                if sha(target)==files[name]:continue
                raise FileExistsError(f'Local file differs: {target}')
            target.parent.mkdir(parents=True,exist_ok=True)
            with z.open(name) as src,target.open('wb') as out:shutil.copyfileobj(src,out)
            if sha(target)!=files[name]:raise ValueError('File checksum mismatch: '+name)
    print(f'Archive verified; {len(files)} research files available in {dest}')

if __name__=='__main__':main()
