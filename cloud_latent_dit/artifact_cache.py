"""Single-writer, crash-recoverable cache transactions with owned-only eviction."""
from contextlib import contextmanager
from pathlib import Path
import hashlib,json,os,shutil,time,uuid
from .contracts import atomic_json,digest


def checksum(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


class ArtifactCache:
    def __init__(self,root,max_bytes,reserve_bytes):
        self.root=Path(root).absolute()
        if self.root.is_symlink() or self.root.is_junction():raise ValueError('Cache root cannot be a link')
        self.root.mkdir(parents=True,exist_ok=True);self.root=self.root.resolve()
        self.max_bytes=int(max_bytes);self.reserve_bytes=int(reserve_bytes);self.depth=0
        if self.max_bytes<=0 or self.reserve_bytes<0:raise ValueError('Invalid cache quota')
        marker=self.root/'owner.json'
        if not marker.exists():
            if any(self.root.iterdir()):raise ValueError('Nonempty cache directory has no ownership marker')
            atomic_json(marker,{'owner':'cloud_latent_dit','uuid':uuid.uuid4().hex})
        record=json.loads(marker.read_text())
        if record['owner']!='cloud_latent_dit':raise ValueError('Cache ownership mismatch')
        self.owner=record['uuid'];self.index_path=self.root/'index.json';self.entries={}
        with self._locked():
            self._reload();self._recover()
            if self.owned_bytes>self.max_bytes:self._room(0)

    def _path(self,name):
        if Path(name).name!=name:raise ValueError('Unsafe cache entry')
        p=self.root/name
        if p.is_symlink() or p.is_junction() or p.resolve().parent!=self.root:raise ValueError('Cache path escapes owned root')
        return p

    @contextmanager
    def _locked(self):
        if self.depth:
            self.depth+=1
            try:yield
            finally:self.depth-=1
            return
        path=self._path('writer-'+self.owner+'.lock')
        with path.open('a+b') as f:
            if path.stat().st_size==0:f.write(b'0');f.flush()
            f.seek(0)
            if os.name=='nt':
                import msvcrt
                try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
                except OSError as exc:raise RuntimeError('Cache is busy in another process; run GPU/data jobs sequentially') from exc
            else:
                import fcntl
                fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            self.depth=1
            try:yield
            finally:
                self.depth=0;f.seek(0)
                if os.name=='nt':msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
                else:fcntl.flock(f.fileno(),fcntl.LOCK_UN)

    def _reload(self):self.entries=json.loads(self.index_path.read_text()) if self.index_path.exists() else {}

    def _transactions(self):
        for path in self.root.glob('txn-*.json'):
            if path.is_symlink() or path.is_junction():continue
            try:record=json.loads(path.read_text())
            except (OSError,ValueError):continue
            if record.get('owner')==self.owner:yield path,record

    @property
    def owned_bytes(self):
        paths={self._path(v['name']) for v in self.entries.values()}
        for _,r in self._transactions():
            paths.add(self._path(r['temporary']));paths.add(self._path(r['destination']))
        return sum(p.stat().st_size for p in paths if p.is_file())

    def _recover(self):
        changed=False
        for journal,r in list(self._transactions()):
            dest=self._path(r['destination']);temp=self._path(r['temporary']);code=r['code']
            if dest.name!=code+'.bin' or not temp.name.startswith(code+'.'):raise ValueError('Invalid owned cache transaction')
            if r['phase']=='ready' and dest.exists():
                if dest.stat().st_size!=r['bytes'] or checksum(dest)!=r['sha256']:raise ValueError('Incomplete committed cache artifact; preserve for inspection')
                self.entries[code]={'name':dest.name,'bytes':r['bytes'],'access':time.time()};changed=True
            if temp.exists():temp.unlink()
            if changed:atomic_json(self.index_path,self.entries)
            journal.unlink()
        if changed:atomic_json(self.index_path,self.entries)

    def _room(self,needed,except_key=None):
        if needed>self.max_bytes:raise OSError('Single artifact exceeds cache quota')
        while self.owned_bytes+needed>self.max_bytes or shutil.disk_usage(self.root).free-needed<self.reserve_bytes:
            choices=[(v['access'],k) for k,v in self.entries.items() if k!=except_key]
            if not choices:raise OSError('Cache quota or free-space reserve cannot be met')
            _,key=min(choices);entry=self.entries.pop(key);p=self._path(entry['name'])
            if p.exists():p.unlink()
        atomic_json(self.index_path,self.entries)

    def get_or_create(self,key,producer):
        with self._locked():
            self._reload();code=digest(key);dest=self._path(code+'.bin');old=self.entries.get(code)
            if old and dest.is_file() and dest.stat().st_size==old['bytes']:
                old['access']=time.time();return dest
            if old:
                self.entries.pop(code)
                if dest.exists():dest.unlink()
            if dest.exists():raise ValueError('Unowned cache filename collision')
            self._room(0);token=uuid.uuid4().hex;temporary=self._path(code+'.'+token+'.tmp');journal=self._path('txn-'+token+'.json')
            record={'owner':self.owner,'code':code,'temporary':temporary.name,'destination':dest.name,'phase':'producing'}
            atomic_json(journal,record);installed=False
            try:
                producer(temporary);size=temporary.stat().st_size
                if size<=0:raise ValueError('Empty cache artifact')
                if size>self.max_bytes:raise OSError('Single artifact exceeds cache quota')
                self._reload();self._room(0,code)
                record.update(phase='ready',bytes=size,sha256=checksum(temporary));atomic_json(journal,record)
                os.replace(temporary,dest);installed=True
                self._reload();self.entries[code]={'name':dest.name,'bytes':size,'access':time.time()}
                atomic_json(self.index_path,self.entries);journal.unlink()
            finally:
                if temporary.exists():temporary.unlink()
                if not installed and journal.exists():journal.unlink()
            return dest
