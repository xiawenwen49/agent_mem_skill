import io, tarfile, gzip, hashlib, json
from pathlib import Path
manifest=Path("amd64.json").read_bytes()
assert hashlib.sha256(manifest).hexdigest()=="52937bd3f190685801b4dac31bd0fb64bb7afcb6cbbd3d9f95470fd39be70ab2"
m=json.loads(manifest)
def checked(blob):
 h=blob['digest'][7:]
 b=Path(h).read_bytes()
 assert len(b)==blob['size'] and hashlib.sha256(b).hexdigest()==h
 return b
c=checked(m['config'])
ids=json.loads(c)['rootfs']['diff_ids']
assert len(ids)==len(m['layers'])==9
names=[x[7:]+'.tar' for x in ids]
cfg=m['config']['digest'][7:]+'.json'
with tarfile.open('tablib-verified.tar','w') as out,tarfile.open('tablib.tar') as old:
 def add(name,b):
  info=tarfile.TarInfo(name)
  info.size=len(b)
  out.addfile(info,io.BytesIO(b))
 add(cfg,c)
 for i,member in enumerate(old):
  with old.extractfile(member) as f:
   assert hashlib.file_digest(f,'sha256').hexdigest()==ids[i][7:]
  with old.extractfile(member) as f:
   info=tarfile.TarInfo(names[i])
   info.size=member.size
   out.addfile(info,f)
 assert i==5
 for i in range(6,9):
  b=gzip.decompress(checked(m['layers'][i]))
  assert hashlib.sha256(b).hexdigest()==ids[i][7:]
  add(names[i],b)
 add("manifest.json",json.dumps([{"Config":cfg,"RepoTags":["pgasawa2/continual-learning-bench:tablib"],"Layers":names}]).encode())
print('Verified 9 layers and config',cfg)
