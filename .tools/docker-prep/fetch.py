import requests,hashlib,json,pathlib,concurrent.futures,sys,time
s=requests.Session()
s.trust_env=False
repo='pgasawa2/continual-learning-bench'
base='https://docker.1ms.run'
token=s.get(base+'/openapi/v1/auth/token',params={'service':'docker.1ms.run','scope':'repository:'+repo+':pull'},timeout=20).json()['token']
def get(blob):
 h=blob['digest'][7:]
 path=pathlib.Path(h)
 if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==h:return
 url=base+'/v2/'+repo+'/blobs/'+blob['digest']
 headers={'Authorization':'Bearer '+token}
 if blob['size']>1000000:headers['Range']='bytes=0-1048575'
 with s.get(url,headers=headers,stream=True,timeout=30) as r:
  print(h[:7],r.status_code,r.headers.get('Content-Range'),r.headers.get('Content-Length'),requests.utils.urlparse(r.url).hostname,flush=True)
  if r.status_code==200 and blob['size']<1000000:
   b=r.content
   assert hashlib.sha256(b).hexdigest()==h
   path.write_bytes(b)
d=json.load(open('amd64.json'))
with concurrent.futures.ThreadPoolExecutor(4) as pool:list(pool.map(get,[d['config'],*d['layers'][6:]]))
blob=d['layers'][7]
length=blob['size']
h=blob['digest'][7:]
url=base+'/v2/'+repo+'/blobs/'+blob['digest']
step=2**20
def chunk(i):
 start=i*step
 end=min(length,start+step)-1
 p=pathlib.Path('chunk-%03d'%i)
 if p.exists() and p.stat().st_size==end-start+1:return
 region=f'bytes={start}-{end}'
 for j in range(4):
  try:
   headers={'Authorization':'Bearer '+token,'Range':region}
   r=s.get(url,headers=headers,timeout=50)
   if r.status_code==206 and r.headers.get("Content-Range")==f'bytes {start}-{end}/{length}' and len(r.content)==end-start+1:
    p.write_bytes(r.content)
    print(i,end=' ',flush=True)
    return
  except requests.RequestException:pass
  time.sleep(2**j)
 raise RuntimeError(region)
indices=range((length+step-1)//step)
with concurrent.futures.ThreadPoolExecutor(6) as pool:list(pool.map(chunk,indices))
b=b''.join(pathlib.Path('chunk-%03d'%i).read_bytes() for i in indices)
assert hashlib.sha256(b).hexdigest()==h
pathlib.Path(h).write_bytes(b)
print('verified')
