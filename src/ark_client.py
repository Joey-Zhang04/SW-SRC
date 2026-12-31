import os,json,urllib.request as http,urllib.error,time,concurrent.futures as cf,threading,hashlib,random,sys
from pathlib import Path
models={
    'DEEPSEEK':os.environ.get('DEEPSEEK_MODEL','DeepSeek-V4.1-flash'),
    'DOUBAO':os.environ.get('DOUBAO_MODEL','doubao-2.1-lite'),
}
url=os.environ.get('ARK_API_BASE','https://ark.cn-beijing.volces.com/api/v3/chat/completions')
def call(m,instruction,data,limit=256):
    payload=dict(model=models[m],messages=[dict(role='system',content=instruction),dict(role='user',content=json.dumps(data,ensure_ascii=False))],temperature=0,thinking={'type':'disabled'},max_tokens=limit)
    req=http.Request(url,data=json.dumps(payload).encode(),headers={'Authorization':'Bearer '+os.environ[m+'_API_KEY'],'Content-Type':'application/json'})
    with http.urlopen(req,timeout=60) as r:
        obj=json.load(r)
    raw=obj['choices'][0]['message']['content'].strip()
    return json.loads(raw.removeprefix('```json').removeprefix('```').removesuffix('```').strip()),obj['id']
def probe(m):
    t=time.time()
    try:
        v,_=call(m,'Return exactly {"ok":true} as JSON.',"ping",32)
        print(m, v=={"ok":True},round(time.time()-t,2))
    except urllib.error.HTTPError as e:
        print(m,e.code,json.load(e)['error']['code'])
    except Exception as e:print(m,type(e).__name__,str(getattr(e,"reason",""))[:90])
if __name__=='__main__' and sys.argv[1]=='probe':
    with cf.ThreadPoolExecutor(2) as pool:list(pool.map(probe,models))

lock=threading.Lock()
next_time={m:0 for m in models}
def cached(job):
    folder,m,inst,data,kind=job
    key=hashlib.sha256(json.dumps([models[m],inst,data],ensure_ascii=False).encode()).hexdigest()
    file=folder/(key+'.json')
    if file.exists():return json.loads(file.read_text())['output']
    for attempt in range(9):
        with lock:
            ts=max(next_time[m],time.monotonic())
            next_time[m]=ts+0.18
        time.sleep(max(0,ts-time.monotonic()))
        try:
            v,rid=call(m,inst,data,100)
            if kind=='slu':
                if type(v['intent']) is not int or not 0<=v['intent']<14 or not 0<=float(v['confidence'])<=1:raise ValueError()
            elif v['winner'] not in ['A','B','tie']:raise ValueError()
            tmp=file.with_suffix('.'+str(threading.get_ident())+'.tmp')
            tmp.write_text(json.dumps(dict(model=models[m],id=rid,output=v)))
            tmp.replace(file)
            return v
        except Exception as e:
            code=getattr(e,'code',type(e).__name__)
            if attempt in (2,6): print(m,code,'retry',attempt+1,flush=True)
            if code in (401,403) or attempt==8:raise RuntimeError(str(code)) from None
            time.sleep(min(40,2**attempt)+random.random())
def execute(tasks):
    unique=list(dict.fromkeys(tasks))
    print('unique',len(unique),flush=True)
    result={}
    with cf.ThreadPoolExecutor(20) as pool:
        futures={pool.submit(cached,job):job for job in unique}
        for i,f in enumerate(cf.as_completed(futures)):
            result[futures[f]]=f.result()
            if i%500==0:print('done',i+1,flush=True)
    return [result[t] for t in tasks]

