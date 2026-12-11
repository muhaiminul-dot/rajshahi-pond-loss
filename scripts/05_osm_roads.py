import os, json, requests, time
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
log=open('08_roads.txt','w')
def p(*a): print(*a); print(*a,file=log); log.flush()
s,w,n,e=24.33,88.53,24.43,88.68
q=f'[out:json][timeout:180];way["highway"]({s},{w},{n},{e});out geom;'
for url in ['https://overpass-api.de/api/interpreter','https://overpass.kumi.systems/api/interpreter','https://overpass.private.coffee/api/interpreter','https://maps.mail.ru/osm/tools/overpass/api/interpreter']:
    try:
        r=requests.post(url,data={'data':q},timeout=300,headers={'User-Agent':'research-script/1.0'}); p(url,r.status_code,len(r.content),r.text[:200].replace('\n',' '))
        js=r.json()
        if 'elements' in js and js['elements']:
            json.dump(js,open('data/osm_roads.json','w')); p('saved ways',len(js['elements'])); break
    except Exception as ex: p('fail',url,str(ex)[:200]); time.sleep(5)
p('DONE')
