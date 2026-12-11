import os, json, requests
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
S=requests.Session(); S.headers['User-Agent']='Mozilla/5.0 research'
cfg=S.get('https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json',timeout=60).json()
rels=sorted([(v['itemTitle'].split('Wayback ')[-1].strip(')'),int(k),v.get('metadataLayerUrl','')) for k,v in cfg.items()])
pts=[(88.60,24.37),(88.57,24.38),(88.63,24.38),(88.58,24.36),(88.62,24.395)]
out=open('05_wayback.txt','w'); seen={}
lyr_ok=None
for d,rid,url in rels:
    row=[d,rid]
    for lon,lat in pts:
        val=None
        for lyr in ([lyr_ok] if lyr_ok is not None else range(0,24)):
            try:
                r=S.get(f'{url}/{lyr}/query',params=dict(geometry=f'{lon},{lat}',geometryType='esriGeometryPoint',inSR=4326,outFields='SRC_DATE,SRC_RES,SRC_DESC',returnGeometry='false',f='json'),timeout=30).json()
                if r.get('features'):
                    a=r['features'][0]['attributes']; val=f"{a.get('SRC_DATE')}/{a.get('SRC_DESC')}/{a.get('SRC_RES')}"; lyr_ok=lyr; break
            except Exception as e: pass
        row.append(val)
    print(*row,file=out,sep='\t'); out.flush()
print('DONE',file=out)
