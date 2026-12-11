# Stratified random reference sample on the 2000-2024 trajectory map, plus image chips for visual interpretation
import os, json, math, io, time, numpy as np, rasterio, requests, pandas as pd
from rasterio import features
from PIL import Image, ImageDraw, ImageFont
from pyproj import Transformer
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.makedirs('ref/chips',exist_ok=True); os.makedirs('ref/sheets',exist_ok=True)
log=open('02_refchips.txt','w')
def p(*a): print(*a); print(*a,file=log); log.flush()
def rd(f):
    with rasterio.open(f) as r: return r.read(1), r.profile, r.transform
# majority aggregation of the 10 m Sentinel-2 map to the 15 m grid (via 5 m sub-cells)
a10,_,_=rd('gee/cls2024_S2_10m.tif'); _,p15,_=rd('gee/cls2000_15m.tif')
a5=np.repeat(np.repeat(a10,2,0),2,1); H,W=p15['height'],p15['width']; a5=a5[:H*3,:W*3].reshape(H,3,W,3).transpose(0,2,1,3).reshape(H,W,9)
cnts=np.stack([(a5==k).sum(-1) for k in range(6)],-1); a15=cnts.argmax(-1).astype(np.uint8); mx=cnts.max(-1); tie=(cnts==mx[...,None]).sum(-1)>1; a15[tie]=a5[...,4][tie]
with rasterio.open('gee/cls2024_S2_15m.tif','w',**p15) as w: w.write(a15,1)
c00,prof,tr=rd('gee/cls2000_15m.tif'); c24,_,_=rd('gee/cls2024_S2_15m.tif')
g=json.load(open('data/bnd.geojson'))['features'][0]['geometry']
t2=Transformer.from_crs(4326,32645,always_xy=True)
gu={'type':'Polygon','coordinates':[[list(t2.transform(*xy)) for xy in ring] for ring in g['coordinates']]}
inside=features.rasterize([(gu,1)],out_shape=c00.shape,transform=tr).astype(bool)
np.save('ref/inside.npy',inside)
r4=lambda c: np.select([c==1,c==2,(c==3)|(c==4),c==5],[1,2,3,4],0)
a,b=r4(c00),r4(c24)
st=np.zeros(a.shape,np.uint8)
st[(a==1)&(b==1)]=1; st[(a==1)&(b==2)]=2; st[(a==1)&(b>=3)]=3; st[(a!=1)&(b==1)]=4
st[(a==2)&(b==2)]=5; st[(a>=3)&(b>=3)]=6; st[(st==0)&(a>0)&(b>0)]=7
st[~inside]=0
N={1:50,2:50,3:50,4:40,5:30,6:30,7:30}
rng=np.random.default_rng(2024); rows=[]
for s,n in N.items():
    idx=np.flatnonzero(st.ravel()==s); p('stratum',s,'pixels',len(idx))
    pick=rng.choice(idx,min(n,len(idx)),replace=False)
    for k in pick:
        i,j=divmod(int(k),a.shape[1]); x,y=rasterio.transform.xy(tr,i,j)
        rows.append(dict(stratum=s,row=i,col=j,x=x,y=y,map2000=int(a[i,j]),map2024=int(b[i,j])))
df=pd.DataFrame(rows).sample(frac=1,random_state=1).reset_index(drop=True); df['pid']=np.arange(1,len(df)+1)
tl=Transformer.from_crs(32645,4326,always_xy=True); df['lon'],df['lat']=tl.transform(df.x.values,df.y.values)
cnt={int(s):int((st==s).sum()) for s in N}; json.dump(cnt,open('ref/strata_counts.json','w'))
df.to_csv('ref/ref_points.csv',index=False); p('points',len(df))
# imagery chips
S=requests.Session(); S.headers['User-Agent']='Mozilla/5.0 research'
cfg=S.get('https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json',timeout=60).json()
rels=sorted([(v['itemTitle'].split('Wayback ')[-1].strip(')'),int(k),v.get('metadataLayerUrl','')) for k,v in cfg.items()])
p('wayback releases',len(rels),rels[0][:2],rels[-1][:2])
R14=rels[0]
def tile(z,x,y,rel=None):
    u=(f'https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/{rel}/{z}/{y}/{x}' if rel
       else f'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}')
    for k in range(3):
        try:
            r=S.get(u,timeout=60)
            if r.status_code==200: return Image.open(io.BytesIO(r.content)).convert('RGB')
        except Exception: time.sleep(2)
    return Image.new('RGB',(256,256),(80,0,0))
def hires(lon,lat,rel=None,z=18,half=45):
    n=2**z; xt=(lon+180)/360*n; yt=(1-math.asinh(math.tan(math.radians(lat)))/math.pi)/2*n
    mpp=156543.03392*math.cos(math.radians(lat))/n
    hp=half/mpp; x0,x1=int(math.floor(xt-hp/256)),int(math.floor(xt+hp/256)); y0,y1=int(math.floor(yt-hp/256)),int(math.floor(yt+hp/256))
    canvas=Image.new('RGB',((x1-x0+1)*256,(y1-y0+1)*256))
    for tx in range(x0,x1+1):
        for ty in range(y0,y1+1): canvas.paste(tile(z,tx,ty,rel),((tx-x0)*256,(ty-y0)*256))
    cx=(xt-x0)*256; cy=(yt-y0)*256
    im=canvas.crop((int(cx-hp),int(cy-hp),int(cx+hp),int(cy+hp))).resize((240,240))
    d=ImageDraw.Draw(im); b=7.5/mpp*240/(2*hp); d.rectangle([120-b,120-b,120+b,120+b],outline=(255,255,0),width=2)
    return im
def meta(rel_url,lon,lat):
    out=[]
    for lyr in range(0,24):
        try:
            r=S.get(f'{rel_url}/{lyr}/query',params=dict(geometry=f'{lon},{lat}',geometryType='esriGeometryPoint',inSR=4326,outFields='*',returnGeometry='false',f='json'),timeout=30).json()
            for f in r.get('features',[]):
                at=f['attributes']; out.append({k:at.get(k) for k in at if k.upper().startswith(('SRC_DATE','SRC_RES','SRC_DESC','NICE_DESC','SAMP_RES'))})
            if out: break
        except Exception: pass
    return out
lon0,lat0=float(df.lon.mean()),float(df.lat.mean())
p('meta 2014 release',R14[0],meta(R14[2],lon0,lat0))
p('meta latest release',rels[-1][0],meta(rels[-1][2],lon0,lat0))
RL=rels[-1]
# Landsat/S2 chips
def loadimg(f):
    with rasterio.open(f) as r: return r.read().astype(float), r.transform
L00,T00=loadimg('gee/img2000_15m.tif'); L14,T14=loadimg('gee/img2014_15m.tif'); S24,T24=loadimg('gee/img2024_S2_10m.tif')
def stretch(a):
    out=np.zeros(a.shape[1:]+(3,),np.uint8)
    for k in range(3):
        v=a[k]; lo,hi=np.nanpercentile(v,2),np.nanpercentile(v,98); out[...,k]=np.clip((v-lo)/(hi-lo+1e-9)*255,0,255)
    return out
FC={'2000':(stretch(L00[[0,1,2]]),T00,15),'2014':(stretch(L14[[0,1,2]]),T14,15),'2024':(stretch(S24[[0,1,2]]),T24,10)}
def mschip(key,x,y,half=105):
    arr,T,res=FC[key]; c,r=~T*(x,y); c,r=int(c),int(r); h=int(half/res)
    sub=arr[max(r-h,0):r+h+1,max(c-h,0):c+h+1]
    im=Image.fromarray(sub).resize((240,240),Image.NEAREST); d=ImageDraw.Draw(im)
    b=(7.5/half)*120; d.rectangle([120-b,120-b,120+b,120+b],outline=(255,255,0),width=2); return im
try: font=ImageFont.truetype('arial.ttf',18)
except Exception: font=ImageFont.load_default()
PER=6; cols=['Esri latest','Esri Wayback '+R14[0],'L7 2000 (15 m)','L8 2014 (15 m)','S2 2024 (10 m)']
for s0 in range(0,len(df),PER):
    sub=df.iloc[s0:s0+PER]; sheet=Image.new('RGB',(70+5*245,30+len(sub)*245),(255,255,255)); d=ImageDraw.Draw(sheet)
    for k,cn in enumerate(cols): d.text((70+k*245,5),cn,fill=(0,0,0),font=font)
    for i,(_,rw) in enumerate(sub.iterrows()):
        y0=30+i*245; d.text((5,y0+110),str(rw.pid),fill=(0,0,0),font=font)
        ims=[hires(rw.lon,rw.lat,None),hires(rw.lon,rw.lat,R14[1]),mschip('2000',rw.x,rw.y),mschip('2014',rw.x,rw.y),mschip('2024',rw.x,rw.y)]
        for k,im in enumerate(ims): sheet.paste(im,(70+k*245,y0))
    sheet.save(f'ref/sheets/sheet_{s0//PER+1:02d}.jpg',quality=85); p('sheet',s0//PER+1)
p('DONE')
