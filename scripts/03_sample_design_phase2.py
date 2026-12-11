import os, json, math, io, time, numpy as np, rasterio, requests, pandas as pd
from PIL import Image, ImageDraw, ImageFont
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.makedirs('ref/sheets4',exist_ok=True)
log=open('10_refchips4.txt','w')
def p(*a): print(*a); print(*a,file=log); log.flush()
df0=pd.read_csv('ref/ref_points.csv')
import rasterio
from pyproj import Transformer
r4=lambda c: np.select([c==1,c==2,(c==3)|(c==4),c==5],[1,2,3,4],0)
with rasterio.open('gee/cls2000_15m.tif') as r: a=r4(r.read(1)); tr=r.transform
with rasterio.open('gee/cls2024_S2_15m.tif') as r: b=r4(r.read(1))
inside=np.load('ref/inside.npy')
st=np.zeros(a.shape,np.uint8)
st[(a==1)&(b==1)]=1; st[(a==1)&(b==2)]=2; st[(a==1)&(b>=3)]=3; st[(a!=1)&(b==1)]=4
st[(a==2)&(b==2)]=5; st[(a>=3)&(b>=3)]=6; st[(st==0)&(a>0)&(b>0)]=7
st[~inside]=0
used=set(zip(df0.row,df0.col)); rng=np.random.default_rng(777); rows=[]
for s_,n in {6:90,7:60}.items():
    idx=[k for k in np.flatnonzero(st.ravel()==s_) if divmod(int(k),a.shape[1]) not in used]
    for k in rng.choice(idx,n,replace=False):
        i,j=divmod(int(k),a.shape[1]); x,y=rasterio.transform.xy(tr,i,j)
        rows.append(dict(stratum=s_,row=i,col=j,x=x,y=y,map2000=int(a[i,j]),map2024=int(b[i,j])))
df=pd.DataFrame(rows).sample(frac=1,random_state=3).reset_index(drop=True); df['pid']=np.arange(281,281+len(df))
tl=Transformer.from_crs(32645,4326,always_xy=True); df['lon'],df['lat']=tl.transform(df.x.values,df.y.values)
df.to_csv('ref/ref_points_phase2.csv',index=False); p('phase2 points',len(df))
# imagery chips
S=requests.Session(); S.headers['User-Agent']='Mozilla/5.0 research'
cfg=S.get('https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json',timeout=60).json()
rels=sorted([(v['itemTitle'].split('Wayback ')[-1].strip(')'),int(k),v.get('metadataLayerUrl','')) for k,v in cfg.items()])
p('wayback releases',len(rels),rels[0][:2],rels[-1][:2])
R14=rels[0]; RL=rels[-1]; TM={}
def tile(z,x,y,rel=None):
    if rel:
        key=(rel,z,x,y)
        try:
            js=S.get(f'https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/MapServer/tilemap/{rel}/{z}/{y}/{x}',timeout=60).json()
            if js.get('select'): rel=js['select'][0]
        except Exception: pass
        u=f'https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/{rel}/{z}/{y}/{x}'
    else:
        u=f'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}'
    for k in range(3):
        try:
            r=S.get(u,timeout=60)
            if r.status_code==200 and r.content[:4]!=b'{"er': return Image.open(io.BytesIO(r.content)).convert('RGB')
            p('tile status',r.status_code,u) if k==2 else None
        except Exception as e: time.sleep(2)
    return Image.new('RGB',(256,256),(80,0,0))
def hires(lon,lat,rel=None,z=18,half=60):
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
def mschip(key,x,y,half=60):
    arr,T,res=FC[key]; c,r=~T*(x,y); c,r=int(c),int(r); h=int(half/res)
    sub=arr[max(r-h,0):r+h+1,max(c-h,0):c+h+1]
    im=Image.fromarray(sub).resize((240,240),Image.NEAREST); d=ImageDraw.Draw(im)
    b=(7.5/half)*120; d.rectangle([120-b,120-b,120+b,120+b],outline=(255,255,0),width=2); return im
try: font=ImageFont.truetype('arial.ttf',18)
except Exception: font=ImageFont.load_default()
PER=6; cols=['WV-2 Nov 2010','WV-2 Dec 2025','L7 2000 (15 m)','L8 2014 (15 m)','S2 2024 (10 m)']
for s0 in range(0,len(df),PER):
    sub=df.iloc[s0:s0+PER]; sheet=Image.new('RGB',(70+5*245,30+len(sub)*245),(255,255,255)); d=ImageDraw.Draw(sheet)
    for k,cn in enumerate(cols): d.text((70+k*245,5),cn,fill=(0,0,0),font=font)
    for i,(_,rw) in enumerate(sub.iterrows()):
        y0=30+i*245; d.text((5,y0+110),str(int(rw.pid)),fill=(0,0,0),font=font)
        ims=[hires(rw.lon,rw.lat,R14[1],z=17),hires(rw.lon,rw.lat,RL[1]),mschip('2000',rw.x,rw.y),mschip('2014',rw.x,rw.y),mschip('2024',rw.x,rw.y)]
        for k,im in enumerate(ims): sheet.paste(im,(70+k*245,y0))
    sheet.save(f'ref/sheets4/sheet_{s0//PER+1:02d}.jpg',quality=85); p('sheet',s0//PER+1)
p('DONE')
