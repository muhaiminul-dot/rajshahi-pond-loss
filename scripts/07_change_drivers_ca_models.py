# Change analysis, pond metrics, driver association and CA-ANN simulation (15 m Landsat-consistent series)
import os, sys, time, json, numpy as np, pandas as pd, rasterio, requests
from rasterio import features
from scipy import ndimage, stats
from scipy.linalg import fractional_matrix_power
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); os.makedirs('res',exist_ok=True); os.makedirs('maps',exist_ok=True)
log=open('12_models.txt','w')
def p(*a): print(*a); print(*a,file=log); log.flush()
t0=time.time(); rng=np.random.default_rng(42)
def rd(f):
    with rasterio.open(f) as r: return r.read(1), r.profile
K=4; NAMES=['Water','Built-up','Vegetation','Bare soil']; PX=225/1e6  # km2 per 15 m cell
r4=lambda c: np.select([c==1,c==2,(c==3)|(c==4),c==5],[0,1,2,3],255).astype(np.uint8)
raw={}
for k,f in [('2000','cls2000_15m'),('2014','cls2014_15m'),('2024','cls2024_L9_15m'),('2024S2','cls2024_S2_15m')]:
    a,prof=rd(f'gee/{f}.tif'); raw[k]=r4(a)
s2_10,prof10=rd('gee/cls2024_S2_10m.tif')
inside=np.load('ref/inside.npy')
mask=inside.copy()
for k in raw: mask&=raw[k]<K
H,W=mask.shape; tr=prof['transform']
p('cells',int(mask.sum()),'area km2',round(mask.sum()*PX,2))
M00,M14,M24,M24S=raw['2000'],raw['2014'],raw['2024'],raw['2024S2']
def save(M,name,nod=255):
    pr=prof.copy(); pr.update(dtype='uint8',nodata=nod,compress='lzw',count=1)
    with rasterio.open(f'maps/{name}.tif','w',**pr) as w: w.write(np.where(mask,M,nod).astype(np.uint8),1)
for k,M in raw.items(): save(M,f'lulc{k}')
# ---- river vs ponds: river = water components connected to the largest water body (Padma) ----
st8=np.ones((3,3))
def split(M):
    w=(M==0)&mask; lab,n=ndimage.label(w,st8)
    if n==0: return w,w
    sz=ndimage.sum(w,lab,range(1,n+1)); big=np.argmax(sz)+1
    river=(lab==big)|np.isin(lab,np.flatnonzero(sz*PX>0.5)+1)
    return river, w&~river
area=pd.DataFrame({k:np.bincount(M[mask],minlength=K)*PX for k,M in raw.items()},index=NAMES)
riv={k:split(M) for k,M in raw.items()}
area.loc['  River (Padma)']=[riv[k][0].sum()*PX for k in raw]; area.loc['  Ponds and standing water']=[riv[k][1].sum()*PX for k in raw]
area.round(4).to_csv('res/area_km2.csv'); p(area.round(3))
# S2 native 10 m water (inside boundary)
with rasterio.open('gee/cls2024_S2_10m.tif') as r10: tr10=r10.transform
g=json.load(open('data/bnd.geojson'))['features'][0]['geometry']
from pyproj import Transformer
t2=Transformer.from_crs(4326,32645,always_xy=True)
gu={'type':'Polygon','coordinates':[[list(t2.transform(*xy)) for xy in ring] for ring in g['coordinates']]}
in10=features.rasterize([(gu,1)],out_shape=s2_10.shape,transform=tr10).astype(bool)
w10=(s2_10==1)&in10; lab10,n10=ndimage.label(w10,st8); sz10=ndimage.sum(w10,lab10,range(1,n10+1))
big10=np.argmax(sz10)+1; riv10=np.isin(lab10,[big10]+list(np.flatnonzero(sz10*1e-4>0.5)+1))
p('S2 10 m water km2',round(w10.sum()*1e-4,4),'river',round(riv10.sum()*1e-4,4),'ponds',round((w10&~riv10).sum()*1e-4,4))
# ---- pond patch metrics ----
rows=[]
def patches(pond,res,label):
    lab,n=ndimage.label(pond,st8); sz=ndimage.sum(pond,lab,range(1,n+1))*res*res if n else np.array([])
    cen=np.array(ndimage.center_of_mass(pond,lab,range(1,n+1)))*res if n else np.zeros((0,2))
    for mmu in [0,900]:
        keep=sz>=max(mmu,res*res); c=cen[keep]
        if len(c)>1:
            from scipy.spatial import cKDTree
            d,_=cKDTree(c).query(c,k=2); nn=d[:,1]
        else: nn=np.array([np.nan])
        rows.append(dict(map=label,mmu_m2=mmu,patches=int(keep.sum()),area_km2=sz[keep].sum()/1e6,mean_ha=sz[keep].mean()/1e4 if keep.any() else 0,
                         median_m2=np.median(sz[keep]) if keep.any() else 0,mean_nn_m=np.nanmean(nn),density_per_km2=keep.sum()/(mask.sum()*PX)))
for k in raw: patches(riv[k][1],15,k)
patches(w10&~riv10,10,'2024S2_10m')
pm=pd.DataFrame(rows); pm.to_csv('res/pond_patches.csv',index=False); p(pm.round(3))
# ---- transitions ----
def trans(A,B):
    T=np.zeros((K,K)); np.add.at(T,(A[mask],B[mask]),1); return T
for tag,A,B in [('2000_2014',M00,M14),('2014_2024',M14,M24),('2000_2024',M00,M24),('2000_2024S2',M00,M24S)]:
    pd.DataFrame(trans(A,B)*PX,index=NAMES,columns=NAMES).round(4).to_csv(f'res/transition_km2_{tag}.csv')
pond00=riv['2000'][1]
fate=pd.Series({NAMES[k]:((M24==k)&pond00).sum()*PX for k in range(K)}); fate['pond2000_total']=pond00.sum()*PX
fate14=pd.Series({NAMES[k]:((M14==k)&pond00).sum()*PX for k in range(K)})
pd.DataFrame({'pond2000_fate_2014':fate14,'pond2000_fate_2024':fate}).round(4).to_csv('res/pond_fate.csv'); p('pond fate 2024',fate.round(4).to_dict())
gainpond=riv['2024'][1]&~((M00==0)&mask); p('new standing water 2024 not water in 2000 km2',round(gainpond.sum()*PX,4))
# ---- drivers ----
def dist(b): return (ndimage.distance_transform_edt(~b)*15).astype('float32')
dem,_=rd('gee/dem_15m.tif'); dem=dem.astype('float32')
gy,gx=np.gradient(dem,15); slope=np.degrees(np.arctan(np.hypot(gx,gy))).astype('float32')
pop={y:rd(f'gee/pop{y}_15m.tif')[0].astype('float32') for y in (2000,2014,2020)}
for y in pop: pop[y][~np.isfinite(pop[y])|(pop[y]<0)]=0
# OSM roads (current network)
try:
    js=json.load(open('data/osm_roads.json'))
    tf=Transformer.from_crs(4326,32645,always_xy=True); allr=[]; mainr=[]
    for el in js['elements']:
        if 'geometry' not in el: continue
        line={'type':'LineString','coordinates':[tf.transform(pt['lon'],pt['lat']) for pt in el['geometry']]}
        allr.append((line,1))
        if el['tags'].get('highway') in ('motorway','trunk','primary','secondary','tertiary','motorway_link','trunk_link','primary_link','secondary_link','tertiary_link'): mainr.append((line,1))
    road=features.rasterize(allr,out_shape=(H,W),transform=tr,all_touched=True).astype(bool)
    mroad=features.rasterize(mainr,out_shape=(H,W),transform=tr,all_touched=True).astype(bool)
    p('OSM ways',len(allr),'main',len(mainr))
except Exception as e:
    p('roads ERR',e); road=np.zeros((H,W),bool); mroad=road
np.save('res/road.npy',road); np.save('res/mroad.npy',mroad)
river00=riv['2000'][0]
STATIC={'elevation':dem,'slope':slope,'dist_road':dist(road),'dist_main_road':dist(mroad),'dist_river':dist(river00)}
PYR={2000:2000,2014:2014,2024:2020}
def dyn(M,year):
    f={}; v=mask.astype('float32'); vs=ndimage.uniform_filter(v,5)
    for k in range(K): f[f'nbr_{k}']=ndimage.uniform_filter(((M==k)&mask).astype('float32'),5)/np.maximum(vs,1e-6)
    f['dist_built']=dist((M==1)&mask); f['dist_water']=dist((M==0)&mask); f['population']=pop[PYR.get(year,2020)]
    return f
# ---- Cramer's V: drivers vs fate of 2000 pond cells (persist / built-up / vegetation-bare) ----
D00={**STATIC,**dyn(M00,2000)}
outc=np.where(M24==0,0,np.where(M24==1,1,2))[pond00]
cv=[]
for n in ['dist_built','dist_road','dist_main_road','dist_river','elevation','slope','population','nbr_1']:
    v=D00[n][pond00]
    if n=='dist_built':  # distance from pond cell to nearest built-up cell in 2000
        pass
    q=pd.qcut(v,5,labels=False,duplicates='drop')
    tab=pd.crosstab(q,outc).values; chi2,pv,_,_=stats.chi2_contingency(tab)
    V=np.sqrt(chi2/(tab.sum()*(min(tab.shape)-1)))
    loss_by_q=[(outc[q==i]!=0).mean() for i in range(int(q.max())+1)]
    cv.append(dict(driver=n,cramers_v=V,chi2=chi2,p=pv,n=int(tab.sum()),loss_share_by_quintile=';'.join(f'{x:.2f}' for x in loss_by_q)))
cvd=pd.DataFrame(cv).sort_values('cramers_v',ascending=False); cvd.to_csv('res/cramers_v.csv',index=False); p(cvd.round(3))
# collinearity among drivers (Spearman, inside mask sample)
smp=rng.choice(np.flatnonzero(mask.ravel()),20000,replace=False)
cm=pd.DataFrame({n:D00[n].ravel()[smp] for n in ['dist_built','dist_water','dist_road','dist_main_road','dist_river','elevation','slope','population']}).corr('spearman')
cm.round(3).to_csv('res/driver_spearman.csv')
# ---- CA-ANN (river channel zone excluded: Padma channel and char dynamics are not urban encroachment) ----
jrc,_=rd('gee/jrc_occ_15m.tif'); lj,nj=ndimage.label(jrc>0,st8); szj=ndimage.sum(jrc>0,lj,range(1,nj+1))
riverzone=ndimage.binary_dilation(lj==(np.argmax(szj)+1),iterations=4); np.save('res/riverzone.npy',riverzone)
mask=mask&~riverzone; p('CA domain cells',int(mask.sum()),'km2',round(mask.sum()*PX,2))
idx=np.flatnonzero(mask.ravel())
FE=list(STATIC)+['population','dist_built','dist_water']+[f'nbr_{k}' for k in range(K)]+[f'cur_{k}' for k in range(K)]
def X(M,year,cells=idx):
    d=dyn(M,year); cols=[]
    for n in FE:
        if n.startswith('cur_'): cols.append((M.ravel()[cells]==int(n[-1])).astype('float32'))
        elif n in STATIC: cols.append(STATIC[n].ravel()[cells])
        else: cols.append(d[n].ravel()[cells])
    return np.column_stack(cols)
def make(kind):
    if kind=='ANN': return MLPClassifier(hidden_layer_sizes=(32,16),learning_rate_init=0.001,alpha=1e-4,max_iter=300,early_stopping=True,validation_fraction=0.2,random_state=42)
    if kind=='RF': return RandomForestClassifier(n_estimators=150,max_depth=18,min_samples_leaf=5,n_jobs=-1,random_state=42)
    if kind=='LR': return LogisticRegression(max_iter=2000,C=1.0)
    if kind=='GBM': return HistGradientBoostingClassifier(max_iter=300,learning_rate=0.08,max_leaf_nodes=31,random_state=42)
def train(pairs,kind,nch=40000,nst=40000):
    if kind=='Markov': return ('Markov',None)
    Xs,ys=[],[]
    for A,B,ya in pairs:
        a=A.ravel()[idx]; b=B.ravel()[idx]; ch=np.flatnonzero(a!=b); stc=np.flatnonzero(a==b)
        s=np.concatenate([rng.choice(ch,min(nch,ch.size),replace=False),rng.choice(stc,min(nst,stc.size),replace=False)])
        Xs.append(X(A,ya)[s]); ys.append(b[s])
    Xa=np.vstack(Xs); ya=np.concatenate(ys); sc=StandardScaler().fit(Xa)
    clf=make(kind); clf.fit(sc.transform(Xa),ya); p(kind,'trained'); return sc,clf
def annual(T,years):
    P=T/np.maximum(T.sum(1,keepdims=True),1); Pa=np.real(fractional_matrix_power(P,1/years)); Pa=np.clip(Pa,0,None)
    Pa[1]=0; Pa[1,1]=1; return Pa/Pa.sum(1,keepdims=True)
def proba(model,M,year):
    sc,clf=model; Pr=np.zeros((idx.size,K),'float32')
    if sc=='Markov': Pr[:]=1.0/K; return Pr
    Xm=sc.transform(X(M,year)); Pr[:,clf.classes_]=clf.predict_proba(Xm); return Pr
def allocate(M,Pr,demand,inertia,lock_extra=None):
    cur=M.ravel()[idx]; S=Pr.copy(); S[np.arange(idx.size),cur]+=inertia
    S*=(1+0.02*rng.standard_normal(S.shape).astype('float32'))
    lock=(cur==1) if lock_extra is None else ((cur==1)|lock_extra)
    lam=np.zeros(K,'float32'); target=np.round(demand).astype(int)
    for it in range(300):
        new=np.argmax(S+lam,1); new[lock]=cur[lock]; c=np.bincount(new,minlength=K); err=target-c
        if np.abs(err).max()<=max(20,0.0002*idx.size): break
        lam+=0.3*err/np.maximum(target,1)
    out=M.copy(); o=out.ravel(); o[idx]=new; return out
def simulate(M0,model,Pa,years,inertia,y0,lock=None,snaps=None):
    M=M0.copy(); d=np.bincount(M[mask],minlength=K).astype(float); out={}
    for y in range(years):
        d=d@Pa; M=allocate(M,proba(model,M,y0+y),d,inertia,lock)
        if snaps and (y+1) in snaps: out[snaps[y+1]]=M.copy()
    return out if snaps else M
def metrics(s0,sim,obs):
    s,pp,o=s0[mask],sim[mask],obs[mask]; oa=(pp==o).mean(); cmx=np.zeros((K,K)); np.add.at(cmx,(o,pp),1); n=cmx.sum()
    pe=(cmx.sum(0)*cmx.sum(1)).sum()/n**2; kap=(oa-pe)/(1-pe)
    A=((o!=s)&(pp==s)).sum(); B=((o!=s)&(pp!=s)&(pp==o)).sum(); C=((o!=s)&(pp!=s)&(pp!=o)).sum(); Dd=((o==s)&(pp!=s)).sum()
    qd=np.abs(cmx.sum(0)-cmx.sum(1)).sum()/2/n
    wl_obs=(s==0)&(o!=0); wl_sim=(s==0)&(pp!=0)
    return dict(OA=oa,Kappa=kap,FoM=B/(A+B+C+Dd),QD=qd,AD=(1-oa)-qd,Null_OA=(s==o).mean(),Hits=int(B),Misses=int(A),WrongHits=int(C),FalseAlarms=int(Dd),
                water_loss_obs_km2=wl_obs.sum()*PX,water_loss_sim_km2=wl_sim.sum()*PX,water_loss_hit_km2=(wl_obs&wl_sim).sum()*PX)
MODELS=['ANN','RF','LR','GBM','Markov']
PaA=annual(trans(M00,M14),14); Pa=annual(trans(M14,M24),10)
Pw=Pa.copy(); Pw[0,:]=0; Pw[0,0]=1; lockw=(M24.ravel()[idx]==0)
val=[]; aucs=[]; best_inert={}
w14=(M14.ravel()[idx]==0); lost=(M24.ravel()[idx]!=0)
for kind in MODELS:
    mA=train([(M00,M14,2000)],kind)
    if kind!='Markov':
        Pr=proba(mA,M14,2014); y=lost[w14]; sc_=1-Pr[w14,0]
        auc=roc_auc_score(y,sc_); Pb=proba(mA,M14,2014); yb=(M24.ravel()[idx]==1)&(M14.ravel()[idx]!=1)
        aucb=roc_auc_score(yb[M14.ravel()[idx]!=1],Pb[M14.ravel()[idx]!=1,1])
        aucs.append(dict(model=kind,AUC_water_loss=auc,AUC_new_builtup=aucb)); p(kind,'AUC water loss',round(auc,3),'AUC new built-up',round(aucb,3))
    best=(-1,None,None)
    for inertia in ([0.0] if kind=='Markov' else [0.1,0.3,0.5,0.8]):
        rng=np.random.default_rng(42)
        S=simulate(M14,mA,PaA,10,inertia,2014)
        m1=metrics(M14,S,M24); m1.update(model=kind,inertia=inertia)
        val.append(m1); p(kind,'inertia',inertia,'FoM',round(m1['FoM'],4),'Kappa',round(m1['Kappa'],4),'OA',round(m1['OA'],4),'QD',round(m1['QD'],4),'AD',round(m1['AD'],4))
        if m1['FoM']>best[0]: best=(m1['FoM'],inertia,S)
    best_inert[kind]=best[1]; save(best[2],f'sim2024_{kind}')
V=pd.DataFrame(val); V.to_csv('res/model_validation_all.csv',index=False)
Vb=V.loc[V.groupby('model').FoM.idxmax()].merge(pd.DataFrame(aucs),on='model',how='left'); Vb.to_csv('res/model_comparison.csv',index=False); p(Vb.round(3).to_string())
proj=pd.DataFrame({k:list(np.bincount(M[mask],minlength=K)*PX)+[split(M)[1].sum()*PX] for k,M in [('2000',M00),('2014',M14),('2024',M24)]},index=NAMES+['Ponds'])
pond24=riv['2024'][1]; lossmaps={}
for kind in MODELS:
    rng=np.random.default_rng(42)
    mP=train([(M00,M14,2000),(M14,M24,2014)],kind)
    for nm,P,lk in [('BAU',Pa,None),('WaterProtection',Pw,lockw)]:
        sn=simulate(M24,mP,P,24,best_inert[kind],2024,lk,snaps={10:'2034',24:'2048'})
        for yr,Mx in sn.items():
            save(Mx,f'lulc{yr}_{nm}_{kind}'); r_,pnd=split(Mx)
            proj[f'{yr}_{nm}_{kind}']=list(np.bincount(Mx[mask],minlength=K)*PX)+[pnd.sum()*PX]
            if nm=='BAU' and yr=='2048': lossmaps[kind]=pond24&(Mx!=0)&mask
        p(kind,nm,'done',round(time.time()-t0),'s')
proj.round(4).to_csv('res/area_projection_models_km2.csv'); p(proj.round(3).T.to_string())
votes=sum(lossmaps[k].astype(np.uint8) for k in ['ANN','RF','LR','GBM'])
save(np.where(pond24&mask,votes,0).astype(np.uint8),'pondloss2048_model_agreement',nod=255)
p('2024 pond km2',round((pond24&mask).sum()*PX,4),'lost by >=3 of 4 models',round((votes>=3).sum()*PX,4),'by all 4',round((votes==4).sum()*PX,4))
for k,v in lossmaps.items(): p(k,'2024 ponds lost by 2048 km2',round(v.sum()*PX,4))
p('DONE',round(time.time()-t0),'s')
