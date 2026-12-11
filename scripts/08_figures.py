import os, json, numpy as np, pandas as pd, rasterio, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch, FancyBboxPatch, Rectangle
from matplotlib import patheffects
from pyproj import Transformer
from scipy import ndimage
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); os.makedirs('figs',exist_ok=True)
plt.rcParams.update({'font.family':'Times New Roman','font.size':9,'axes.linewidth':0.8})
log=open('13_figures.txt','w')
def p(*a): print(*a); print(*a,file=log); log.flush()
def rd(f):
    with rasterio.open(f) as r: return r.read(1), r.transform, r.nodata
g=json.load(open('data/bnd.geojson'))['features'][0]['geometry']
t2=Transformer.from_crs(4326,32645,always_xy=True)
ring=np.array([t2.transform(*xy) for xy in g['coordinates'][0]])
_,TR,_=rd('maps/lulc2000.tif'); H,W=482,856
X0,Y1=TR.c,TR.f; EXT=[X0,X0+W*15,Y1-H*15,Y1]
inside=np.load('ref/inside.npy')
PROJ='Projection: WGS 84 / UTM zone 45N (EPSG:32645)'
def carto(ax,scale_km=2,loc='lr',arrow=True,proj=True):
    ax.set_xlim(EXT[0],EXT[1]); ax.set_ylim(EXT[2],EXT[3]); ax.set_aspect('equal')
    ax.plot(ring[:,0],ring[:,1],color='k',lw=0.7)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_linewidth(1.0)
    x0=EXT[0]+0.04*(EXT[1]-EXT[0]); y0=EXT[2]+0.06*(EXT[3]-EXT[2]); L=scale_km*1000
    for i in range(2):
        ax.add_patch(Rectangle((x0+i*L/2,y0),L/2,90,facecolor='k' if i==0 else 'w',edgecolor='k',lw=0.6,zorder=5))
    for v,lab in [(0,'0'),(L/2,f'{scale_km/2:g}'),(L,f'{scale_km:g} km')]:
        ax.text(x0+v,y0+160,lab,ha='center',va='bottom',fontsize=7,zorder=5,path_effects=[patheffects.withStroke(linewidth=2,foreground='w')])
    if arrow:
        xa=EXT[1]-0.05*(EXT[1]-EXT[0]); ya=EXT[3]-0.20*(EXT[3]-EXT[2])
        ax.annotate('N',xy=(xa,ya+900),xytext=(xa,ya),ha='center',fontsize=9,fontweight='bold',
                    arrowprops=dict(arrowstyle='-|>',color='k',lw=1.2),zorder=6,path_effects=[patheffects.withStroke(linewidth=2,foreground='w')])
    if proj: ax.text(EXT[1]-150,EXT[2]+120,PROJ,ha='right',va='bottom',fontsize=6,path_effects=[patheffects.withStroke(linewidth=2,foreground='w')])
CL=['#2166ac','#d7301f','#4dac26','#e6c47a']; NAMES=['Water','Built-up','Vegetation','Bare soil/sand']
cmap=ListedColormap(CL); norm=BoundaryNorm([-0.5,0.5,1.5,2.5,3.5],4)
def show(ax,M,title):
    A=np.ma.masked_where((M>3)|(~inside),M); ax.imshow(A,cmap=cmap,norm=norm,extent=EXT,interpolation='nearest'); ax.set_title(title,fontsize=10)
def save(fig,name): fig.savefig(f'figs/{name}.png',dpi=300,bbox_inches='tight'); plt.close(fig); p('saved',name)
r4=lambda c: np.select([c==1,c==2,(c==3)|(c==4),c==5],[0,1,2,3],255).astype(np.uint8)
L={k:r4(rd(f'gee/{f}.tif')[0]) for k,f in [('2000','cls2000_15m'),('2014','cls2014_15m'),('2024','cls2024_L9_15m'),('2024S2','cls2024_S2_15m')]}
# ---------- Fig 1 study area ----------

try:
    import ee; ee.Initialize(project='YOUR-EARTH-ENGINE-PROJECT')
    bd=ee.FeatureCollection('FAO/GAUL_SIMPLIFIED_500m/2015/level0').filter(ee.Filter.eq('ADM0_NAME','Bangladesh')).geometry().simplify(2000).getInfo()
    rj=ee.FeatureCollection('FAO/GAUL_SIMPLIFIED_500m/2015/level2').filter(ee.Filter.eq('ADM2_NAME','Rajshahi')).geometry().simplify(500).getInfo()
    json.dump({'bd':bd,'rj':rj},open('data/admin.json','w'))
except Exception as e: p('admin err',e); bd=rj=None
with rasterio.open('gee/img2024_S2_10m.tif') as r: im=r.read().astype(float)
rgb=np.dstack([im[0],im[1],im[2]])
for k in range(3):
    v=rgb[...,k]; lo,hi=np.percentile(v,2),np.percentile(v,98); rgb[...,k]=np.clip((v-lo)/(hi-lo),0,1)
fig=plt.figure(figsize=(7.2,4.6))
ax=fig.add_axes([0.0,0.0,0.74,1.0]); ax.imshow(rgb,extent=EXT)
wd=json.load(open('data/bnd.geojson'))
carto(ax,2)
ax.text(EXT[0]+300,EXT[3]-400,'Sentinel-2 false colour (NIR, red, green), Nov 2023 to Feb 2025',fontsize=7,va='top',path_effects=[patheffects.withStroke(linewidth=2,foreground='w')])
ax.legend(handles=[plt.Line2D([0],[0],color='k',lw=1,label='RCC boundary')],loc='lower right',bbox_to_anchor=(1,0.08),fontsize=7,frameon=True)
def polys(geo):
    if geo is None: return []
    if geo['type']=='GeometryCollection': return sum([polys(g_) for g_ in geo['geometries']],[])
    if geo['type'] not in ('Polygon','MultiPolygon'): return []
    cs=geo['coordinates'] if geo['type']=='MultiPolygon' else [geo['coordinates']]
    return [np.array(c[0]) for c in cs]
a2=fig.add_axes([0.755,0.42,0.24,0.56])
for pg in polys(bd): a2.fill(pg[:,0],pg[:,1],color='#dddddd',ec='k',lw=0.4)
for pg in polys(rj): a2.fill(pg[:,0],pg[:,1],color='#fdae61',ec='k',lw=0.4)
a2.plot(88.60,24.37,'r*',ms=8); a2.set_aspect('equal'); a2.set_xticks([]); a2.set_yticks([]); a2.set_title('Bangladesh',fontsize=8)
a2.annotate('N',xy=(92.3,26.4),xytext=(92.3,25.6),ha='center',fontsize=7,arrowprops=dict(arrowstyle='-|>',lw=0.8))
a2.text(88.9,24.6,'Rajshahi',fontsize=6)
a2.legend(handles=[Patch(fc='#fdae61',ec='k',label='Rajshahi district'),plt.Line2D([0],[0],marker='*',color='r',lw=0,label='Study area')],fontsize=6,loc='lower left')
a2.text(0.98,0.01,'WGS 84',transform=a2.transAxes,ha='right',fontsize=5)
a3=fig.add_axes([0.755,0.04,0.24,0.33])
dem,_,_=rd('gee/dem_15m.tif'); dm=np.ma.masked_where(~inside,dem)
imd=a3.imshow(dm,cmap='terrain',extent=EXT,vmin=np.percentile(dem[inside],2),vmax=np.percentile(dem[inside],98))
a3.plot(ring[:,0],ring[:,1],'k',lw=0.5); a3.set_xticks([]); a3.set_yticks([]); a3.set_title('Elevation (m)',fontsize=8)
cb=fig.colorbar(imd,ax=a3,orientation='horizontal',fraction=0.08,pad=0.03); cb.ax.tick_params(labelsize=6)
save(fig,'Fig1_study_area')
# ---------- Fig 3 LULC maps ----------
fig,axs=plt.subplots(2,2,figsize=(7.2,4.4))
for ax,(k,t) in zip(axs.ravel(),[('2000','(a) 2000, Landsat 7 (15 m)'),('2014','(b) 2014, Landsat 8 (15 m)'),('2024','(c) 2024, Landsat 9 (15 m)'),('2024S2','(d) 2024, Sentinel-2 aggregated to 15 m')]):
    show(ax,L[k],t); carto(ax,2)
fig.legend(handles=[Patch(fc=c,label=n) for c,n in zip(CL,NAMES)],loc='lower center',ncol=4,fontsize=8,frameon=False,bbox_to_anchor=(0.5,-0.02))
fig.subplots_adjust(wspace=0.03,hspace=0.12); save(fig,'Fig3_LULC_maps')
# ---------- Fig 4 accuracy / area-adjusted ----------
acc=pd.read_csv('res/accuracy_area_adjusted.csv'); chg=pd.read_csv('res/change_area_adjusted.csv')
fig,axs=plt.subplots(1,3,figsize=(7.2,2.6))
for ax,cls in zip(axs[:2],['Water','Built-up']):
    d=acc[(acc.cls==cls)&(acc['map'].astype(str)!='2024S2')]
    x=np.arange(len(d)); ax.bar(x-0.18,d.mapped_km2,0.36,color='#bbbbbb',label='Mapped (pixel count)')
    ax.bar(x+0.18,d.adj_km2,0.36,yerr=d.adj_ci95,capsize=3,color=CL[0] if cls=='Water' else CL[1],label='Area-adjusted (95% CI)')
    ax.set_xticks(x); ax.set_xticklabels(d.epoch.astype(str)); ax.set_ylabel('Area (km²)'); ax.set_title(f'({"a" if cls=="Water" else "b"}) {cls}',fontsize=10); ax.legend(fontsize=6,frameon=False)
d=acc[acc.cls.isin(['Water','Built-up'])]

ax=axs[2]; x=np.arange(4)
for j,(cls,col) in enumerate([('Water',CL[0]),('Built-up',CL[1])]):
    dd=d[d.cls==cls]; ax.scatter(x+(j-0.5)*0.2,dd.UA,marker='o',color=col,label=f'{cls} UA',zorder=3); ax.scatter(x+(j-0.5)*0.2,dd.PA,marker='^',facecolors='none',edgecolors=col,label=f'{cls} PA',zorder=3)
ax.set_xticks(x); ax.set_xticklabels(['L7 2000','L8 2014','L9 2024','S2 2024'],fontsize=7); ax.set_ylim(0,1.05); ax.set_ylabel('Accuracy'); ax.set_title("(c) User's and producer's accuracy",fontsize=10); ax.legend(fontsize=6,ncol=2,frameon=False,loc='lower left')
fig.tight_layout(); save(fig,'Fig4_accuracy_area')
# ---------- Fig 5 pond change ----------
jrc,_,_=rd('gee/jrc_occ_15m.tif'); lj,nj=ndimage.label(jrc>0,np.ones((3,3))); szj=ndimage.sum(jrc>0,lj,range(1,nj+1))
riverzone=ndimage.binary_dilation(lj==(np.argmax(szj)+1),iterations=4)
a,b=L['2000'],L['2024S2']
ch=np.zeros(a.shape,np.uint8)
ch[(a==0)&(b==0)]=1; ch[(a==0)&(b==1)]=2; ch[(a==0)&(b>=2)&(b<=3)]=3; ch[(a!=0)&(a<=3)&(b==0)]=4
ch[riverzone&(ch>0)]=ch[riverzone&(ch>0)]+4
ch[~inside]=0
cc=['#ffffff','#08519c','#e31a1c','#ff7f00','#41b6c4','#9ecae1','#fcbba1','#fdd0a2','#c7e9b4']
fig,axs=plt.subplots(1,2,figsize=(7.2,3.2),gridspec_kw={'width_ratios':[1.75,1]})
ax=axs[0]; ax.imshow(np.ma.masked_where(ch==0,ch),cmap=ListedColormap(cc),norm=BoundaryNorm(np.arange(-0.5,9.5),9),extent=EXT,interpolation='nearest')
ax.contour(riverzone[::-1],levels=[0.5],colors='grey',linewidths=0.4,extent=EXT)
carto(ax,2); ax.set_title('(a) Water change 2000 to 2024 (Landsat 7 vs Sentinel-2, 15 m)',fontsize=9)
zx0,zy0=661000,2696300; zw=2400
ax.add_patch(Rectangle((zx0,zy0),zw,zw*0.75,fill=False,ec='k',lw=1))
ax2=axs[1]; ax2.imshow(np.ma.masked_where(ch==0,ch),cmap=ListedColormap(cc),norm=BoundaryNorm(np.arange(-0.5,9.5),9),extent=EXT,interpolation='nearest')
ax2.plot(ring[:,0],ring[:,1],'k',lw=0.6); ax2.set_xlim(zx0,zx0+zw); ax2.set_ylim(zy0,zy0+zw*0.75); ax2.set_xticks([]); ax2.set_yticks([]); ax2.set_aspect('equal'); ax2.set_title('(b) Enlarged central city',fontsize=9)
ax2.add_patch(Rectangle((zx0+150,zy0+120),500,40,fc='k')); ax2.text(zx0+400,zy0+200,'500 m',ha='center',fontsize=7)
ax2.annotate('N',xy=(zx0+zw-150,zy0+zw*0.75-150),xytext=(zx0+zw-150,zy0+zw*0.75-550),ha='center',fontsize=8,arrowprops=dict(arrowstyle='-|>',lw=1))
labs=['Persistent pond water','Pond lost to built-up','Pond lost to vegetation or bare soil','New pond water','Persistent river water','River channel to built-up','River channel to sand bar or vegetation','New river water']
fig.legend(handles=[Patch(fc=cc[i+1],ec='k',lw=0.3,label=labs[i]) for i in range(8)],loc='lower center',ncol=4,fontsize=6.5,frameon=False,bbox_to_anchor=(0.5,-0.08))
fig.subplots_adjust(wspace=0.04); save(fig,'Fig5_water_change')
# ---------- Fig 6 drivers ----------
cv=pd.read_csv('res/cramers_v.csv')
nice={'slope':'Slope','dist_road':'Distance to road','dist_main_road':'Distance to main road','dist_river':'Distance to Padma','population':'Population','elevation':'Elevation','dist_built':'Distance to built-up','nbr_1':'Built-up neighbourhood'}
fig,axs=plt.subplots(1,2,figsize=(7.2,2.8),gridspec_kw={'width_ratios':[1,1.5]})
c2=cv.sort_values('cramers_v'); axs[0].barh([nice[x] for x in c2.driver],c2.cramers_v,color='#636363'); axs[0].set_xlabel("Cramér's V"); axs[0].set_title('(a) Association with pond fate',fontsize=10)
for _,r in cv[cv.driver.isin(['dist_road','dist_river','slope','population'])].iterrows():
    v=[float(x) for x in r.loss_share_by_quintile.split(';')]; axs[1].plot(range(1,len(v)+1),np.array(v)*100,marker='o',label=nice[r.driver])
axs[1].set_xlabel('Quintile of driver value (1 = lowest)'); axs[1].set_ylabel('Share of 2000 pond cells lost (%)'); axs[1].set_xticks(range(1,6)); axs[1].legend(fontsize=7,frameon=False); axs[1].set_title('(b) Pond loss by driver quintile',fontsize=10)
fig.tight_layout(); save(fig,'Fig6_drivers')
# ---------- Fig 7 model comparison ----------
mc=pd.read_csv('res/model_comparison.csv'); mc=mc[mc.model!='Markov'].set_index('model').loc[['RF','GBM','ANN','LR']]
full={'RF':'CA–RF','GBM':'CA–GBM','ANN':'CA–ANN','LR':'CA–LR'}
fig=plt.figure(figsize=(7.2,5.4)); gs=fig.add_gridspec(2,3,height_ratios=[1,1.35])
ax=fig.add_subplot(gs[0,0]); 
comp=mc[['Hits','Misses','WrongHits','FalseAlarms']]*225/1e6; left=np.zeros(4)
for col,cname in zip(['Hits','WrongHits','Misses','FalseAlarms'],['#1a9641','#fdae61','#d7191c','#2b83ba']):
    ax.barh([full[m] for m in comp.index],comp[col],left=left,color=cname,label={'WrongHits':'Wrong hits','FalseAlarms':'False alarms'}.get(col,col)); left+=comp[col].values
ax.set_xlabel('Area (km²)'); ax.legend(fontsize=6,frameon=False,loc='lower right'); ax.set_title('(a) Figure of merit components',fontsize=9)
ax=fig.add_subplot(gs[0,1]); x=np.arange(4)
ax.bar(x-0.2,mc.FoM,0.4,color='#1a9641',label='Figure of merit'); ax2_=ax.twinx(); ax2_.plot(x,mc.Kappa,'ko-',label='Kappa'); ax2_.set_ylim(0.45,0.56)
ax.set_xticks(x); ax.set_xticklabels([full[m] for m in mc.index],fontsize=7); ax.set_ylabel('Figure of merit'); ax2_.set_ylabel('Kappa'); ax.set_title('(b) Validation against 2024',fontsize=9)
ax.legend(loc='upper right',fontsize=6,frameon=False); ax2_.legend(loc='upper center',fontsize=6,frameon=False)
ax=fig.add_subplot(gs[0,2]); ax.bar(x-0.2,mc.AUC_water_loss,0.4,color=CL[0],label='Pond loss'); ax.bar(x+0.2,mc.AUC_new_builtup,0.4,color=CL[1],label='New built-up')
ax.axhline(0.5,color='grey',ls='--',lw=0.7); ax.set_ylim(0.4,0.9); ax.set_xticks(x); ax.set_xticklabels([full[m] for m in mc.index],fontsize=7); ax.set_ylabel('AUC'); ax.legend(fontsize=6,frameon=False); ax.set_title('(c) Transition potential AUC',fontsize=9)
S,_,_=rd('maps/sim2024_RF.tif'); O=L['2024']; S0=L['2014']
ev=np.zeros(O.shape,np.uint8); valid=(S<4)&inside
ev[valid&(O!=S0)&(S==O)]=1; ev[valid&(O!=S0)&(S==S0)]=2; ev[valid&(O==S0)&(S!=S0)]=3; ev[valid&(O!=S0)&(S!=S0)&(S!=O)]=4; ev[valid&(O==S0)&(S==S0)]=5
ax=fig.add_subplot(gs[1,:]); cev=['#ffffff','#1a9641','#d7191c','#2b83ba','#fdae61','#eeeeee']
ax.imshow(np.ma.masked_where(ev==0,ev),cmap=ListedColormap(cev),norm=BoundaryNorm(np.arange(-0.5,6.5),6),extent=EXT,interpolation='nearest')
carto(ax,2); ax.set_title('(d) CA–RF simulation of 2024 from 2014 compared with the Landsat 9 2024 map',fontsize=9)
ax.legend(handles=[Patch(fc=cev[i],ec='k',lw=0.3,label=l) for i,l in [(1,'Hit'),(2,'Miss'),(3,'False alarm'),(4,'Wrong hit'),(5,'Correct persistence')]],fontsize=7,loc='upper left',frameon=True)
fig.tight_layout(); save(fig,'Fig7_model_comparison')
# ---------- Fig 8 projections ----------
pj=pd.read_csv('res/area_projection_models_km2.csv',index_col=0)
agree,_,_=rd('maps/pondloss2048_model_agreement.tif')
fig=plt.figure(figsize=(7.2,5.6)); gs=fig.add_gridspec(2,2)
for i,(f,t) in enumerate([('lulc2048_BAU_RF','(a) CA–RF 2048, business as usual'),('lulc2048_WaterProtection_RF','(b) CA–RF 2048, pond protection')]):
    M,_,_=rd(f'maps/{f}.tif'); ax=fig.add_subplot(gs[0,i]); A=np.ma.masked_where((M>3)|(~inside),M); ax.imshow(A,cmap=cmap,norm=norm,extent=EXT,interpolation='nearest'); carto(ax,2,proj=(i==1)); ax.set_title(t,fontsize=9)
ax=fig.add_subplot(gs[1,0]); ag=np.where(agree==255,0,agree).astype(int)
pond24=np.zeros_like(inside); 
cag=['#ffffff','#c6dbef','#fdd49e','#fc8d59','#d7301f','#7f0000']
base=np.ma.masked_where(~inside,np.zeros(inside.shape)); ax.imshow(base,cmap=ListedColormap(['#f2f2f2']),extent=EXT)
M24=L['2024']; vis=np.where((M24==0)&inside&~riverzone,np.maximum(ag,0)+1,0)
ax.imshow(np.ma.masked_where(vis==0,vis),cmap=ListedColormap(cag),norm=BoundaryNorm(np.arange(-0.5,6.5),6),extent=EXT,interpolation='nearest')
carto(ax,2,proj=False); ax.set_title('(c) Number of models projecting loss of 2024 ponds by 2048',fontsize=9)
ax.legend(handles=[Patch(fc=cag[i+1],ec='k',lw=0.3,label=f'{i} of 4') for i in range(5)],fontsize=7,loc='upper left',title='Models',title_fontsize=7)
ax=fig.add_subplot(gs[1,1]); yrs=[2000,2014,2024,2034,2048]
cols={'RF':'#1a9641','GBM':'#7570b3','ANN':'#d95f02','LR':'#e7298a'}
for m,c in cols.items():
    v=[pj.loc[str(y) if y<=2024 else f'{y}_BAU_{m}','Ponds'] for y in yrs]; ax.plot(yrs,v,marker='o',color=c,label=f'{full[m]} BAU')
    v=[pj.loc[str(y) if y<=2024 else f'{y}_WaterProtection_{m}','Ponds'] for y in yrs]; ax.plot(yrs,v,ls='--',color=c,lw=0.8)
ax.plot([],[],'k--',lw=0.8,label='Pond protection'); ax.set_ylabel('Mapped pond area (km²)'); ax.set_xlabel('Year'); ax.legend(fontsize=6.5,frameon=False); ax.set_title('(d) Pond area trajectories by model',fontsize=9)
fig.legend(handles=[Patch(fc=c,label=n) for c,n in zip(CL,NAMES)],loc='upper center',ncol=4,fontsize=7,frameon=False,bbox_to_anchor=(0.5,0.53))
fig.tight_layout(rect=(0,0,1,1)); save(fig,'Fig8_projections')
# ---------- Supplementary ----------
fig,axs=plt.subplots(2,3,figsize=(7.2,3.6))
for ax,(f,t) in zip(axs.ravel(),[('lulc2034_BAU_RF','(a) CA–RF 2034'),('lulc2034_BAU_GBM','(b) CA–GBM 2034'),('lulc2034_BAU_ANN','(c) CA–ANN 2034'),('lulc2048_BAU_GBM','(d) CA–GBM 2048'),('lulc2048_BAU_ANN','(e) CA–ANN 2048'),('lulc2048_BAU_LR','(f) CA–LR 2048')]):
    M,_,_=rd(f'maps/{f}.tif'); show(ax,M,t); carto(ax,2,proj=False); ax.title.set_fontsize(8)
fig.legend(handles=[Patch(fc=c,label=n) for c,n in zip(CL,NAMES)],loc='lower center',ncol=4,fontsize=7,frameon=False,bbox_to_anchor=(0.5,-0.03))
fig.text(0.99,0.0,PROJ,ha='right',fontsize=6); fig.subplots_adjust(wspace=0.03,hspace=0.15); save(fig,'FigS2_other_model_maps')
fig,axs=plt.subplots(1,2,figsize=(7.2,2.4))
s10,_,_=rd('gee/cls2024_S2_10m.tif')
with rasterio.open('gee/cls2024_S2_10m.tif') as r: t10=r.transform
E10=[t10.c,t10.c+s10.shape[1]*10,t10.f-s10.shape[0]*10,t10.f]
for ax,(M,e,t) in zip(axs,[(L['2024'],EXT,'(a) Landsat 9, 15 m: water'),(s10,E10,'(b) Sentinel-2, 10 m: water')]):
    w=(M==0) if M is L['2024'] else (M==1)
    ax.imshow(np.ma.masked_where(~w,w),cmap=ListedColormap([CL[0]]),extent=e,interpolation='nearest'); carto(ax,2,proj=False); ax.set_title(t,fontsize=9)
fig.text(0.99,0.0,PROJ,ha='right',fontsize=6); fig.tight_layout(); save(fig,'FigS3_L9_vs_S2_water')
# workflow diagram
fig,ax=plt.subplots(figsize=(7.2,4.2)); ax.axis('off'); ax.set_xlim(0,10); ax.set_ylim(0,7)
def box(x,y,w,h,t,fc):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.05',fc=fc,ec='k',lw=0.7)); ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=7.5,wrap=True)
def arr(x1,y1,x2,y2): ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='-|>',lw=0.8))
cols_=['#deebf7','#e5f5e0','#fee6ce','#efedf5']
ax.text(1.6,6.75,'Data',ha='center',fontweight='bold'); ax.text(5,6.75,'Mapping and accuracy',ha='center',fontweight='bold'); ax.text(8.4,6.75,'Modelling',ha='center',fontweight='bold')
box(0.2,5.4,2.8,1.0,'Landsat 7, 8, 9 dry-season composites\n(Nov to Feb), pan-sharpened to 15 m',cols_[0])
box(0.2,4.1,2.8,1.0,'Sentinel-2 2024 composite (10 m)',cols_[0])
box(0.2,2.8,2.8,1.0,'WorldView-2 0.5 m (2010, 2025)\nreference imagery',cols_[0])
box(0.2,1.5,2.8,1.0,'Copernicus DEM, WorldPop,\nOpenStreetMap roads, JRC water',cols_[0])
box(3.6,5.4,2.8,1.0,'Seed labels from stable pixels and\nRandom Forest classification (4 classes)',cols_[1])
box(3.6,4.1,2.8,1.0,'Stratified random sample\n(430 points, 7 strata)',cols_[1])
box(3.6,2.8,2.8,1.0,"Error matrices, user's and producer's\naccuracy, area-adjusted estimates",cols_[1])
box(3.6,1.5,2.8,1.0,'Pond and river water change,\npond patches, driver association',cols_[1])
box(7.0,5.4,2.8,1.0,'Transition potential: ANN, RF,\nlogistic regression, gradient boosting',cols_[2])
box(7.0,4.1,2.8,1.0,'Markov demand and CA allocation\n(calibration 2000 to 2014)',cols_[2])
box(7.0,2.8,2.8,1.0,'Validation against 2024: figure of\nmerit, Kappa, QD, AD, null model, AUC',cols_[2])
box(7.0,1.5,2.8,1.0,'Projection to 2034 and 2048:\nbusiness as usual and pond protection',cols_[2])
box(3.6,0.2,6.2,0.9,'Model agreement map of pond loss and planning implications',cols_[3])
for y in [5.9,4.6]: arr(3.0,y,3.6,5.9 if y==5.9 else 4.6)
arr(3.0,3.3,3.6,3.3); arr(3.0,2.0,7.0,5.7)
for x,(y1,y2) in [(5.0,(5.4,5.1)),(5.0,(4.1,3.8)),(5.0,(2.8,2.5)),(8.4,(5.4,5.1)),(8.4,(4.1,3.8)),(8.4,(2.8,2.5)),(8.4,(1.5,1.1))]: arr(x,y1,x,y2)
arr(6.4,5.9,7.0,5.9); arr(6.4,2.0,7.0,4.4)
save(fig,'Fig2_workflow')
p('DONE')
