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
log=open('16_figfix2.txt','w')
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
riverzone=None
jrc,_,_=rd('gee/jrc_occ_15m.tif'); lj,nj=ndimage.label(jrc>0,np.ones((3,3))); szj=ndimage.sum(jrc>0,lj,range(1,nj+1))
riverzone=ndimage.binary_dilation(lj==(np.argmax(szj)+1),iterations=4)
full={'RF':'CA–RF','GBM':'CA–GBM','ANN':'CA–ANN','LR':'CA–LR'}
# ---------- Fig 8 projections ----------
pj=pd.read_csv('res/area_projection_models_km2.csv',index_col=0).T
agree,_,_=rd('maps/pondloss2048_model_agreement.tif')
fig=plt.figure(figsize=(7.2,6.0)); gs=fig.add_gridspec(2,2,hspace=0.32)
for i,(f,t) in enumerate([('lulc2048_BAU_RF','(a) CA–RF 2048, business as usual'),('lulc2048_WaterProtection_RF','(b) CA–RF 2048, pond protection')]):
    M,_,_=rd(f'maps/{f}.tif'); ax=fig.add_subplot(gs[0,i]); A=np.ma.masked_where((M>3)|(~inside),M); ax.imshow(A,cmap=cmap,norm=norm,extent=EXT,interpolation='nearest'); carto(ax,2,proj=(i==1)); ax.set_title(t,fontsize=9)
ax=fig.add_subplot(gs[1,0]); ag=np.where(agree==255,0,agree).astype(int)
pond24=np.zeros_like(inside); 
cag=['#ffffff','#c6dbef','#fdd49e','#fc8d59','#d7301f','#7f0000']
base=np.ma.masked_where(~inside,np.zeros(inside.shape)); ax.imshow(base,cmap=ListedColormap(['#f2f2f2']),extent=EXT)
M24=L['2024']; vis=np.where((M24==0)&inside&~riverzone,np.maximum(ag,0)+1,0)
ax.imshow(np.ma.masked_where(vis==0,vis),cmap=ListedColormap(cag),norm=BoundaryNorm(np.arange(-0.5,6.5),6),extent=EXT,interpolation='nearest')
carto(ax,2,proj=False); ax.set_title('(c) Models projecting loss of 2024 ponds by 2048',fontsize=9)
ax.legend(handles=[Patch(fc=cag[i+1],ec='k',lw=0.3,label=f'{i} of 4') for i in range(5)],fontsize=7,loc='upper left',title='Models',title_fontsize=7)
ax=fig.add_subplot(gs[1,1]); yrs=[2000,2014,2024,2034,2048]
cols={'RF':'#1a9641','GBM':'#7570b3','ANN':'#d95f02','LR':'#e7298a'}
for m,c in cols.items():
    v=[pj.loc[str(y) if y<=2024 else f'{y}_BAU_{m}','Ponds'] for y in yrs]; ax.plot(yrs,v,marker='o',color=c,label=f'{full[m]} BAU')
    v=[pj.loc[str(y) if y<=2024 else f'{y}_WaterProtection_{m}','Ponds'] for y in yrs]; ax.plot(yrs,v,ls='--',color=c,lw=0.8)
ax.plot([],[],'k--',lw=0.8,label='Pond protection'); ax.set_ylabel('Mapped pond area (km²)'); ax.set_xlabel('Year'); ax.legend(fontsize=6.5,frameon=False); ax.set_title('(d) Pond area trajectories by model',fontsize=9)
fig.legend(handles=[Patch(fc=c,label=n) for c,n in zip(CL,NAMES)],loc='center',ncol=4,fontsize=7,frameon=False,bbox_to_anchor=(0.5,0.515))
save(fig,'Fig8_projections')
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
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.05',fc=fc,ec='k',lw=0.7)); ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=7)
def arr(x1,y1,x2,y2): ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='-|>',lw=0.8))
cols_=['#deebf7','#e5f5e0','#fee6ce','#efedf5']
ax.text(1.6,6.75,'Data',ha='center',fontweight='bold'); ax.text(5,6.75,'Mapping and accuracy',ha='center',fontweight='bold'); ax.text(8.4,6.75,'Modelling',ha='center',fontweight='bold')
box(0.2,5.4,2.8,1.0,'Landsat 7, 8, 9 dry-season composites\n(Nov to Feb), pan-sharpened to 15 m',cols_[0])
box(0.2,4.1,2.8,1.0,'Sentinel-2 2024 composite (10 m)',cols_[0])
box(0.2,2.8,2.8,1.0,'WorldView-2 0.5 m (2010, 2025)\nreference imagery',cols_[0])
box(0.2,1.5,2.8,1.0,'Copernicus DEM, WorldPop,\nOpenStreetMap roads, JRC water',cols_[0])
box(3.6,5.4,2.8,1.0,'Seed labels from stable pixels;\nRandom Forest classification\n(water, built-up, vegetation, bare soil)',cols_[1])
box(3.6,4.1,2.8,1.0,'Stratified random sample\n(430 points, 7 strata)',cols_[1])
box(3.6,2.8,2.8,1.0,"Error matrices, user's and producer's\naccuracy, area-adjusted estimates",cols_[1])
box(3.6,1.5,2.8,1.0,'Pond and river water change,\npond patches, driver association',cols_[1])
box(7.0,5.4,2.8,1.0,'Transition potential:\nANN, RF, logistic regression,\ngradient boosting',cols_[2])
box(7.0,4.1,2.8,1.0,'Markov demand and CA allocation\n(calibration 2000 to 2014)',cols_[2])
box(7.0,2.8,2.8,1.0,'Validation against 2024:\nfigure of merit, Kappa, QD, AD,\nnull model, AUC',cols_[2])
box(7.0,1.5,2.8,1.0,'Projection to 2034 and 2048:\nbusiness as usual and pond protection',cols_[2])
box(3.6,0.2,6.2,0.9,'Model agreement map of pond loss and planning implications',cols_[3])
for y in [5.9,4.6]: arr(3.0,y,3.6,5.9 if y==5.9 else 4.6)
arr(3.0,3.3,3.6,3.3); arr(3.0,2.0,3.6,2.0)
for x,(y1,y2) in [(5.0,(5.4,5.1)),(5.0,(4.1,3.8)),(5.0,(2.8,2.5)),(8.4,(5.4,5.1)),(8.4,(4.1,3.8)),(8.4,(2.8,2.5)),(8.4,(1.5,1.1))]: arr(x,y1,x,y2)
arr(6.4,5.9,7.0,5.9); ax.plot([6.45,6.7,6.7],[2.0,2.0,5.65],color='k',lw=0.8); arr(6.7,5.65,7.0,5.65); ax.text(6.75,3.9,'drivers',rotation=90,fontsize=6.5,va='center')
save(fig,'Fig2_workflow')
p('DONE')
