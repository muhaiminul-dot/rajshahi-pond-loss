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
log=open('15_figfix.txt','w')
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
jrc,_,_=rd('gee/jrc_occ_15m.tif')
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
fig.legend(handles=[Patch(fc=cc[i+1],ec='k',lw=0.3,label=labs[i]) for i in range(8)],loc='lower center',ncol=4,fontsize=6.5,frameon=False,bbox_to_anchor=(0.5,0.02))
fig.subplots_adjust(wspace=0.04,bottom=0.16); save(fig,'Fig5_water_change')
# ---------- Fig 7 model comparison ----------
mc=pd.read_csv('res/model_comparison.csv'); mc=mc[mc.model!='Markov'].set_index('model').loc[['RF','GBM','ANN','LR']]
full={'RF':'CA–RF','GBM':'CA–GBM','ANN':'CA–ANN','LR':'CA–LR'}; short={'RF':'RF','GBM':'GBM','ANN':'ANN','LR':'LR'}
fig=plt.figure(figsize=(7.2,5.4)); gs=fig.add_gridspec(2,3,height_ratios=[1,1.35])
ax=fig.add_subplot(gs[0,0]); 
comp=mc[['Hits','Misses','WrongHits','FalseAlarms']]*225/1e6; left=np.zeros(4)
for col,cname in zip(['Hits','WrongHits','Misses','FalseAlarms'],['#1a9641','#fdae61','#d7191c','#2b83ba']):
    ax.barh([short[m] for m in comp.index],comp[col],left=left,color=cname,label={'WrongHits':'Wrong hits','FalseAlarms':'False alarms'}.get(col,col)); left+=comp[col].values
ax.set_xlabel('Area (km²)'); ax.set_xlim(0,7.8); ax.legend(fontsize=6,frameon=True,loc='center right'); ax.set_title('(a) Figure of merit components',fontsize=9)
ax=fig.add_subplot(gs[0,1]); x=np.arange(4)
ax.bar(x-0.2,mc.FoM,0.4,color='#1a9641',label='Figure of merit'); ax2_=ax.twinx(); ax2_.plot(x,mc.Kappa,'ko-',label='Kappa'); ax2_.set_ylim(0.45,0.56)
ax.set_xticks(x); ax.set_xticklabels([short[m] for m in mc.index],fontsize=8); ax.set_ylabel('Figure of merit'); ax2_.set_ylabel('Kappa'); ax.set_title('(b) Validation against 2024',fontsize=9)
ax.set_ylim(0,0.16); h1,l1=ax.get_legend_handles_labels(); h2,l2=ax2_.get_legend_handles_labels(); ax.legend(h1+h2,l1+l2,loc='upper right',fontsize=6,frameon=False)
ax=fig.add_subplot(gs[0,2]); ax.bar(x-0.2,mc.AUC_water_loss,0.4,color=CL[0],label='Pond loss'); ax.bar(x+0.2,mc.AUC_new_builtup,0.4,color=CL[1],label='New built-up')
ax.axhline(0.5,color='grey',ls='--',lw=0.7); ax.set_ylim(0.4,0.9); ax.set_xticks(x); ax.set_xticklabels([short[m] for m in mc.index],fontsize=8); ax.set_ylabel('AUC'); ax.legend(fontsize=6,frameon=False); ax.set_title('(c) Transition potential AUC',fontsize=9)
S,_,_=rd('maps/sim2024_RF.tif'); O=L['2024']; S0=L['2014']
ev=np.zeros(O.shape,np.uint8); valid=(S<4)&inside
ev[valid&(O!=S0)&(S==O)]=1; ev[valid&(O!=S0)&(S==S0)]=2; ev[valid&(O==S0)&(S!=S0)]=3; ev[valid&(O!=S0)&(S!=S0)&(S!=O)]=4; ev[valid&(O==S0)&(S==S0)]=5
ax=fig.add_subplot(gs[1,:]); cev=['#ffffff','#1a9641','#d7191c','#2b83ba','#fdae61','#eeeeee']
ax.imshow(np.ma.masked_where(ev==0,ev),cmap=ListedColormap(cev),norm=BoundaryNorm(np.arange(-0.5,6.5),6),extent=EXT,interpolation='nearest')
carto(ax,2); ax.set_title('(d) CA–RF simulation of 2024 from 2014 compared with the Landsat 9 2024 map',fontsize=9)
ax.legend(handles=[Patch(fc=cev[i],ec='k',lw=0.3,label=l) for i,l in [(1,'Hit'),(2,'Miss'),(3,'False alarm'),(4,'Wrong hit'),(5,'Correct persistence')]],fontsize=7,loc='upper left',frameon=True)
fig.tight_layout(); save(fig,'Fig7_model_comparison')
p('DONE')
