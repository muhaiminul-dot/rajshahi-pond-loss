# Composites (sharpest free imagery per epoch), automatic seed labels, RF classification, downloads
import ee, os, json, requests, time
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.makedirs('gee', exist_ok=True)
ee.Initialize(project='YOUR-EARTH-ENGINE-PROJECT')
log=open('03_classify.txt','w')
def p(*a): print(*a); print(*a,file=log); log.flush()
CRS='EPSG:32645'; X0,Y1,X1,Y0=656460,2701200,669300,2693970
rect=ee.Geometry.Rectangle([X0,Y0,X1,Y1],ee.Projection(CRS),False)
bnd=ee.FeatureCollection([ee.Feature(ee.Geometry(json.load(open('data/bnd.geojson'))['features'][0]['geometry']))])
region=ee.Geometry.Rectangle([X0-300,Y0-300,X1+300,Y1+300],ee.Projection(CRS),False)
def dl(img,name,scale):
    tr=[scale,0,X0,0,-scale,Y1]; w=int((X1-X0)/scale); h=int((Y1-Y0)/scale)
    for k in range(4):
        try:
            url=img.getDownloadURL({'crs':CRS,'crs_transform':tr,'dimensions':f'{w}x{h}','format':'GEO_TIFF'})
            r=requests.get(url,timeout=600); r.raise_for_status()
            open(f'gee/{name}.tif','wb').write(r.content); p('saved',name,len(r.content)); return
        except Exception as e: p('retry',name,str(e)[:200]); time.sleep(5)
dry=ee.Filter.Or(ee.Filter.calendarRange(11,12,'month'),ee.Filter.calendarRange(1,2,'month'))
def lsr(img,bands):
    qa=img.select('QA_PIXEL'); m=qa.bitwiseAnd(0b11111).eq(0)  # fill, dilated cloud, cirrus, cloud, shadow
    return img.select(bands,['blue','green','red','nir','swir1','swir2']).multiply(0.0000275).add(-0.2).updateMask(m).resample('bilinear').copyProperties(img,['system:time_start'])
def toa_pan(img):
    m=img.select('QA_PIXEL').bitwiseAnd(0b11111).eq(0)
    return img.select('B8').updateMask(m)
def sfim(ms,pan):
    # Smoothing-filter-based intensity modulation: band30 * pan15 / lowpass(pan)
    proj15=ee.Projection(CRS).atScale(15)
    pan15=pan.reproject(proj15)
    low=pan15.reduceNeighborhood(ee.Reducer.mean(),ee.Kernel.square(1)).reproject(proj15)
    ms15=ms.reproject(proj15)
    return ms15.multiply(pan15.divide(low)).rename(ms.bandNames()), pan15
def landsat(sr_id,toa_id,bands,d0,d1,extra=None):
    srC=ee.ImageCollection(sr_id).filterBounds(region).filterDate(d0,d1).filter(dry)
    if extra: srC=srC.merge(ee.ImageCollection(extra[0]).filterBounds(region).filterDate(d0,d1).filter(dry))
    p(sr_id,d0,d1,'scenes',srC.size().getInfo())
    ms=srC.map(lambda i: lsr(i,bands)).median()
    panC=ee.ImageCollection(toa_id).filterBounds(region).filterDate(d0,d1).filter(dry)
    pan=panC.map(toa_pan).median()
    return sfim(ms,pan)
def feats(img,pan):
    ndvi=img.normalizedDifference(['nir','red']).rename('ndvi')
    mndwi=img.normalizedDifference(['green','swir1']).rename('mndwi')
    ndbi=img.normalizedDifference(['swir1','nir']).rename('ndbi')
    bsi=img.expression('((s+r)-(n+b))/((s+r)+(n+b))',{'s':img.select('swir1'),'r':img.select('red'),'n':img.select('nir'),'b':img.select('blue')}).rename('bsi')
    tex=pan.reduceNeighborhood(ee.Reducer.stdDev(),ee.Kernel.square(1)).rename('tex')
    sd=ndvi.reduceNeighborhood(ee.Reducer.stdDev(),ee.Kernel.square(1)).rename('ndvi_sd')
    return img.addBands([ndvi,mndwi,ndbi,bsi,tex,sd])
gaia=ee.Image('Tsinghua/FROM-GLC/GAIA/v10').unmask(0)
jrc=lambda y: ee.ImageCollection('JRC/GSW1_4/YearlyHistory').filter(ee.Filter.eq('year',y)).first().unmask(0)
wc=ee.ImageCollection('ESA/WorldCover/v200').first()
hansen=ee.Image('UMD/hansen/global_forest_change_2025_v1_13').select('treecover2000')
def labels(f,year,jy):
    nd=f.select('ndvi'); mw=f.select('mndwi'); nb=f.select('ndbi')
    built_ref=gaia.gte(2019-year) if year<2019 else gaia.gte(1)
    w=jrc(jy)
    water=w.eq(3).And(mw.gt(0.15)).Or(mw.gt(0.35).And(nd.lt(0.05)))
    built=built_ref.And(nd.lt(0.30)).And(mw.lt(0)).And(water.Not())
    treeref=hansen.gt(40) if year<2010 else wc.eq(10)
    tree=treeref.And(nd.gt(0.50)).And(built_ref.Not()).And(water.Not())
    cropref=hansen.lt(15) if year<2010 else wc.eq(40).Or(wc.eq(30))
    crop=cropref.And(nd.gt(0.30)).And(nd.lt(0.55)).And(built_ref.Not()).And(water.Not())
    bare=nd.lt(0.18).And(mw.lt(-0.05)).And(f.select('bsi').gt(0)).And(built_ref.Not()).And(w.eq(0))
    lab=ee.Image(0).where(bare,5).where(crop,4).where(tree,3).where(built,2).where(water,1)
    return lab.selfMask().rename('label')
NAMES=['water','built','tree','crop','bare']
def classify(f,year,jy,scale,tag):
    bands=f.bandNames()
    lab=labels(f,year,jy)
    cnt=lab.reduceRegion(ee.Reducer.frequencyHistogram(),region,scale,maxPixels=1e9).getInfo(); p(tag,'label pixels',cnt)
    smp=f.addBands(lab).stratifiedSample(numPoints=600,classBand='label',region=region,scale=scale,seed=7,geometries=False,tileScale=4)
    p(tag,'training',smp.aggregate_histogram('label').getInfo())
    rf=ee.Classifier.smileRandomForest(numberOfTrees=300,minLeafPopulation=2,bagFraction=0.632,seed=7).train(smp,'label',bands)
    ex=rf.explain().getInfo(); p(tag,'OOB error',ex.get('outOfBagErrorEstimate')); p(tag,'importance',ex.get('importance'))
    cls=f.classify(rf).rename('cls').toByte()
    return cls, lab
out={}
# 2000: Landsat 7 ETM+ (SLC-on), dry seasons 1999/2000 and 2000/2001
L7=['SR_B1','SR_B2','SR_B3','SR_B4','SR_B5','SR_B7']
ms00,pan00=landsat('LANDSAT/LE07/C02/T1_L2','LANDSAT/LE07/C02/T1_TOA',L7,'1999-11-01','2001-03-01')
f00=feats(ms00,pan00)
# 2014: Landsat 8 OLI, dry seasons 2013/14 and 2014/15
L8=['SR_B2','SR_B3','SR_B4','SR_B5','SR_B6','SR_B7']
ms14,pan14=landsat('LANDSAT/LC08/C02/T1_L2','LANDSAT/LC08/C02/T1_TOA',L8,'2013-11-01','2015-03-01')
f14=feats(ms14,pan14)
# 2024 Landsat 8/9 15 m (sensor-consistency check)
ms24L,pan24L=landsat('LANDSAT/LC09/C02/T1_L2','LANDSAT/LC09/C02/T1_TOA',L8,'2023-11-01','2025-03-01')
f24L=feats(ms24L,pan24L)
# 2024: Sentinel-2 MSI 10 m with Cloud Score+
csp=ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED')
s2=ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(region).filterDate('2023-11-01','2025-03-01').filter(dry).linkCollection(csp,['cs'])
p('S2 scenes',s2.size().getInfo())
proj10=ee.Projection(CRS).atScale(10)
s2m=s2.map(lambda i: i.updateMask(i.select('cs').gte(0.6)).select(['B2','B3','B4','B8','B11','B12'],['blue','green','red','nir','swir1','swir2']).divide(10000).resample('bilinear')).median()
s2m=s2m.reproject(proj10)
f24=feats(s2m,s2m.select('nir'))
c00,l00=classify(f00,2000,2000,15,'2000')
c14,l14=classify(f14,2014,2014,15,'2014')
c24,l24=classify(f24,2024,2021,10,'2024S2')
c24L,_=classify(f24L,2024,2021,15,'2024L9')
# 2024 S2 to 15 m grid by majority of 5 m sub-cells
for img,n,s in [(c00,'cls2000_15m',15),(c14,'cls2014_15m',15),(c24,'cls2024_S2_10m',10),(c24L,'cls2024_L9_15m',15),
                (l00.unmask(0).toByte(),'lab2000',15),(l14.unmask(0).toByte(),'lab2014',15),(l24.unmask(0).toByte(),'lab2024',10)]:
    dl(img,n,s)
def vis(f,n,s):
    dl(f.select(['nir','red','green','swir1']).multiply(10000).clamp(0,65535).toUint16(),n,s)
vis(f00,'img2000_15m',15); vis(f14,'img2014_15m',15); vis(f24,'img2024_S2_10m',10); vis(f24L,'img2024_L9_15m',15)
dl(f00.select('tex').multiply(10000).toUint16(),'pan2000_15m',15)
# ancillary
dl(ee.ImageCollection('COPERNICUS/DEM/GLO30').filterBounds(region).select('DEM').map(lambda i: i.resample('bilinear')).mosaic().toFloat(),'dem_15m',15)
for y in [2000,2014,2020]:
    dl(ee.ImageCollection('WorldPop/GP/100m/pop').filter(ee.Filter.eq('country','BGD')).filter(ee.Filter.eq('year',y)).first().resample('bilinear').toFloat(),f'pop{y}_15m',15)
dl(ee.Image('JRC/GSW1_4/GlobalSurfaceWater').select('occurrence').unmask(0).toByte(),'jrc_occ_15m',15)
dl(gaia.toByte(),'gaia_15m',15)
p('DONE')
