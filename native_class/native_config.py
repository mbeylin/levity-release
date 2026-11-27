from local import read
def point_config(base,hist):
    meta=read(hist/'history.json');p=meta['params']
    coordinates=hist/'primordial.json'
    if coordinates.exists():base=dict(base,**read(coordinates))
    return dict(base,h=meta['h'],omega_b=p['WB'],omega_cdm=p['WM']-p['WB'],Omega_Lambda=0.)
