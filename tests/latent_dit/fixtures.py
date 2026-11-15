from pathlib import Path
from datetime import datetime, timedelta, timezone
import h5py
import numpy as np


def make_frame(path, nominal='2026-06-01T00:00:00+00:00', sensor='3S', size=12, value=2, lut_value=277.25, invalid=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    t = datetime.fromisoformat(nominal)
    with h5py.File(path, 'w') as f:
        f.attrs['Satellite_Name'] = 'INSAT-3DS' if sensor == '3S' else 'INSAT-3DR'
        f.attrs['Acquisition_Start_Time'] = t.strftime('%d-%b-%YT%H:%M:%S')
        f.attrs['Acquisition_End_Time'] = (t + timedelta(minutes=27)).strftime('%d-%b-%YT%H:%M:%S')
        f.attrs['Nominal_Altitude(km)'] = 35786.
        f.create_dataset('X', data=633851. + (np.arange(size)-size//2)*4000.)
        f.create_dataset('Y', data=2231691. - (np.arange(size)-size//2)*4000.)
        d = f.create_dataset('Projection_Information', data=[0])
        for k, v in dict(grid_mapping_name='mercator', standard_parallel=17.75, longitude_of_projection_origin=77.25, semi_major_axis=6378137., semi_minor_axis=6356752.3142, false_easting=0., false_northing=0.).items(): d.attrs[k] = v
        for ch in ['TIR1', 'TIR2', 'WV']:
            counts = np.full((1,size,size), value, np.uint16)
            if invalid: counts[0,4,4] = 1023
            d = f.create_dataset('IMG_'+ch, data=counts)
            d.attrs['_FillValue'] = 1023
            lut = np.linspace(150.,350.,1024,dtype=np.float32)
            lut[value] = lut_value if ch == 'TIR1' else 250.
            lut[1023] = 999.
            d = f.create_dataset('IMG_'+ch+'_TEMP', data=lut)
            d.attrs['_FillValue'] = 999.
    return path


def sequence_files(root, start='2026-06-01T00:00:00+00:00', count=40, size=12):
    t = datetime.fromisoformat(start)
    paths=[]
    for i in range(count):
        stamp=t+timedelta(minutes=15*i)
        sensor='3S' if stamp.minute in (0,30) else '3R'
        name=sensor+'IMG_'+stamp.strftime('%d%b%Y_%H%M').upper()+'_L1C_ASIA_MER_V01R00.h5'
        paths.append(make_frame(Path(root)/name,stamp.isoformat(),sensor,size=size))
    return paths
