"""Download only the series used. Existing inputs must match the pinned hashes."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import struct
import urllib.request as u
import zipfile
import zlib
from regime_inputs import BASE

REV='4ee53dad6b81543c444d44282053def0d82d97b3'
SOFTWARE=f'https://raw.githubusercontent.com/ChristianKaltenecker/PerformanceEvolution_Website/{REV}/PerformanceEvolution_Data/'
URLS={name+'.csv':SOFTWARE+name+'/measurements.csv' for name in ('VP9','VP8','Opus','lrzip','HSQLDB')}
URLS['metro.zip']='https://archive.ics.uci.edu/static/public/791/metropt+3+dataset.zip'
URLS['ff.zip']='https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_daily_CSV.zip'
CARE_URL='https://zenodo.org/records/15846963/files/CARE_To_Compare.zip'
START,END=5503374137,5503439672
MANIFEST=Path(__file__).with_name('regime_sources.json')


def request(url,a=None,b=None):
    headers={} if a is None else {'Range':f'bytes={a}-{b}'}
    with u.urlopen(u.Request(url,headers=headers),timeout=100) as response:
        if a is not None:
            if response.status!=206 or response.headers['Content-Range']!=f'bytes {a}-{b}/{END+1}':
                raise IOError('The pinned CARE archive or range support has changed')
        return response.read()


class Tail(io.BytesIO):
    def tell(self):
        return super().tell()+START

    def seek(self,offset,whence=0):
        return super().seek(offset-(START if not whence else 0),whence)+START


def care(archive,filename):
    farm,item=filename[5:].split('_',1)
    if item.endswith('.gz'):item='datasets/'+item[:-3]
    info=archive.getinfo(f'CARE_To_Compare/Wind Farm {farm}/{item}')
    offset=info.header_offset
    chunk=request(CARE_URL,offset,min(END,offset+info.compress_size+512))
    pos=30+sum(struct.unpack_from('<HH',chunk,26))
    data=chunk[pos:pos+info.compress_size]
    if info.compress_type==zipfile.ZIP_DEFLATED:data=zlib.decompress(data,-15)
    if zlib.crc32(data)!=info.CRC:raise IOError(filename)
    return data


def main():
    BASE.mkdir(parents=True,exist_ok=True)
    archive=None
    for name,digest in json.loads(MANIFEST.read_bytes()).items():
        target=BASE/name
        packed=name.endswith('.gz')
        if target.exists():
            data=target.read_bytes()
            if packed:data=gzip.decompress(data)
        elif name in URLS:
            data=request(URLS[name])
        else:
            if archive is None:archive=zipfile.ZipFile(Tail(request(CARE_URL,START,END)))
            data=care(archive,name)
        if hashlib.sha256(data).hexdigest()!=digest:
            raise ValueError(f'{name} differs from the study snapshot. Keep the original data separate.')
        if not target.exists():
            target.write_bytes(gzip.compress(data,compresslevel=2) if packed else data)
        print(name,'OK')


if __name__=='__main__':main()
