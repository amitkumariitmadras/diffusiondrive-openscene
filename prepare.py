"""Prepare lossless, model-ready OpenScene Mini windows, one file per log."""
import hashlib, io, json, os, pickle, tarfile
from pathlib import Path
from types import SimpleNamespace as Obj
import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pyquaternion import Quaternion
from huggingface_hub import hf_hub_download
from navsim.agents.diffusiondrive.transfuser_config import TransfuserConfig
from navsim.agents.diffusiondrive.transfuser_features import TransfuserFeatureBuilder

SOURCE = "OpenDriveLab/OpenScene"
REV = "a76f840b65e972bc45e56c2adced897498e9a026"
BASE = "hustvl/DiffusionDrive"
MODEL_REV = "8e3cc29cfdb5aa1a4c0818012f9a250d5153bc71"
ROOT = Path(os.environ["RUN"])
DATA = ROOT/"data"
builder = TransfuserFeatureBuilder(TransfuserConfig())

def sha(p):
    h = hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20), b''):
            h.update(b)
    return h.hexdigest()

def base():
    p = Path(hf_hub_download(BASE, "diffusiondrive_navsim_88p1_PDMS", revision=MODEL_REV))
    if sha(p) != "008ffc39cc6c57ff9007025217e601f408818afa036c0bae4e543907993a005b":
        raise ValueError("Unexpected upstream checkpoint digest")
    return p

def fetch(name):
    return Path(hf_hub_download(SOURCE, "openscene-v1.1/openscene_"+name,
                                repo_type="dataset", revision=REV))

def select(archive, wanted, directory):
    directory.mkdir(exist_ok=True,parents=True)
    missing = {n for n in wanted if not (directory/n).is_file()}
    if not missing:
        return
    with tarfile.open(fetch(archive),"r|gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            key = '/'.join(Path(member.name).parts[-(1 if archive.startswith('metadata') else 3):])
            if key in missing:
                p = directory/key
                if not p.resolve().is_relative_to(directory.resolve()):
                    raise ValueError(key)
                p.parent.mkdir(parents=True,exist_ok=True)
                tmp = p.with_suffix('.part')
                tmp.write_bytes(tar.extractfile(member).read())
                tmp.replace(p)
                missing.remove(key)
                if not missing:
                    return
    raise RuntimeError(f"Missing {len(missing)} files in {archive}: {sorted(missing)[:3]}")

class Metadata(pickle.Unpickler):
    def find_class(self, module, name):
        if (module,name) in {("numpy.core.multiarray","_reconstruct"),("numpy","ndarray"),
                             ("numpy","dtype"),("numpy.core.multiarray","scalar")}:
            return super().find_class(module,name)
        raise ValueError((module,name))

def lidar(p):
    with open(p,'rb') as f:
        info = {}
        for line in f:
            k,*v = line.decode('ascii').strip().split()
            info[k]=v
            if k=="DATA":
                break
        if info['DATA']!=['binary'] or info['FIELDS'][:3]!=['x','y','z'] or info['TYPE'][:3]!=['F']*3 or info['SIZE'][:3]!=['4']*3:
            raise ValueError(p)
        stride = sum(int(a)*int(b) for a,b in zip(info['SIZE'],info['COUNT']))
        return np.ndarray((int(info["POINTS"][0]),3),dtype='<f4',buffer=f.read(),strides=(stride,4)).T

def pose(frame):
    return [*frame['ego2global_translation'][:2],Quaternion(*frame['ego2global_rotation']).yaw_pitch_roll[0]]

def windows(frames,stride):
    for i in range(3,len(frames)-8,stride):
        f=frames[i]
        if not len(f['roadblock_ids']):
            continue
        seq=frames[i:i+9]
        if np.max(abs(np.diff([x['timestamp'] for x in seq])/1e6-.5))>.11:
            continue
        pos=np.asarray([pose(x) for x in seq],dtype=np.float64)
        h=pos[0,2]
        delta=pos[1:]-pos[0]
        c,s=np.cos(h),np.sin(h)
        delta[:,:2]=delta[:,:2] @ np.array([[c,-s],[s,c]])
        delta[:,2]=np.arctan2(np.sin(delta[:,2]),np.cos(delta[:,2]))
        cams={k.lower():v['data_path'] for k,v in f['cams'].items()}
        paths=[cams['cam_'+k] for k in ('l0','f0','r0')]
        status=np.r_[f['driving_command'],f['ego_dynamic_state']].astype('f')
        if status.shape!=(8,) or not np.isfinite(status).all() or not np.isfinite(delta).all():
            raise ValueError(f['token'])
        yield (f['token'],paths,f['lidar_path'],status,delta.astype('f'))

def row(sample,raw,log):
    token,paths,pc,status,target=sample
    cams=Obj(**{'cam_'+k:Obj(image=cv2.cvtColor(cv2.imread(str(raw/p)),cv2.COLOR_BGR2RGB))
                for k,p in zip(('l0','f0','r0'),paths)})
    obs=Obj(cameras=[cams],lidars=[Obj(lidar_pc=lidar(raw/pc))])
    rgb=builder._get_camera_feature(obs).permute(1,2,0).numpy()
    hist=builder._get_lidar_feature(obs).numpy()[0]
    ok,png=cv2.imencode('.png',np.rint(rgb[:,:,::-1]*255).astype('uint8'))
    if not ok or not hist.any():
        raise ValueError(token)
    return dict(token=token,log=log,camera_png=png.tobytes(),lidar_u8=np.rint(hist*5).astype('uint8').tobytes(),
                status=status.tolist(),trajectory=target.tolist())

def main():
    import torch
    torch.set_num_threads(1)
    base()
    n=int(os.getenv('SHARDS',4))
    stride=int(os.getenv('STRIDE',4))
    if not 2<=n<=32 or stride<1:
        raise ValueError("SHARDS must be 2..32, STRIDE >=1")
    index=json.loads(fetch('sensor_mini_0-31.json').read_text())
    groups=[index[f'openscene_sensor_mini_{i}'] for i in range(n)]
    logs=sum(groups,[])
    drives=list(dict.fromkeys(log.rsplit('_',2)[0] for log in logs))
    m=max(1,round(len(drives)*.15))
    if len(drives)<=2*m:
        raise ValueError("Need more drives")
    splits={log:('test' if log.rsplit('_',2)[0] in drives[:m] else
                 'validation' if log.rsplit('_',2)[0] in drives[m:2*m] else 'train') for log in logs}
    cfg=dict(source=SOURCE,revision=REV,shards=n,stride=stride,splits=splits)
    DATA.mkdir(exist_ok=True)
    config=DATA/'config.json'
    if config.exists() and json.loads(config.read_text())!=cfg:
        raise ValueError("Different split or settings. Start a fresh RUN")
    config.write_text(json.dumps(cfg,indent=2))
    raw=ROOT/'raw'
    select('metadata_mini.tgz',[x+'.pkl' for x in logs],raw)
    manifest={}
    for i,group in enumerate(groups):
        todo={}
        for log in group:
            dest=DATA/splits[log]/(log+'.parquet')
            if not dest.exists():
                with open(raw/(log+'.pkl'),'rb') as f:
                    todo[log]=list(windows(Metadata(f).load(),stride))
                if not todo[log]:
                    raise ValueError('No windows in '+log)
        samples=sum(todo.values(),[])
        for kind,paths in [('camera',[p for x in samples for p in x[1]]),('lidar',[x[2] for x in samples])]:
            select(f'sensor_mini_{kind}/openscene_sensor_mini_{kind}_{i}.tgz',paths,raw)
        for log in group:
            dest=DATA/splits[log]/(log+'.parquet')
            dest.parent.mkdir(exist_ok=True)
            if log in todo:
                tmp=dest.with_suffix('.part')
                with pq.ParquetWriter(tmp,pa.Table.from_pylist([row(todo[log][0],raw,log)]).schema,compression='zstd') as w:
                    for j in range(0,len(todo[log]),16):
                        w.write_table(pa.Table.from_pylist([row(x,raw,log) for x in todo[log][j:j+16]]))
                tmp.replace(dest)
            manifest[str(dest.relative_to(DATA))]=dict(rows=pq.ParquetFile(dest).metadata.num_rows,sha256=sha(dest))
            print(log,splits[log],manifest[str(dest.relative_to(DATA))])
    (DATA/'manifest.json').write_text(json.dumps(manifest,indent=2))

if __name__=='__main__':
    main()
