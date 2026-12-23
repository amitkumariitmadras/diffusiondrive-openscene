"""Stage allowlisted files, create private repositories and verify pinned commits."""
import os, json, shutil, subprocess, sys, tempfile
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
from drive import ROOT, DATA, REPORT, BASE, MODEL_REV, REV, sha, write, infer

stage=ROOT/'release'
ledger=ROOT/'uploads.json'
terms="""Derived from [OpenScene v1.1 Mini](https://huggingface.co/datasets/OpenDriveLab/OpenScene)
by OpenDriveLab, based on [nuPlan](https://www.nuscenes.org/nuplan) by Motional.
The [source terms](https://github.com/OpenDriveLab/OpenScene#license-and-citation)
include [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
and the [nuPlan noncommercial agreement](https://www.nuscenes.org/terms-of-use).
Research only. Images may contain identifiable people and vehicles. No driving safety claims.
"""
def package():
    scores=json.loads((ROOT/'scores.json').read_text())
    weights=ROOT/(scores['selected']+'.safetensors')
    if sha(weights)!=scores['weights_sha256']:
        raise ValueError('Changed weights')
    if sha(DATA/'manifest.json')!=json.loads((ROOT/'training.json').read_text())['config']['manifest']:
        raise ValueError('Changed data')
    if stage.exists():
        raise FileExistsError("Release already staged. Use upload or verify, or move the stage aside for a new release.")
    temp=Path(tempfile.mkdtemp(dir=ROOT))
    model=temp/'model'
    data=temp/'dataset'
    model.mkdir()
    data.mkdir()
    shutil.copyfile(weights,model/'model.safetensors')
    shutil.copyfile('LICENSE-weights',model/'LICENSE')
    for p in [ROOT/'scores.json',ROOT/'training.json',REPORT/'metrics.png',REPORT/'scenes.png',REPORT/'summary.md']:
        shutil.copyfile(p,model/p.name)
    for name,info in json.loads((DATA/'manifest.json').read_text()).items():
        p=DATA/name
        assert p.resolve().is_relative_to(DATA.resolve()) and p.suffix=='.parquet' and sha(p)==info['sha256']
        (data/name).parent.mkdir(exist_ok=True)
        shutil.copyfile(p,data/name)
    for name in ['config.json','manifest.json']:
        shutil.copyfile(DATA/name,data/name)
    (data/'README.md').write_text("""---
license: cc-by-nc-sa-4.0
configs:
- config_name: default
  data_files:
  - split: train
    path: train/*.parquet
  - split: validation
    path: validation/*.parquet
  - split: test
    path: test/*.parquet
---
# OpenScene Mini trajectory windows

"""+terms+f"""
Source revision `{REV}`. See config.json for drive splits and stride. Each row has a log,
token, three cropped and stitched views in camera_png (1024 × 256), lidar_u8
(256 × 256 row-major clipped counts, divide by five), status (command, velocity,
acceleration), and trajectory (eight local x, y, yaw poses at 2 Hz in m and rad).
Inputs are transformed. Logs from one recording stay together. Windows overlap.
Use code/drive.py to decode. The source archives are excluded.
""")
    (model/'README.md').write_text(f"""---
base_model: {BASE}
tags:
- autonomous-driving
- diffusiondrive
---
# DiffusionDrive on OpenScene Mini

Fine-tuned the trajectory head of [DiffusionDrive](https://huggingface.co/{BASE}/tree/{MODEL_REV})
by HUST Vision Lab et al. The weights were modified by supervised training on OpenScene Mini. See LICENSE for the upstream Apache 2.0 terms. The perception backbone and anchors stayed fixed.
Full safetensors state dictionary with native model keys. Use code/run.sh infer
with this file and the matching processed dataset. See training.json and scores.json.

{terms}

{(REPORT/'summary.md').read_text()}

![Training and validation](metrics.png)

![Example test trajectories](scenes.png)
""")
    for folder in [model,data]:
        subprocess.run(['bash','code.sh',str(folder/'code')],check=True)
    temp.rename(stage)
    print(stage)

def hashes(folder):
    return {str(f.relative_to(folder)):sha(f) for f in folder.rglob('*') if f.is_file() and '.cache' not in f.parts}

def publish(action):
    state=json.loads(ledger.read_text()) if ledger.exists() else {}
    if not stage.exists():
        raise ValueError("Run package and review it first")
    api=HfApi()
    user=api.whoami()['name']
    ns=os.getenv('HF_NAMESPACE') or user
    slug=os.environ['SLUG']
    for kind in ('dataset','model'):
        repo=ns+'/'+slug+('-data' if kind=='dataset' else '')
        folder=stage/kind
        if kind not in state:
            if action!='upload':
                raise ValueError('No upload record')
            api.create_repo(repo,repo_type=kind,private=True,exist_ok=False)
            state[kind]=dict(repo=repo,hashes=hashes(folder))
            write(ledger,state)
        entry=state[kind]
        if repo!=entry['repo'] or entry['hashes']!=hashes(folder):
            raise ValueError('Release changed. Use original settings and files.')
        if 'revision' not in entry:
            if action!='upload' or not api.repo_info(repo,repo_type=kind).private:
                raise ValueError('Expected private repository and upload command')
            entry['revision']=api.upload_folder(repo_id=repo,repo_type=kind,folder_path=folder).oid
            write(ledger,state)
        print(repo,entry['revision'])
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        for kind,entry in state.items():
            target=Path(tmp)/kind
            snapshot_download(entry['repo'],repo_type=kind,revision=entry['revision'],
                              local_dir=target,max_workers=3)
            for name,digest in entry['hashes'].items():
                if sha(target/name)!=digest:
                    raise ValueError(name)
        subprocess.run([sys.executable,str(Path(tmp)/'model/code/drive.py'),'infer',
                       str(Path(tmp)/'model/model.safetensors'),str(Path(tmp)/'dataset')],
                       env=dict(os.environ,HF_HUB_OFFLINE='1'),check=True)
    print('Both releases verified',ledger)

if __name__=='__main__':
    if sys.argv[1]=='package':
        package()
    else:
        publish(sys.argv[1])
