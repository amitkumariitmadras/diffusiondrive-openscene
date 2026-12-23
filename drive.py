"""Single GPU training, paired evaluation and portable inference."""
import json, os, sys, time, math
from pathlib import Path
import numpy as np
import torch
import cv2
import pyarrow.parquet as pq
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader, Dataset
from prepare import base, ROOT, DATA, sha, BASE, MODEL_REV, REV
from navsim.agents.diffusiondrive.transfuser_model_v2 import V2TransfuserModel
from navsim.agents.diffusiondrive.transfuser_config import TransfuserConfig

DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
REPORT=ROOT/'report'
SEEDS=(42,43)
cv2.setNumThreads(1)
torch.set_num_threads(2)

def write(p,x):
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(x,indent=2,allow_nan=False))
    t.replace(p)

def network(path):
    if path.suffix=='.safetensors':
        state=load_file(path)
    else:
        raw=torch.load(path,map_location='cpu',weights_only=True,mmap=True)['state_dict']
        state={k.removeprefix('agent._transfuser_model.'):v for k,v in raw.items()}
    anchor=state['_trajectory_head.plan_anchor']
    assert anchor.shape==(20,8,2)
    import io
    buf=io.BytesIO()
    np.save(buf,anchor.numpy())
    buf.seek(0)
    model=V2TransfuserModel(TransfuserConfig(plan_anchor_path=buf))
    model.load_state_dict(state,strict=True)
    for name,p in model.named_parameters():
        p.requires_grad_(name.startswith('_trajectory_head.') and name!='_trajectory_head.plan_anchor' and p.requires_grad)
    return model.to(DEVICE).eval()

def decode(r):
    im=cv2.imdecode(np.frombuffer(r['camera_png'],np.uint8),cv2.IMREAD_COLOR)
    return dict(camera_feature=torch.from_numpy(im[:,:,::-1].copy()).permute(2,0,1).float()/255,
                lidar_feature=torch.tensor(np.frombuffer(r['lidar_u8'],np.uint8).reshape(1,256,256),dtype=torch.float32)/5,
                status_feature=torch.tensor(r['status'],dtype=torch.float32)),torch.tensor(r['trajectory'],dtype=torch.float32)

class Windows(Dataset):
    def __init__(self,split,root=DATA):
        self.rows=[]
        for name,info in sorted(json.loads((root/'manifest.json').read_text()).items()):
            if name.startswith(split+'/'):
                p=root/name
                if sha(p)!=info['sha256']:
                    raise ValueError(name)
                self.rows.extend(pq.ParquetFile(p).read().to_pylist())
        if not self.rows:
            raise ValueError(split)
        print(split,len(self.rows))
    def __len__(self):
        return len(self.rows)
    def __getitem__(self,i):
        return decode(self.rows[i])

def batches(data,bs,shuffle=False):
    for x,y in DataLoader(data,batch_size=bs,shuffle=shuffle,num_workers=0):
        yield {k:v.to(DEVICE) for k,v in x.items()},y.to(DEVICE)

def train(action):
    epochs=int(os.getenv('EPOCHS',3))
    bs=int(os.getenv('BATCH',8))
    lr=float(os.getenv('LR','1e-5'))
    assert epochs>0 and bs>0 and 0<lr<1
    cfg=dict(epochs=epochs,batch=bs,lr=lr,manifest=sha(DATA/'manifest.json'),model=MODEL_REV)
    torch.manual_seed(42)
    model=network(base())
    model._trajectory_head.train()
    params=[p for p in model.parameters() if p.requires_grad]
    cfg.update(trainable=sum(p.numel() for p in params),total=sum(p.numel() for p in model.parameters()))
    print(cfg)
    opt=torch.optim.AdamW(params,lr=lr,weight_decay=.01)
    trainset=Windows('train')
    last=ROOT/'last.pt'
    history=[]
    if action=='resume':
        state=torch.load(last,weights_only=True,map_location='cpu')
        if state['config']!=cfg:
            raise ValueError("Resume with identical settings")
        history=state['history']
        write(ROOT/'training.json',dict(config=cfg,history=history))
        model._trajectory_head.load_state_dict(state['head'])
        opt.load_state_dict(state['opt'])
    elif action!='smoke' and (last.exists() or (ROOT/'scores.json').exists()):
        raise FileExistsError('Use resume or a fresh RUN')
    for e in range(len(history)+1,epochs+1):
        torch.manual_seed(42+e)
        start=time.monotonic()
        model._trajectory_head.train()
        total=count=0
        before=params[0].detach().clone()
        for step,(x,y) in enumerate(batches(trainset,bs,True),1):
            opt.zero_grad(set_to_none=True)
            loss=model(x,targets={'trajectory':y})['trajectory_loss']
            if not torch.isfinite(loss):
                raise ArithmeticError('Loss is not finite')
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            assert norm>0 and all(p.grad is None for p in model._backbone.parameters())
            opt.step()
            total+=loss.item()*len(y)
            count+=len(y)
            if step%10==1:
                print(e,step,total/count,'grad',norm.item())
            if action=='smoke' and step==2:
                assert not torch.equal(before,params[0])
                print('Two updates passed. Peak allocated GiB',torch.cuda.max_memory_allocated()/2**30)
                return
        if action=='smoke':
            raise ValueError("Need two batches, reduce BATCH")
        assert not torch.equal(before,params[0])
        history.append(dict(epoch=e,loss=total/count,seconds=time.monotonic()-start,
                            peak_GiB=torch.cuda.max_memory_allocated()/2**30))
        print(history[-1])
        tmp=ROOT/'epoch.tmp'
        save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},str(tmp))
        tmp.replace(ROOT/f'epoch-{e}.safetensors')
        torch.save(dict(config=cfg,history=history,head=model._trajectory_head.state_dict(),opt=opt.state_dict()),ROOT/'last.tmp')
        (ROOT/'last.tmp').replace(last)
        write(ROOT/'training.json',dict(config=cfg,history=history))

@torch.no_grad()
def evaluate(model,data,bs):
    results=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        pred=[]
        for x,y in batches(data,bs):
            if model is None:
                t=torch.arange(1,9,device=DEVICE)*.5
                out=x['status_feature'][:,None,4:6]*t[None,:,None]
            else:
                out=model(x)['trajectory'][...,:2]
            pred.append(out.cpu().numpy())
        results.append(np.concatenate(pred))
    preds=np.stack(results)
    truth=np.asarray([r['trajectory'] for r in data.rows])[:,:,:2]
    d=np.linalg.norm(preds-truth[None],axis=-1)
    if not np.isfinite(d).all():
        raise ArithmeticError("Invalid predictions")
    return dict(ADE_m=float(d.mean()),FDE_m=float(d[:,:,-1].mean()),
                ADE_by_seed_m={s:float(v.mean()) for s,v in zip(SEEDS,d)},
                **{f'L2_{i}s_m':float(d[:,:,2*i-1].mean()) for i in range(1,5)}),preds[0]

def plot(scores,history,data,preds):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    ax[0].plot([r['epoch'] for r in history],[r['loss'] for r in history],'o-',color='#046c76')
    ax[0].set(xlabel='Epoch',ylabel='Trajectory loss',title='Training')
    vals={k:v['ADE_m'] for k,v in scores['validation'].items() if k!='velocity'}
    bars=ax[1].bar(range(len(vals)),vals.values(),color=['#394360']+['#00877d']*(len(vals)-1))
    ax[1].bar_label(bars,fmt='%.3f',padding=2)
    ax[1].set_xticks(range(len(vals)),vals.keys(),rotation=25)
    ax[1].set(title='Validation · lower is better',ylabel='ADE (m)',ylim=(0,max(vals.values())*1.2+.01))
    fig.savefig(REPORT/'metrics.png',dpi=150)
    fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    truth=np.array([r['trajectory'] for r in data.rows])
    for ax,i in zip(axes.flat,np.linspace(0,len(data)-1,6,dtype=int)):
        for key,a,color in [('Recorded',truth,'#192647'),('Base',preds['base'],'#d86629'),('Tuned',preds[scores['selected']],'#00877d')]:
            xy=np.vstack(([0,0],a[i,:,:2]))
            ax.plot(*xy.T,'.-',label=key,color=color)
        ax.set(title=f'Test window {i}',xlabel='Forward (m)',ylabel='Left (m)')
        ax.axis('equal')
        ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.suptitle('Four-second trajectories · seed 42')
    fig.savefig(REPORT/'scenes.png',dpi=150)

def benchmark():
    run=json.loads((ROOT/'training.json').read_text())
    cfg=run['config']
    if len(run['history'])!=cfg['epochs'] or cfg['manifest']!=sha(DATA/'manifest.json'):
        raise ValueError("Complete training with the original data")
    REPORT.mkdir(exist_ok=True)
    paths={'base':base(),**{f'epoch-{i}':ROOT/f'epoch-{i}.safetensors' for i in range(1,cfg['epochs']+1)}}
    scores=dict(base_model=BASE,revision=MODEL_REV,data_revision=REV,seeds=SEEDS)
    table=['# Four-second open-loop benchmark','', 'Split | Model | Windows | ADE (m) | FDE (m)','---|---|---:|---:|---:']
    for split in ['validation','test']:
        data=Windows(split)
        scores[split]={}
        preds={}
        names=['base','velocity']+(list(paths)[1:] if split=='validation' else [scores['selected']])
        for name in names:
            m=None if name=='velocity' else network(paths[name])
            result,preds[name]=evaluate(m,data,cfg['batch'])
            del m
            scores[split][name]=result
            print(split,name,result)
            table.append(f"{split} | {name} | {len(data)} | {result['ADE_m']:.4f} | {result['FDE_m']:.4f}")
        if split=='validation':
            scores['selected']=min(names[2:],key=lambda n:scores[split][n]['ADE_m'])
    best=scores['selected']
    scores['test_delta_m']=scores['test'][best]['ADE_m']-scores['test']['base']['ADE_m']
    scores['weights_sha256']=sha(paths[best])
    table.extend(['',f"Selected {best} by validation ADE. Test ADE change (tuned minus base) {scores['test_delta_m']:+.4f} m. Negative favors tuning.",
                  '', 'Top-1 XY distances averaged over seeds 42 and 43. Windows overlap. Pretraining overlap is unknown. Offline research only.'])
    plot(scores,run['history'],data,preds)
    (REPORT/'summary.md').write_text('\n'.join(table)+'\n')
    write(ROOT/'scores.json',scores)

@torch.no_grad()
def infer(model_path,root):
    model=network(model_path)
    data=Windows('test',root)
    x,y=next(batches(data,1))
    torch.manual_seed(42)
    pred=model(x)['trajectory']
    assert pred.shape==(1,8,3) and torch.isfinite(pred).all()
    print(json.dumps(dict(token=data.rows[0]['token'],trajectory=pred[0].tolist())))

if __name__=='__main__':
    action=sys.argv[1]
    if action=='infer':
        infer(Path(sys.argv[2]),Path(sys.argv[3]))
    elif action=='benchmark':
        benchmark()
    elif action in ('train','resume','smoke'):
        train(action)
    else:
        raise ValueError(action)
