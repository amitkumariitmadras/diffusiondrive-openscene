# DiffusionDrive on OpenScene Mini

This repository trains the diffusion trajectory head of [DiffusionDrive](https://github.com/hustvl/DiffusionDrive) on OpenScene Mini. The camera and LiDAR backbone remains frozen. The model predicts eight ego poses over four seconds.

[Model weights](https://huggingface.co/amitkumariitm/DiffusionDrive-OpenScene-Mini-Head) · [Processed dataset](https://huggingface.co/datasets/amitkumariitm/DiffusionDrive-OpenScene-Mini-Head-data) · [Validation and test results](results/summary.md) · [Scores by seed](results/scores.json)

## Reference run

On 201 overlapping windows from one held-out drive, fine-tuning reduced average displacement error (ADE) by **64.40%** relative to the pretrained checkpoint. Final displacement error (FDE) fell by **63.03%**. Both metrics are in meters, and lower is better.

| Test model | ADE (m) | FDE (m) |
|---|---:|---:|
| Pretrained DiffusionDrive | 1.4337 | 4.6005 |
| Constant velocity | 0.8864 | 2.0782 |
| **Tuned, epoch 3** | **0.5104** | **1.7007** |

The run used 1,228 training windows and selected epoch 3 by the lowest validation ADE on 281 windows from another drive. The three training epochs took 42.34 seconds on one NVIDIA L40S, excluding preparation, checkpoint writes and evaluation. [Training history](results/training.json) records 4,950,338 trainable parameters out of 60,715,727.

![Training loss and validation ADE by epoch](results/metrics.png)

![Recorded, pretrained and fine-tuned trajectories for six held-out windows](results/scenes.png)

**Scope.** These results describe offline imitation on a small split. Overlap with the base model's training data is unknown. One test recording cannot establish performance on other routes, cities or real-world driving tasks.

## 1. Install without sudo

Use Linux x86-64 with Bash, curl and a recent NVIDIA driver compatible with CUDA 12.4 wheels. A CUDA compiler is unnecessary. Budget roughly 60 GB free persistent storage and 32 GB RAM for the four-shard trial. More shards require more disk and host RAM. Keep RUN on a filesystem visible to the compute node. Use a new directory for each experiment and repeat the exports in new shells.

```bash
export RUN="$HOME/dd-l40s-01"
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
df -h "$HOME"
bash run.sh setup
SHARDS=4 STRIDE=4 bash run.sh prepare
cat "$RUN/data/manifest.json"
```

Run preparation where CPU work and outbound downloads are permitted. It can be restarted with the same parameters. The default downloads about 21 GB of archives plus model and environment. It selects the first four pairs of camera and LiDAR shards. Use SHARDS=2 for a smaller trial or increase to 32 for the full Mini archive. STRIDE counts half-second frames. The converter keeps only needed files and retains downloaded archives in the HF cache. Do not change HF_HOME between preparation and GPU work. The default is inside RUN. Only the pinned OpenScene metadata is intended as pickle input.

The first roughly 15% of distinct recording IDs in archive index order are test, the next 15% validation and the remainder train, with at least one each. Segments sharing the timestamp and vehicle prefix stay together. Check config.json for exact assignments. The default has few test drives. Nearby routes, overlapping windows and unknown base-model pretraining overlap limit generalization claims.

### Run the published model without training

After setup, the following optional example downloads the verified release revisions and predicts the first test trajectory. You can skip raw data preparation for inference alone.

```bash
"$RUN/venv/bin/python" - <<'PYTHON'
import os
from huggingface_hub import snapshot_download
repo = "amitkumariitm/DiffusionDrive-OpenScene-Mini-Head"
root = os.environ["RUN"]
snapshot_download(repo, revision="842ef126cf679630a4143ca5d922d7ba2165b5e4",
                  allow_patterns=["model.safetensors"], local_dir=root+"/published/model")
snapshot_download(repo+"-data", repo_type="dataset", revision="ac1d6e0ef4307f9329541e45fe665e23af26b631",
                  allow_patterns=["manifest.json", "test/*.parquet"], local_dir=root+"/published/data")
PYTHON
bash run.sh infer "$RUN/published/model/model.safetensors" "$RUN/published/data"
```

## 2. Train and evaluate

Inside an allocation with one GPU visible, run these in order. Each stage starts a separate process.

```bash
nvidia-smi
bash run.sh smoke
BATCH=8 EPOCHS=3 LR=1e-5 bash run.sh train
bash run.sh benchmark
cat "$RUN/report/summary.md"
```

Alternatively submit all three stages from this directory with Slurm. Use your site's account, partition, QoS and GPU resource type. The launcher respects scheduler device visibility and runs offline after preparation.

```bash
export BATCH=8 EPOCHS=3 LR=1e-5
sbatch train.sbatch
```

The smoke test checks two optimizer updates and discards them. Lower BATCH to 4 or 2 if needed before training. Training starts from the 88.1 NAVSIM checkpoint, loads all weights strictly, and keeps the frozen encoder, detection and BEV modules in evaluation mode. Only originally trainable trajectory-head parameters update. The fixed 20 anchors come from the checkpoint. The objective is the upstream trajectory classification and regression loss across decoder layers. AdamW uses FP32, constant LR, 0.01 weight decay and gradient clipping at 1. No auxiliary map labels or separate ResNet download are required.

An epoch writes full epoch-N.safetensors and local last.pt optimizer state. After interruption use the same settings and RUN with bash run.sh resume, then bash run.sh benchmark. For Slurm submit STAGE=resume and STAGE=benchmark separately in order. Without a completed epoch rerun train. Do not load arbitrary last.pt files. Keep the same code, hardware and dependencies when resuming.

## 3. Interpret and reuse

The model chooses one trajectory per window. For each seed, compute Euclidean XY error against recorded poses every 0.5 s through 4 s. ADE averages eight distances and FDE uses the last. Scores average all windows and both seeds, 42 and 43. The velocity control extrapolates current local XY velocity. Validation ADE selects the best tuned epoch. Only that epoch, the base and velocity control are evaluated on test. A positive test_delta_m means tuning made ADE worse. Report it honestly. Avoid tuning against the test split.

Inspect training.json, scores.json, report/summary.md, report/metrics.png and report/scenes.png. The plots show optimization, validation and six evenly spaced test examples. Scores include 1–4 s errors and seed-level ADE. GPU memory is peak allocated by PyTorch. These offline metrics measure trajectory imitation. The authors' [88.1 PDMS](https://github.com/hustvl/DiffusionDrive) uses the official NAVSIM benchmark with maps and simulation. This smaller run computes no PDMS, collision rate or driving safety guarantee.

```bash
bash run.sh package
bash run.sh infer "$RUN/release/model/model.safetensors" "$RUN/release/dataset"
du -sh "$RUN/release/"*
```

Inference prints the first test token and eight [forward m, left m, yaw rad] poses. To reuse the published artifacts download both Hub snapshots and pass their corresponding paths to infer. The files use V2TransfuserModel state keys, without Lightning prefixes. Packaging includes the selected tuned weights even if base performs better.

## 4. Release to Hugging Face

Check dataset terms, imagery, model provenance and results first. Keep identifying imagery restricted. Use a personal write token through the interactive prompt on a trusted networked host. Never paste it into shell commands, code, chat or a Slurm file. Set an unused slug. The default namespace is the signed-in account.

```bash
bash run.sh login
export SLUG=DiffusionDrive-OpenScene-Mini-Head
bash run.sh upload
cat "$RUN/uploads.json"
```

Two new private repositories are created, SLUG-data for processed Parquet splits and SLUG for weights, scores and plots. Both include code and cards. No raw archives, training optimizer, credentials or home directories are copied. The script downloads the pinned revisions to temporary storage, checks SHA-256 for every staged file and runs offline inference. Re-run upload with identical settings after a partial failure, retaining uploads.json. Use bash run.sh verify to repeat verification. A collision with an existing untracked repo stops the upload. If you change the release, use a fresh experiment or preserve and move the old stage and ledger together and choose new names.

## Sources and terms

- [DiffusionDrive code](https://github.com/hustvl/DiffusionDrive/tree/9b52ed0ec06b073d82d6f392ab084c7b301c8681), Bencheng Liao et al., CVPR 2025. The bundled navsim subset retains LICENSE-DiffusionDrive. Changes remove unused nuPlan map dependencies, simplify config and disable redundant image initialization. Upstream attribution also includes NAVSIM and TransFuser.
- [HUST Vision Lab weights](https://huggingface.co/hustvl/DiffusionDrive/tree/8e3cc29cfdb5aa1a4c0818012f9a250d5153bc71) are marked Apache-2.0. Retain applicable notices and [license](https://www.apache.org/licenses/LICENSE-2.0) when redistributing modified weights.
- [OpenScene Mini](https://huggingface.co/datasets/OpenDriveLab/OpenScene/tree/a76f840b65e972bc45e56c2adced897498e9a026) from OpenDriveLab derives from Motional nuPlan. [OpenScene terms](https://github.com/OpenDriveLab/OpenScene#license-and-citation) include [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) and the [nuPlan noncommercial agreement](https://www.nuscenes.org/terms-of-use). The adapted dataset contains cropped, stitched camera PNGs, clipped LiDAR histograms, commands, motion state and local future poses. No unrestricted commercial use is implied.
