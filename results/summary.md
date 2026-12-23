# Four-second open-loop benchmark

Split | Model | Windows | ADE (m) | FDE (m)
---|---|---:|---:|---:
validation | base | 281 | 0.7698 | 2.0448
validation | velocity | 281 | 1.4591 | 3.4865
validation | epoch-1 | 281 | 0.6076 | 1.6063
validation | epoch-2 | 281 | 0.5690 | 1.4573
validation | epoch-3 | 281 | 0.5583 | 1.3795
test | base | 201 | 1.4337 | 4.6005
test | velocity | 201 | 0.8864 | 2.0782
test | epoch-3 | 201 | 0.5104 | 1.7007

Selected epoch-3 by validation ADE. Test ADE change (tuned minus base) -0.9233 m. Negative favors tuning.

Top-1 XY distances averaged over seeds 42 and 43. Windows overlap. Pretraining overlap is unknown. Offline research only.
