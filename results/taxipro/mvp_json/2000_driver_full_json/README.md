# TAXI-PRO MVP Results

- Drivers: {'train': 1400, 'dev': 300, 'test': 300}
- Samples: train=39200, dev=8400, test=8400
- Types: 6

| Split | Type Global | Type Vote | Type EM | Type Linear | Type Oracle | Time Global RMSE | Time Trans RMSE | Time Mean RMSE | Time Ridge RMSE | Time Oracle RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 0.3652 | 0.4054 | 0.7728 | 0.7805 | 0.8321 | 0.3343 | 0.3320 | 0.3394 | 0.3302 | 0.3060 |
| dev | 0.3605 | 0.4054 | 0.7661 | 0.7737 | 0.8269 | 0.3401 | 0.3381 | 0.3459 | 0.3377 | 0.3147 |
| test | 0.3689 | 0.4065 | 0.7658 | 0.7729 | 0.8299 | 0.3166 | 0.3140 | 0.3213 | 0.3136 | 0.2884 |
