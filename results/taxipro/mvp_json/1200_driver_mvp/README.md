# TAXI-PRO MVP Results

- Drivers: {'train': 840, 'dev': 180, 'test': 180}
- Samples: train=23520, dev=5040, test=5040
- Types: 6

| Split | Type Global | Type Vote | Type EM | Type Linear | Type Oracle | Time Global RMSE | Time Trans RMSE | Time Mean RMSE | Time Ridge RMSE | Time Oracle RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 0.3673 | 0.3898 | 0.7725 | 0.7799 | 0.8318 | 0.3372 | 0.3349 | 0.3425 | 0.3330 | 0.3101 |
| dev | 0.3698 | 0.3944 | 0.7849 | 0.7869 | 0.8397 | 0.3136 | 0.3121 | 0.3185 | 0.3112 | 0.2850 |
| test | 0.3593 | 0.3794 | 0.7696 | 0.7714 | 0.8276 | 0.3407 | 0.3374 | 0.3460 | 0.3368 | 0.3112 |
