# TAXI-PRO MVP Results

- Drivers: {'train': 280, 'dev': 60, 'test': 60}
- Samples: train=7840, dev=1680, test=1680
- Types: 6

| Split | Type Global | Type Vote | Type EM | Type Linear | Type Oracle | Time Global RMSE | Time Trans RMSE | Time Mean RMSE | Time Ridge RMSE | Time Oracle RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 0.3629 | 0.4474 | 0.7684 | 0.7739 | 0.8265 | 0.3265 | 0.3237 | 0.3310 | 0.3195 | 0.2963 |
| dev | 0.3673 | 0.4560 | 0.7804 | 0.7881 | 0.8351 | 0.3500 | 0.3483 | 0.3562 | 0.3510 | 0.3254 |
| test | 0.3565 | 0.4488 | 0.7702 | 0.7673 | 0.8304 | 0.3182 | 0.3156 | 0.3230 | 0.3183 | 0.2885 |
