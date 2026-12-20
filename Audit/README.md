# DeepSense 6G Scenarios 31-34 -> Online Decision Transformer Pipeline
# Skeleton code for thesis: "Online Decision Transformer-Based Reinforcement Learning
# for Beam Tracking and User Localization in Dynamic 6G Network Environments"

Files:
  config.py          - all paths and hyperparameters in one place (EDIT THIS FIRST)
  deepsense_io.py    - raw file loading (mat v7 / v7.3 / json) for DeepSense layouts
  audit_dataset.py   - STEP 1: run first; prints a trust-but-verify summary per scenario
  preprocess.py      - STEP 2: GPS cleaning, power normalization, burst stitching, splits
  dataset.py         - PyTorch Dataset yielding (return-to-go, state, action) sequences
  models.py          - Decision Transformer backbone + supervised baseline head
  train_baseline.py  - STEP 3: supervised beam-classification baseline (top-k acc, dB loss)
  make_mock_data.py  - synthetic DeepSense-like data to smoke-test the whole pipeline

Run order (with mock data, to verify everything works):
  python make_mock_data.py
  python audit_dataset.py
  python preprocess.py
  python train_baseline.py --epochs 1

Then point config.py at your real combined dataset and repeat.

IMPORTANT: DeepSense file layouts vary slightly across scenarios (mat versions,
image storage as .mat arrays vs .jpg). deepsense_io.py has TODO markers where you
must verify names against your actual folders. audit_dataset.py will tell you
exactly what is missing.
