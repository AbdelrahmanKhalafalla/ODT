import os
import numpy as np
import pandas as pd

def build_scenario32_episodes(
    scenario_dir,
    converted_gps_csv,
    output_dir,
    seq_len=25,
    min_len=15,
    offline_pass_ratio=0.8,
):
  df = pd.read_csv(converted_gps_csv)

  # Detect the 64-beam power column name
  pwr_col = "unit1_pwr_60ghz" if "unit1_pwr_60ghz" in df.columns else "unit1_pwr1"

  # Sort vehicle passes cleanly
  unique_passes = sorted(df["seq_index"].unique())
  split_idx = int(len(unique_passes) * offline_pass_ratio)
  offline_passes = set(unique_passes[:split_idx])
  online_passes = set(unique_passes[split_idx:])

  print(f"Total vehicle passes: {len(unique_passes)}")
  print(f"Offline passes ({len(offline_passes)}): {sorted(offline_passes)}")
  print(f"Online passes  ({len(online_passes)}): {sorted(online_passes)}")

  offline_episodes = []
  online_episodes = []

  for seq_id, group in df.groupby("seq_index"):
    # Keep chronological order inside each vehicle pass
    group = group.sort_index().reset_index(drop=True)

    # Load 64-beam power vectors for this entire vehicle pass
    pwr_list = []
    for _, row in group.iterrows():
      pwr_path = os.path.join(scenario_dir, str(row[pwr_col]).lstrip("./"))
      pwr = np.loadtxt(pwr_path, dtype=np.float32)
      pwr_list.append(pwr)

    pwr_array = np.array(pwr_list, dtype=np.float32)  # shape: (N, 64)
    xy_array = group[["dx_meters", "dy_meters"]].to_numpy(dtype=np.float32)  # shape: (N, 2)

    # Slice the long pass (104-405 steps) into fixed-length episodes
    for start in range(0, len(group), seq_len):
      xy_chunk = xy_array[start : start + seq_len]
      pwr_chunk = pwr_array[start : start + seq_len]

      if len(xy_chunk) < min_len:
        continue

      episode = {
          "seq_index": int(seq_id),
          "xy_meters": xy_chunk,    # (T, 2)
          "beam_powers": pwr_chunk, # (T, 64)
      }

      if seq_id in offline_passes:
        offline_episodes.append(episode)
      else:
        online_episodes.append(episode)

  # Compute GPS normalization stats ONLY from offline episodes (no data leakage)
  all_offline_xy = np.concatenate([ep["xy_meters"] for ep in offline_episodes], axis=0)
  xy_mean = all_offline_xy.mean(axis=0)
  xy_std = all_offline_xy.std(axis=0) + 1e-8

  for ep in offline_episodes:
    ep["xy_norm"] = ((ep["xy_meters"] - xy_mean) / xy_std).astype(np.float32)
  for ep in online_episodes:
    ep["xy_norm"] = ((ep["xy_meters"] - xy_mean) / xy_std).astype(np.float32)

  os.makedirs(output_dir, exist_ok=True)
  np.save(os.path.join(output_dir, "sc32_offline_episodes.npy"), offline_episodes, allow_pickle=True)
  np.save(os.path.join(output_dir, "sc32_online_episodes.npy"), online_episodes, allow_pickle=True)
  np.savez(os.path.join(output_dir, "sc32_gps_stats.npz"), xy_mean=xy_mean, xy_std=xy_std)

  print(f"\nCreated {len(offline_episodes)} offline episodes and {len(online_episodes)} online episodes.")
  print(f"Sample episode shapes -> xy_norm: {offline_episodes[0]['xy_norm'].shape}, beam_powers: {offline_episodes[0]['beam_powers'].shape}")
  print(f"GPS Mean: {xy_mean} | GPS Std: {xy_std}")

if __name__ == "__main__":
  scenario_dir = r"C:\Users\Abdelrahman\Desktop\Thesis\scenario32"
  converted_gps_csv = r"C:\Users\Abdelrahman\Desktop\Thesis\ODT\converted_gps\scenario32_gps.csv"
  output_dir = r"C:\Users\Abdelrahman\Desktop\Thesis\processed_sc32"

  build_scenario32_episodes(
      scenario_dir=scenario_dir,
      converted_gps_csv=converted_gps_csv,
      output_dir=output_dir,
      seq_len=25,
      min_len=15,
      offline_pass_ratio=0.8,
  )
