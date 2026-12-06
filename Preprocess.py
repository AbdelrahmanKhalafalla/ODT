import os
import numpy as np
import pandas as pd

sc = "32"
def latlon_to_meters(lat1, lon1, lat2, lon2):
  """Converts the GPS coordinates of the mobile user (Unit 2) to meters

  relative to the base station (Unit 1).
  """
  lat1_rad = np.radians(lat1)

  x_cartesian = (lon2 - lon1) * 111320.0 * np.cos(lat1_rad)
  y_cartesian = (lat2 - lat1) * 110540.0
  return x_cartesian, y_cartesian


def convert_scenario_gps(scenario_dir, output_csv_path):
  csv_files = [f for f in os.listdir(scenario_dir) if f.endswith(".csv")]
  if not csv_files:
    raise FileNotFoundError(f"No CSV file found in {scenario_dir}")

  df = pd.read_csv(os.path.join(scenario_dir, csv_files[0]))

  unit2_col = "unit2_loc_cal" if "unit2_loc_cal" in df.columns else "unit2_loc"
  unit1_col = "unit1_loc"

  x_cartesian_list = []
  y_cartesian_list = []

  for _, row in df.iterrows():
    unit1_path = os.path.join(scenario_dir, str(row[unit1_col]).lstrip("./"))
    unit2_path = os.path.join(scenario_dir, str(row[unit2_col]).lstrip("./"))

    lat1, lon1 = np.loadtxt(unit1_path, dtype=np.float64)
    lat2, lon2 = np.loadtxt(unit2_path, dtype=np.float64)

    x_cart, y_cart = latlon_to_meters(lat1, lon1, lat2, lon2)
    x_cartesian_list.append(x_cart)
    y_cartesian_list.append(y_cart)

  # Unindented: runs once after all rows are processed
  df["dx_meters"] = np.round(x_cartesian_list, 4)
  df["dy_meters"] = np.round(y_cartesian_list, 4)

  os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
  df.to_csv(output_csv_path, index=False)
  print(f"Saved {len(df)} converted rows -> {output_csv_path}")


if __name__ == "__main__":
  # Update this path to the exact folder containing scenario31, scenario32, etc.
  base_data_dir = r"C:\Users\Abdelrahman\Desktop\Thesis"
  output_dir = r"C:\Users\Abdelrahman\Desktop\Thesis\converted_gps"



  for Sc in sc:
    sc_dir = os.path.join(base_data_dir, f"scenario{sc}")
    out_csv = os.path.join(output_dir, f"scenario{sc}_gps.csv")
    if os.path.exists(sc_dir):
      convert_scenario_gps(sc_dir, out_csv)
    else:
      print(f"Skipping scenario {sc} (folder not found at {sc_dir})")
