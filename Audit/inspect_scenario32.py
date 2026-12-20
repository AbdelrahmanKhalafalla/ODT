import pandas as pd, json
m = pd.read_csv(r"C:\Users\Abdelrahman\Desktop\Thesis\combined_deepsense\scenario32\manifest.csv")
print(m.columns.tolist()); print(m.head(3))
print(open(r"C:\Users\Abdelrahman\Desktop\Thesis\combined_deepsense\scenario32\unit1_bs_location.json").read()[:300])
print(open(r"C:\Users\Abdelrahman\Desktop\Thesis\combined_deepsense\scenario32\unit1_gps.json").read()[:300])
