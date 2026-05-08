import pandas as pd
import json

df = pd.read_parquet("dataset/smaclite_MMM2_random_seed0.parquet")

print(df.head())
print(df.shape)

first_actions = json.loads(df.loc[0, "actions"])
first_obs = json.loads(df.loc[0, "obs"])

print(first_actions)
print(len(first_obs))