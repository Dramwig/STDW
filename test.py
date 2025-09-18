import pandas as pd


columns = [
    "dataset",
    "c_model",
]
df = pd.DataFrame(columns=columns)
new_row = {
    "dataset": 1,
    "c_model": 2,
}

df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
