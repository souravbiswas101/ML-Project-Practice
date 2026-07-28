import pandas as pd

df = pd.DataFrame({
    "Color": ["Red", "Blue", "Green", "Red"]
})

encoded_df = pd.get_dummies(df, columns=["Color"], dtype=int)
print(encoded_df)