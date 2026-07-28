from sklearn.preprocessing import LabelEncoder

colors = ["Red", "Blue", "Green", "Red", "Blue"]

encoder = LabelEncoder()
encoded_colors = encoder.fit_transform(colors)

print(encoded_colors)