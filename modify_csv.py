import pandas as pd

# Load the CSV file
df = pd.read_csv('/home/itoliu/Desktop/feaselnet/multespectral-field-images/table_field2.csv')

base_path = "/home/itoliu/Desktop/feaselnet/multespectral-field-images/"

df["path"] = df["path"].apply(lambda x: base_path + x.split("files/")[-1])

# Save the modified CSV
df.to_csv('/home/itoliu/Desktop/feaselnet/multespectral-field-images/table_field2.csv', index=False)