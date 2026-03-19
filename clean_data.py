import pandas as pd

# Load dataset
df = pd.read_csv("crime_data.csv")

# Show columns (just to verify)
print("Columns:", df.columns)

# Convert wide format to long format
df_melted = df.melt(
    id_vars=["STATE/UT", "DISTRICT", "YEAR"],
    var_name="Crime_Type",
    value_name="Cases"
)

# Rename columns
df_melted.rename(columns={
    "STATE/UT": "Location",
    "YEAR": "Year"
}, inplace=True)

# Remove rows with 0 or missing values
df_melted = df_melted[df_melted["Cases"] > 0]

# Save cleaned dataset
df_melted.to_csv("cleaned_crime_data.csv", index=False)

print("✅ Cleaned dataset saved as cleaned_crime_data.csv")