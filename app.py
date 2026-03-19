import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np

st.set_page_config(page_title="Crime Dashboard", layout="wide") 

st.markdown("""
<style>
body {
    background-color: #0e1117;
    color: white;
}
.stApp {
    background-color: #0e1117;
}
</style>
""", unsafe_allow_html=True)

# Load data
df = pd.read_csv("cleaned_crime_data.csv")
df["Location"] = df["Location"].str.upper()

# Title
st.title("🚔 Crime Rate Dashboard (India)")

# Sidebar filters
st.sidebar.header("Filters")

year = st.sidebar.selectbox("Select Year", sorted(df["Year"].unique()))
location = st.sidebar.selectbox("Select Location", df["Location"].unique())

# Filter data
filtered_df = df[(df["Year"] == year) & (df["Location"] == location)]

# KPIs
total_cases = filtered_df["Cases"].sum()
top_crime = filtered_df.groupby("Crime_Type")["Cases"].sum().idxmax()

col1, col2 = st.columns(2)
col1.metric("Total Cases", total_cases)
col2.metric("Most Common Crime", top_crime)

# Bar Chart
# 📊 Top 10 Crime Types
top_crimes = (
    filtered_df.groupby("Crime_Type")["Cases"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
    .reset_index()
)

st.markdown("### 📊 Top 10 Crime Types")

crime_chart = px.bar(
    top_crimes,
    x="Crime_Type",
    y="Cases",
    title="Top 10 Crime Types",
)

crime_chart.update_layout(xaxis_tickangle=-45)

st.plotly_chart(crime_chart, width='stretch')

# Line Chart (trend)
trend = df.groupby("Year")["Cases"].sum().reset_index()

line_chart = px.line(
    trend,
    x="Year",
    y="Cases",
    title="Crime Trend Over Years"
)

st.plotly_chart(line_chart, width='stretch')
# 🔥 Top 10 Crime Locations
top_locations = df.groupby("Location")["Cases"].sum().sort_values(ascending=False).head(10)

st.subheader("🔥 Top 10 Crime Locations")
st.bar_chart(top_locations)


# 🗺️ Map
# 🗺️ Real India Map (State-level approx coordinates)

# 🗺️ Map Fix

# Normalize location names
df["Location"] = df["Location"].str.upper()

state_coords = {
    "ANDHRA PRADESH": [15.9129, 79.7400],
    "MAHARASHTRA": [19.7515, 75.7139],
    "KARNATAKA": [15.3173, 75.7139],
    "TAMIL NADU": [11.1271, 78.6569],
    "DELHI": [28.7041, 77.1025],
    "UTTAR PRADESH": [26.8467, 80.9462],
    "BIHAR": [25.0961, 85.3131],
    "WEST BENGAL": [22.9868, 87.8550],
    "RAJASTHAN": [27.0238, 74.2179],
    "GUJARAT": [22.2587, 71.1924]
}

df["lat"] = df["Location"].map(lambda x: state_coords.get(x, [20, 78])[0])
df["lon"] = df["Location"].map(lambda x: state_coords.get(x, [20, 78])[1])

st.write(df[["Location", "lat", "lon"]].head())
st.subheader("🗺️ Crime Map (India)")
st.map(df[["lat", "lon"]], zoom=5, use_container_width=True)

# 🤖 ML Prediction
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

le_loc = LabelEncoder()
le_crime = LabelEncoder()

df["Location_encoded"] = le_loc.fit_transform(df["Location"])
df["Crime_encoded"] = le_crime.fit_transform(df["Crime_Type"])

X = df[["Location_encoded", "Year"]]
y = df["Crime_encoded"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestClassifier()
model.fit(X_train, y_train)

st.subheader("🤖 Predict Crime Type")

loc_input = st.selectbox("Select Location", df["Location"].unique())
year_input = st.selectbox("Select Year", df["Year"].unique())

if st.button("Predict"):
    loc_encoded = le_loc.transform([loc_input])[0]
    pred = model.predict(np.array([[loc_encoded, year_input]]))
    crime_pred = le_crime.inverse_transform(pred)
    st.success(f"Predicted Crime Type: {crime_pred[0]}")