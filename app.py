import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing

st.set_page_config(page_title="Housing Dashboard", layout="wide")

st.title("🏠 California Housing Dashboard")

# Load data
data = fetch_california_housing(as_frame=True)
df = data.frame

# Sidebar
st.sidebar.header("Controls")
feature = st.sidebar.selectbox("Select Feature", df.columns[:-1])

# Dataset preview
st.subheader("Dataset Preview")
st.dataframe(df.head())

# Feature distribution
st.subheader(f"Distribution of {feature}")
st.bar_chart(df[feature])

# Correlation heatmap
st.subheader("Correlation Heatmap")
fig, ax = plt.subplots()
sns.heatmap(df.corr(), cmap="coolwarm", ax=ax)
st.pyplot(fig)

# Statistics
st.subheader("Summary Statistics")
st.write(df.describe())
