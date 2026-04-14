import streamlit as st
import pandas as pd

st.title("Telecom Complaint Dashboard")

df = pd.read_csv("data/features.csv")

st.dataframe(df)

st.bar_chart(df.groupby('state')['complaint_count'].sum())

st.line_chart(df.groupby('month')['complaint_count'].sum())