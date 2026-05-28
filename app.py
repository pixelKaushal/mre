# app.py
import streamlit as st
import joblib as jb
from flask import Flask, request, jsonify


st.set_page_config(page_title="Movie Recommender", page_icon="🎬")
st.title("🎬 AI Movie Recommendation Engine")

@st.cache_resource  
def load_data():
    return jb.load('models/similarity_df.pkl') # Matches your jb.dump exactly!

try:
    similarity_df = load_data()
    movie_list = similarity_df.index.tolist()

    selected_movie = st.selectbox("Select a movie you love:", options=movie_list)

    if st.button("Get Recommendations", type="primary"):
        st.write("---")
        st.subheader(f"If you liked **{selected_movie}**, you might also enjoy:")
        
        top_5 = similarity_df[selected_movie].sort_values(ascending=False).iloc[1:6]
        
        for movie, score in top_5.items():
            st.markdown(f"🍿 **{movie}** *(Match: {int(score * 100)}%)*")

except FileNotFoundError:
    st.error("⚠️ 'models/similarity_df.pkl' not found. Make sure you ran your training script first!")