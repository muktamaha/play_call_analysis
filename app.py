import streamlit as st
import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier
import numpy as np

st.title("NFL Play Prediction")
st.write("Enter a game situation to predict if a team will pass or run")

down = st.selectbox("Down", [1, 2, 3, 4])
ydstogo = st.slider("Yards to Go", 1, 30, 10)
yardline_100 = st.slider("Yards from Opponent End Zone", 1, 99, 50)
score_differential = st.slider("Score Differential", -28, 28, 0)
wp = st.slider("Win Probability", 0.0, 1.0, 0.5)
half_seconds_remaining = st.slider("Seconds Left in Half", 0, 1800, 900)
quarter_seconds_remaining = st.slider("Seconds Left in Quarter", 0, 900, 450)
posteam_timeouts = st.selectbox("Offense Timeouts Remaining", [0, 1, 2, 3])
defteam_timeouts = st.selectbox("Defense Timeouts Remaining", [0, 1, 2, 3])
shotgun = st.selectbox("Shotgun Formation?", [0, 1])
no_huddle = st.selectbox("No Huddle?", [0, 1])

if st.button("Predict Play"):
    #load data and retrain the model
    df= pd.read_csv("pbp_clean.csv")
    df= df.dropna(subset=["down", "ydstogo", "yardline_100", "score_differential",
                            "wp", "quarter_seconds_remaining", "half_seconds_remaining",
                            "posteam_timeouts_remaining", "defteam_timeouts_remaining",
                            "shotgun", "no_huddle"])
    df["is_pass"]= (df["play_type"]=="pass").astype(int)
    X = df[["down", "ydstogo", "yardline_100", "score_differential",
            "wp", "half_seconds_remaining", "quarter_seconds_remaining",
            "posteam_timeouts_remaining", "defteam_timeouts_remaining",
            "shotgun", "no_huddle"]]
    y = df["is_pass"]

    model = RandomForestClassifier(n_estimators=100,random_state= 42)
    model.fit(X,y)

    #user input
    input_data= pd.DataFrame([[down, ydstogo, yardline_100, score_differential,
                                 wp, half_seconds_remaining, quarter_seconds_remaining,
                                 posteam_timeouts, defteam_timeouts, shotgun, no_huddle]],
                               columns=X.columns)
    
    prediciton= model.predict(input_data)[0]
    probability= model.predict_proba(input_data)[0]

    if prediciton == 1:
        st.success(f"PASS- {round(probability[1]*100)}% confidence")
    else:
        st.success(f" RUN — {round(probability[0]*100)}% confidence")
