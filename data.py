import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
import numpy as np

#load data
df = pd.read_csv("pbp_clean.csv")

#drop NAs

df= df.dropna(subset=["down","ydstogo", "yardline_100", "score_differential", "wp", "quarter_seconds_remaining",
                        "posteam_timeouts_remaining", "defteam_timeouts_remaining",
                        "shotgun", "no_huddle"])

#create target variables -1 for pass, 0 for run
df["is_pass"]=(df["play_type"]=="pass").astype(int)

#features

X = df[["down", "ydstogo", "yardline_100", "score_differential", 
        "wp", "half_seconds_remaining",
        "quarter_seconds_remaining",
        "posteam_timeouts_remaining",
        "defteam_timeouts_remaining",
        "shotgun",
        "no_huddle"]] 

Y= df["is_pass"]


#split

X_train, X_test, Y_train, Y_test= train_test_split(X,Y, test_size= 0.2, random_state=42)
print(X_train.shape)


#train model
model= RandomForestClassifier(n_estimators=100,random_state=42)
model.fit(X_train,Y_train)

#evaluate
y_pred= model.predict(X_test)
print(classification_report(Y_test, y_pred))
print(df.columns.tolist())

plt.close()
plt.figure(figsize=(10, 8))
features = X.columns.tolist()
importances = model.feature_importances_
plt.barh(features, importances)
plt.title("Feature Importance")
plt.tight_layout()  # this fixes the cut off labels
plt.show()
