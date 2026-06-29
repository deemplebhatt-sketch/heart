# %% [markdown]
# Step1:Import libraries dataset

# %%
import pandas as pd
import joblib 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
df=pd.read_csv("heart.csv")


# %%
df

# %% [markdown]
# Step2:Data Preprocessing

# %%
df.info()

# %%
X = df[["age","sex","cp","trestbps","chol","fbs","restecg","thalach","exang","oldpeak","slope","ca","thal"]]

# %%
y = df["target"]

# %% [markdown]
# Step3:Split the model

# %%

X_train,X_test,y_train,y_test= train_test_split(X,y,test_size=0.2,random_state=42)

# %%
X_train

# %%
Scaler = StandardScaler()
X_train = Scaler.fit_transform(X_train)
X_test = Scaler.transform(X_test)

# %%
X_train

# %% [markdown]
# Step4:Train the model

# %%
model = LogisticRegression()

# %%
model.fit(X_train,y_train)

# %% [markdown]
# Step5:Test the model

# %%
y_predict = model.predict(X_test)

# %% [markdown]
# Step6:Evaluation

# %%
accuracy = accuracy_score(y_test,y_predict)

# %%
accuracy

# %% [markdown]
# Step6:Prediction for new patient

# %%
new_patient = pd.DataFrame([{
    "age":50,
    "sex":1,
    "cp":0,
    "trestbps":120,
    "chol":234,
    "fbs":0,
    "restecg":2,
    "thalach":170,
    "exang":1,
    "oldpeak":2,
    "slope":3,
    "ca":1,
    "thal":3
}])

# %%
new_patient = Scaler.transform(new_patient)

# %%
prediction = model.predict(new_patient)

# %%
prediction

# Save Model
joblib.dump(model, "backend/model.pkl")

# Save Scaler
joblib.dump(Scaler, "backend/scaler.pkl")

print("Model Saved Successfully")

# %%
probability = model.predict_proba(new_patient)
probability


