from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, accuracy_score, precision_score, recall_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os


"""                                     CREAT 3 DFs FOR TRAINING                                     """

""" Reading the dataset from the csv file """
df = pd.read_csv("diabetes.csv")

""" Preprocess (changing 0 values) """
# Change Glucose and Insulin dtypes as float because mean and median will be in float type
df = df.astype({'Glucose':float})
df = df.astype({'BloodPressure':float})
df = df.astype({'SkinThickness':float})
df = df.astype({'Insulin':float})
df = df.astype({'BMI':float})

# I did not understand how the authors choose between mean and median
# There were one median value that is 0, because of this I used mean
df.loc[((df["Glucose"] == 0) & (df["Outcome"] == 0)), "Glucose"] = df.loc[((df["Outcome"] == 0) &
                                                                           (df["Glucose"] != 0)), "Glucose"].mean()
df.loc[((df["Glucose"] == 0) & (df["Outcome"] == 1)), "Glucose"] = df.loc[((df["Outcome"] == 1) &
                                                                           (df["Glucose"] != 0)), "Glucose"].mean()

df.loc[((df["BloodPressure"] == 0) & (df["Outcome"] == 0)), "BloodPressure"] = df.loc[((df["Outcome"] == 0) &
                                                                                       (df["BloodPressure"] != 0)), "BloodPressure"].mean()
df.loc[((df["BloodPressure"] == 0) & (df["Outcome"] == 1)), "BloodPressure"] = df.loc[((df["Outcome"] == 1) &
                                                                                       (df["BloodPressure"] != 0)), "BloodPressure"].mean()

df.loc[((df["SkinThickness"] == 0) & (df["Outcome"] == 0)), "SkinThickness"] = df.loc[((df["Outcome"] == 0) &
                                                                                       (df["SkinThickness"] != 0)), "SkinThickness"].mean()
df.loc[((df["SkinThickness"] == 0) & (df["Outcome"] == 1)), "SkinThickness"] = df.loc[((df["Outcome"] == 1) &
                                                                                       (df["SkinThickness"] != 0)), "SkinThickness"].mean()

df.loc[((df["Insulin"] == 0) & (df["Outcome"] == 0)), "Insulin"] = df.loc[((df["Outcome"] == 0) &
                                                                           (df["Insulin"] != 0)), "Insulin"].mean()
df.loc[((df["Insulin"] == 0) & (df["Outcome"] == 1)), "Insulin"] = df.loc[((df["Outcome"] == 1) &
                                                                           (df["Insulin"] != 0)), "Insulin"].mean()

df.loc[((df["BMI"] == 0) & (df["Outcome"] == 0)), "BMI"] = df.loc[((df["Outcome"] == 0) &
                                                                   (df["BMI"] != 0)), "BMI"].mean()
df.loc[((df["BMI"] == 0) & (df["Outcome"] == 1)), "BMI"] = df.loc[((df["Outcome"] == 1) &
                                                                   (df["BMI"] != 0)), "BMI"].mean()


""" Get the df without SkinThickness and DiabetesPedigreeFunction features """
# to drop the SkinThickness and DiabetesPedigreeFunction without changing original df
df_dropped = df.copy()
df_dropped = df_dropped.drop(["SkinThickness", "DiabetesPedigreeFunction"], axis=1)


""" Get the df with new features """
# to add the new features without changing original df
df_modified = df.copy()

""" Creating new features """
# 1st condition BloodPressure > 80
high_blood_pressure_conditions = [(df["BloodPressure"] > 80),
                                  (df["BloodPressure"] <= 80)]
high_blood_pressure_values = [1, 0]
df_modified["HighBloodPressure"] = np.select(high_blood_pressure_conditions, high_blood_pressure_values)

# 2nd condition BloodPressure > 80 and Glucose > 105
high_blood_pressure_high_glucose_conditions = [((df["BloodPressure"] > 80) & (df["Glucose"] > 105)),
                                               ((df["BloodPressure"] <= 80) | (df["Glucose"] <= 105))]
high_blood_pressure_high_glucose_values = [1, 0]
df_modified["HighBloodPressureAndGlucose"] = np.select(high_blood_pressure_high_glucose_conditions,
                                              high_blood_pressure_high_glucose_values)


"""                                     START TO SPLIT DFs                                      """

""" Split the dfs into X and y """
# original df
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# modified df
X_m = df_modified.drop("Outcome", axis=1)
y_m = df_modified["Outcome"]

# dropped df
X_d = df_dropped.drop("Outcome", axis=1)
y_d = df_dropped["Outcome"]

""" Split the data into train and test (70/30 in the paper) """
# original df
X_train, X_test, y_train, y_test = train_test_split(X, y,
                                                    test_size=0.3,
                                                    random_state=22,
                                                    stratify=y)

# modified df
X_m_train, X_m_test, y_m_train, y_m_test = train_test_split(X_m, y_m,
                                                    test_size=0.3,
                                                    random_state=22,
                                                    stratify=y_m)

# dropped df
X_d_train, X_d_test, y_d_train, y_d_test = train_test_split(X_d, y_d,
                                                    test_size=0.3,
                                                    random_state=22,
                                                    stratify=y_d)


"""                                     SCALE X VALUES                                      """

# original df
scaler = MinMaxScaler(feature_range=(0, 1))
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)  # scaler is already fitted, do not need to fit again

# modified df
scaler_m = MinMaxScaler(feature_range=(0, 1))
X_m_train_scaled = scaler_m.fit_transform(X_m_train)
X_m_test_scaled = scaler_m.transform(X_m_test)  # scaler is already fitted, do not need to fit again

# dropped df
scaler_d = MinMaxScaler(feature_range=(0, 1))
X_d_train_scaled = scaler_d.fit_transform(X_d_train)
X_d_test_scaled = scaler_d.transform(X_d_test)  # scaler is already fitted, do not need to fit again


"""                                     TRAIN & EVALUATE MODELS                                        """

def train_and_evaluate_model(model, X_train, X_test, y_train, y_test, title) :
    print("---------------------------------------------------------------")
    print(title)

    model.fit(X_train, y_train)                 # train the model
    y_pred = model.predict(X_test)              # get the predictions for test set

    print(classification_report(y_test, y_pred, labels=[0, 1]))

    acc = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, labels=[0, 1])
    recall = recall_score(y_test, y_pred, labels=[0, 1])
    f1 = f1_score(y_test, y_pred, labels=[0, 1])

    print(f"Accuracy : {acc} \nPrecision : {precision} \nRecall : {recall} \nF1 : {f1} \n")

    conf_matrix = confusion_matrix(y_test,y_pred)

    disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix)
    disp.plot(cmap="YlGnBu")

    output_dir = "confusion matrices"
    os.makedirs(output_dir, exist_ok=True)

    plt.savefig(f"{output_dir}/{title}.png")
    plt.show()
    plt.close()


""" K-Nearest Neighbors (KNN) """
# with original df
train_and_evaluate_model(KNeighborsClassifier(), X_train_scaled, X_test_scaled, y_train, y_test, "KNN - Original")

# with modified df
train_and_evaluate_model(KNeighborsClassifier(), X_m_train_scaled, X_m_test_scaled, y_m_train, y_m_test, "KNN - Modified")

# with dropped df
train_and_evaluate_model(KNeighborsClassifier(), X_d_train_scaled, X_d_test_scaled, y_d_train, y_d_test, "KNN - Dropped")


""" Random Forest (RF) """
# with original df
train_and_evaluate_model(RandomForestClassifier(), X_train_scaled, X_test_scaled, y_train, y_test, "RF - Original")

# with modified df
train_and_evaluate_model(RandomForestClassifier(), X_m_train_scaled, X_m_test_scaled, y_m_train, y_m_test, "RF - Modified")

# with dropped df
train_and_evaluate_model(RandomForestClassifier(), X_d_train_scaled, X_d_test_scaled, y_d_train, y_d_test, "RF - Dropped")


""" Support Vector Machine (SVM) """
# with original df
train_and_evaluate_model(SVC(), X_train_scaled, X_test_scaled, y_train, y_test, "SVM - Original")

# with modified df
train_and_evaluate_model(SVC(), X_m_train_scaled, X_m_test_scaled, y_m_train, y_m_test, "SVM - Modified")

# with dropped df
train_and_evaluate_model(SVC(), X_d_train_scaled, X_d_test_scaled, y_d_train, y_d_test, "SVM - Dropped")


""" Artificial Neural Network (ANN) """
# with original df
train_and_evaluate_model(MLPClassifier(), X_train_scaled, X_test_scaled, y_train, y_test, "ANN - Original")

# with modified df
train_and_evaluate_model(MLPClassifier(), X_m_train_scaled, X_m_test_scaled, y_m_train, y_m_test, "ANN - Modified")

# with dropped df
train_and_evaluate_model(MLPClassifier(), X_d_train_scaled, X_d_test_scaled, y_d_train, y_d_test, "ANN - Dropped")


""" Decision Tree (DT) """
# with original df
train_and_evaluate_model(DecisionTreeClassifier(), X_train_scaled, X_test_scaled, y_train, y_test, "DT - Original")

# with modified df
train_and_evaluate_model(DecisionTreeClassifier(), X_m_train_scaled, X_m_test_scaled, y_m_train, y_m_test, "DT - Modified")

# with dropped df
train_and_evaluate_model(DecisionTreeClassifier(), X_d_train_scaled, X_d_test_scaled, y_d_train, y_d_test, "DT - Dropped")