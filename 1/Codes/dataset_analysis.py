
import pandas as pd


# to see the whole df columns
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
pd.set_option('display.width', None)


""" Reading the dataset from the csv file """
df = pd.read_csv("diabetes.csv")


print("")
print("Statistics Before Preprocessing")
print("")
print(df.describe())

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

print("")
print("Statistics After Preprocessing")
print("")
print(df.describe())
