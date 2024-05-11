[final_dataset.csv](https://github.com/schueler-gthb/ai-coding-projects/files/15283238/final_dataset.csv)

#Machine Learning and Deep Learning Project 
#Prediction of CO2 Emissions

# Load the Drive module:
from google.colab import drive

drive.mount("/content/drive")
! ls "/content/drive/MyDrive"

import pandas as pd

df = pd.read_csv("/content/drive/MyDrive/final_dataset.csv")

columns_to_drop = ['uuid', 'Make', 'Vehicle Class', 'Transmission', 'Fuel Type', 'Model']
df.drop(columns=columns_to_drop, inplace=True)

from sklearn.model_selection import train_test_split

# Define X and y
X = df.drop(['CO2 Emissions(g/km)'], axis=1)  # Drop the target column 'CO2 Emissions(g/km)'
y = df['CO2 Emissions(g/km)']  # Target column 'CO2 Emissions(g/km)' as y

from sklearn.tree import DecisionTreeClassifier
from sklearn import metrics

df_ACC = pd.DataFrame(columns=['iRandom_State', 'iMax_Depth', 'accuracy'])
for iRandom_State in range(1, 20):
    for iMax_Depth in range(1, 20):
        model = DecisionTreeClassifier(random_state=iRandom_State, max_depth=iMax_Depth, criterion='entropy')
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        dAccuracy = metrics.accuracy_score(y_test, y_pred)

        df_ACC = df_ACC.append({'iRandom_State': iRandom_State,
                        'iMax_Depth': iMax_Depth,
                        'accuracy': dAccuracy,
                        }, ignore_index=True)

import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn import metrics

# Create an empty list to hold the dictionaries for each combination of hyperparameters
results = []

for iRandom_State in range(1, 20):
    for iMax_Depth in range(1, 20):
        model = DecisionTreeClassifier(random_state=iRandom_State, max_depth=iMax_Depth, criterion='entropy')
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        dAccuracy = metrics.accuracy_score(y_test, y_pred)

        # Append the results as a dictionary to the list
        results.append({'iRandom_State': iRandom_State, 'iMax_Depth': iMax_Depth, 'accuracy': dAccuracy})

# Create a DataFrame from the list of dictionaries
df_ACC = pd.DataFrame(results)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# Print the first few rows of the training set
print("Training set:")
print(X_train.head())
print(y_train.head())

# Print the first few rows of the testing set
print("\nTesting set:")
print(X_test.head())
print(y_test.head())

from sklearn.ensemble import RandomForestClassifier
from sklearn import metrics

# Create a Random Forest Classifier
rf_model = RandomForestClassifier(n_estimators=100, random_state=0)

# Train the model on the training data
rf_model.fit(X_train, y_train)

# Predict on the test set
y_pred_rf = rf_model.predict(X_test)

# Calculate accuracy (or any other desired evaluation metric)
accuracy_rf = metrics.accuracy_score(y_test, y_pred_rf)
print("Random Forest Accuracy:", accuracy_rf)

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn import metrics
import numpy as np

# Assuming you have already trained the model with the given code
# rf_model = RandomForestClassifier(n_estimators=100, random_state=0)
# rf_model.fit(X_train, y_train)

# Create a new DataFrame 'new_data' with the same features as 'X'
new_data = pd.DataFrame(columns=X.columns)

# Add a single dummy row to 'new_data'
new_data = new_data.append(pd.Series([0] * len(X.columns), index=X.columns), ignore_index=True)

# Assuming 'new_data' has the same features as 'X', you can make predictions as follows:
y_pred_new = rf_model.predict(new_data)

# The 'y_pred_new' variable now contains the predicted classes for the new data.

# If you are using the RandomForestClassifier for regression, you can predict continuous values like this:
y_pred_new_regression = rf_model.predict(new_data)

# The 'y_pred_new_regression' variable now contains the predicted values for the new data.

# Evaluating the model on test data
# Assuming you already have y_test (the true target values) and y_pred_rf (predicted values on the test set)

# Calculate Mean Squared Error (MSE) on the test set
mse_rf = metrics.mean_squared_error(y_test, y_pred_rf)

# Calculate R-squared (R^2) on the test set
r_squared_rf = metrics.r2_score(y_test, y_pred_rf)

# Calculate Root Mean Squared Error (RMSE) on the test set
rmse_rf = np.sqrt(mse_rf)

print("Random Forest Mean Squared Error (MSE):", mse_rf)
print("Random Forest R-squared (R^2):", r_squared_rf)
print("Random Forest Root Mean Squared Error (RMSE):", rmse_rf)

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn import metrics

# Assuming you have already trained the model with the given code
# rf_model = RandomForestClassifier(n_estimators=100, random_state=0)
# rf_model.fit(X_train, y_train)

# Create a new DataFrame 'new_data' with the same features as 'X'
new_data = pd.DataFrame(columns=X.columns)

# Add a single dummy row to 'new_data' using pandas.concat()
new_row = pd.DataFrame([[0] * len(X.columns)], columns=X.columns)
new_data = pd.concat([new_data, new_row], ignore_index=True)

# Assuming 'new_data' has the same features as 'X', you can make predictions as follows:
y_pred_new = rf_model.predict(new_data)

# The 'y_pred_new' variable now contains the predicted classes for the new data.

# If you are using the RandomForestClassifier for regression, you can predict continuous values like this:
y_pred_new_regression = rf_model.predict(new_data)

# The 'y_pred_new_regression' variable now contains the predicted values for the new data.

# Show the predicted output for classification (predicted classes)
print("Predicted Classes for New Data:")
print(y_pred_new)

# Show the predicted output for regression (predicted values)
print("Predicted Values for New Data:")
print(y_pred_new_regression)

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn import metrics

# Assuming you have already trained the model with the given code
# rf_model = RandomForestClassifier(n_estimators=100, random_state=0)
# rf_model.fit(X_train, y_train)

# Load your new data with feature values for over 1,400 data points.
# Ensure that 'new_data' has the same features as 'X_train' (excluding the target column).
# Replace this with the actual data containing feature values for each data point you want to predict.
new_data = pd.read_csv("/content/drive/MyDrive/final_dataset.csv")

# Drop the target column 'CO2 Emissions(g/km)' from 'new_data' if it's present
if 'CO2 Emissions(g/km)' in new_data.columns:
    new_data.drop(columns=['CO2 Emissions(g/km)'], inplace=True)

# Drop the columns that were dropped from the training data
columns_to_drop = ['uuid', 'Make', 'Vehicle Class', 'Transmission', 'Fuel Type', 'Model']
new_data.drop(columns=columns_to_drop, inplace=True)

# Assuming 'new_data' has the same features (except the dropped ones and target column) as 'X_train', you can make predictions as follows:
y_pred_new = rf_model.predict(new_data)

# The 'y_pred_new' variable now contains the predicted classes for each data point in 'new_data'.

# Show the predicted output for classification (predicted classes)
print("Predicted Classes for New Data:")
for prediction in y_pred_new:
    print(prediction)

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn import metrics

# Assuming you have already trained the model with the given code
# rf_model = RandomForestRegressor(n_estimators=100, random_state=0)
# rf_model.fit(X_train_scaled, y_train)  # Assuming you have standardized the data

# Load your new data with feature values for over 1,400 data points.
# Ensure that 'new_data' has the same features as 'X_train' (excluding the target column).
# Replace this with the actual data containing feature values for each data point you want to predict.
new_data = pd.read_csv("/content/drive/MyDrive/final_dataset.csv")

# Drop the target column 'CO2 Emissions(g/km)' from 'new_data' if it's present
if 'CO2 Emissions(g/km)' in new_data.columns:
    new_data.drop(columns=['CO2 Emissions(g/km)'], inplace=True)

# Drop the columns that were dropped from the training data
columns_to_drop = ['uuid', 'Make', 'Vehicle Class', 'Transmission', 'Fuel Type', 'Model']
new_data.drop(columns=columns_to_drop, inplace=True)

# Assuming 'new_data' has the same features (except the dropped ones and target column) as 'X_train',
# and you have standardized the data, you can make predictions as follows:
y_pred_new_regression = rf_model.predict(new_data)

# Show the predicted output for regression (predicted CO2 values) and the true CO2 values
print("Predicted and True CO2 Values for New Data:")
for i, y_pred in enumerate(y_pred_new_regression):
    if i < len(y_test):
        print(f"Sample {i + 1}: Predicted CO2 Emissions = {y_pred}, True CO2 Emissions = {y_test.values[i]}")

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor

# Assuming you have already trained the model with the given code
# rf_model = RandomForestRegressor(n_estimators=100, random_state=0)
# rf_model.fit(X_train_scaled, y_train)  # Assuming you have standardized the data

# Load your new data with feature values for over 1,400 data points.
# Ensure that 'new_data' has the same features as 'X_train' (excluding the target column).
# Replace this with the actual data containing feature values for each data point you want to predict.
new_data = pd.read_csv("/content/drive/MyDrive/final_dataset.csv")

# Drop the target column 'CO2 Emissions(g/km)' from 'new_data' if it's present
if 'CO2 Emissions(g/km)' in new_data.columns:
    new_data.drop(columns=['CO2 Emissions(g/km)'], inplace=True)

# Drop the columns that were dropped from the training data
columns_to_drop = ['uuid', 'Make', 'Vehicle Class', 'Transmission', 'Fuel Type', 'Model']
new_data.drop(columns=columns_to_drop, inplace=True)

# Assuming 'new_data' has the same features (except the dropped ones and target column) as 'X_train',
# and you have standardized the data, you can make predictions as follows:
y_pred_new_regression = rf_model.predict(new_data)

# Create a DataFrame with the predicted CO2 values for easy plotting
results_df = pd.DataFrame({'Predicted CO2 Emissions': y_pred_new_regression})

# Reset the index of y_test to ensure proper alignment
y_test.reset_index(drop=True, inplace=True)

# Plotting the 'Predicted CO2' against the data index (as we don't have true CO2 values for new_data)
plt.scatter(range(len(results_df)), results_df['Predicted CO2 Emissions'], c='b', label='Predicted CO2 Emissions')

# Plotting the true CO2 values for the original data (assuming you still have y_test available)
plt.scatter(range(len(y_test)), y_test, c='r', label='True CO2 Emissions')

plt.xlabel("Datapoints")
plt.ylabel("CO2 Emissions")
plt.title("True and Predicted CO2 Emissions for New Data")
plt.legend()
plt.show()