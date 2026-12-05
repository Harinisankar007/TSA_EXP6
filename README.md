# Ex.No: 6               HOLT WINTERS METHOD

### Date: 21.11.2026

### AIM:
To implement the Holt-Winters Exponential Smoothing method for time-series forecasting and predict future mean temperature values using the Daily Delhi Climate dataset.

### ALGORITHM:
1. Import the necessary Python libraries such as Pandas, NumPy, Matplotlib, Statsmodels, and Scikit-learn.
2. Load the Daily Delhi Climate CSV dataset into a DataFrame, convert the date column into datetime format, set it as the index, and perform initial data exploration such as checking the first few rows, dataset shape, column names, data information, and missing values.
3. Select the meantemp column as the target variable and resample the daily temperature data into monthly mean temperature values using the month-start frequency.
4. Plot the monthly mean temperature time series to observe the overall trend and variation in temperature.
5. Scale the monthly temperature data using MinMaxScaler so that the values are normalized between 0 and 1.
6. Decompose the monthly time series using the additive seasonal decomposition method with a seasonal period of 12 months, and plot the observed, trend, seasonal, and residual components.
7. Split the scaled time series into 80% training data and 20% testing data, then build and train a Holt-Winters Exponential Smoothing model using additive trend and additive seasonality with a 12-month seasonal period.
8. Generate predictions for the test data and evaluate the model performance using Mean Absolute Error (MAE), Mean Squared Error (MSE), and Root Mean Squared Error (RMSE).
9. Train the final Holt-Winters model using the complete monthly temperature dataset and forecast the next 12 months of mean temperature.
10. Convert the forecasted values back to the original temperature scale and plot the historical monthly mean temperature along with the future predictions.
### PROGRAM:
```python

# 1. IMPORT LIBRARIES

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
```
```python
# 2. LOAD TRAIN DATASET

train_data = pd.read_csv('DailyDelhiClimateTrain.csv')

print("TRAIN DATA - FIRST 5 ROWS")
print(train_data.head())

print("\nTRAIN DATA SHAPE")
print(train_data.shape)

print("\nTRAIN DATA COLUMNS")
print(train_data.columns)

print("\nTRAIN DATA INFORMATION")
print(train_data.info())

print("\nTRAIN DATA MISSING VALUES")
print(train_data.isnull().sum())
```

```python
# 3. LOAD TEST DATASET
test_data = pd.read_csv('DailyDelhiClimateTest.csv')
print("TEST DATA - FIRST 5 ROWS")

print(test_data.head())

print("\nTEST DATA SHAPE")
print(test_data.shape)

print("\nTEST DATA COLUMNS")
print(test_data.columns)

print("\nTEST DATA INFORMATION")
print(test_data.info())

print("\nTEST DATA MISSING VALUES")
print(test_data.isnull().sum())
```

```python
# 4. CONVERT DATE COLUMN
train_data['date'] = pd.to_datetime(train_data['date'])

test_data['date'] = pd.to_datetime(test_data['date'])
# 5. SET DATE AS INDEX
train_data.set_index('date', inplace=True)

test_data.set_index('date', inplace=True)


print("\nTRAIN DATA AFTER DATE INDEX")
print(train_data.head())

print("\nTEST DATA AFTER DATE INDEX")
print(test_data.head())
```

```python
# predicting mean temperature

train_target = train_data['meantemp']

test_target = test_data['meantemp']


print("\nTRAIN TARGET")
print(train_target.head())

print("\nTEST TARGET")
print(test_target.head())

# 7. RESAMPLE DAILY DATA INTO MONTHLY DATA

train_monthly = train_target.resample('MS').mean()

test_monthly = test_target.resample('MS').mean()
print("TRAIN MONTHLY DATA")
print(train_monthly)
print("TEST MONTHLY DATA")
print(test_monthly)
```

```python
# 8. PLOT TRAIN AND TEST DATA


plt.figure(figsize=(12, 5))

plt.plot(
    train_monthly,
    label='Training Data'
)

plt.plot(
    test_monthly,
    label='Test Data'
)

plt.title('Monthly Mean Temperature')

plt.xlabel('Date')

plt.ylabel('Mean Temperature')

plt.legend()

plt.grid(True)

plt.show()

# 9. SCALE TRAIN DATA

scaler = MinMaxScaler()

train_scaled_values = scaler.fit_transform(
    train_monthly.values.reshape(-1, 1)
).flatten()

train_scaled = pd.Series(
    train_scaled_values,
    index=train_monthly.index
)

# 10. SCALE TEST DATA USING TRAIN SCALER


test_scaled_values = scaler.transform(
    test_monthly.values.reshape(-1, 1)
).flatten()

test_scaled = pd.Series(
    test_scaled_values,
    index=test_monthly.index
)


print("\nSCALED TRAIN DATA")
print(train_scaled.head())

print("\nSCALED TEST DATA")
print(test_scaled.head())
# 11. PLOT SCALED DATA
plt.figure(figsize=(12, 5))

plt.plot(
    train_scaled,
    label='Scaled Train Data'
)

plt.plot(
    test_scaled,
    label='Scaled Test Data'
)

plt.title('Scaled Monthly Mean Temperature')

plt.xlabel('Date')

plt.ylabel('Scaled Temperature')

plt.legend()

plt.grid(True)

plt.show()
# 12. CHECK SEASONALITY

decomposition = seasonal_decompose(
    train_monthly,
    model='additive',
    period=12
)

# Correct way to set figure size
fig = decomposition.plot()

fig.set_size_inches(12, 10)

plt.show()

# 13. CREATE HOLT-WINTERS MODEL

model = ExponentialSmoothing(
    train_scaled,
    trend='add',
    seasonal='add',
    seasonal_periods=12
).fit()

print("HOLT-WINTERS MODEL TRAINED")

# 14. PREDICT TEST DATA
test_predictions_scaled = model.forecast(
    steps=len(test_scaled)
)


print("\nSCALED TEST PREDICTIONS")

print(test_predictions_scaled)
# 15. CONVERT TEST PREDICTIONS
#    BACK TO ORIGINAL SCALE

test_predictions_original = scaler.inverse_transform(
    test_predictions_scaled.values.reshape(-1, 1)
).flatten()


test_predictions = pd.Series(
    test_predictions_original,
    index=test_monthly.index
)

print("TEST PREDICTIONS")


print(test_predictions)
# 16. VISUALIZE ACTUAL VS PREDICTED

plt.plot(
    train_monthly,
    label='Training Data'
)

plt.plot(
    test_monthly,
    label='Actual Test Data'
)

plt.plot(
    test_predictions,
    label='Predicted Test Data'
)

plt.title(
    'Holt-Winters - Actual vs Predicted'
)

plt.xlabel('Date')

plt.ylabel('Mean Temperature')

plt.legend()

plt.grid(True)

plt.show()

# 17. MODEL EVALUATION

mae = mean_absolute_error(
    test_monthly,
    test_predictions
)

mse = mean_squared_error(
    test_monthly,
    test_predictions
)

rmse = np.sqrt(mse)

print("MODEL EVALUATION")

print("MAE  :", mae)

print("MSE  :", mse)

print("RMSE :", rmse)

# 18. CREATE FINAL MODEL

# Combine train and test monthly data

complete_data = pd.concat(  [train_monthly, test_monthly])

print("COMPLETE DATA")

print(complete_data)
# 19. SCALE COMPLETE DATA

final_scaler = MinMaxScaler()

complete_scaled_values = final_scaler.fit_transform(
    complete_data.values.reshape(-1, 1)
).flatten()

complete_scaled = pd.Series( complete_scaled_values,index=complete_data.index)

# 20. TRAIN FINAL HOLT-WINTERS MODEL
final_model = ExponentialSmoothing(complete_scaled,trend='add',seasonal='add',seasonal_periods=12).fit()

print("FINAL MODEL TRAINED")
# 21. FORECAST FUTURE 12 MONTHS
future_steps = 12

future_predictions_scaled = final_model.forecast(steps=future_steps)

# 22. CONVERT FUTURE PREDICTIONS
#    BACK TO ORIGINAL SCALE

future_predictions_original =
final_scaler.inverse_transform(future_predictions_scaled.values.reshape(-1, 1)).flatten()

# 23. CREATE FUTURE DATES

future_dates = pd.date_range(start=complete_data.index[-1] + pd.DateOffset(months=1),periods=future_steps, freq='MS')
# 24. CREATE FUTURE PREDICTION SERIES
future_predictions = pd.Series( future_predictions_original,index=future_dates)
# 25. DISPLAY FUTURE PREDICTIONS

print("FUTURE 12 MONTH PREDICTIONS")
print(future_predictions)

# 26. FINAL FORECAST GRAPH

plt.figure(figsize=(14, 6))
plt.plot(complete_data, label='Historical Data')
plt.plot( future_predictions,label='Future Predictions')
plt.title('Holt-Winters Forecast - Future Mean Temperature')
plt.xlabel('Date')
plt.ylabel('Mean Temperature')
plt.legend()
plt.grid(True)
plt.show()
# 27. FORECAST TABLE
forecast_table = pd.DataFrame({ 'Date': future_predictions.index,'Predicted_Mean_Temperature': future_predictions.values})
print("FORECAST TABLE")
print(forecast_table)

```


### OUTPUT:

<img width="913" height="463" alt="image" src="https://github.com/user-attachments/assets/6c029603-73a2-4c89-bc9d-284fee974019" />


## TEST_PREDICTION
<img width="820" height="372" alt="image" src="https://github.com/user-attachments/assets/caf73e45-a345-4bb1-a6ae-964c4ecff24c" />

```
SCALED TRAIN DATA
date
2013-01-01    0.083168
2013-02-01    0.275288
2013-03-01    0.513661
2013-04-01    0.757415
2013-05-01    0.953097
Freq: MS, dtype: float64

SCALED TEST DATA
date
2017-01-01    0.228922
2017-02-01    0.334711
2017-03-01    0.551323
2017-04-01    0.831916
Freq: MS, dtype: float64
```
<img width="820" height="372" alt="image" src="https://github.com/user-attachments/assets/6f28f84a-6513-43d9-97c3-297fece3952a" />


<img width="1050" height="447" alt="image" src="https://github.com/user-attachments/assets/7019b38a-62dc-4e19-9b56-24b89e40ddc9" />

## FINAL_PREDICTION
<img width="836" height="432" alt="image" src="https://github.com/user-attachments/assets/2820c06b-bcaa-4a8e-931c-8c7af47dfbd1" />
<img width="867" height="442" alt="image" src="https://github.com/user-attachments/assets/9a4eca3e-f320-48ee-90b4-51f8c148a9d0" />

```
FORECAST TABLE
         Date  Predicted_Mean_Temperature
0  2017-05-01                   30.379186
1  2017-06-01                   27.640917
2  2017-07-01                   27.246884
3  2017-08-01                   27.078283
4  2017-09-01                   23.758178
5  2017-10-01                   17.301882
6  2017-11-01                   12.311407
7  2017-12-01                    9.415544
8  2018-01-01                   13.973199
9  2018-02-01                   18.745993
10 2018-03-01                   24.996808
11 2018-04-01                   29.548163

```
<img width="269" height="74" alt="image" src="https://github.com/user-attachments/assets/867f893e-2827-4d62-a6ba-38310019ac6f" />



### RESULT:
Thus the program run successfully based on the Holt Winters Method model.
