from temperature_prediction import predict_next_temperature

# Option 1
next_temp = predict_next_temperature(
    recent_temperatures=[20.9, 21.0, 21.1],
    humidity=45.0,
    pressure=1013.0,
)
print(next_temp)

# Option 2:
next_temp = predict_next_temperature(readings, room="laboratory", sensor_id="station-01")
```



Train and save the model using the multi-sensor generators:

```powershell
.\.venv\Scripts\python.exe -m temperature_prediction.run_predictor train
```

Predict the next temperature from the latest recorded session:

```powershell
.\.venv\Scripts\python.exe -m temperature_prediction.run_predictor predict
```

Run a step-by-step live generator prediction demo:

```powershell
.\.venv\Scripts\python.exe -m temperature_prediction.run_predictor demo
```

## Streamlit AI Prediction Dashboard

Launch the per-room AI prediction & low-temperature warning dashboard:

```powershell
.\.venv\Scripts\python.exe -m streamlit run temperature_prediction/dashboard_app.py --server.address=127.0.0.1
```
