
import streamlit as st
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
import joblib

# 加载模型和标准化器
model = tf.keras.models.load_model("cooling_model.h5")
scaler_X = joblib.load("scaler_X.pkl")
scaler_y = joblib.load("scaler_y.pkl")

st.title("换热器性能预测")

# 用户输入
air_flow = st.number_input("风量 (m³/h)", value=5000.0)
inlet_air_temp = st.number_input("进风温度 (℃)", value=27.0)
inlet_air_humidity = st.number_input("进风湿球温度 (℃)", value=19.5)
inlet_water_temp = st.number_input("进水温度 (℃)", value=7.0)
water_flow = st.number_input("水流量 (m³/h)", value=1.5)

if st.button("预测"):
    X_input = np.array([[air_flow, inlet_air_temp, inlet_air_humidity, inlet_water_temp, water_flow]])
    X_scaled = scaler_X.transform(X_input)
    y_scaled = model.predict(X_scaled)
    y_pred = scaler_y.inverse_transform(y_scaled)

    st.write("预测结果：")
    st.write(f"制冷量: {y_pred[0][0]:.2f} kW")
    st.write(f"水侧阻力: {y_pred[0][1]:.2f} kPa")
    st.write(f"风侧阻力: {y_pred[0][2]:.2f} Pa")
    st.write(f"出风温度: {y_pred[0][3]:.2f} ℃")
    st.write(f"出水温度: {y_pred[0][4]:.2f} ℃")
