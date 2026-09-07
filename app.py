import streamlit as st
import pandas as pd
import joblib
from utils import DataCleaner, FeatureEngineer, OutlierCapper
# Loading the final serialized pipeline
pipeline = joblib.load('pricepred_modelpipeline.pkl')
brand_model_map={'audi': ['a4', 'a6', 'q7', 'a8'],
 'bentley': ['continental'],
 'bmw': ['5', '3', 'z4', '6', 'x5', 'x1', '7', 'x3', 'x4'],
 'datsun': ['redigo', 'go', 'redi-go'],
 'ferrari': ['gtc4lusso'],
 'ford': ['ecosport', 'aspire', 'figo', 'endeavour', 'freestyle'],
 'honda': ['city', 'amaze', 'cr-v', 'jazz', 'civic', 'wr-v', 'cr'],
 'hyundai': ['grand','i20','i10','venue','verna','creta','santro','elantra','aura','tucson'],
 'isuzu': ['d-max', 'mux'],
 'jaguar': ['xf', 'f-pace', 'xe'],
 'jeep': ['wrangler', 'compass'],
 'kia': ['seltos', 'carnival'],
 'land rover': ['rover'],
 'lexus': ['es', 'nx', 'rx'],
 'mahindra': ['bolero','xuv500','kuv100','scorpio','marazzo','kuv','thar','xuv300','alturas'],
 'maruti': ['alto','wagon r','swift','ciaz','baleno','swift dzire','ignis','vitara','celerio','ertiga','eeco','dzire vxi','xl6','s-presso',
            'dzire lxi','dzire zxi'],
 'maserati': ['ghibli', 'quattroporte'],
 'mercedes-amg': ['c'],
 'mercedes-benz': ['c-class', 'e-class', 'gl-class', 's-class', 'cls', 'gls'],
 'mg': ['hector'],
 'mini': ['cooper'],
 'nissan': ['kicks', 'x-trail'],
 'porsche': ['cayenne', 'macan', 'panamera'],
 'renault': ['duster', 'kwid', 'triber'],
 'rolls-royce': ['ghost'],
 'skoda': ['rapid', 'superb', 'octavia'],
 'tata': ['tiago', 'tigor', 'safari', 'hexa', 'nexon', 'harrier', 'altroz'],
 'toyota': ['innova', 'fortuner', 'camry', 'yaris', 'glanza'],
 'volkswagen': ['vento', 'polo'],
 'volvo': ['s90', 'xc', 'xc90', 'xc60']}
st.title("🚗Smart CarValuer🚗")
st.caption("Pre-Owned Vehicle Price Estimator")
st.write("Enter the details of the car below to get an estimated resale price.")

# Input fields mapping to your pipeline features
brand = st.selectbox("Select Brand", options=list(brand_model_map.keys()))
valid_models= brand_model_map[brand]
car_model = st.selectbox("Select Model Name", options=valid_models)
km_driven = st.number_input("Kilometers Driven", min_value=0, max_value=500000, value=0)
fuel_type = st.selectbox("Select Fuel Type", ["Petrol", "Diesel", "CNG", "LPG", "Electric"])
transmission_type = st.selectbox("Select Transmission Type", ["Manual", "Automatic"])
seller_type = st.selectbox("Select Seller Type", ["Individual", "Dealer", "Trustmark Dealer"])
engine = st.number_input("Engine Displacement (CC)", min_value=0, max_value=5000, value=0)
max_power = st.number_input("Max Power (bhp)", min_value=0.0, max_value=500.0, value=0.0)
seats = st.number_input("Seats", min_value=2, max_value=8, value=2)
vehicle_age = st.number_input("Vehicle Age (Years)", min_value=0, max_value=30, value=0)
mileage = st.number_input("Mileage (kmpl or km/kg)", min_value=0.0, max_value=50.0, value=0.0)

if st.button("Predict Price"):
    if engine <= 0 or max_power <= 0 or mileage <= 0:
        st.error("⚠️ Invalid Input: Please double-check your inputs for Engine displacement, Max Power, and Mileage.")
    else:
        input_df = pd.DataFrame({
            'brand': [brand],
            'model': [car_model],
            'km_driven': [km_driven],
            'fuel_type': [fuel_type],
            'transmission_type': [transmission_type],
            'seller_type': [seller_type],
            'engine': [engine],
            'max_power': [max_power],
            'seats': [seats],
            'vehicle_age': [vehicle_age],
            'mileage': [mileage] 
        }) 
        
        try:
            prediction = pipeline.predict(input_df)[0]
            st.success("### Estimated Resale Price 💵\n" f"**₹ {prediction:,.2f}**")
        except Exception as e:
            st.error(f"Oops!😮 Something went wrong while calculating the price. Please double-check your inputs and try again.😊")
