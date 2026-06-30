from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

import pickle
import numpy as np
import pandas as pd
import csv
import os
from datetime import datetime


# Create App

app = FastAPI(
    title="Bangalore House Price Prediction API",
    version="1.0"
)


# Frontend

app.mount(
    "/frontend",
    StaticFiles(directory="frontend"),
    name="frontend"
)


@app.get("/home")
def frontend():
    return FileResponse("frontend/index.html")


# Load Model

with open("bangalore_home_price_model.pickle", "rb") as file:
    model = pickle.load(file)

print("Model loaded successfully")


# Input Model

class HouseData(BaseModel):
    total_sqft: float
    bath: int
    price_per_sqft: float
    location: str


# Home API

@app.get("/")
def home():
    return {
        "message": "API Running"
    }


# Locations API

@app.get("/locations")
def locations():

    data = []

    for col in model.feature_names_in_:

        if col.startswith("location_"):
            data.append(col.replace("location_", ""))

    return {
        "locations": data
    }


# Prediction API

@app.post("/predict")
def predict(data: HouseData):

    columns = model.feature_names_in_

    input_data = pd.DataFrame(
        np.zeros((1, len(columns))),
        columns=columns
    )

    input_data["total_sqft"] = data.total_sqft
    input_data["bath"] = data.bath
    input_data["price_per_sqft"] = data.price_per_sqft

    location = "location_" + data.location

    if location in columns:
        input_data[location] = 1
    else:
        return {
            "error": "Location not found"
        }

    result = model.predict(input_data)

    price = round(float(result[0]), 2)

    file_exists = os.path.exists("predictions.csv")

    with open(
        "predictions.csv",
        "a",
        newline=""
    ) as file:

        writer = csv.writer(file)

        if not file_exists:
            writer.writerow([
                "date",
                "total_sqft",
                "bath",
                "price_per_sqft",
                "location",
                "price"
            ])

        writer.writerow([
            datetime.now(),
            data.total_sqft,
            data.bath,
            data.price_per_sqft,
            data.location,
            price
        ])

    return {
        "location": data.location,
        "predicted_price_lakhs": price,
        "status": "saved"
    }