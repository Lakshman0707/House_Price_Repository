import pickle
import numpy as np
import pandas as pd


# load model
with open("bangalore_home_price_model.pickle", "rb") as file:
    model = pickle.load(file)

print("Model loaded successfully")


def predict_price():

    sqft = float(input("Enter house size sqft: "))
    bath = int(input("Enter bathrooms: "))
    price_sqft = float(input("Enter price per sqft: "))
    location = input("Enter location: ").lower()


    # get exact training columns
    columns = model.feature_names_in_


    # create empty dataframe
    data = pd.DataFrame(
        np.zeros((1, len(columns))),
        columns=columns
    )


    # fill available columns only

    if "total_sqft" in columns:
        data["total_sqft"] = sqft

    if "bath" in columns:
        data["bath"] = bath

    if "price_per_sqft" in columns:
        data["price_per_sqft"] = price_sqft


    # location
    loc_col = "location_" + location

    if loc_col in columns:
        data[loc_col] = 1
    else:
        print("Location not found, using default")


    result = model.predict(data)

    print("Predicted House Price =", round(result[0],2), "Lakhs")


predict_price()