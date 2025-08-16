# Car Price Prediction using Lasso Regression

This project predicts the price of a car based on features like Car Name, Car Color, Fuel Type, Owner Type, and other details.
We use **Lasso Regression** for model training and a Flask web application for deployment.

## Features

- Train a Lasso Regression model on custom car price dataset

**Input:**

- Car Name

- Car Color

- Fuel Type

- Owner Type


**Output:**

- Predicted Price of the Car

- Simple Flask Web App with HTML/CSS form

## Project Structure

```
car_price_pred/
│
├── train_model.py      # Script to train the Lasso Regression model
├── app.py              # Flask web app
├── templates/
│   └── index.html      # Frontend HTML page
├── static/
│   └── style.css       # CSS for styling
├── requirements.txt    # Python dependencies
├── cars.csv            # Dataset file
├── model.pkl           # Trained Lasso model
├── encoder.pkl         # OneHotEncoder for categorical features
└── README.md           # Project documentation
```

## Installation

### Clone the repository
```
git clone https://github.com/username/car-price-prediction.git
cd car-price-prediction
```

### Install dependencies
```
pip install -r requirements.txt
```

### Train the model

```
python train_model.py
```

### Run the Flask app
```
python app.py
```

### Open in browser

```
http://127.0.0.1:5000
```

### Tech Stack

- Python

- Pandas, NumPy

- Scikit-learn (Lasso Regression)

- Flask

- HTML, CSS

## Screenshots
![WhatsApp Image 2025-08-15 at 21 30 38](https://github.com/user-attachments/assets/d8eb2d86-68ff-4d58-b812-06ff1e57bbbf)
![WhatsApp Image 2025-08-15 at 21 30 38 (1)](https://github.com/user-attachments/assets/2b96e930-a8d2-4560-9085-7c4abea56590)

