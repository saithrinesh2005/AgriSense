from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, session
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle
import os
from datetime import datetime
import json
app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///crop_prediction.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# Database Models
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(120), nullable=False)
    full_name = db.Column(db.String(120), nullable=False)
    phone = db.Column(db.String(20))
    location = db.Column(db.String(100))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    predictions = db.relationship('Prediction', backref='user', lazy=True)

class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    farmer_name = db.Column(db.String(100), nullable=False)
    mobile_number = db.Column(db.String(20), nullable=False)
    soil_type = db.Column(db.String(50), nullable=False)
    crop_predicted = db.Column(db.String(100), nullable=False)
    soil_ph = db.Column(db.Float, nullable=False)
    nitrogen = db.Column(db.Float, nullable=False)
    phosphorus = db.Column(db.Float, nullable=False)
    potassium = db.Column(db.Float, nullable=False)
    organic_carbon = db.Column(db.Float, nullable=False)
    rainfall = db.Column(db.Float, nullable=False)
    temperature = db.Column(db.Float, nullable=False)
    humidity = db.Column(db.Float, nullable=False)
    farm_size = db.Column(db.Float, nullable=False)
    recommended_crop = db.Column(db.String(50), nullable=False)
    predicted_yield = db.Column(db.Float, nullable=False)
    confidence_score = db.Column(db.Float, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# Crop data and ML models
CROP_DATA = {
    # Food Grains (Cereals & Millets)
    'rice': {
        'name': 'Rice (Paddy)', 'category': 'Food Grains (Cereals & Millets)',
        'min_temp': 20, 'max_temp': 35, 'min_rainfall': 1000, 'max_rainfall': 2000,
        'min_ph': 5.5, 'max_ph': 7.5, 'nitrogen_req': 'High', 'phosphorus_req': 'Medium', 'potassium_req': 'Medium',
        'yield_range': (3.5, 6.0), 'nutrition': {'nitrogen': {'min': 120, 'max': 150, 'unit': 'kg/ha'}, 'phosphorus': {'min': 60, 'max': 80, 'unit': 'kg/ha'}, 'potassium': {'min': 60, 'max': 80, 'unit': 'kg/ha'}}
    },
    'wheat': {
        'name': 'Wheat', 'category': 'Food Grains (Cereals & Millets)',
        'min_temp': 15, 'max_temp': 25, 'min_rainfall': 400, 'max_rainfall': 800,
        'min_ph': 6.0, 'max_ph': 7.5, 'nitrogen_req': 'High', 'phosphorus_req': 'High', 'potassium_req': 'Medium',
        'yield_range': (4.0, 6.5), 'nutrition': {'nitrogen': {'min': 120, 'max': 150, 'unit': 'kg/ha'}, 'phosphorus': {'min': 60, 'max': 80, 'unit': 'kg/ha'}, 'potassium': {'min': 40, 'max': 60, 'unit': 'kg/ha'}}
    },
    'maize': {
        'name': 'Maize (Corn)', 'category': 'Food Grains (Cereals & Millets)',
        'min_temp': 18, 'max_temp': 32, 'min_rainfall': 500, 'max_rainfall': 1200,
        'min_ph': 5.5, 'max_ph': 7.5, 'nitrogen_req': 'High', 'phosphorus_req': 'Medium', 'potassium_req': 'High',
        'yield_range': (6.0, 9.0), 'nutrition': {'nitrogen': {'min': 150, 'max': 200, 'unit': 'kg/ha'}, 'phosphorus': {'min': 60, 'max': 80, 'unit': 'kg/ha'}, 'potassium': {'min': 80, 'max': 120, 'unit': 'kg/ha'}}
    },
    'barley': {
        'name': 'Barley', 'category': 'Food Grains (Cereals & Millets)',
        'min_temp': 12, 'max_temp': 22, 'min_rainfall': 300, 'max_rainfall': 600,
        'min_ph': 6.0, 'max_ph': 8.0, 'nitrogen_req': 'Medium', 'phosphorus_req': 'Medium', 'potassium_req': 'Low',
        'yield_range': (3.0, 5.0), 'nutrition': {'nitrogen': {'min': 80, 'max': 120, 'unit': 'kg/ha'}, 'phosphorus': {'min': 40, 'max': 60, 'unit': 'kg/ha'}, 'potassium': {'min': 30, 'max': 50, 'unit': 'kg/ha'}}
    },
    'jowar': {
        'name': 'Jowar (Sorghum)', 'category': 'Food Grains (Cereals & Millets)',
        'min_temp': 20, 'max_temp': 35, 'min_rainfall': 400, 'max_rainfall': 800,
        'min_ph': 6.0, 'max_ph': 8.5, 'nitrogen_req': 'Medium', 'phosphorus_req': 'Medium', 'potassium_req': 'Low',
        'yield_range': (2.5, 4.0), 'nutrition': {'nitrogen': {'min': 60, 'max': 100, 'unit': 'kg/ha'}, 'phosphorus': {'min': 30, 'max': 50, 'unit': 'kg/ha'}, 'potassium': {'min': 20, 'max': 40, 'unit': 'kg/ha'}}
    },
    'bajra': {
        'name': 'Bajra (Pearl Millet)', 'category': 'Food Grains (Cereals & Millets)',
        'min_temp': 25, 'max_temp': 35, 'min_rainfall': 300, 'max_rainfall': 600,
        'min_ph': 6.5, 'max_ph': 8.5, 'nitrogen_req': 'Low', 'phosphorus_req': 'Low', 'potassium_req': 'Low',
        'yield_range': (1.5, 3.0), 'nutrition': {'nitrogen': {'min': 40, 'max': 80, 'unit': 'kg/ha'}, 'phosphorus': {'min': 20, 'max': 40, 'unit': 'kg/ha'}, 'potassium': {'min': 15, 'max': 30, 'unit': 'kg/ha'}}
    },
    'ragi': {
        'name': 'Ragi (Finger Millet)', 'category': 'Food Grains (Cereals & Millets)',
        'min_temp': 20, 'max_temp': 30, 'min_rainfall': 600, 'max_rainfall': 1000,
        'min_ph': 5.5, 'max_ph': 7.5, 'nitrogen_req': 'Medium', 'phosphorus_req': 'Medium', 'potassium_req': 'Medium',
        'yield_range': (2.0, 3.5), 'nutrition': {'nitrogen': {'min': 60, 'max': 100, 'unit': 'kg/ha'}, 'phosphorus': {'min': 30, 'max': 50, 'unit': 'kg/ha'}, 'potassium': {'min': 25, 'max': 45, 'unit': 'kg/ha'}}
    },
    
    # Pulses (Legumes)
    'gram': {
        'name': 'Gram (Chickpea)', 'category': 'Pulses (Legumes)',
        'min_temp': 15, 'max_temp': 30, 'min_rainfall': 400, 'max_rainfall': 800,
        'min_ph': 6.0, 'max_ph': 7.5, 'nitrogen_req': 'Low', 'phosphorus_req': 'Medium', 'potassium_req': 'Low',
        'yield_range': (1.5, 2.5), 'nutrition': {'nitrogen': {'min': 20, 'max': 40, 'unit': 'kg/ha'}, 'phosphorus': {'min': 40, 'max': 60, 'unit': 'kg/ha'}, 'potassium': {'min': 20, 'max': 40, 'unit': 'kg/ha'}}
    },
    'pigeon_pea': {
        'name': 'Pigeon Pea (Arhar/Tur)', 'category': 'Pulses (Legumes)',
        'min_temp': 20, 'max_temp': 35, 'min_rainfall': 600, 'max_rainfall': 1200,
        'min_ph': 6.0, 'max_ph': 8.0, 'nitrogen_req': 'Low', 'phosphorus_req': 'Medium', 'potassium_req': 'Low',
        'yield_range': (1.0, 2.0), 'nutrition': {'nitrogen': {'min': 20, 'max': 40, 'unit': 'kg/ha'}, 'phosphorus': {'min': 40, 'max': 60, 'unit': 'kg/ha'}, 'potassium': {'min': 20, 'max': 40, 'unit': 'kg/ha'}}
    },
    'moong': {
        'name': 'Moong (Green Gram)', 'category': 'Pulses (Legumes)',
        'min_temp': 25, 'max_temp': 35, 'min_rainfall': 400, 'max_rainfall': 800,
        'min_ph': 6.0, 'max_ph': 7.5, 'nitrogen_req': 'Low', 'phosphorus_req': 'Medium', 'potassium_req': 'Low',
        'yield_range': (1.0, 1.8), 'nutrition': {'nitrogen': {'min': 20, 'max': 40, 'unit': 'kg/ha'}, 'phosphorus': {'min': 40, 'max': 60, 'unit': 'kg/ha'}, 'potassium': {'min': 20, 'max': 40, 'unit': 'kg/ha'}}
    },
    'urad': {
        'name': 'Urad (Black Gram)', 'category': 'Pulses (Legumes)',
        'min_temp': 25, 'max_temp': 35, 'min_rainfall': 400, 'max_rainfall': 800,
        'min_ph': 6.0, 'max_ph': 7.5, 'nitrogen_req': 'Low', 'phosphorus_req': 'Medium', 'potassium_req': 'Low',
        'yield_range': (1.0, 1.8), 'nutrition': {'nitrogen': {'min': 20, 'max': 40, 'unit': 'kg/ha'}, 'phosphorus': {'min': 40, 'max': 60, 'unit': 'kg/ha'}, 'potassium': {'min': 20, 'max': 40, 'unit': 'kg/ha'}}
    },
    'masoor': {
        'name': 'Masoor (Lentil)', 'category': 'Pulses (Legumes)',
        'min_temp': 15, 'max_temp': 25, 'min_rainfall': 300, 'max_rainfall': 600,
        'min_ph': 6.0, 'max_ph': 7.5, 'nitrogen_req': 'Low', 'phosphorus_req': 'Medium', 'potassium_req': 'Low',
        'yield_range': (1.0, 1.5), 'nutrition': {'nitrogen': {'min': 20, 'max': 40, 'unit': 'kg/ha'}, 'phosphorus': {'min': 40, 'max': 60, 'unit': 'kg/ha'}, 'potassium': {'min': 20, 'max': 40, 'unit': 'kg/ha'}}
    },
    'peas': {
        'name': 'Peas', 'category': 'Pulses (Legumes)',
        'min_temp': 10, 'max_temp': 25, 'min_rainfall': 400, 'max_rainfall': 800,
        'min_ph': 6.0, 'max_ph': 7.5, 'nitrogen_req': 'Low', 'phosphorus_req': 'Medium', 'potassium_req': 'Low',
        'yield_range': (2.0, 3.0), 'nutrition': {'nitrogen': {'min': 20, 'max': 40, 'unit': 'kg/ha'}, 'phosphorus': {'min': 40, 'max': 60, 'unit': 'kg/ha'}, 'potassium': {'min': 20, 'max': 40, 'unit': 'kg/ha'}}
    },
    'lobia': {
        'name': 'Lobia (Cowpea)', 'category': 'Pulses (Legumes)',
        'min_temp': 25, 'max_temp': 35, 'min_rainfall': 400, 'max_rainfall': 800,
        'min_ph': 6.0, 'max_ph': 7.5, 'nitrogen_req': 'Low', 'phosphorus_req': 'Medium', 'potassium_req': 'Low',
        'yield_range': (1.5, 2.5), 'nutrition': {'nitrogen': {'min': 20, 'max': 40, 'unit': 'kg/ha'}, 'phosphorus': {'min': 40, 'max': 60, 'unit': 'kg/ha'}, 'potassium': {'min': 20, 'max': 40, 'unit': 'kg/ha'}}
    },
    'soybean': {
        'name': 'Soybean', 'category': 'Pulses (Legumes)',
        'min_temp': 20, 'max_temp': 30, 'min_rainfall': 500, 'max_rainfall': 1000,
        'min_ph': 6.0, 'max_ph': 7.5, 'nitrogen_req': 'Low', 'phosphorus_req': 'Medium', 'potassium_req': 'Medium',
        'yield_range': (2.0, 3.0), 'nutrition': {'nitrogen': {'min': 20, 'max': 40, 'unit': 'kg/ha'}, 'phosphorus': {'min': 40, 'max': 60, 'unit': 'kg/ha'}, 'potassium': {'min': 40, 'max': 60, 'unit': 'kg/ha'}}
    },
    
    # Oilseeds
    'groundnut': {
        'name': 'Groundnut (Peanut)', 'category': 'Oilseeds',
        'min_temp': 25, 'max_temp': 35, 'min_rainfall': 500, 'max_rainfall': 1000,
        'min_ph': 6.0, 'max_ph': 7.5, 'nitrogen_req': 'Low', 'phosphorus_req': 'Medium', 'potassium_req': 'Medium',
        'yield_range': (2.0, 3.5), 'nutrition': {'nitrogen': {'min': 20, 'max': 40, 'unit': 'kg/ha'}, 'phosphorus': {'min': 40, 'max': 60, 'unit': 'kg/ha'}, 'potassium': {'min': 40, 'max': 60, 'unit': 'kg/ha'}}
    },
    'mustard': {
        'name': 'Mustard & Rapeseed', 'category': 'Oilseeds',
        'min_temp': 15, 'max_temp': 25, 'min_rainfall': 400, 'max_rainfall': 800,
        'min_ph': 6.0, 'max_ph': 7.5, 'nitrogen_req': 'Medium', 'phosphorus_req': 'Medium', 'potassium_req': 'Medium',
        'yield_range': (1.5, 2.5), 'nutrition': {'nitrogen': {'min': 60, 'max': 100, 'unit': 'kg/ha'}, 'phosphorus': {'min': 40, 'max': 60, 'unit': 'kg/ha'}, 'potassium': {'min': 40, 'max': 60, 'unit': 'kg/ha'}}
    },
    'sunflower': {
        'name': 'Sunflower', 'category': 'Oilseeds',
        'min_temp': 20, 'max_temp': 30, 'min_rainfall': 400, 'max_rainfall': 800,
        'min_ph': 6.0, 'max_ph': 8.0, 'nitrogen_req': 'Medium', 'phosphorus_req': 'Medium', 'potassium_req': 'Medium',
        'yield_range': (1.5, 2.5), 'nutrition': {'nitrogen': {'min': 60, 'max': 100, 'unit': 'kg/ha'}, 'phosphorus': {'min': 40, 'max': 60, 'unit': 'kg/ha'}, 'potassium': {'min': 40, 'max': 60, 'unit': 'kg/ha'}}
    },
    'sesamum': {
        'name': 'Sesamum (Til)', 'category': 'Oilseeds',
        'min_temp': 25, 'max_temp': 35, 'min_rainfall': 400, 'max_rainfall': 800,
        'min_ph': 6.0, 'max_ph': 8.0, 'nitrogen_req': 'Low', 'phosphorus_req': 'Medium', 'potassium_req': 'Low',
        'yield_range': (0.8, 1.5), 'nutrition': {'nitrogen': {'min': 30, 'max': 50, 'unit': 'kg/ha'}, 'phosphorus': {'min': 30, 'max': 50, 'unit': 'kg/ha'}, 'potassium': {'min': 20, 'max': 40, 'unit': 'kg/ha'}}
    },
    'castor': {
        'name': 'Castor Seed', 'category': 'Oilseeds',
        'min_temp': 20, 'max_temp': 35, 'min_rainfall': 500, 'max_rainfall': 1000,
        'min_ph': 6.0, 'max_ph': 8.0, 'nitrogen_req': 'Medium', 'phosphorus_req': 'Medium', 'potassium_req': 'Medium',
        'yield_range': (1.5, 2.5), 'nutrition': {'nitrogen': {'min': 60, 'max': 100, 'unit': 'kg/ha'}, 'phosphorus': {'min': 40, 'max': 60, 'unit': 'kg/ha'}, 'potassium': {'min': 40, 'max': 60, 'unit': 'kg/ha'}}
    },
    
    # Commercial / Cash Crops
    'cotton': {
        'name': 'Cotton', 'category': 'Commercial / Cash Crops',
        'min_temp': 20, 'max_temp': 35, 'min_rainfall': 600, 'max_rainfall': 1200,
        'min_ph': 5.5, 'max_ph': 8.5, 'nitrogen_req': 'Medium', 'phosphorus_req': 'Medium', 'potassium_req': 'High',
        'yield_range': (2.0, 3.5), 'nutrition': {'nitrogen': {'min': 80, 'max': 120, 'unit': 'kg/ha'}, 'phosphorus': {'min': 40, 'max': 60, 'unit': 'kg/ha'}, 'potassium': {'min': 60, 'max': 100, 'unit': 'kg/ha'}}
    },
    'sugarcane': {
        'name': 'Sugarcane', 'category': 'Commercial / Cash Crops',
        'min_temp': 20, 'max_temp': 38, 'min_rainfall': 1500, 'max_rainfall': 2500,
        'min_ph': 6.0, 'max_ph': 8.0, 'nitrogen_req': 'High', 'phosphorus_req': 'Medium', 'potassium_req': 'High',
        'yield_range': (70.0, 120.0), 'nutrition': {'nitrogen': {'min': 200, 'max': 300, 'unit': 'kg/ha'}, 'phosphorus': {'min': 60, 'max': 100, 'unit': 'kg/ha'}, 'potassium': {'min': 150, 'max': 250, 'unit': 'kg/ha'}}
    },
    'jute': {
        'name': 'Jute', 'category': 'Commercial / Cash Crops',
        'min_temp': 25, 'max_temp': 35, 'min_rainfall': 1500, 'max_rainfall': 2500,
        'min_ph': 6.0, 'max_ph': 7.5, 'nitrogen_req': 'Medium', 'phosphorus_req': 'Medium', 'potassium_req': 'Medium',
        'yield_range': (2.5, 4.0), 'nutrition': {'nitrogen': {'min': 60, 'max': 100, 'unit': 'kg/ha'}, 'phosphorus': {'min': 40, 'max': 60, 'unit': 'kg/ha'}, 'potassium': {'min': 40, 'max': 60, 'unit': 'kg/ha'}}
    },
    'tobacco': {
        'name': 'Tobacco', 'category': 'Commercial / Cash Crops',
        'min_temp': 20, 'max_temp': 30, 'min_rainfall': 800, 'max_rainfall': 1500,
        'min_ph': 5.5, 'max_ph': 7.0, 'nitrogen_req': 'High', 'phosphorus_req': 'Medium', 'potassium_req': 'High',
        'yield_range': (1.5, 2.5), 'nutrition': {'nitrogen': {'min': 100, 'max': 150, 'unit': 'kg/ha'}, 'phosphorus': {'min': 40, 'max': 60, 'unit': 'kg/ha'}, 'potassium': {'min': 80, 'max': 120, 'unit': 'kg/ha'}}
    },
    
    # Horticulture Crops (Fruits)
    'mango': {
        'name': 'Mango', 'category': 'Horticulture Crops (Fruits)',
        'min_temp': 25, 'max_temp': 35, 'min_rainfall': 800, 'max_rainfall': 1500,
        'min_ph': 6.0, 'max_ph': 7.5, 'nitrogen_req': 'Medium', 'phosphorus_req': 'Medium', 'potassium_req': 'High',
        'yield_range': (8.0, 15.0), 'nutrition': {'nitrogen': {'min': 80, 'max': 120, 'unit': 'kg/ha'}, 'phosphorus': {'min': 40, 'max': 60, 'unit': 'kg/ha'}, 'potassium': {'min': 80, 'max': 120, 'unit': 'kg/ha'}}
    },
    'banana': {
        'name': 'Banana', 'category': 'Horticulture Crops (Fruits)',
        'min_temp': 25, 'max_temp': 35, 'min_rainfall': 1000, 'max_rainfall': 2000,
        'min_ph': 6.0, 'max_ph': 7.5, 'nitrogen_req': 'High', 'phosphorus_req': 'Medium', 'potassium_req': 'High',
        'yield_range': (25.0, 40.0), 'nutrition': {'nitrogen': {'min': 150, 'max': 200, 'unit': 'kg/ha'}, 'phosphorus': {'min': 60, 'max': 80, 'unit': 'kg/ha'}, 'potassium': {'min': 200, 'max': 300, 'unit': 'kg/ha'}}
    },
    'guava': {
        'name': 'Guava', 'category': 'Horticulture Crops (Fruits)',
        'min_temp': 20, 'max_temp': 30, 'min_rainfall': 600, 'max_rainfall': 1200,
        'min_ph': 6.0, 'max_ph': 7.5, 'nitrogen_req': 'Medium', 'phosphorus_req': 'Medium', 'potassium_req': 'Medium',
        'yield_range': (15.0, 25.0), 'nutrition': {'nitrogen': {'min': 80, 'max': 120, 'unit': 'kg/ha'}, 'phosphorus': {'min': 40, 'max': 60, 'unit': 'kg/ha'}, 'potassium': {'min': 60, 'max': 80, 'unit': 'kg/ha'}}
    },
    'papaya': {
        'name': 'Papaya', 'category': 'Horticulture Crops (Fruits)',
        'min_temp': 25, 'max_temp': 35, 'min_rainfall': 800, 'max_rainfall': 1500,
        'min_ph': 6.0, 'max_ph': 7.5, 'nitrogen_req': 'Medium', 'phosphorus_req': 'Medium', 'potassium_req': 'High',
        'yield_range': (20.0, 35.0), 'nutrition': {'nitrogen': {'min': 80, 'max': 120, 'unit': 'kg/ha'}, 'phosphorus': {'min': 40, 'max': 60, 'unit': 'kg/ha'}, 'potassium': {'min': 80, 'max': 120, 'unit': 'kg/ha'}}
    },
    'citrus': {
        'name': 'Citrus Fruits', 'category': 'Horticulture Crops (Fruits)',
        'min_temp': 15, 'max_temp': 30, 'min_rainfall': 600, 'max_rainfall': 1200,
        'min_ph': 6.0, 'max_ph': 7.5, 'nitrogen_req': 'Medium', 'phosphorus_req': 'Medium', 'potassium_req': 'High',
        'yield_range': (15.0, 25.0), 'nutrition': {'nitrogen': {'min': 80, 'max': 120, 'unit': 'kg/ha'}, 'phosphorus': {'min': 40, 'max': 60, 'unit': 'kg/ha'}, 'potassium': {'min': 80, 'max': 120, 'unit': 'kg/ha'}}
    },
    
    # Vegetables
    'potato': {
        'name': 'Potato', 'category': 'Vegetables',
        'min_temp': 15, 'max_temp': 25, 'min_rainfall': 500, 'max_rainfall': 1000,
        'min_ph': 5.5, 'max_ph': 7.0, 'nitrogen_req': 'High', 'phosphorus_req': 'High', 'potassium_req': 'High',
        'yield_range': (20.0, 35.0), 'nutrition': {'nitrogen': {'min': 120, 'max': 180, 'unit': 'kg/ha'}, 'phosphorus': {'min': 60, 'max': 100, 'unit': 'kg/ha'}, 'potassium': {'min': 100, 'max': 150, 'unit': 'kg/ha'}}
    },
    'tomato': {
        'name': 'Tomato', 'category': 'Vegetables',
        'min_temp': 20, 'max_temp': 30, 'min_rainfall': 600, 'max_rainfall': 1200,
        'min_ph': 6.0, 'max_ph': 7.0, 'nitrogen_req': 'High', 'phosphorus_req': 'Medium', 'potassium_req': 'High',
        'yield_range': (25.0, 40.0), 'nutrition': {'nitrogen': {'min': 100, 'max': 150, 'unit': 'kg/ha'}, 'phosphorus': {'min': 40, 'max': 60, 'unit': 'kg/ha'}, 'potassium': {'min': 80, 'max': 120, 'unit': 'kg/ha'}}
    },
    'onion': {
        'name': 'Onion', 'category': 'Vegetables',
        'min_temp': 15, 'max_temp': 30, 'min_rainfall': 400, 'max_rainfall': 800,
        'min_ph': 6.0, 'max_ph': 7.5, 'nitrogen_req': 'Medium', 'phosphorus_req': 'Medium', 'potassium_req': 'Medium',
        'yield_range': (15.0, 25.0), 'nutrition': {'nitrogen': {'min': 60, 'max': 100, 'unit': 'kg/ha'}, 'phosphorus': {'min': 40, 'max': 60, 'unit': 'kg/ha'}, 'potassium': {'min': 40, 'max': 60, 'unit': 'kg/ha'}}
    },
    'brinjal': {
        'name': 'Brinjal (Eggplant)', 'category': 'Vegetables',
        'min_temp': 20, 'max_temp': 30, 'min_rainfall': 600, 'max_rainfall': 1200,
        'min_ph': 6.0, 'max_ph': 7.0, 'nitrogen_req': 'Medium', 'phosphorus_req': 'Medium', 'potassium_req': 'Medium',
        'yield_range': (20.0, 30.0), 'nutrition': {'nitrogen': {'min': 80, 'max': 120, 'unit': 'kg/ha'}, 'phosphorus': {'min': 40, 'max': 60, 'unit': 'kg/ha'}, 'potassium': {'min': 40, 'max': 60, 'unit': 'kg/ha'}}
    },
    'cabbage': {
        'name': 'Cabbage', 'category': 'Vegetables',
        'min_temp': 15, 'max_temp': 25, 'min_rainfall': 500, 'max_rainfall': 1000,
        'min_ph': 6.0, 'max_ph': 7.0, 'nitrogen_req': 'High', 'phosphorus_req': 'Medium', 'potassium_req': 'Medium',
        'yield_range': (25.0, 35.0), 'nutrition': {'nitrogen': {'min': 100, 'max': 150, 'unit': 'kg/ha'}, 'phosphorus': {'min': 40, 'max': 60, 'unit': 'kg/ha'}, 'potassium': {'min': 60, 'max': 80, 'unit': 'kg/ha'}}
    },
    
    # Spices & Condiments
    'chillies': {
        'name': 'Chillies', 'category': 'Spices & Condiments',
        'min_temp': 20, 'max_temp': 30, 'min_rainfall': 600, 'max_rainfall': 1200,
        'min_ph': 6.0, 'max_ph': 7.0, 'nitrogen_req': 'Medium', 'phosphorus_req': 'Medium', 'potassium_req': 'Medium',
        'yield_range': (2.0, 3.5), 'nutrition': {'nitrogen': {'min': 80, 'max': 120, 'unit': 'kg/ha'}, 'phosphorus': {'min': 40, 'max': 60, 'unit': 'kg/ha'}, 'potassium': {'min': 40, 'max': 60, 'unit': 'kg/ha'}}
    },
    'turmeric': {
        'name': 'Turmeric', 'category': 'Spices & Condiments',
        'min_temp': 20, 'max_temp': 35, 'min_rainfall': 800, 'max_rainfall': 1500,
        'min_ph': 6.0, 'max_ph': 7.5, 'nitrogen_req': 'Medium', 'phosphorus_req': 'Medium', 'potassium_req': 'High',
        'yield_range': (15.0, 25.0), 'nutrition': {'nitrogen': {'min': 80, 'max': 120, 'unit': 'kg/ha'}, 'phosphorus': {'min': 40, 'max': 60, 'unit': 'kg/ha'}, 'potassium': {'min': 80, 'max': 120, 'unit': 'kg/ha'}}
    },
    'ginger': {
        'name': 'Ginger', 'category': 'Spices & Condiments',
        'min_temp': 20, 'max_temp': 35, 'min_rainfall': 800, 'max_rainfall': 1500,
        'min_ph': 6.0, 'max_ph': 7.5, 'nitrogen_req': 'Medium', 'phosphorus_req': 'Medium', 'potassium_req': 'High',
        'yield_range': (15.0, 25.0), 'nutrition': {'nitrogen': {'min': 80, 'max': 120, 'unit': 'kg/ha'}, 'phosphorus': {'min': 40, 'max': 60, 'unit': 'kg/ha'}, 'potassium': {'min': 80, 'max': 120, 'unit': 'kg/ha'}}
    },
    'garlic': {
        'name': 'Garlic', 'category': 'Spices & Condiments',
        'min_temp': 15, 'max_temp': 25, 'min_rainfall': 400, 'max_rainfall': 800,
        'min_ph': 6.0, 'max_ph': 7.5, 'nitrogen_req': 'Medium', 'phosphorus_req': 'Medium', 'potassium_req': 'Medium',
        'yield_range': (8.0, 15.0), 'nutrition': {'nitrogen': {'min': 60, 'max': 100, 'unit': 'kg/ha'}, 'phosphorus': {'min': 40, 'max': 60, 'unit': 'kg/ha'}, 'potassium': {'min': 40, 'max': 60, 'unit': 'kg/ha'}}
    },
    
    # Plantation Crops
    'tea': {
        'name': 'Tea', 'category': 'Plantation Crops',
        'min_temp': 20, 'max_temp': 30, 'min_rainfall': 1500, 'max_rainfall': 2500,
        'min_ph': 5.0, 'max_ph': 6.5, 'nitrogen_req': 'High', 'phosphorus_req': 'Medium', 'potassium_req': 'Medium',
        'yield_range': (2.0, 3.5), 'nutrition': {'nitrogen': {'min': 120, 'max': 180, 'unit': 'kg/ha'}, 'phosphorus': {'min': 40, 'max': 60, 'unit': 'kg/ha'}, 'potassium': {'min': 60, 'max': 80, 'unit': 'kg/ha'}}
    },
    'coffee': {
        'name': 'Coffee', 'category': 'Plantation Crops',
        'min_temp': 15, 'max_temp': 25, 'min_rainfall': 1500, 'max_rainfall': 2500,
        'min_ph': 5.5, 'max_ph': 6.5, 'nitrogen_req': 'Medium', 'phosphorus_req': 'Medium', 'potassium_req': 'Medium',
        'yield_range': (1.0, 2.0), 'nutrition': {'nitrogen': {'min': 80, 'max': 120, 'unit': 'kg/ha'}, 'phosphorus': {'min': 40, 'max': 60, 'unit': 'kg/ha'}, 'potassium': {'min': 40, 'max': 60, 'unit': 'kg/ha'}}
    },
    'coconut': {
        'name': 'Coconut', 'category': 'Plantation Crops',
        'min_temp': 25, 'max_temp': 35, 'min_rainfall': 1000, 'max_rainfall': 2000,
        'min_ph': 6.0, 'max_ph': 8.0, 'nitrogen_req': 'Medium', 'phosphorus_req': 'Medium', 'potassium_req': 'High',
        'yield_range': (80.0, 120.0), 'nutrition': {'nitrogen': {'min': 80, 'max': 120, 'unit': 'kg/ha'}, 'phosphorus': {'min': 40, 'max': 60, 'unit': 'kg/ha'}, 'potassium': {'min': 100, 'max': 150, 'unit': 'kg/ha'}}
    },
    
    # Medicinal & Aromatic Crops
    'aloe_vera': {
        'name': 'Aloe Vera', 'category': 'Medicinal & Aromatic Crops',
        'min_temp': 20, 'max_temp': 35, 'min_rainfall': 400, 'max_rainfall': 800,
        'min_ph': 6.0, 'max_ph': 8.0, 'nitrogen_req': 'Low', 'phosphorus_req': 'Low', 'potassium_req': 'Low',
        'yield_range': (20.0, 35.0), 'nutrition': {'nitrogen': {'min': 40, 'max': 80, 'unit': 'kg/ha'}, 'phosphorus': {'min': 20, 'max': 40, 'unit': 'kg/ha'}, 'potassium': {'min': 30, 'max': 50, 'unit': 'kg/ha'}}
    },
    'tulsi': {
        'name': 'Tulsi (Holy Basil)', 'category': 'Medicinal & Aromatic Crops',
        'min_temp': 20, 'max_temp': 30, 'min_rainfall': 600, 'max_rainfall': 1200,
        'min_ph': 6.0, 'max_ph': 7.5, 'nitrogen_req': 'Medium', 'phosphorus_req': 'Medium', 'potassium_req': 'Medium',
        'yield_range': (2.0, 3.5), 'nutrition': {'nitrogen': {'min': 60, 'max': 100, 'unit': 'kg/ha'}, 'phosphorus': {'min': 40, 'max': 60, 'unit': 'kg/ha'}, 'potassium': {'min': 40, 'max': 60, 'unit': 'kg/ha'}}
    },
    'ashwagandha': {
        'name': 'Ashwagandha', 'category': 'Medicinal & Aromatic Crops',
        'min_temp': 20, 'max_temp': 35, 'min_rainfall': 400, 'max_rainfall': 800,
        'min_ph': 6.0, 'max_ph': 8.0, 'nitrogen_req': 'Low', 'phosphorus_req': 'Medium', 'potassium_req': 'Low',
        'yield_range': (1.5, 2.5), 'nutrition': {'nitrogen': {'min': 40, 'max': 80, 'unit': 'kg/ha'}, 'phosphorus': {'min': 40, 'max': 60, 'unit': 'kg/ha'}, 'potassium': {'min': 20, 'max': 40, 'unit': 'kg/ha'}}
    },
    'mentha': {
        'name': 'Mentha (Mint)', 'category': 'Medicinal & Aromatic Crops',
        'min_temp': 20, 'max_temp': 30, 'min_rainfall': 600, 'max_rainfall': 1200,
        'min_ph': 6.0, 'max_ph': 7.5, 'nitrogen_req': 'Medium', 'phosphorus_req': 'Medium', 'potassium_req': 'Medium',
        'yield_range': (2.0, 3.5), 'nutrition': {'nitrogen': {'min': 60, 'max': 100, 'unit': 'kg/ha'}, 'phosphorus': {'min': 40, 'max': 60, 'unit': 'kg/ha'}, 'potassium': {'min': 40, 'max': 60, 'unit': 'kg/ha'}}
    },
	'lemongrass': {
        'name': 'Lemongrass', 'category': 'Medicinal & Aromatic Crops',
        'min_temp': 20, 'max_temp': 35, 'min_rainfall': 600, 'max_rainfall': 1200,
        'min_ph': 6.0, 'max_ph': 7.5, 'nitrogen_req': 'Medium', 'phosphorus_req': 'Medium', 'potassium_req': 'Medium',
        'yield_range': (15.0, 25.0), 'nutrition': {'nitrogen': {'min': 60, 'max': 100, 'unit': 'kg/ha'}, 'phosphorus': {'min': 40, 'max': 60, 'unit': 'kg/ha'}, 'potassium': {'min': 40, 'max': 60, 'unit': 'kg/ha'}}
    }
}

# Growth metadata: suitable seasons and typical crop duration (days)
CROP_GROWTH_INFO = {
    # Food Grains
    'rice': {'seasons': ['Kharif'], 'duration_days': (100, 150)},
    'wheat': {'seasons': ['Rabi'], 'duration_days': (120, 150)},
    'maize': {'seasons': ['Kharif', 'Rabi'], 'duration_days': (90, 120)},
    'barley': {'seasons': ['Rabi'], 'duration_days': (90, 110)},
    'jowar': {'seasons': ['Kharif'], 'duration_days': (110, 120)},
    'bajra': {'seasons': ['Kharif'], 'duration_days': (75, 90)},
    'ragi': {'seasons': ['Kharif'], 'duration_days': (100, 120)},

    # Pulses
    'gram': {'seasons': ['Rabi'], 'duration_days': (110, 120)},
    'pigeon_pea': {'seasons': ['Kharif'], 'duration_days': (150, 210)},
    'moong': {'seasons': ['Kharif', 'Summer'], 'duration_days': (60, 70)},
    'urad': {'seasons': ['Kharif'], 'duration_days': (70, 90)},
    'masoor': {'seasons': ['Rabi'], 'duration_days': (100, 120)},
    'peas': {'seasons': ['Rabi'], 'duration_days': (100, 120)},
    'lobia': {'seasons': ['Kharif', 'Summer'], 'duration_days': (70, 100)},
    'soybean': {'seasons': ['Kharif'], 'duration_days': (90, 120)},

    # Oilseeds
    'groundnut': {'seasons': ['Kharif', 'Summer'], 'duration_days': (100, 120)},
    'mustard': {'seasons': ['Rabi'], 'duration_days': (110, 130)},
    'sunflower': {'seasons': ['Kharif', 'Rabi'], 'duration_days': (80, 100)},
    'sesamum': {'seasons': ['Kharif'], 'duration_days': (80, 100)},
    'castor': {'seasons': ['Kharif'], 'duration_days': (150, 180)},

    # Commercial
    'cotton': {'seasons': ['Kharif'], 'duration_days': (150, 180)},
    'sugarcane': {'seasons': ['Annual'], 'duration_days': (300, 420)},
    'jute': {'seasons': ['Kharif'], 'duration_days': (120, 150)},
    'tobacco': {'seasons': ['Rabi'], 'duration_days': (110, 130)},

    # Horticulture (indicative for fruiting cycle)
    'mango': {'seasons': ['Summer harvest'], 'duration_days': (300, 365)},
    'banana': {'seasons': ['Year-round (warm)'], 'duration_days': (270, 330)},
    'guava': {'seasons': ['Monsoon/Winter harvest'], 'duration_days': (180, 240)},
    'papaya': {'seasons': ['Year-round (warm)'], 'duration_days': (240, 300)},
    'citrus': {'seasons': ['Winter harvest'], 'duration_days': (240, 300)},

    # Vegetables
    'potato': {'seasons': ['Rabi'], 'duration_days': (90, 120)},
    'tomato': {'seasons': ['Year-round (mild)'], 'duration_days': (90, 110)},
    'onion': {'seasons': ['Rabi', 'Kharif'], 'duration_days': (100, 120)},
    'brinjal': {'seasons': ['Year-round (mild)'], 'duration_days': (120, 150)},
    'cabbage': {'seasons': ['Rabi'], 'duration_days': (90, 120)},

    # Spices
    'chillies': {'seasons': ['Kharif', 'Rabi'], 'duration_days': (120, 150)},
    'turmeric': {'seasons': ['Kharif'], 'duration_days': (210, 240)},
    'ginger': {'seasons': ['Kharif'], 'duration_days': (210, 240)},
    'garlic': {'seasons': ['Rabi'], 'duration_days': (120, 150)},

    # Plantation
    'tea': {'seasons': ['Perennial'], 'duration_days': (365, 365)},
    'coffee': {'seasons': ['Perennial'], 'duration_days': (365, 365)},
    'coconut': {'seasons': ['Perennial'], 'duration_days': (365, 365)},

    # Medicinal & Aromatic
    'aloe_vera': {'seasons': ['Summer', 'Kharif'], 'duration_days': (180, 240)},
    'tulsi': {'seasons': ['Kharif'], 'duration_days': (90, 120)},
    'ashwagandha': {'seasons': ['Kharif'], 'duration_days': (150, 180)},
    'mentha': {'seasons': ['Rabi', 'Summer'], 'duration_days': (90, 120)},
    'lemongrass': {'seasons': ['Perennial'], 'duration_days': (240, 365)}
}

def get_crop_growth_info(crop_key):
    info = CROP_GROWTH_INFO.get(crop_key, None)
    if info:
        return info['seasons'], info['duration_days']
    # Sensible defaults if not specified
    return ['Kharif', 'Rabi'], (90, 120)

def get_crop_categories():
    """Get all available crop categories with detailed crop information"""
    categories = {}
    for crop_key, crop_info in CROP_DATA.items():
        category = crop_info['category']
        if category not in categories:
            categories[category] = []
        
        # Get nutritional requirements
        nutrition = crop_info.get('nutrition', {})
        
        categories[category].append({
            'key': crop_key,
            'name': crop_info['name'],
            'min_temp': crop_info['min_temp'],
            'max_temp': crop_info['max_temp'],
            'min_rainfall': crop_info['min_rainfall'],
            'max_rainfall': crop_info['max_rainfall'],
            'min_ph': crop_info['min_ph'],
            'max_ph': crop_info['max_ph'],
            'nitrogen_req': crop_info['nitrogen_req'],
            'phosphorus_req': crop_info['phosphorus_req'],
            'potassium_req': crop_info['potassium_req'],
            'yield_range': crop_info['yield_range'],
            'nitrogen_min': nutrition.get('nitrogen', {}).get('min', 0),
            'nitrogen_max': nutrition.get('nitrogen', {}).get('max', 0),
            'phosphorus_min': nutrition.get('phosphorus', {}).get('min', 0),
            'phosphorus_max': nutrition.get('phosphorus', {}).get('max', 0),
            'potassium_min': nutrition.get('potassium', {}).get('min', 0),
            'potassium_max': nutrition.get('potassium', {}).get('max', 0),
            'organic_carbon_min': 0.5,  # Default minimum
            'organic_carbon_max': 2.0,  # Default maximum
            'humidity_min': 40,  # Default minimum
            'humidity_max': 90   # Default maximum
        })
    return categories

def generate_synthetic_data():
    """Generate synthetic training data for crop recommendation"""
    np.random.seed(42)
    n_samples = 1000
    
    data = []
    for crop_name, crop_info in CROP_DATA.items():
        for _ in range(n_samples // len(CROP_DATA)):
            # Generate data within crop-specific ranges
            temp = np.random.uniform(crop_info['min_temp'], crop_info['max_temp'])
            rainfall = np.random.uniform(crop_info['min_rainfall'], crop_info['max_rainfall'])
            ph = np.random.uniform(crop_info['min_ph'], crop_info['max_ph'])
            
            # Generate soil nutrients
            nitrogen = np.random.uniform(50, 200)
            phosphorus = np.random.uniform(20, 100)
            potassium = np.random.uniform(20, 100)
            organic_carbon = np.random.uniform(0.5, 2.0)
            humidity = np.random.uniform(40, 90)
            
            # Calculate yield based on conditions
            base_yield = np.random.uniform(*crop_info['yield_range'])
            
            # Adjust yield based on soil conditions
            yield_factor = 1.0
            if nitrogen < 100: yield_factor *= 0.8
            if phosphorus < 50: yield_factor *= 0.9
            if potassium < 50: yield_factor *= 0.9
            if ph < 6.0 or ph > 7.5: yield_factor *= 0.85
            
            predicted_yield = base_yield * yield_factor
            
            data.append([
                ph, nitrogen, phosphorus, potassium, organic_carbon,
                rainfall, temp, humidity, crop_name, predicted_yield
            ])
    
    return pd.DataFrame(data, columns=[
        'ph', 'nitrogen', 'phosphorus', 'potassium', 'organic_carbon',
        'rainfall', 'temperature', 'humidity', 'crop', 'yield'
    ])

def train_models():
    """Train crop recommendation and yield prediction models"""
    data = generate_synthetic_data()
    
    # Prepare features for crop recommendation
    X_crop = data[['ph', 'nitrogen', 'phosphorus', 'potassium', 'organic_carbon', 
                   'rainfall', 'temperature', 'humidity']]
    y_crop = data['crop']
    
    # Train crop recommendation model
    crop_model = RandomForestClassifier(n_estimators=100, random_state=42)
    crop_model.fit(X_crop, y_crop)
    
    # Prepare features for yield prediction
    X_yield = data[['ph', 'nitrogen', 'phosphorus', 'potassium', 'organic_carbon', 
                    'rainfall', 'temperature', 'humidity']]
    y_yield = data['yield']
    
    # Train yield prediction model
    yield_model = RandomForestRegressor(n_estimators=100, random_state=42)
    yield_model.fit(X_yield, y_yield)
    
    return crop_model, yield_model

def predict_crop_and_yield(input_data):
    """Predict crop recommendation and yield using intelligent matching"""
    
    # Get all crops and their suitability scores
    crop_scores = []
    
    for crop_key, crop_info in CROP_DATA.items():
        score = 0
        reasons = []
        
        # Temperature suitability (30% weight)
        temp_score = 0
        if crop_info['min_temp'] <= input_data['temperature'] <= crop_info['max_temp']:
            temp_score = 100
            reasons.append("Temperature " + str(input_data['temperature']) + "C is optimal for " + crop_info['name'])
        elif abs(input_data['temperature'] - crop_info['min_temp']) <= 5 or abs(input_data['temperature'] - crop_info['max_temp']) <= 5:
            temp_score = 70
            reasons.append("Temperature " + str(input_data['temperature']) + "C is near optimal for " + crop_info['name'])
        else:
            temp_score = 30
            reasons.append("Temperature " + str(input_data['temperature']) + "C is suboptimal for " + crop_info['name'])
        
        score += temp_score * 0.30
        
        # Rainfall suitability (25% weight)
        rain_score = 0
        if crop_info['min_rainfall'] <= input_data['rainfall'] <= crop_info['max_rainfall']:
            rain_score = 100
            reasons.append("Rainfall " + str(input_data['rainfall']) + "mm is optimal for " + crop_info['name'])
        elif abs(input_data['rainfall'] - crop_info['min_rainfall']) <= 200 or abs(input_data['rainfall'] - crop_info['max_rainfall']) <= 200:
            rain_score = 70
            reasons.append("Rainfall " + str(input_data['rainfall']) + "mm is near optimal for " + crop_info['name'])
        else:
            rain_score = 30
            reasons.append("Rainfall " + str(input_data['rainfall']) + "mm is suboptimal for " + crop_info['name'])
        
        score += rain_score * 0.25
        
        # Soil pH suitability (20% weight)
        ph_score = 0
        if crop_info['min_ph'] <= input_data['soil_ph'] <= crop_info['max_ph']:
            ph_score = 100
            reasons.append("Soil pH " + str(input_data['soil_ph']) + " is optimal for " + crop_info['name'])
        elif abs(input_data['soil_ph'] - crop_info['min_ph']) <= 0.5 or abs(input_data['soil_ph'] - crop_info['max_ph']) <= 0.5:
            ph_score = 70
            reasons.append("Soil pH " + str(input_data['soil_ph']) + " is near optimal for " + crop_info['name'])
        else:
            ph_score = 30
            reasons.append("Soil pH " + str(input_data['soil_ph']) + " is suboptimal for " + crop_info['name'])
        
        score += ph_score * 0.20
        
        # Nutrient suitability (15% weight)
        nutrition = crop_info.get('nutrition', {})
        nutrient_score = 0
        
        if nutrition:
            n_score = 0
            p_score = 0
            k_score = 0
            
            # Nitrogen
            if 'nitrogen' in nutrition:
                n_req = nutrition['nitrogen']
                if n_req['min'] <= input_data['nitrogen'] <= n_req['max']:
                    n_score = 100
                elif input_data['nitrogen'] >= n_req['min'] * 0.8:
                    n_score = 70
                else:
                    n_score = 40
            
            # Phosphorus
            if 'phosphorus' in nutrition:
                p_req = nutrition['phosphorus']
                if p_req['min'] <= input_data['phosphorus'] <= p_req['max']:
                    p_score = 100
                elif input_data['phosphorus'] >= p_req['min'] * 0.8:
                    p_score = 70
                else:
                    p_score = 40
            
            # Potassium
            if 'potassium' in nutrition:
                k_req = nutrition['potassium']
                if k_req['min'] <= input_data['potassium'] <= k_req['max']:
                    k_score = 100
                elif input_data['potassium'] >= k_req['min'] * 0.8:
                    k_score = 70
                else:
                    k_score = 40
            
            nutrient_score = (n_score + p_score + k_score) / 3
        
        score += nutrient_score * 0.15
        
        # Organic carbon suitability (10% weight)
        oc_score = 0
        if 0.5 <= input_data['organic_carbon'] <= 2.0:
            oc_score = 100
            reasons.append("Organic carbon " + str(input_data['organic_carbon']) + "% is good for " + crop_info['name'])
        elif input_data['organic_carbon'] < 0.5:
            oc_score = 50
            reasons.append("Organic carbon " + str(input_data['organic_carbon']) + "% is low for " + crop_info['name'])
        else:
            oc_score = 80
            reasons.append("Organic carbon " + str(input_data['organic_carbon']) + "% is high for " + crop_info['name'])
        
        score += oc_score * 0.10
        
        # Calculate expected yield based on conditions
        base_yield = np.random.uniform(*crop_info['yield_range'])
        yield_factor = score / 100
        expected_yield = base_yield * yield_factor
        
        crop_scores.append({
            'crop_key': crop_key,
            'crop_name': crop_info['name'],
            'category': crop_info['category'],
            'suitability_score': round(score, 1),
            'expected_yield': round(expected_yield, 2),
            'reasons': reasons,
            'requirements': {
                'temperature': str(crop_info['min_temp']) + "-" + str(crop_info['max_temp']) + "C",
                'rainfall': str(crop_info['min_rainfall']) + "-" + str(crop_info['max_rainfall']) + "mm",
                'ph': str(crop_info['min_ph']) + "-" + str(crop_info['max_ph']),
                'nitrogen': str(nutrition.get('nitrogen', {}).get('min', 0)) + "-" + str(nutrition.get('nitrogen', {}).get('max', 0)) + " kg/ha",
                'phosphorus': str(nutrition.get('phosphorus', {}).get('min', 0)) + "-" + str(nutrition.get('phosphorus', {}).get('max', 0)) + " kg/ha",
                'potassium': str(nutrition.get('potassium', {}).get('min', 0)) + "-" + str(nutrition.get('potassium', {}).get('max', 0)) + " kg/ha"
            }
        })
    
    # Sort crops by suitability score
    crop_scores.sort(key=lambda x: x['suitability_score'], reverse=True)
    
    # Get top recommendations
    top_crop = crop_scores[0]

    # Attach season and duration for top crop and alternatives
    top_seasons, top_duration = get_crop_growth_info(top_crop['crop_key'])
    for alt in crop_scores:
        seasons, duration = get_crop_growth_info(alt['crop_key'])
        alt['seasons'] = seasons
        alt['duration_days'] = duration
    alternatives = crop_scores[1:4]  # Next 3 best options
    
    return {
        'recommended_crop': top_crop['crop_name'],
        'crop_key': top_crop['crop_key'],
        'category': top_crop['category'],
        'suitability_score': top_crop['suitability_score'],
        'predicted_yield': top_crop['expected_yield'],
        'confidence_score': top_crop['suitability_score'] / 100,
        'reasons': top_crop['reasons'],
        'requirements': top_crop['requirements'],
        'seasons': top_seasons,
        'duration_days': top_duration,
        'alternatives': alternatives,
        'all_crops_ranked': crop_scores[:10]  # Top 10 crops
    }

def analyze_nutritional_requirements(crop_name, soil_data):
    """Analyze nutritional requirements and provide actionable suggestions.

    Rules:
    - If below min: recommend adding exactly the deficit to reach min.
    - If within 10% of the range above min: flag as near-min and suggest topping up
      to min + 10% of range.
    - If above max: advise reduction.
    - Otherwise: maintain levels.
    """
    crop_info = CROP_DATA.get(crop_name, {})
    nutrition = crop_info.get('nutrition', {})

    analysis = {}
    recommendations = []

    for nutrient, requirements in nutrition.items():
        current_level = soil_data.get(nutrient, 0)
        min_req = requirements['min']
        max_req = requirements['max']
        unit = requirements['unit']
        range_width = max_req - min_req
        near_min_threshold = min_req + 0.10 * range_width

        if current_level < min_req:
            deficit = round(min_req - current_level, 1)
            analysis[nutrient] = {
                'status': 'Deficient',
                'current': current_level,
                'required': str(min_req) + "-" + str(max_req),
                'deficiency': deficit,
                'unit': unit,
                'recommendation': "Add " + str(deficit) + " " + unit + " of " + nutrient.title() + " (to reach minimum)"
            }
            recommendations.append("Add " + str(deficit) + " " + unit + " of " + nutrient.title() + " for " + crop_info.get('name', crop_name))
        elif current_level > max_req:
            analysis[nutrient] = {
                'status': 'Excess',
                'current': current_level,
                'required': str(min_req) + "-" + str(max_req),
                'unit': unit,
                'recommendation': "Reduce " + nutrient.title() + " application"
            }
        else:
            # Within range; check if near minimum
            if current_level <= near_min_threshold:
                target = round(near_min_threshold, 1)
                top_up = round(max(target - current_level, 0), 1)
                analysis[nutrient] = {
                    'status': 'Near-Minimum',
                    'current': current_level,
                    'required': str(min_req) + "-" + str(max_req),
                    'unit': unit,
                    'recommendation': "Add ~" + str(top_up) + " " + unit + " of " + nutrient.title() + " (near minimum)"
                }
                if top_up > 0:
                    recommendations.append(nutrient.title() + " is near minimum; add ~" + str(top_up) + " " + unit + " for " + crop_info.get('name', crop_name))
            else:
                analysis[nutrient] = {
                    'status': 'Optimal',
                    'current': current_level,
                    'required': str(min_req) + "-" + str(max_req),
                    'unit': unit,
                    'recommendation': "Maintain current levels"
                }

    return analysis, recommendations

# Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        user = User.query.filter_by(username=username).first()
        
        if user and check_password_hash(user.password_hash, password):
            login_user(user)
            flash('Login successful!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password', 'error')
    
    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        full_name = request.form['full_name']
        phone = request.form['phone']
        location = request.form['location']
        
        if User.query.filter_by(username=username).first():
            flash('Username already exists', 'error')
            return render_template('signup.html')
        
        if User.query.filter_by(email=email).first():
            flash('Email already registered', 'error')
            return render_template('signup.html')
        
        user = User(
            username=username,
            email=email,
            password_hash=generate_password_hash(password),
            full_name=full_name,
            phone=phone,
            location=location
        )
        
        db.session.add(user)
        db.session.commit()
        
        flash('Registration successful! Please login.', 'success')
        return redirect(url_for('login'))
    
    return render_template('signup.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('Logged out successfully', 'success')
    return redirect(url_for('index'))

@app.route('/dashboard')
@login_required
def dashboard():
    predictions = Prediction.query.filter_by(user_id=current_user.id).order_by(Prediction.created_at.desc()).limit(5).all()
    return render_template('dashboard.html', predictions=predictions)

@app.route('/predict', methods=['GET', 'POST'])
@login_required
def predict():
    if request.method == 'GET':
        crop_categories = get_crop_categories()
        return render_template('predict.html', crop_categories=crop_categories)
    
    # Handle POST request for prediction
    try:
        # Get form data
        farmer_name = request.form['farmer_name']
        mobile_number = request.form['mobile_number']
        soil_type = request.form['soil_type']
        soil_ph = float(request.form['soil_ph'])
        nitrogen = float(request.form['nitrogen'])
        phosphorus = float(request.form['phosphorus'])
        potassium = float(request.form['potassium'])
        organic_carbon = float(request.form['organic_carbon'])
        rainfall = float(request.form['rainfall'])
        temperature = float(request.form['temperature'])
        humidity = float(request.form['humidity'])
        farm_size = float(request.form['farm_size'])
        
        # Prepare input data for prediction
        input_data = {
            'soil_ph': soil_ph,
            'nitrogen': nitrogen,
            'phosphorus': phosphorus,
            'potassium': potassium,
            'organic_carbon': organic_carbon,
            'rainfall': rainfall,
            'temperature': temperature,
            'humidity': humidity,
            'farm_size': farm_size
        }
        
        # Get crop prediction
        prediction_result = predict_crop_and_yield(input_data)
        
        # Analyze nutritional requirements
        nutritional_analysis, recommendations = analyze_nutritional_requirements(
            prediction_result['crop_key'], input_data
        )
        
        # Create prediction record
        prediction = Prediction(
            farmer_name=farmer_name,
            mobile_number=mobile_number,
            soil_type=soil_type,
            crop_predicted=prediction_result['recommended_crop'],
            soil_ph=soil_ph,
            nitrogen=nitrogen,
            phosphorus=phosphorus,
            potassium=potassium,
            organic_carbon=organic_carbon,
            rainfall=rainfall,
            temperature=temperature,
            humidity=humidity,
            farm_size=farm_size,
            recommended_crop=prediction_result['recommended_crop'],
            predicted_yield=prediction_result['predicted_yield'],
            confidence_score=prediction_result['confidence_score'],
            user_id=current_user.id
        )
        
        db.session.add(prediction)
        db.session.commit()
        
        # Prepare data for result template
        result_data = {
            'prediction': prediction_result,
            'input_data': input_data,
            'recommendations': recommendations,
            'nutritional_analysis': nutritional_analysis,
            'alternative_suggestions': []
        }
        
        # Get nutritional suggestions for alternatives
        for alt_crop in prediction_result['alternatives']:
            alt_analysis, alt_recommendations = analyze_nutritional_requirements(
                alt_crop['crop_key'], input_data
            )
            result_data['alternative_suggestions'].append({
                'crop_key': alt_crop['crop_key'],
                'recommendations': alt_recommendations
            })
        
        return render_template('prediction_result.html', **result_data)
        
    except Exception as e:
        flash('Error processing prediction: ' + str(e), 'error')
        return redirect(url_for('predict'))

@app.route('/crops')
def crops():
    crop_categories = get_crop_categories()
    return render_template('crops.html', crop_categories=crop_categories)

@app.route('/history')
@login_required
def history():
    predictions = Prediction.query.filter_by(user_id=current_user.id).order_by(Prediction.created_at.desc()).all()
    return render_template('history.html', predictions=predictions)

@app.route('/profile')
@login_required
def profile():
    return render_template('profile.html', user=current_user)

@app.route('/profile', methods=['POST'])
@login_required
def update_profile():
    try:
        current_user.full_name = request.form['full_name']
        current_user.phone = request.form['phone']
        current_user.location = request.form['location']
        
        db.session.commit()
        flash('Profile updated successfully!', 'success')
    except Exception as e:
        flash('Error updating profile: ' + str(e), 'error')
    
    return redirect(url_for('profile'))

# Initialize database
def create_tables():
    db.create_all()

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True)

