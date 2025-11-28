# CropPredict - AI-Powered Crop Yield Prediction System

A comprehensive web-based application that uses machine learning to predict crop yields and provide personalized recommendations for farmers based on soil conditions and climate data.

## 🌱 Features

### Core Functionality
- **Farmer Authentication System**: Secure login and registration with personalized dashboards
- **Crop Recommendation Engine**: AI-powered crop suggestions based on soil and climate data
- **Yield Prediction**: Accurate yield estimates using machine learning models
- **Nutritional Analysis**: Detailed soil nutrient requirements and deficiency analysis
- **Alternative Crop Suggestions**: Multiple crop options for different conditions

### Technical Features
- **Machine Learning Models**: Random Forest algorithms for crop classification and yield prediction
- **Real-time Analysis**: Instant predictions with confidence scores
- **Data Visualization**: Interactive charts and progress indicators
- **Responsive Design**: Mobile-friendly interface for field use
- **Data Persistence**: SQLite database for storing user data and predictions

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- pip (Python package installer)

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd crop
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**
   ```bash
   python app.py
   ```

4. **Access the application**
   - Open your browser and go to `http://localhost:5000`
   - Register a new farmer account or login with existing credentials

## 📊 How It Works

### 1. Data Input
Farmers provide the following information:
- **Soil Parameters**: pH level, nitrogen, phosphorus, potassium, organic carbon
- **Climate Data**: rainfall, temperature, humidity
- **Farm Details**: farm size in hectares

### 2. AI Analysis
The system processes data using:
- **Random Forest Classifier**: Determines the most suitable crop
- **Random Forest Regressor**: Predicts expected yield
- **Nutritional Analysis**: Identifies soil deficiencies and recommendations

### 3. Results
Farmers receive:
- **Primary Crop Recommendation** with confidence score
- **Alternative Crop Options** for comparison
- **Predicted Yield** per hectare and total farm yield
- **Nutritional Requirements** with specific fertilizer recommendations
- **Actionable Insights** for soil improvement

## 🎯 Example Use Case

**Scenario**: A farmer from Bihar inputs:
- Soil pH: 6.2
- Nitrogen: 80 kg/ha (low)
- Temperature: 32°C
- Rainfall: 1100 mm

**System Response**:
- **Recommended Crop**: Rice
- **Predicted Yield**: 4.2 tons/ha
- **Confidence**: 85%
- **Recommendation**: "Add 40 kg/ha of Nitrogen for better productivity"
- **Alternatives**: Maize, Pulses

## 🛠️ Technology Stack

### Backend
- **Flask**: Web framework
- **SQLAlchemy**: Database ORM
- **Flask-Login**: User authentication
- **scikit-learn**: Machine learning models
- **pandas & numpy**: Data processing

### Frontend
- **Bootstrap 5**: Responsive UI framework
- **Font Awesome**: Icons
- **JavaScript**: Interactive features

### Database
- **SQLite**: Lightweight database for development

## 📁 Project Structure

```
crop/
├── app.py                 # Main Flask application
├── requirements.txt       # Python dependencies
├── README.md             # Project documentation
├── templates/            # HTML templates
│   ├── base.html         # Base template with navigation
│   ├── index.html        # Landing page
│   ├── login.html        # Login form
│   ├── signup.html       # Registration form
│   ├── dashboard.html    # User dashboard
│   ├── predict.html      # Prediction form
│   ├── prediction_result.html  # Results display
│   ├── history.html      # Prediction history
│   └── profile.html      # User profile
└── crop_prediction.db    # SQLite database (created automatically)
```

## 🔧 Configuration

### Environment Variables
Create a `.env` file in the root directory:
```env
SECRET_KEY=your-secret-key-here
DATABASE_URL=sqlite:///crop_prediction.db
```

### Database Setup
The database is automatically created when you first run the application. Tables include:
- **User**: Farmer account information
- **Prediction**: Crop prediction history and results

## 📈 Machine Learning Models

### Crop Recommendation Model
- **Algorithm**: Random Forest Classifier
- **Features**: Soil pH, N-P-K levels, organic carbon, rainfall, temperature, humidity
- **Output**: Crop classification with confidence scores

### Yield Prediction Model
- **Algorithm**: Random Forest Regressor
- **Features**: Same as crop recommendation model
- **Output**: Yield prediction in tons per hectare

### Training Data
The system uses synthetic training data generated based on:
- Crop-specific optimal ranges for soil and climate parameters
- Realistic yield variations based on soil conditions
- Agricultural best practices and research data

## 🎨 User Interface

### Design Features
- **Modern UI**: Clean, professional design with green agricultural theme
- **Responsive Layout**: Works on desktop, tablet, and mobile devices
- **Interactive Elements**: Progress bars, charts, and dynamic content
- **User-Friendly Forms**: Input validation and helpful tooltips

### Key Pages
1. **Landing Page**: Feature overview and call-to-action
2. **Dashboard**: Overview of predictions and quick actions
3. **Prediction Form**: Comprehensive data input interface
4. **Results Page**: Detailed analysis and recommendations
5. **History**: Past predictions with filtering and export options

## 🔒 Security Features

- **Password Hashing**: Secure password storage using Werkzeug
- **Session Management**: Flask-Login for user sessions
- **Input Validation**: Server-side validation of all user inputs
- **SQL Injection Protection**: SQLAlchemy ORM prevents SQL injection

## 📊 Data Privacy

- **Local Storage**: All data stored locally in SQLite database
- **User Isolation**: Each farmer's data is isolated and secure
- **No External Sharing**: Data remains within the application

## 🚀 Deployment

### Development
```bash
python app.py
```

### Production
For production deployment, consider:
- Using a production WSGI server (Gunicorn)
- Setting up a proper database (PostgreSQL/MySQL)
- Configuring environment variables
- Setting up SSL certificates

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Agricultural research data and best practices
- Machine learning community for algorithms and techniques
- Bootstrap and Font Awesome for UI components

## 📞 Support

For support and questions:
- Create an issue in the repository
- Contact the development team
- Check the documentation

---

**CropPredict** - Empowering farmers with AI-driven insights for better crop management and increased productivity.
