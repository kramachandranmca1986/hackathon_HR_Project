"""
Employee Promotion Prediction API
FastAPI application for predicting employee promotions
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import pickle
import pandas as pd
import numpy as np
from typing import Optional
import uvicorn

# Initialize FastAPI app
app = FastAPI(
    title="Employee Promotion Prediction API",
    description="API for predicting employee promotion likelihood using machine learning",
    version="1.0.0"
)

# Add CORS middleware to allow cross-origin requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the trained model and encoders at startup
try:
    with open('promotion_prediction_model.pkl', 'rb') as f:
        model = pickle.load(f)
    
    with open('label_encoders.pkl', 'rb') as f:
        label_encoders = pickle.load(f)
    
    with open('feature_names.pkl', 'rb') as f:
        feature_names = pickle.load(f)
    
    print("✅ Model and encoders loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None
    label_encoders = None
    feature_names = None


# Define input data model (adjust based on your actual features)
class EmployeeData(BaseModel):
    """
    Employee data for promotion prediction.
    Adjust these fields based on your actual dataset features.
    """
    department: str = Field(..., example="Sales & Marketing")
    region: str = Field(..., example="region_2")
    education: str = Field(..., example="Bachelor's")
    gender: str = Field(..., example="m")
    recruitment_channel: str = Field(..., example="sourcing")
    no_of_trainings: int = Field(..., ge=0, example=1)
    age: int = Field(..., ge=18, le=65, example=35)
    previous_year_rating: Optional[float] = Field(None, ge=1, le=5, example=3.0)
    length_of_service: int = Field(..., ge=0, example=5)
    KPIs_met_more_than_80: int = Field(..., ge=0, le=1, example=1)
    awards_won: int = Field(..., ge=0, le=1, example=0)
    avg_training_score: int = Field(..., ge=0, le=100, example=75)
    
    class Config:
        schema_extra = {
            "example": {
                "department": "Sales & Marketing",
                "region": "region_2",
                "education": "Bachelor's",
                "gender": "m",
                "recruitment_channel": "sourcing",
                "no_of_trainings": 1,
                "age": 35,
                "previous_year_rating": 3.0,
                "length_of_service": 5,
                "KPIs_met_more_than_80": 1,
                "awards_won": 0,
                "avg_training_score": 75
            }
        }


class PredictionResponse(BaseModel):
    """Response model for predictions"""
    promotion_prediction: int
    promotion_probability: float
    confidence: str
    message: str


@app.get("/")
async def root():
    """Root endpoint - API health check"""
    return {
        "message": "Employee Promotion Prediction API",
        "status": "active",
        "version": "1.0.0",
        "endpoints": {
            "predict": "/predict",
            "health": "/health",
            "docs": "/docs"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    model_status = "loaded" if model is not None else "not loaded"
    return {
        "status": "healthy",
        "model_status": model_status,
        "api_version": "1.0.0"
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict_promotion(employee: EmployeeData):
    """
    Predict promotion likelihood for an employee
    
    Args:
        employee: Employee data including demographics, performance, and training info
        
    Returns:
        Prediction result with probability and confidence level
    """
    
    if model is None:
        raise HTTPException(
            status_code=500,
            detail="Model not loaded. Please check server logs."
        )
    
    try:
        # Convert input to dictionary
        input_dict = employee.dict()
        
        # Create DataFrame with single row
        input_df = pd.DataFrame([input_dict])
        
        # Encode categorical variables using saved encoders
        categorical_cols = ['department', 'region', 'education', 'gender', 'recruitment_channel']
        
        for col in categorical_cols:
            if col in label_encoders and col in input_df.columns:
                le = label_encoders[col]
                # Handle unseen categories by using most frequent category
                if input_df[col].iloc[0] not in le.classes_:
                    input_df[col] = le.transform([le.classes_[0]])
                else:
                    input_df[col] = le.transform(input_df[col])
        
        # Handle missing previous_year_rating (fill with median or mode)
        if input_df['previous_year_rating'].isna().any():
            input_df['previous_year_rating'].fillna(3.0, inplace=True)
        
        # Create engineered features (match what was done in training)
        if 'length_of_service' in input_df.columns and 'no_of_trainings' in input_df.columns:
            input_df['experience_per_training'] = input_df['length_of_service'] / (input_df['no_of_trainings'] + 1)
        
        if 'age' in input_df.columns:
            input_df['age_group'] = pd.cut(input_df['age'], bins=[0, 30, 40, 50, 100], labels=[0, 1, 2, 3])
            input_df['age_group'] = input_df['age_group'].astype(int)
        
        if 'length_of_service' in input_df.columns:
            input_df['service_group'] = pd.cut(input_df['length_of_service'], bins=[0, 2, 5, 10, 100], labels=[0, 1, 2, 3])
            input_df['service_group'] = input_df['service_group'].astype(int)
        
        if 'avg_training_score' in input_df.columns:
            input_df['score_category'] = pd.cut(input_df['avg_training_score'], bins=[0, 50, 70, 85, 100], labels=[0, 1, 2, 3])
            input_df['score_category'] = input_df['score_category'].astype(int)
        
        if 'previous_year_rating' in input_df.columns and 'awards_won' in input_df.columns:
            input_df['performance_indicator'] = input_df['previous_year_rating'] * 2 + input_df['awards_won'] * 3
        
        # Ensure all feature columns are present
        for col in feature_names:
            if col not in input_df.columns:
                input_df[col] = 0  # Default value for missing features
        
        # Select only the features used in training (in correct order)
        input_df = input_df[feature_names]
        
        # Make prediction
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1]  # Probability of promotion (class 1)
        
        # Determine confidence level
        if probability >= 0.7:
            confidence = "High"
        elif probability >= 0.4:
            confidence = "Medium"
        else:
            confidence = "Low"
        
        # Create response message
        if prediction == 1:
            message = f"Employee is likely to be PROMOTED (Probability: {probability:.2%})"
        else:
            message = f"Employee is NOT likely to be promoted (Probability: {probability:.2%})"
        
        return PredictionResponse(
            promotion_prediction=int(prediction),
            promotion_probability=round(float(probability), 4),
            confidence=confidence,
            message=message
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(e)}"
        )


@app.get("/model-info")
async def model_info():
    """Get information about the loaded model"""
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    return {
        "model_type": type(model).__name__,
        "features_count": len(feature_names) if feature_names else 0,
        "features": feature_names if feature_names else [],
        "encoders_available": list(label_encoders.keys()) if label_encoders else []
    }


# Run the application
if __name__ == "__main__":
    # For local testing
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8080,
        reload=True
    )
