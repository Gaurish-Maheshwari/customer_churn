from fastapi import FastAPI, Depends, HTTPException, status, Form
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import create_engine, Column, Integer, String
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
from pydantic import BaseModel
from passlib.context import CryptContext
from jose import JWTError, jwt
from datetime import datetime, timedelta
import redis
import joblib
import pandas as pd
import json
import bcrypt
import hashlib
import os
from redis.exceptions import ConnectionError as RedisConnectionError

def hash_password(password: str) -> str:
    # 1. Pre-hash to a fixed 64-character string to avoid the 72-byte limit
    sha256_hash = hashlib.sha256(password.encode('utf-8')).hexdigest().encode('utf-8')
    # 2. Hash securely with bcrypt
    salt = bcrypt.gensalt()
    return bcrypt.hashpw(sha256_hash, salt).decode('utf-8')

def verify_password(plain_password: str, hashed_password: str) -> bool:
    # 1. Pre-hash the incoming password exactly the same way
    sha256_hash = hashlib.sha256(plain_password.encode('utf-8')).hexdigest().encode('utf-8')
    # 2. Verify against the stored bcrypt hash
    return bcrypt.checkpw(sha256_hash, hashed_password.encode('utf-8'))

# --- Configurations ---
SECRET_KEY = os.getenv("SECRET_KEY", "supersecretkey123")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
redis_client = redis.Redis.from_url(REDIS_URL, decode_responses=True)

# --- SQLite Database ---
SQLALCHEMY_DATABASE_URL = "sqlite:///./users.db"
engine = create_engine(SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class UserDB(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True, index=True)
    hashed_password = Column(String)

Base.metadata.create_all(bind=engine)

# --- Auth Setup ---
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# --- ML Model Loading ---
model = joblib.load('churn_model.pkl')

# --- Pydantic Schemas ---
class UserCreate(BaseModel):
    username: str
    password: str

class PredictRequest(BaseModel):
    credit_score: float
    country: str
    gender: str
    age: int
    tenure: int
    balance: float
    products_number: int
    credit_card: int
    active_member: int
    estimated_salary: float

# --- FastAPI App ---
app = FastAPI(title="Bank Churn Predictor API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Update for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Routes ---
@app.post("/register")
def register(user: UserCreate, db: Session = Depends(get_db)):
    db_user = db.query(UserDB).filter(UserDB.username == user.username).first()
    if db_user:
        raise HTTPException(status_code=400, detail="Username registered")
    
    # Use the new helper function
    hashed_pwd = hash_password(user.password)
    
    new_user = UserDB(username=user.username, hashed_password=hashed_pwd)
    db.add(new_user)
    db.commit()
    return {"message": "User created successfully"}

@app.post("/token")
def login(form_data: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    user = db.query(UserDB).filter(UserDB.username == form_data.username).first()
    
    # Use the new helper function
    if not user or not verify_password(form_data.password, user.hashed_password):
        raise HTTPException(status_code=400, detail="Incorrect username or password")
    
    expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode = {"sub": user.username, "exp": expire}
    token = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return {"access_token": token, "token_type": "bearer"}

def get_current_user(token: str = Depends(oauth2_scheme)):
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username: str = payload.get("sub")
        if username is None:
            raise HTTPException(status_code=401, detail="Invalid token")
        return username
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid token")

@app.post("/predict")
def predict_churn(request: PredictRequest, current_user: str = Depends(get_current_user)):
    # Create a unique cache key based on the input data
    cache_key = f"churn_pred:{hash(json.dumps(request.dict(), sort_keys=True))}"
    
    # Try to use Redis Cache, but don't crash if it's down
    try:
        cached_result = redis_client.get(cache_key)
        if cached_result:
            return {"prediction": int(cached_result), "source": "redis_cache"}
    except RedisConnectionError:
        print("⚠️ Redis is unavailable. Bypassing cache and running model directly.")
        pass # Continue to the model prediction

    # If not in cache (or Redis is down), format data for the model
    input_df = pd.DataFrame([request.dict()])
    
    # Predict
    prediction = int(model.predict(input_df)[0])
    
    # Try to save to Redis Cache (expire in 1 hour)
    try:
        redis_client.setex(cache_key, 3600, prediction)
    except RedisConnectionError:
        pass # Ignore the error if we can't save to cache
    
    return {"prediction": prediction, "source": "logistic_regression_model"}