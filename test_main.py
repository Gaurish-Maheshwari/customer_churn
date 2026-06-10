import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from main import app, get_db, Base
import os

# --- Setup Test Database ---
SQLALCHEMY_DATABASE_URL = "sqlite:///./test_users.db"
engine = create_engine(SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False})
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Create the tables in the test database
Base.metadata.create_all(bind=engine)

# Override the database dependency to use the test database
def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()

app.dependency_overrides[get_db] = override_get_db

client = TestClient(app)

# --- Mocks ---
@pytest.fixture(autouse=True)
def mock_redis(mocker):
    """Mock Redis cache so tests don't require a running Redis server."""
    mocker.patch('main.redis_client.get', return_value=None)
    mocker.patch('main.redis_client.setex', return_value=True)

@pytest.fixture(autouse=True)
def cleanup_test_db():
    """Clear the users table after each test to ensure isolation."""
    yield
    db = TestingSessionLocal()
    for table in reversed(Base.metadata.sorted_tables):
        db.execute(table.delete())
    db.commit()
    db.close()

# --- Tests ---
def test_register_user():
    response = client.post("/register", json={"username": "testuser", "password": "securepassword123"})
    assert response.status_code == 200
    assert response.json() == {"message": "User created successfully"}

def test_register_duplicate_user():
    client.post("/register", json={"username": "testuser", "password": "securepassword123"})
    response = client.post("/register", json={"username": "testuser", "password": "newpassword"})
    assert response.status_code == 400
    assert response.json() == {"detail": "Username registered"}

def test_login_success():
    client.post("/register", json={"username": "loginuser", "password": "mypassword"})
    
    # OAuth2 expects form-data, not JSON
    response = client.post("/token", data={"username": "loginuser", "password": "mypassword"})
    assert response.status_code == 200
    data = response.json()
    assert "access_token" in data
    assert data["token_type"] == "bearer"

def test_login_failure():
    client.post("/register", json={"username": "loginuser", "password": "mypassword"})
    response = client.post("/token", data={"username": "loginuser", "password": "wrongpassword"})
    assert response.status_code == 400
    assert response.json() == {"detail": "Incorrect username or password"}

def test_predict_unauthorized():
    payload = {
        "credit_score": 650, "country": "France", "gender": "Female",
        "age": 35, "tenure": 5, "balance": 80000, "products_number": 2,
        "credit_card": 1, "active_member": 1, "estimated_salary": 60000
    }
    response = client.post("/predict", json=payload)
    # Should fail because no JWT token was provided
    assert response.status_code == 401 
    assert response.json() == {"detail": "Not authenticated"}

def test_predict_authorized():
    # 1. Register and Login to get the token
    client.post("/register", json={"username": "preduser", "password": "predpassword"})
    login_res = client.post("/token", data={"username": "preduser", "password": "predpassword"})
    token = login_res.json()["access_token"]
    
    # 2. Make the prediction request
    payload = {
        "credit_score": 650, "country": "France", "gender": "Female",
        "age": 35, "tenure": 5, "balance": 80000, "products_number": 2,
        "credit_card": 1, "active_member": 1, "estimated_salary": 60000
    }
    
    response = client.post(
        "/predict", 
        json=payload,
        headers={"Authorization": f"Bearer {token}"}
    )
    
    # Ensure dataloader.py has been run and churn_model.pkl exists for this to pass
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert data["prediction"] in [0, 1]  # Churn should be a binary classification
    assert "source" in data