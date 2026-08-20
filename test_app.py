"""
Verification Test Script for Flask REST API Endpoints
"""

import app

def test_api():
    client = app.app.test_client()
    
    print("Testing GET /api/stats...")
    r = client.get('/api/stats')
    print("Stats Response:", r.status_code, r.get_json())
    assert r.status_code == 200
    
    print("\nTesting GET /api/metrics...")
    r = client.get('/api/metrics')
    print("Best Model:", r.get_json().get('best_model'))
    assert r.status_code == 200
    
    print("\nTesting GET /api/customers...")
    r = client.get('/api/customers?limit=5')
    print("Fetched Customers Count:", len(r.get_json()))
    assert r.status_code == 200
    
    print("\nTesting POST /api/predict...")
    payload = {
        'age': 42,
        'gender': 'Female',
        'annual_income': 85.0,
        'spending_score': 78,
        'previous_purchases': 5,
        'time_spent': 45.0,
        'site_visits': 12,
        'model_name': 'Random Forest'
    }
    r = client.post('/api/predict', json=payload)
    print("Predict Response:", r.status_code, r.get_json())
    assert r.status_code == 200
    assert r.get_json()['success'] == True
    
    print("\nAll REST API endpoints verified successfully!")

if __name__ == '__main__':
    test_api()
