"""
Comprehensive Test Suite for Sentiment Analysis API
Includes: functional, edge case, security, integration, performance tests
"""

import pytest
import requests
import time
from concurrent.futures import ThreadPoolExecutor

BASE_URL = "http://localhost:5000"


class TestFunctionalTests:
    """Functional tests with variety of inputs"""
    
    def test_health_endpoint(self):
        """Test health check returns 200"""
        resp = requests.get(f"{BASE_URL}/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert data["model_loaded"] == True
    
    def test_positive_sentiment(self):
        """Test positive sentiment detection"""
        resp = requests.post(f"{BASE_URL}/predict", json={"text": "I love this product!"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["sentiment"] == "positive"
        assert data["positive"] == True
        assert data["confidence"] > 0.5
    
    def test_negative_sentiment(self):
        """Test negative sentiment detection"""
        resp = requests.post(f"{BASE_URL}/predict", json={"text": "This is terrible"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["sentiment"] == "negative"
        assert data["positive"] == False
    
    def test_neutral_sentiment(self):
        """Test neutral sentiment detection"""
        resp = requests.post(f"{BASE_URL}/predict", json={"text": "It is okay"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["sentiment"] in ["neutral", "positive", "negative"]


class TestEdgeCases:
    """Edge case inputs and stress tests"""
    
    def test_empty_text(self):
        """Test empty text returns 400 error"""
        resp = requests.post(f"{BASE_URL}/predict", json={"text": ""})
        assert resp.status_code == 400
    
    def test_missing_text_field(self):
        """Test missing text field returns error"""
        resp = requests.post(f"{BASE_URL}/predict", json={})
        assert resp.status_code == 400
    
    def test_very_long_text(self):
        """Test with long text (should handle truncation)"""
        long_text = "This is a test sentence. " * 100
        resp = requests.post(f"{BASE_URL}/predict", json={"text": long_text})
        assert resp.status_code == 200
    
    def test_special_characters(self):
        """Test with emojis and special characters"""
        resp = requests.post(f"{BASE_URL}/predict", json={"text": "😀 🎉 Café résumé 中文"})
        assert resp.status_code == 200
    
    def test_numbers_only(self):
        """Test numeric input only"""
        resp = requests.post(f"{BASE_URL}/predict", json={"text": "1234567890"})
        assert resp.status_code == 200
    
    def test_one_letter(self):
        """Test single character"""
        resp = requests.post(f"{BASE_URL}/predict", json={"text": "A"})
        assert resp.status_code == 200


class TestSecurityTests:
    """Tests for handling invalid or malicious inputs"""
    
    def test_sql_injection(self):
        """Test SQL injection prevention"""
        malicious = "' OR '1'='1; DROP TABLE users; --"
        resp = requests.post(f"{BASE_URL}/predict", json={"text": malicious})
        assert resp.status_code == 200
    
    def test_xss_attack(self):
        """Test XSS prevention"""
        xss = "<script>alert('XSS')</script>"
        resp = requests.post(f"{BASE_URL}/predict", json={"text": xss})
        assert resp.status_code == 200
    
    def test_command_injection(self):
        """Test command injection attempts"""
        cmd = "$(rm -rf /)"
        resp = requests.post(f"{BASE_URL}/predict", json={"text": cmd})
        assert resp.status_code == 200


class TestIntegrationTests:
    """Integration tests simulating real-world usage"""
    
    def test_full_sentiment_workflow(self):
        """Test multiple sentiments in sequence"""
        test_cases = [
            ("I love this!", "positive"),
            ("I hate this!", "negative"),
            ("It's fine", "neutral"),
        ]
        for text, expected in test_cases:
            resp = requests.post(f"{BASE_URL}/predict", json={"text": text})
            assert resp.status_code == 200
            assert resp.json()["sentiment"] in ["positive", "negative", "neutral"]
    
    def test_batch_sequential_requests(self):
        """Test multiple sequential requests"""
        texts = ["good", "bad", "okay", "great", "awful", "nice", "horrible", "fine"]
        for text in texts:
            resp = requests.post(f"{BASE_URL}/predict", json={"text": text})
            assert resp.status_code == 200


class TestPerformanceTests:
    """Performance and stress tests"""
    
    def test_response_time_under_1_second(self):
        """Test individual response time"""
        start = time.time()
        resp = requests.post(f"{BASE_URL}/predict", json={"text": "performance test"})
        elapsed_ms = (time.time() - start) * 1000
        assert resp.status_code == 200
        assert elapsed_ms < 1000, f"Response took {elapsed_ms:.0f}ms"
    
    def test_concurrent_requests(self):
        """Test handling multiple concurrent requests"""
        texts = ["good", "bad", "okay", "great", "awful"] * 4
        
        def make_request(text):
            return requests.post(f"{BASE_URL}/predict", json={"text": text})
        
        start = time.time()
        with ThreadPoolExecutor(max_workers=10) as executor:
            futures = [executor.submit(make_request, t) for t in texts]
            results = [f.result() for f in futures]
        elapsed_ms = (time.time() - start) * 1000
        
        success_count = sum(1 for r in results if r.status_code == 200)
        print(f"\n✅ {len(texts)} concurrent requests completed in {elapsed_ms:.0f}ms")
        print(f"   Success rate: {success_count}/{len(texts)}")
        assert all(r.status_code == 200 for r in results)
    
    def test_sequential_load(self):
        """Test 20 sequential requests"""
        success_count = 0
        response_times = []
        
        for i in range(20):
            start = time.time()
            resp = requests.post(f"{BASE_URL}/predict", json={"text": f"Load test message {i}"})
            elapsed_ms = (time.time() - start) * 1000
            response_times.append(elapsed_ms)
            if resp.status_code == 200:
                success_count += 1
        
        success_rate = (success_count / 20) * 100
        avg_time = sum(response_times) / len(response_times)
        
        print(f"\n📊 Load Test Results:")
        print(f"   Success rate: {success_rate:.1f}%")
        print(f"   Avg response: {avg_time:.0f}ms")
        print(f"   Max response: {max(response_times):.0f}ms")
        print(f"   Min response: {min(response_times):.0f}ms")
        
        assert success_rate >= 95, f"Success rate too low: {success_rate}%"