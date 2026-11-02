"""Standard-library client for the local PromoterX application API."""
from __future__ import annotations
import json
import urllib.error
import urllib.request

class PromoterXError(RuntimeError):
    pass

class PromoterXClient:
    def __init__(self, base_url="http://127.0.0.1:3000", timeout=260):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def request(self, path, payload=None, method=None):
        data = json.dumps(payload).encode() if payload is not None else None
        request = urllib.request.Request(self.base_url + path, data=data,
            headers={"Content-Type": "application/json"}, method=method)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            try:
                detail = json.load(error).get("error", str(error))
            except (ValueError, AttributeError):
                detail = str(error)
            raise PromoterXError(detail) from error
        except (urllib.error.URLError, TimeoutError) as error:
            raise PromoterXError(f"Local PromoterX API is unavailable: {error}") from error

    def health(self):
        return self.request("/api/health")

    def generate_product_description(self, product):
        return self.request("/api/generations", product)

    def extract_product_attributes(self, category, specification=None, image=None):
        return self.request("/api/extractions", {"category": category, "specification": specification, "image": image})

    def summarize_reviews(self, reviews):
        return self.request("/api/review-summaries", {"reviews": reviews})

    def predict_preferences(self, events):
        return self.request("/api/preferences", {"events": events})

    def explain_recommendations(self, preferences_id):
        return self.request("/api/recommendations", {"preferencesId": preferences_id})

    def save_copy(self, record_id, output, revision, approve=False):
        return self.request(f"/api/generations/{record_id}",
            {"output": output, "revision": revision, "action": "approve" if approve else "save"}, "PATCH")
