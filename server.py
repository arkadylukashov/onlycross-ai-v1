from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import base64
from typing import Optional
import httpx

from modules.shoe_detector import ShoePredictor
from modules.color_detector import ColorDetector

app = FastAPI(title="OnlyCross AI", version="1.0")

# Load predictor and color detector once at startup
_predictor: Optional[ShoePredictor] = None
_color_detector: Optional[ColorDetector] = None


class DetectRequest(BaseModel):
	image_base64: Optional[str] = None
	image_url: Optional[str] = None


def get_predictor() -> ShoePredictor:
	global _predictor
	if _predictor is None:
		_predictor = ShoePredictor(model_type='mobilenetv2')
	return _predictor


def get_color_detector() -> ColorDetector:
	global _color_detector
	if _color_detector is None:
		_color_detector = ColorDetector()
	return _color_detector


@app.post("/v1/detect")
async def detect(body: DetectRequest):
	try:
		predictor = get_predictor()
		
		# Validate that at least one field is provided
		if body is None or (not body.image_base64 and not body.image_url):
			return JSONResponse(status_code=400, content={
				"status": False,
				"data": {
					"code": 400,
					"message": "Provide either 'image_base64' or 'image_url' in JSON body"
				}
			})

		# Handle image_base64
		if body.image_base64:
			try:
				base64.b64decode(body.image_base64, validate=True)
			except Exception:
				return JSONResponse(status_code=400, content={
					"status": False,
					"data": {
						"code": 400,
						"message": "Invalid base64 image"
					}
				})
			image_base64 = body.image_base64
		
		# Handle image_url
		elif body.image_url:
			try:
				async with httpx.AsyncClient(timeout=30.0) as client:
					response = await client.get(body.image_url)
					response.raise_for_status()
					
					# Check if content type is an image
					content_type = response.headers.get("content-type", "").lower()
					if not content_type.startswith("image/"):
						return JSONResponse(status_code=400, content={
							"status": False,
							"data": {
								"code": 400,
								"message": "URL does not point to an image"
							}
						})
					
					# Convert to base64
					image_base64 = base64.b64encode(response.content).decode('utf-8')
			except httpx.HTTPError as e:
				return JSONResponse(status_code=400, content={
					"status": False,
					"data": {
						"code": 400,
						"message": f"Failed to download image from URL: {str(e)}"
					}
				})
			except Exception as e:
				return JSONResponse(status_code=400, content={
					"status": False,
					"data": {
						"code": 400,
						"message": f"Invalid image URL: {str(e)}"
					}
				})
		else:
			image_base64 = None

		# Predict shoe type
		result = predictor.predict_from_base64(image_base64)
		if result is None:
			return JSONResponse(status_code=500, content={
				"status": False,
				"data": {
					"code": 500,
					"message": "Prediction failed"
				}
			})

		# Detect colors
		color_detector = get_color_detector()
		color_result = color_detector.detect_colors_from_base64(image_base64, max_colors=3)

		# Build response
		response_data = {
			"is_shoe": bool(result.get("is_shoe", False)),
			"type": result.get("type") if result.get("is_shoe") else None,
			"confidence": round(result.get("confidence", 0.0), 2)
		}

		# Add color information if shoe is detected
		if result.get("is_shoe"):
			response_data["colors"] = {
				"primary": color_result.get("primary", "unknown"),
				"all": color_result.get("colors", [])
			}

		return {
			"status": True,
			"data": response_data
		}
	except Exception as e:
		return JSONResponse(status_code=500, content={
			"status": False,
			"data": {
				"code": 500,
				"message": "Internal server error"
			}
		})


@app.get("/v1/")
async def docs_root():
	return {
		"name": "OnlyCross AI",
		"version": "1.0",
		"routes": [
			{
				"method": "GET",
				"path": "/v1/",
				"description": "This documentation"
			},
			{
				"method": "POST",
				"path": "/v1/detect",
				"description": "Detect if an image contains a shoe",
				"request": {
					"content_type": "application/json",
					"body": {
						"image_base64": "base64-encoded image string (optional)",
						"image_url": "URL to an image (optional)"
					},
					"note": "Provide either 'image_base64' or 'image_url' (not both required, but at least one)"
				},
				"responses": {
					"success": {
						"status": True,
						"data": {
							"is_shoe": True,
							"type": "sneaker",
							"confidence": 95.5,
							"colors": {
								"primary": "red",
								"all": [
									{"name": "red", "rgb": [255, 0, 0], "percentage": 45.2},
									{"name": "white", "rgb": [255, 255, 255], "percentage": 30.1}
								]
							}
						}
					},
					"error": {
						"status": False,
						"data": {"code": 400, "message": "error message"}
					}
				},
				"shoe_types": [
					"sneaker", "boot", "sandal", "loafer", "heel",
					"slipper", "oxford", "cleat", "uggs", "other"
				]
			}
		],
		"usage": {
			"curl_base64": "curl -X POST -H 'Content-Type: application/json' -d '{\"image_base64\": \"<base64>\"}' http://localhost:8000/v1/detect",
			"curl_url": "curl -X POST -H 'Content-Type: application/json' -d '{\"image_url\": \"https://example.com/image.jpg\"}' http://localhost:8000/v1/detect"
		}
	}


@app.get("/v1/health")
async def health():
    return {
        "status": True
    }

# For local dev: uvicorn server:app --host 0.0.0.0 --port 8000 --reload
