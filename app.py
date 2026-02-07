"""
FastAPI Backend for Diabetic Retinopathy Detection with Eye Extraction
"""
from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
import model_utils
import uvicorn

app = FastAPI(title="Ocular Risk Indicator")

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files (CSS, JS)
try:
    app.mount("/static", StaticFiles(directory="static"), name="static")
except:
    print("⚠ Static directory not found - creating it...")
    import os
    os.makedirs("static", exist_ok=True)

# Templates
try:
    templates = Jinja2Templates(directory="templates")
except:
    print("⚠ Templates directory not found - creating it...")
    import os
    os.makedirs("templates", exist_ok=True)

# Load model on startup
model = None

@app.on_event("startup")
async def startup_event():
    global model
    print("🚀 Loading model...")
    model = model_utils.get_model()
    print("✓ Server ready!")

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Serve the main page"""
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/results.html", response_class=HTMLResponse)
async def results_page(request: Request):
    """Serve the results page"""
    return templates.TemplateResponse("results.html", {"request": request})

@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    """
    Analyze uploaded image for diabetic retinopathy
    Handles both face images (extracts eyes) and direct retinal images
    """
    try:
        # Read image bytes
        contents = await file.read()
        
        # Predict DR
        result = model_utils.predict_dr(contents, model)
        
        return JSONResponse(content=result)
        
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={
                "error": str(e),
                "level": "Error",
                "confidence": "0%"
            }
        )

@app.post("/scan")
async def scan(file: UploadFile = File(...)):
    """
    Alternative endpoint that returns HTML (for HTMX)
    """
    try:
        contents = await file.read()
        result = model_utils.predict_dr(contents, model)
        
        # Color mapping
        color_map = {
            "No DR": "green",
            "Mild": "yellow",
            "Moderate": "orange",
            "Severe": "red",
            "Proliferative DR": "red"
        }
        
        color = color_map.get(result["level"], "gray")
        
        return HTMLResponse(f"""
            <div class="p-6 rounded-xl bg-{color}-50 border border-{color}-300">
                <h3 class="text-2xl font-bold text-{color}-800">{result['level']}</h3>
                <p class="text-{color}-700">Confidence: {result['confidence']}</p>
                <p class="text-sm text-{color}-600 mt-2">Eyes detected: {result['eyes_detected']}</p>
                
                <details class="mt-3">
                    <summary class="cursor-pointer text-sm font-medium">View all predictions</summary>
                    <ul class="mt-2 text-sm">
                        {''.join([f"<li>{level}: {prob}</li>" for level, prob in result['probabilities'].items()])}
                    </ul>
                </details>
            </div>
        """)
    except Exception as e:
        return HTMLResponse(f"""
            <div class="p-4 rounded-xl bg-red-50 border border-red-300">
                <p class='text-red-600 font-medium'>Error processing image</p>
                <p class='text-red-500 text-sm mt-1'>{str(e)}</p>
            </div>
        """)

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "model_loaded": model is not None}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)