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
    try:
        return templates.TemplateResponse("index.html", {"request": request})
    except:
        # Fallback if template doesn't exist
        return HTMLResponse("""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Ocular Risk Indicator</title>
            <script src="https://cdn.tailwindcss.com"></script>
        </head>
        <body class="bg-gray-50">
            <div class="container mx-auto max-w-2xl p-8">
                <h1 class="text-4xl font-bold text-center mb-4">Ocular Risk Indicator</h1>
                <p class="text-center text-gray-600 mb-8">Upload a face or eye image for DR risk assessment</p>
                
                <div class="bg-white rounded-lg shadow-lg p-6">
                    <input type="file" id="imageInput" accept="image/*" 
                           class="mb-4 block w-full text-sm text-gray-500
                                  file:mr-4 file:py-2 file:px-4
                                  file:rounded-full file:border-0
                                  file:text-sm file:font-semibold
                                  file:bg-blue-50 file:text-blue-700
                                  hover:file:bg-blue-100"/>
                    
                    <button onclick="analyzeImage()" 
                            class="w-full bg-blue-600 text-white py-2 px-4 rounded-lg hover:bg-blue-700">
                        Analyze Image
                    </button>
                    
                    <div id="preview" class="mt-4"></div>
                    <div id="result" class="mt-4"></div>
                </div>
                
                <p class="text-xs text-gray-500 mt-4 text-center">
                    ⚠️ This tool is for research purposes only and does not provide medical diagnosis.
                </p>
            </div>
            
            <script>
                async function analyzeImage() {
                    const input = document.getElementById('imageInput');
                    const preview = document.getElementById('preview');
                    const resultDiv = document.getElementById('result');
                    
                    if (!input.files.length) {
                        alert('Please select an image first');
                        return;
                    }
                    
                    const file = input.files[0];
                    const formData = new FormData();
                    formData.append('file', file);
                    
                    // Show preview
                    preview.innerHTML = `<img src="${URL.createObjectURL(file)}" class="max-w-full rounded-lg"/>`;
                    resultDiv.innerHTML = '<p class="text-gray-500">Analyzing...</p>';
                    
                    try {
                        const response = await fetch('/analyze', {
                            method: 'POST',
                            body: formData
                        });
                        
                        const data = await response.json();
                        
                        const severityColors = {
                            'No DR': 'green',
                            'Mild': 'yellow',
                            'Moderate': 'orange',
                            'Severe': 'red',
                            'Proliferative DR': 'red'
                        };
                        
                        const color = severityColors[data.level] || 'gray';
                        
                        resultDiv.innerHTML = `
                            <div class="bg-${color}-50 border border-${color}-300 rounded-lg p-4 mt-4">
                                <h3 class="text-xl font-bold text-${color}-800">${data.level}</h3>
                                <p class="text-${color}-700">Confidence: ${data.confidence}</p>
                                <p class="text-sm text-${color}-600 mt-2">Eyes detected: ${data.eyes_detected}</p>
                                
                                <details class="mt-3">
                                    <summary class="cursor-pointer text-sm font-medium">View all predictions</summary>
                                    <ul class="mt-2 text-sm">
                                        ${Object.entries(data.probabilities).map(([level, prob]) => 
                                            `<li>${level}: ${prob}</li>`
                                        ).join('')}
                                    </ul>
                                </details>
                            </div>
                        `;
                    } catch (error) {
                        resultDiv.innerHTML = `
                            <div class="bg-red-50 border border-red-300 rounded-lg p-4">
                                <p class="text-red-600">Error: ${error.message}</p>
                            </div>
                        `;
                    }
                }
            </script>
        </body>
        </html>
        """)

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

