from fastapi import FastAPI, Request, File, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import model_utils
import torch

# Remove duplicate app initialization
app = FastAPI()
templates = Jinja2Templates(directory="templates")
model = model_utils.get_model()

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/scan")
async def scan(request: Request, file: UploadFile = File(...)):
    content = await file.read()
    
    try:
        result = model_utils.predict_dr(content, model)
        
        # Color code by severity - using Tailwind CSS classes
        color_map = {
            "No DR": {"bg": "green", "text": "green"},
            "Mild": {"bg": "yellow", "text": "yellow"}, 
            "Moderate": {"bg": "orange", "text": "orange"},
            "Severe": {"bg": "red", "text": "red"},
            "Proliferative": {"bg": "red", "text": "red"}  # darkred doesn't exist in default Tailwind
        }
        
        # Get the color or default to gray
        color_info = color_map.get(result["level"], {"bg": "gray", "text": "gray"})
        bg_color = color_info["bg"]
        text_color = color_info["text"]
        
        # Use percentage format for confidence if needed
        confidence_display = result['confidence']
        if isinstance(confidence_display, float):
            confidence_display = f"{confidence_display:.1%}"
        
        return HTMLResponse(f"""
            <div class="p-6 rounded-xl bg-{bg_color}-50 border border-{bg_color}-300">
                <h3 class="text-2xl font-bold text-{text_color}-800">{result['level']}</h3>
                <p class="text-{text_color}-700">Confidence: {confidence_display}</p>
            </div>
        """)
    except Exception as e:
        # Better error handling with proper Tailwind classes
        return HTMLResponse(f"""
            <div class="p-4 rounded-xl bg-red-50 border border-red-300">
                <p class='text-red-600 font-medium'>Error processing image:</p>
                <p class='text-red-500 text-sm mt-1'>{str(e)}</p>
            </div>
        """)
        