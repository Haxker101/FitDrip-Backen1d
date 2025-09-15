from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import torch
from PIL import Image
import io
import logging

# Import CP-VTON+ pipeline and model management
from models.cpvton_pipeline import create_pipeline
from utils.model_manager import cleanup_model_manager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Fitdrip Virtual Try-On API",
    description="AI-powered virtual clothing try-on service using CP-VTON",
    version="1.0.0"
)

# CORS middleware for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global pipeline variable
cpvton_pipeline = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class VirtualTryOnProcessor:
    def __init__(self):
        self.device = device
        self.pipeline = None
    
    def load_models(self):
        """Load CP-VTON+ pipeline and models"""
        try:
            # Create pipeline
            self.pipeline = create_pipeline(
                device=str(self.device),
                model_dir='./checkpoints'
            )
            
            # Load models (weights will be loaded if available)
            success = self.pipeline.load_models(
                gmm_checkpoint='./checkpoints/gmm_final.pth',
                tom_checkpoint='./checkpoints/tom_final.pth',
                parser_checkpoint='./checkpoints/lip_final.pth'
            )
            
            if success:
                logger.info("CP-VTON+ pipeline loaded successfully")
                return True
            else:
                logger.warning("CP-VTON+ pipeline loaded with warnings (no pre-trained weights)")
                return True
            
        except Exception as e:
            logger.error(f"Failed to load models: {e}")
            return False
    
    def preprocess_image(self, image_bytes: bytes) -> Image.Image:
        """Convert uploaded image bytes to PIL Image"""
        try:
            # Convert bytes to PIL Image
            image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
            return image
        except Exception as e:
            logger.error(f"Image preprocessing failed: {e}")
            raise HTTPException(status_code=400, detail="Invalid image format")
    
    def generate_tryon(self, person_image: Image.Image, clothing_image: Image.Image) -> dict:
        """Generate virtual try-on result using CP-VTON+ pipeline"""
        try:
            if self.pipeline is None:
                raise RuntimeError("Pipeline not loaded. Call load_models() first.")
            
            # Validate inputs
            if not self.pipeline.validate_inputs(person_image, clothing_image):
                raise ValueError("Invalid input images")
            
            # Generate try-on result
            result = self.pipeline.generate_tryon(person_image, clothing_image)
            return result
            
        except Exception as e:
            logger.error(f"Try-on generation failed: {e}")
            return {
                'success': False,
                'error': str(e),
                'message': 'Virtual try-on failed'
            }
    


# Initialize processor
processor = VirtualTryOnProcessor()

@app.on_event("startup")
async def startup_event():
    """Load models on startup"""
    try:
        processor.load_models()
        logger.info("Virtual Try-On API started successfully")
    except Exception as e:
        logger.error(f"Startup failed: {e}")

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup models on shutdown"""
    try:
        cleanup_model_manager()
        logger.info("Models cleaned up successfully")
    except Exception as e:
        logger.error(f"Cleanup failed: {e}")

@app.get("/")
async def root():
    return {
        "message": "Fitdrip Virtual Try-On API",
        "version": "1.0.0",
        "device": str(device),
        "cuda_available": torch.cuda.is_available()
    }

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "device": str(device),
        "models_loaded": processor.pipeline is not None
    }

@app.post("/virtual-tryon")
async def virtual_tryon(
    person_image: UploadFile = File(..., description="Full body person image"),
    clothing_image: UploadFile = File(..., description="Clothing item image")
):
    """Process virtual try-on request with comprehensive error handling"""
    try:
        # Validate file types
        if not person_image.content_type.startswith('image/'):
            logger.warning(f"Invalid person image type: {person_image.content_type}")
            raise HTTPException(status_code=400, detail="Person file must be an image")
        if not clothing_image.content_type.startswith('image/'):
            logger.warning(f"Invalid clothing image type: {clothing_image.content_type}")
            raise HTTPException(status_code=400, detail="Clothing file must be an image")
        
        # Validate file sizes
        if person_image.size > 10 * 1024 * 1024:  # 10MB limit
            raise HTTPException(status_code=400, detail="Person image too large (max 10MB)")
        if clothing_image.size > 10 * 1024 * 1024:  # 10MB limit
            raise HTTPException(status_code=400, detail="Clothing image too large (max 10MB)")
        
        # Read image data
        try:
            person_bytes = await person_image.read()
            clothing_bytes = await clothing_image.read()
        except Exception as e:
            logger.error(f"Failed to read uploaded files: {e}")
            raise HTTPException(status_code=400, detail="Failed to read uploaded images")
        
        # Preprocess images
        try:
            person_img = processor.preprocess_image(person_bytes)
            clothing_img = processor.preprocess_image(clothing_bytes)
        except Exception as e:
            logger.error(f"Image preprocessing failed: {e}")
            raise HTTPException(status_code=400, detail=f"Image preprocessing failed: {str(e)}")
        
        # Generate try-on result using CP-VTON+ pipeline
        result = processor.generate_tryon(person_img, clothing_img)
        
        # Handle different error types from the pipeline
        if not result.get('success', False):
            error_type = result.get('error_type', 'unknown')
            error_message = result.get('error', 'Virtual try-on generation failed')
            
            # Map error types to appropriate HTTP status codes
            if error_type == 'model_not_loaded':
                logger.error("Models not loaded when processing request")
                raise HTTPException(status_code=503, detail="Service temporarily unavailable. Models not loaded.")
            elif error_type == 'invalid_input':
                logger.warning(f"Invalid input: {error_message}")
                raise HTTPException(status_code=400, detail=error_message)
            elif error_type == 'cuda_oom':
                logger.error("CUDA out of memory during processing")
                raise HTTPException(status_code=507, detail="Server temporarily overloaded. Please try again later.")
            elif error_type in ['preprocessing_error', 'postprocessing_error']:
                logger.error(f"Processing error: {error_message}")
                raise HTTPException(status_code=422, detail=error_message)
            elif error_type == 'inference_error':
                logger.error(f"Model inference error: {error_message}")
                raise HTTPException(status_code=500, detail="Model inference failed. Please try again.")
            else:
                logger.error(f"Unexpected error: {error_message}")
                raise HTTPException(status_code=500, detail="An unexpected error occurred during processing.")
        
        # Success response
        return JSONResponse({
            "success": True,
            "result_image": result.get('result'),
            "warped_cloth": result.get('warped_cloth'),
            "parsing": result.get('parsing'),
            "message": result.get('message', 'Virtual try-on completed successfully'),
            "model_version": "CP-VTON+-v1.0",
            "device": str(device)
        })
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Virtual try-on processing failed: {e}")
        raise HTTPException(status_code=500, detail="Internal processing error")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)