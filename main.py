from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from PIL import Image
import io
import pdf2image
from typing import List, Optional
import uvicorn
import asyncio
import sys
import logging
import tempfile
import os
import requests
import base64
from dotenv import load_dotenv
from pydantic import BaseModel
import json

load_dotenv()

# ==================== CONFIGURATION ====================
# Easily change these values to configure the service

# vLLM endpoint configuration
VLLM_URL = os.getenv("VLLM_URL", "http://34.123.253.26:11434/v1/chat/completions")

# Default model to use when none is specified
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "mistral-small3.2")

# =======================================================

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

# Allow multiple concurrent requests
request_semaphore = asyncio.Semaphore(4)


class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[dict]
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = 4000
    base_url: Optional[str] = None


def load_and_optionally_resize(image, max_dim=1024):
    """Process image and resize if needed."""
    try:
        width, height = image.size
        if max(width, height) > max_dim:
            scale = max_dim / float(max(width, height))
            new_w = int(width * scale)
            new_h = int(height * scale)
            image = image.resize((new_w, new_h), Image.LANCZOS)
        return image
    except Exception as e:
        logger.error(f"Error resizing image: {str(e)}")
        raise HTTPException(
            status_code=400, detail=f"Failed to resize image: {str(e)}")


def is_pdf(filename: str, content: bytes) -> bool:
    """Check if file is PDF by extension and content."""
    # Check if content starts with PDF signature
    is_pdf_content = content.startswith(b'%PDF')
    # Check extension if present
    has_pdf_ext = filename.lower().endswith('.pdf') if filename else False
    return is_pdf_content or has_pdf_ext


@app.post("/process_images/")
async def process_images(
    files: List[UploadFile] = File(...),
    prompt: Optional[str] = Form(None),
    model: Optional[str] = Form(None),
    base_url: Optional[str] = Form(None)
):
    """Process multiple images or PDFs with a prompt."""
    async with request_semaphore:
        temp_files = []  # Track temporary files for cleanup
        try:
            images = []
            logger.info(f"[SERVER] Received request with {len(files)} files")
            logger.info(
                f"[SERVER] Prompt length: {len(prompt) if prompt else 0}")

            for idx, file in enumerate(files):
                logger.info(
                    f"[SERVER] Processing file {idx + 1}/{len(files)}")
                logger.info(
                    f"[SERVER] File details - Name: {file.filename}, Content-Type: {file.content_type}")

                # Read content and log size
                content = await file.read()
                logger.info(
                    f"[SERVER] Read file content: {len(content)} bytes")

                # Log content preview for debugging
                content_preview = content[:50].hex()
                logger.info(
                    f"[SERVER] Content preview (hex): {content_preview}")

                # Check if file is PDF
                if is_pdf(file.filename, content):
                    try:
                        logger.info("[SERVER] Processing as PDF file")
                        # Create temporary file
                        temp_pdf = tempfile.NamedTemporaryFile(
                            suffix='.pdf', delete=False)
                        temp_files.append(temp_pdf.name)

                        # Write content
                        with open(temp_pdf.name, 'wb') as f:
                            f.write(content)

                        logger.info(
                            f"[SERVER] Created temp PDF file: {temp_pdf.name}")
                        logger.info(
                            f"[SERVER] Temp file size: {os.path.getsize(temp_pdf.name)}")

                        # Convert to images
                        logger.info("[SERVER] Converting PDF to images...")
                        pdf_images = pdf2image.convert_from_path(
                            temp_pdf.name,
                            dpi=200,
                            fmt='PIL'
                        )
                        logger.info(
                            f"[SERVER] Extracted {len(pdf_images)} pages from PDF")

                        # Process pages
                        for page_num, page in enumerate(pdf_images):
                            logger.info(
                                f"[SERVER] Processing page {page_num + 1}")
                            logger.info(
                                f"[SERVER] Original page size: {page.size}")
                            resized_page = load_and_optionally_resize(page)
                            logger.info(
                                f"[SERVER] Resized page size: {resized_page.size}")
                            images.append(resized_page)

                    except Exception as e:
                        logger.error(
                            f"[SERVER] PDF processing error: {str(e)}", exc_info=True)
                        raise HTTPException(
                            status_code=400, detail=f"Failed to process PDF: {str(e)}")
                else:
                    try:
                        logger.info("[SERVER] Processing as image file")
                        content_io = io.BytesIO(content)
                        content_io.seek(0)  # Reset position to start
                        logger.info(
                            f"[SERVER] Created BytesIO object: {content_io.tell()} position")

                        image = Image.open(content_io).convert("RGB")
                        logger.info(
                            f"[SERVER] Opened image: {image.size}, {image.mode}")

                        resized_image = load_and_optionally_resize(image)
                        logger.info(
                            f"[SERVER] Resized image: {resized_image.size}")

                        images.append(resized_image)
                        logger.info(
                            f"[SERVER] Successfully processed image")

                    except Exception as e:
                        logger.error(
                            f"[SERVER] Image processing error: {str(e)}", exc_info=True)
                        raise HTTPException(
                            status_code=400, detail=f"Failed to process image: {str(e)}")
                    finally:
                        content_io.close()

            if not images:
                logger.error("[SERVER] No valid images processed")
                raise HTTPException(
                    status_code=400, detail="No valid images provided")

            logger.info(f"[SERVER] Total processed images: {len(images)}")

            # Prepare model input for vLLM
            content_parts = []
            if prompt:
                content_parts.append({"type": "text", "text": prompt})

            for image in images:
                buffered = io.BytesIO()
                image.save(buffered, format="JPEG")
                img_str = base64.b64encode(buffered.getvalue()).decode()
                content_parts.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{img_str}"
                    }
                })

            # Use provided model or default
            model_name = model or DEFAULT_MODEL
            
            # Use provided base URL or default
            target_url = base_url or VLLM_URL

            payload = {
                "model": model_name,
                "messages": [{"role": "user", "content": content_parts}],
                "max_tokens": 6000,
                "temperature": 0.5,
            }

            try:
                logger.info(f"[SERVER] Sending request to {target_url}...")
                response = requests.post(target_url, json=payload)
                response.raise_for_status()
                logger.info("[SERVER] Received response from vLLM.")
                return response.json()
            except requests.exceptions.RequestException as e:
                logger.error(
                    f"[SERVER] vLLM request error: {str(e)}", exc_info=True)
                raise HTTPException(
                    status_code=500, detail=f"Failed to communicate with vLLM service: {str(e)}")

        except HTTPException:
            raise
        except Exception as e:
            logger.error(
                f"[SERVER] Unexpected error: {str(e)}", exc_info=True)
            raise HTTPException(
                status_code=500, detail=f"Internal server error: {str(e)}")
        finally:
            # Clean up temporary files
            for temp_file in temp_files:
                try:
                    if os.path.exists(temp_file):
                        os.unlink(temp_file)
                        logger.info(
                            f"[SERVER] Cleaned up temp file: {temp_file}")
                except Exception as e:
                    logger.error(
                        f"[SERVER] Error cleaning up temporary file {temp_file}: {str(e)}")


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    """Handle OpenAI-compatible chat completions API requests."""
    async with request_semaphore:
        try:
            logger.info(f"[SERVER] Received chat completion request for model: {request.model}")
            
            # Use provided base URL or default
            target_url = request.base_url or VLLM_URL
            
            # Prepare the payload
            payload = {
                "model": request.model,
                "messages": request.messages,
                "temperature": request.temperature,
                "max_tokens": request.max_tokens,
            }
            
            try:
                logger.info(f"[SERVER] Sending request to {target_url}...")
                response = requests.post(target_url, json=payload)
                response.raise_for_status()
                logger.info("[SERVER] Received response from vLLM.")
                return response.json()
            except requests.exceptions.RequestException as e:
                logger.error(
                    f"[SERVER] vLLM request error: {str(e)}", exc_info=True)
                raise HTTPException(
                    status_code=500, detail=f"Failed to communicate with vLLM service: {str(e)}")
                    
        except HTTPException:
            raise
        except Exception as e:
            logger.error(
                f"[SERVER] Unexpected error: {str(e)}", exc_info=True)
            raise HTTPException(
                status_code=500, detail=f"Internal server error: {str(e)}")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)