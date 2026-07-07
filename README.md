# ALPR - Automated License Plate Recognition

Classical image processing pipeline that detects and reads a car's license
plate from a photo, using OpenCV for preprocessing/contour detection and
Tesseract for OCR.

## Pipeline
1. Load image
2. Convert to grayscale + apply noise-reducing filter
3. Canny edge detection
4. Find contours, isolate the rectangular plate-shaped one
5. Crop the plate region
6. Run OCR (pytesseract) to extract the text

## Setup
\`\`\`bash
python -m venv venv
source venv/bin/activate      # Windows: venv\\Scripts\\activate
pip install -r requirements.txt
\`\`\`

Tesseract binary must also be installed on the system:
- Ubuntu/Debian: `sudo apt install tesseract-ocr`
- macOS: `brew install tesseract`
- Windows: install from https://github.com/UB-Mannheim/tesseract/wiki and add to PATH

## Usage
Place a car photo in the project folder and update `IMAGE_PATH` in `alpr.py`,
then run:
\`\`\`bash
python alpr.py
\`\`\`