# AI-Powered Signature Verification System

A Flask-based signature verification application that combines YOLOv8 signature and registration-code detection, OCR-based student registration-code extraction, and a neural-network similarity model to review signatures against reference samples.

## 🎬 Project Demonstration

I shared a screen-recorded walkthrough of the application on LinkedIn:

[**Watch the Signature Verification System demo on LinkedIn**](https://lnkd.in/p/gS4AbVhM)

The video link is the LinkedIn post supplied by the project author.

## 🖥️ Application UI Walkthrough

The following visuals are source-derived previews based on the current Flask templates and CSS. They are illustrative recreations of the interface, not screenshots captured from a live browser session.

### 1. Upload Signature Sheet

![Signature Verification System upload page preview](docs/images/signature-verification-upload-ui.svg)

The upload page provides a file-selection control and an **Upload and Verify** action. The current HTML form accepts PNG, JPG, JPEG, and PDF file selections.

### 2. Processing State

![Signature Verification System processing overlay preview](docs/images/signature-verification-processing-ui.svg)

After submission, the page displays a loading overlay while the request is processed. The percentage shown in the existing front-end script is a visual timer, not a measurement of actual backend processing progress.

### 3. Verification Results

![Signature Verification System results page preview](docs/images/signature-verification-results-ui.svg)

The results page displays each processed registration code, its Genuine/Fake classification, and a confidence value. The page also offers **Download CSV** and **Back to Upload** actions. All rows and values in this preview are fictional placeholders.

---

## 🚀 Features

- **Multi-Signature Detection**: Detects signature and registration-code regions in a signature sheet using a YOLO model.
- **Registration Code Extraction**: Uses Tesseract OCR and a registration-code pattern to read student registration codes.
- **AI-Powered Verification**: Compares extracted signatures with genuine reference signatures using a TensorFlow/Keras verification model.
- **Web Interface**: Flask-based upload and results pages.
- **CSV Export**: Saves the verification results and provides a CSV download.
- **Batch Processing**: Processes multiple detected signatures from one signature sheet.

## 📋 Prerequisites

- Python 3.8+
- Tesseract OCR
- CUDA-compatible GPU (optional; the current app configuration forces CPU usage)

## 🛠️ Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/lsandun/Sign_.git
   cd Sign_
   ```

2. **Create and activate a virtual environment**

   ```bash
   python -m venv env

   # Windows
   env\Scripts\activate

   # Linux / macOS
   source env/bin/activate
   ```

3. **Install Python dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Install Tesseract OCR**

   - **Windows**: Install from [UB Mannheim's Tesseract builds](https://github.com/UB-Mannheim/tesseract/wiki).
   - **Linux**: `sudo apt-get install tesseract-ocr`
   - **macOS**: `brew install tesseract`

5. **Check model files**

   The repository includes the model files under `models/`:

   - `models/best.pt` — YOLO detection model.
   - `models/signature_verification_model.keras` — signature verification model.

## 🏃‍♂️ Run the Application

Start the Flask application:

```bash
python app.py
```

Open the application at [http://localhost:5000](http://localhost:5000), select a signature-sheet image, and submit it for verification.

## 🔄 Processing Workflow

1. The user uploads a signature sheet.
2. The YOLO model detects registration-code and signature regions.
3. Tesseract OCR reads and validates the registration code.
4. Each detected signature is associated with a registration code.
5. The verification model compares the signature with reference samples in the corresponding student's `genuine/` folder.
6. The application records the result and confidence value.
7. The results page displays the verification table and allows CSV export.

## 🧠 Technical Details

### Signature Detection

- YOLO model loaded from `models/best.pt`.
- Detection confidence threshold: `0.5`.
- Class 0: registration-code region.
- Class 1: signature region.

### Registration Code OCR

- Engine: Tesseract OCR.
- Expected format in the current application code: `SEU/IS/20/XX/000` (with the corresponding two-letter group and three-digit number).
- OCR configuration restricts recognition to uppercase letters, digits, and slashes.

### Signature Verification

- Model: custom TensorFlow/Keras model.
- Input preprocessing: grayscale, resized to `64 × 64`, and normalized.
- Verification threshold used by the Flask application: `0.3`.
- Similarity is returned as a percentage-style confidence value.

## 📁 Project Structure

```text
Sign_/
├── app.py
├── signature_extraction.py
├── signature_verification.py
├── requirements.txt
├── models/
│   ├── best.pt
│   └── signature_verification_model.keras
├── dataset/
│   └── <student-registration-code>/
│       └── genuine/
├── templates/
│   ├── index.html
│   └── results.html
├── static/
│   ├── css/
│   │   └── style.css
│   └── results.csv
├── uploads/
└── docs/
    └── images/
        ├── signature-verification-upload-ui.svg
        ├── signature-verification-processing-ui.svg
        └── signature-verification-results-ui.svg
```

## ⚙️ Configuration Notes

The current application sets the following environment variables:

```bash
CUDA_VISIBLE_DEVICES=-1
TF_CPP_MIN_LOG_LEVEL=2
```

The upload form lists PDF as an accepted file type, but the current processing path reads the uploaded file with `cv2.imread()`, which handles image files rather than PDF documents. Use PNG, JPG, or JPEG for the current implementation; PDF page-to-image conversion would need to be added before PDF uploads can be processed reliably.

## ⚠️ Research and Privacy Note

This is an educational/research project. Signature images and student registration identifiers are sensitive personal data. Use consented or synthetic samples for demonstrations, do not publish identifiable student signatures or registration codes, and add appropriate authentication, access control, retention, and secure-upload protections before any real institutional deployment.

---

## 👨‍💻 Author

**Lakshan Sandun**  
[GitHub](https://github.com/lsandun) · [LinkedIn](https://www.linkedin.com/in/lakshan-sandun/) · [Email](mailto:lsandun119@gmail.com)
