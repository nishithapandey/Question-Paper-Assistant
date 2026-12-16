# Question Paper Assistant

An AI-powered study companion that analyzes your syllabus and past exam papers to help you prepare smarter. Built with Streamlit, Ollama, ChromaDB, LangChain, and Pandas.

## 🎯 Features

### 📄 **Document Chat with Source Citations**
- Ask questions about your syllabus and past papers
- Get AI-powered answers with exact source references (file name and page number)
- View excerpts from the original documents
- Example: "Which topics appear most frequently in Unit 2?"

### 📊 **Topic Frequency Analysis**
- Interactive Pandas DataFrame showing topic coverage across papers
- Columns: Topic, Unit, Total Occurrences, Papers Appeared In, Priority (High/Medium/Low/Unobserved)
- Filter by syllabus units
- Download analysis as CSV
- Bar charts and historical question inspection
- Identify high-priority recurring topics for exam preparation

### ✨ **AI-Generated Practice Questions**
- Generate custom practice questions based on syllabus and historical patterns
- Clearly labeled as "AI-Generated / Predicted Questions"
- Select specific units or all units
- 1-10 questions per generation
- Each question includes source syllabus references

### 📚 **Additional Features**
- Overview dashboard with key metrics and insights
- Full syllabus breakdown by unit with verified topics
- Multi-subject support (analyze 3 subjects simultaneously)
- OCR support for scanned PDFs
- 💬 AI Assistant help chatbox for app usage and study tips

---

## 🚀 Installation

### Prerequisites

1. **Python 3.11 or 3.12** (64-bit)
2. **[Ollama](https://ollama.com/download)** - Local AI model server
3. **Tesseract OCR** - For processing scanned PDFs
   - Download from: [GitHub - Tesseract](https://github.com/UB-Mannheim/tesseract/wiki)
   - Ensure `tesseract --list-langs` includes `eng`

### Setup on Windows

1. **Clone or download this repository**

2. **Open PowerShell in the project directory**

3. **Create virtual environment:**
```powershell
py -3.12 -m venv .venv
```

4. **Install Python dependencies:**
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

5. **Download AI models:**
```powershell
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```
*Note: Using `qwen2.5:3b` (lighter 2GB model). For better performance on powerful machines, use `qwen2.5:7b`*

6. **Start Ollama:**
   - **Option A:** Open the Ollama desktop application
   - **Option B:** Run in terminal: `ollama serve`

### Setup on macOS/Linux

```bash
# Create virtual environment
python3 -m venv .venv

# Activate virtual environment
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Download AI models
ollama pull qwen2.5:3b
ollama pull nomic-embed-text

# Start Ollama (if not running)
ollama serve
```

---

## 🎮 Running the Application

### Start the app:

**Windows:**
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

**macOS/Linux:**
```bash
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

### Access the dashboard:
Open your browser and go to: **http://localhost:8501**

---

## 📖 How to Use

### 1. **Study Setup** (Sidebar)
- Select any three subjects:
  - Artificial Intelligence
  - Computer Networks
  - Software Engineering
  - Project Management

### 2. **Choose Documents**
- **Option A: Bundled Sample** - Use provided sample papers in `Resources/` folder
- **Option B: Upload Your Documents** - Upload your own syllabus and 3-5 past papers per subject
  - Supported formats: PDF, DOCX, TXT, Markdown
  - For multi-course syllabi, specify page ranges (e.g., "12-13")
  - Use "Force OCR" for scanned documents with poor text layer

### 3. **Analyze Documents**
- Click the **"Analyze documents"** button
- Wait for processing (may take several minutes for OCR and AI analysis)
- Once complete, you'll see: "The three subject dashboards are ready"

### 4. **Explore Results**

#### 📈 **Overview**
- View key statistics (units, topics, papers analyzed)
- See recurring topics across papers
- Identify syllabus gaps and preparation insights

#### 📚 **Syllabus**
- Browse complete syllabus content organized by unit
- View verified topics extracted from your documents

#### 📊 **Topic Frequency** *(Pandas DataFrame Output)*
- Interactive table showing:
  - Topic names
  - Associated units
  - Total occurrences across papers
  - Number of papers each topic appeared in
  - Priority level (High ≥70%, Medium 40-70%, Low ≤40%, Unobserved 0%)
- Filter by unit
- Download as CSV
- Inspect historical questions for each topic
- Bar charts showing question distribution by unit

#### ✨ **Practice Questions** *(AI-Generated)*
- Select scope: All units or specific unit
- Choose number of questions (1-10)
- Click "Generate practice questions"
- Review AI-generated questions with syllabus source references
- Clearly labeled: "AI-Generated / Predicted Questions"

#### 💬 **Document Chat** *(Source Citations)*
- Ask questions about your documents
- Example queries:
  - "Which topics are repeated most often in Unit 2?"
  - "What should I focus on for my exam?"
  - "Compare Unit 1 and Unit 2 coverage"
  - "Generate 5 practice questions for Unit 3"
- Receive AI answers with:
  - Source file names
  - Page numbers
  - Expandable excerpts showing exact text

### 5. **AI Assistant Help**
- Expandable chatbox at the top of the page
- Ask about:
  - How to use the app
  - Study tips and exam preparation
  - Understanding topic frequency
  - Generating practice questions

---

## ⚙️ Configuration

### Change AI Models:
Expand **"Local models"** in the sidebar to change:
- **Chat model** (default: `qwen2.5:3b`)
  - For powerful machines: `qwen2.5:7b`
  - For slower machines: `qwen2.5:1.5b`
- **Embedding model** (default: `nomic-embed-text`)
- **Ollama port** (default: 11434)
- **OCR language** (default: eng)

### Environment Variables:
Set defaults before starting the app:
```powershell
$env:OLLAMA_CHAT_MODEL="qwen2.5:3b"
$env:OLLAMA_EMBED_MODEL="nomic-embed-text"
$env:TESSERACT_LANGUAGE="eng"
```

---

## 📊 Understanding the Results

### Priority Levels:
- **High (≥70%)**: Appeared in most papers - **definitely study these!**
- **Medium (40-70%)**: Moderately frequent - important to cover
- **Low (≤40%)**: Appeared but infrequently - review if time permits
- **Unobserved (0%)**: Never appeared in analyzed papers - still part of syllabus

### Source Citations Format:
- `Syllabus · Page 25-26` - From syllabus document, pages 25-26
- `qp_ai1.pdf · Page 3` - From question paper file, page 3
- `qp_sepm2.pdf · Pages 5-7` - From question paper, pages 5-7

### Important Notes:
- **Historical frequency does not guarantee future exam questions**
- Multi-topic questions count toward multiple topics
- Same question may count in multiple units if it covers multiple topics
- Use frequency as a guide for prioritization, not prediction
- Always review the full syllabus

---

## 📁 Project Structure

```
Question-Paper-Assistant/
├── app.py                    # Main Streamlit application
├── assistant_engine.py       # AI analysis and question generation
├── documents.py              # Document processing and OCR
├── requirements.txt          # Python dependencies
├── .gitignore               # Git ignore file
├── README.md                # This file
└── Resources/               # Sample documents
    ├── syllabus.pdf
    ├── qp_ai1.pdf
    ├── qp_ai2.pdf
    ├── qp_cn1.pdf
    ├── qp_cn2.pdf
    ├── qp_sepm1.pdf
    ├── qp_sepm2.pdf
    └── ...
```

---

## 🔧 Troubleshooting

### Ollama Connection Issues:
```powershell
# Check if Ollama is running
ollama list

# Start Ollama service
ollama serve
```

### Models Not Found:
```powershell
# Download required models
ollama pull qwen2.5:3b
ollama pull nomic-embed-text

# Verify models are installed
ollama list
```

### Tesseract OCR Issues:
```powershell
# Check if Tesseract is installed
tesseract --version

# Check available languages
tesseract --list-langs
```

### Memory Issues:
- Use lighter model: `qwen2.5:1.5b` or `qwen2.5:3b`
- Close other applications
- Analyze one subject at a time

### Analysis Taking Too Long:
- OCR processing can take several minutes per document
- Check terminal/PowerShell for progress messages
- Ensure Ollama models are fully downloaded
- Try with "Bundled sample" first to verify setup

---

## 🎓 Sample Data

The bundled sample includes:
- **Syllabus**: Combined syllabus for AI, CN, SE, and PM courses
- **Question Papers**: 2 papers per course group
  - AI: `qp_ai1.pdf`, `qp_ai2.pdf`
  - CN: `qp_cn1.pdf`, `qp_cn2.pdf`
  - SE/PM (combined): `qp_sepm1.pdf`, `qp_sepm2.pdf`

**Note:** Software Engineering and Project Management share papers but are scoped to different syllabus modules (SE: Modules 1-4, PM: Module 5).

---

## 🛠️ Technical Stack

- **Streamlit** - Web application framework
- **Ollama** - Local AI model inference (qwen2.5, nomic-embed-text)
- **ChromaDB** - Vector database for document retrieval
- **LangChain** - Text splitting and processing
- **Pandas** - Data analysis and frequency tables
- **Tesseract OCR** - Optical character recognition for scanned PDFs
- **pypdf/pypdfium2** - PDF text extraction
- **python-docx** - DOCX document processing

---

## 📝 License

This project is for educational purposes. Ensure you have the right to use and analyze any documents you upload.

---

## 🤝 Contributing

This is an educational project. Feel free to fork and modify for your own use.

---

## 📧 Support

If you encounter issues:
1. Check the Troubleshooting section above
2. Verify all prerequisites are installed correctly
3. Ensure Ollama is running and models are downloaded
4. Try the bundled sample first to verify setup

---

## ⚠️ Important Notes

- **Privacy**: All data stays local in your Streamlit session. Nothing is uploaded to external servers.
- **Offline Mode**: After initial model downloads, the app can run offline (set `OLLAMA_NO_CLOUD=1`)
- **Performance**: First run may be slow while models load. Subsequent analyses are faster.
- **Accuracy**: AI-generated questions and analysis are for practice only, not guaranteed exam predictions.

---

**Happy Studying! 📚🎓**
