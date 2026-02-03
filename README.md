# AI Data Analyst

A web-based application that uses a local LLM to analyze data files through natural language questions.

## Features

- **Natural Language Queries**: Ask questions about your data in plain English
- **Multiple File Formats**: Supports CSV, XLSX, JSON, SQLite, and Parquet
- **Local LLM**: Powered by Qwen2.5-Coder-7B running locally
- **Data Preview**: View and explore your uploaded data
- **Smart Analysis**: Descriptive, diagnostic, and predictive analytics
- **Secure Execution**: Sandboxed code execution environment

## Requirements

- Python 3.10+
- 8GB+ RAM recommended
- 4GB free disk space (for LLM model)
- GPU optional (NVIDIA CUDA for acceleration)

## Quick Start

### 1. Setup

```bash
python setup.py
```

This will install dependencies, download the LLM model, and create sample datasets.

### 2. Run

```bash
python app.py
```

### 3. Open

Navigate to `http://localhost:5000` in your browser.

## Usage

1. Upload a data file using drag-and-drop or click to browse
2. View the data schema and click "View Data" to explore contents
3. Ask questions in natural language:
   - "What is the average sales amount?"
   - "Show me the top 10 customers by revenue"
   - "What's the correlation between price and quantity?"
   - "Forecast sales for the next 6 months"

## Project Structure

```
db_analysis/
├── app.py                 # Main entry point
├── config.py              # Configuration
├── setup.py               # Setup script
├── static/                # Frontend assets
├── services/              # Backend services
│   ├── api/               # REST API endpoints
│   ├── data/              # Data loading and processing
│   ├── llm/               # LLM integration
│   ├── execution/         # Code execution sandbox
│   ├── analysis/          # Analysis engines
│   └── agent/             # Orchestration
├── models/                # Data models
└── interfaces/            # Abstract interfaces
```

## Configuration

Environment variables can be used to customize settings:

```bash
export LLM_MODEL_PATH=/path/to/model.gguf
export API_PORT=8000
export API_DEBUG=true
```

## Author

Aaron
