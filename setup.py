#!/usr/bin/env python3
"""
Setup script for AI Data Analyst application.
Downloads the LLM model, validates GPU availability, and creates sample data.
"""

import os
import sys
import subprocess
from pathlib import Path
import urllib.request
import json


# Model configuration
MODEL_REPO = "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF"
MODEL_FILE = "qwen2.5-coder-7b-instruct-q4_k_m.gguf"
MODEL_URL = f"https://huggingface.co/{MODEL_REPO}/resolve/main/{MODEL_FILE}"
MODEL_DIR = Path(__file__).parent / "llm_models"
MODEL_PATH = MODEL_DIR / MODEL_FILE


def print_header(text: str) -> None:
    """Print a formatted header."""
    print(f"\n{'='*60}")
    print(f" {text}")
    print(f"{'='*60}\n")


def print_step(step: int, text: str) -> None:
    """Print a step indicator."""
    print(f"[{step}] {text}")


def check_python_version() -> bool:
    """Check Python version is 3.10+."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 10):
        print(f"Error: Python 3.10+ required, found {version.major}.{version.minor}")
        return False
    print(f"Python version: {version.major}.{version.minor}.{version.micro} OK")
    return True


def check_gpu_availability() -> dict:
    """Check GPU availability and VRAM."""
    info = {
        "cuda_available": False,
        "gpu_name": None,
        "vram_gb": None,
    }

    try:
        import torch
        if torch.cuda.is_available():
            info["cuda_available"] = True
            info["gpu_name"] = torch.cuda.get_device_name(0)
            vram_bytes = torch.cuda.get_device_properties(0).total_memory
            info["vram_gb"] = round(vram_bytes / (1024**3), 1)
            print(f"GPU: {info['gpu_name']}")
            print(f"VRAM: {info['vram_gb']} GB")
        else:
            print("No CUDA GPU detected - will use CPU (slower)")
    except ImportError:
        print("PyTorch not installed - GPU check skipped")

    return info


def create_directories() -> None:
    """Create necessary directories."""
    dirs = [
        MODEL_DIR,
        Path(__file__).parent / "uploads",
        Path(__file__).parent / "cache",
    ]

    for dir_path in dirs:
        dir_path.mkdir(parents=True, exist_ok=True)
        print(f"  Created: {dir_path}")


def download_model() -> bool:
    """Download the LLM model if not present."""
    if MODEL_PATH.exists():
        size_gb = MODEL_PATH.stat().st_size / (1024**3)
        print(f"Model already exists: {MODEL_PATH}")
        print(f"Size: {size_gb:.2f} GB")
        return True

    print(f"Downloading model from HuggingFace...")
    print(f"URL: {MODEL_URL}")
    print(f"Destination: {MODEL_PATH}")
    print("This may take a while (model is ~4GB)...")

    # Try using huggingface-cli first
    try:
        result = subprocess.run(
            [
                "huggingface-cli", "download",
                MODEL_REPO,
                MODEL_FILE,
                "--local-dir", str(MODEL_DIR),
                "--local-dir-use-symlinks", "False",
            ],
            capture_output=True,
            text=True,
        )

        if result.returncode == 0:
            # Rename if needed
            downloaded = MODEL_DIR / MODEL_FILE
            if downloaded.exists():
                print(f"Model downloaded successfully!")
                return True
    except FileNotFoundError:
        print("huggingface-cli not found, trying direct download...")

    # Fall back to direct download with progress
    try:
        def progress_callback(count, block_size, total_size):
            percent = min(100, count * block_size * 100 / total_size)
            print(f"\rDownloading: {percent:.1f}%", end="", flush=True)

        urllib.request.urlretrieve(MODEL_URL, str(MODEL_PATH), progress_callback)
        print("\nDownload complete!")
        return True

    except Exception as e:
        print(f"\nError downloading model: {e}")
        print("\nAlternative: Download manually from:")
        print(f"  {MODEL_URL}")
        print(f"  Save to: {MODEL_PATH}")
        return False


def install_dependencies() -> bool:
    """Install Python dependencies."""
    requirements_file = Path(__file__).parent / "requirements.txt"

    if not requirements_file.exists():
        print("requirements.txt not found!")
        return False

    print("Installing dependencies...")
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-r", str(requirements_file)],
            check=True,
        )
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error installing dependencies: {e}")
        return False


def create_sample_data() -> None:
    """Create sample datasets for testing."""
    import pandas as pd
    import numpy as np

    sample_dir = Path(__file__).parent / "sample_data"
    sample_dir.mkdir(exist_ok=True)

    print("Creating sample datasets...")

    # Sales data
    np.random.seed(42)
    dates = pd.date_range("2023-01-01", "2024-01-01", freq="D")
    sales_data = pd.DataFrame({
        "date": dates,
        "product": np.random.choice(["Laptop", "Phone", "Tablet", "Watch", "Headphones"], len(dates)),
        "category": np.random.choice(["Electronics", "Accessories"], len(dates)),
        "region": np.random.choice(["North", "South", "East", "West"], len(dates)),
        "sales_amount": np.random.uniform(100, 1000, len(dates)).round(2),
        "quantity": np.random.randint(1, 20, len(dates)),
        "customer_id": np.random.randint(1000, 9999, len(dates)),
    })
    sales_data.to_csv(sample_dir / "sales_data.csv", index=False)
    print(f"  Created: sales_data.csv ({len(sales_data)} rows)")

    # Employee data
    np.random.seed(123)
    n_employees = 100
    employee_data = pd.DataFrame({
        "employee_id": range(1, n_employees + 1),
        "name": [f"Employee_{i}" for i in range(1, n_employees + 1)],
        "department": np.random.choice(["Engineering", "Sales", "Marketing", "HR", "Finance"], n_employees),
        "hire_date": pd.date_range("2015-01-01", periods=n_employees, freq="M"),
        "salary": np.random.randint(40000, 150000, n_employees),
        "performance_score": np.random.uniform(1, 5, n_employees).round(2),
        "is_remote": np.random.choice([True, False], n_employees),
    })
    employee_data.to_csv(sample_dir / "employee_data.csv", index=False)
    print(f"  Created: employee_data.csv ({len(employee_data)} rows)")

    # Stock prices
    np.random.seed(456)
    stock_dates = pd.date_range("2020-01-01", "2024-01-01", freq="B")
    stock_data = pd.DataFrame({
        "date": stock_dates,
        "symbol": "ACME",
        "open": np.random.uniform(100, 200, len(stock_dates)).round(2),
        "high": np.random.uniform(100, 220, len(stock_dates)).round(2),
        "low": np.random.uniform(80, 200, len(stock_dates)).round(2),
        "close": np.random.uniform(100, 200, len(stock_dates)).round(2),
        "volume": np.random.randint(100000, 1000000, len(stock_dates)),
    })
    stock_data.to_csv(sample_dir / "stock_data.csv", index=False)
    print(f"  Created: stock_data.csv ({len(stock_data)} rows)")

    print(f"\nSample data created in: {sample_dir}")


def test_model_loading() -> bool:
    """Test loading the LLM model."""
    if not MODEL_PATH.exists():
        print("Model not found, skipping load test")
        return False

    print("Testing model loading...")
    try:
        from llama_cpp import Llama

        model = Llama(
            model_path=str(MODEL_PATH),
            n_ctx=512,  # Small context for testing
            n_gpu_layers=0,  # CPU only for quick test
            verbose=False,
        )

        # Quick inference test
        response = model("Hello, I am", max_tokens=10)
        print(f"Test inference successful!")
        print(f"  Response: {response['choices'][0]['text'][:50]}...")

        del model
        return True

    except Exception as e:
        print(f"Model test failed: {e}")
        return False


def main() -> int:
    """Main setup function."""
    print_header("AI Data Analyst Setup")

    # Step 1: Check Python version
    print_step(1, "Checking Python version...")
    if not check_python_version():
        return 1

    # Step 2: Install dependencies
    print_step(2, "Installing dependencies...")
    if not install_dependencies():
        print("Warning: Some dependencies may not be installed")

    # Step 3: Check GPU
    print_step(3, "Checking GPU availability...")
    gpu_info = check_gpu_availability()

    # Step 4: Create directories
    print_step(4, "Creating directories...")
    create_directories()

    # Step 5: Download model
    print_step(5, "Checking/downloading LLM model...")
    model_ok = download_model()

    # Step 6: Create sample data
    print_step(6, "Creating sample datasets...")
    try:
        create_sample_data()
    except ImportError:
        print("  Skipping (pandas not yet installed)")

    # Step 7: Test model
    if model_ok:
        print_step(7, "Testing model loading...")
        test_model_loading()

    # Summary
    print_header("Setup Complete!")
    print("Next steps:")
    print("  1. Run the application:")
    print("     python app.py")
    print("")
    print("  2. Open in browser:")
    print("     http://localhost:5000")
    print("")
    print("  3. Try uploading sample data from:")
    print(f"     {Path(__file__).parent / 'sample_data'}")

    if not model_ok:
        print("\nWarning: LLM model not downloaded. Analysis will use fallback methods.")
        print(f"Download manually from: {MODEL_URL}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
