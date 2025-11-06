#!/bin/bash
# Installation script for PCD-Tryon

echo "=========================================="
echo "  PCD-Tryon Installation Script"
echo "=========================================="
echo ""

# Check Python version
echo "Checking Python version..."
python_version=$(python3 --version 2>&1 | grep -oP '\d+\.\d+')
required_version="3.10"

if (( $(echo "$python_version >= $required_version" | bc -l) )); then
    echo "✓ Python $python_version detected"
else
    echo "✗ Python $required_version or higher required (found $python_version)"
    exit 1
fi

echo ""
echo "Installing dependencies..."
pip3 install -r requirements.txt

if [ $? -eq 0 ]; then
    echo "✓ Dependencies installed successfully"
else
    echo "✗ Failed to install dependencies"
    exit 1
fi

echo ""
echo "Running setup..."
python3 setup.py

if [ $? -eq 0 ]; then
    echo "✓ Setup completed successfully"
else
    echo "✗ Setup failed"
    exit 1
fi

echo ""
echo "Running tests..."
python3 test_installation.py

echo ""
echo "=========================================="
echo "  Installation Complete!"
echo "=========================================="
echo ""
echo "Quick Start:"
echo "  python app.py infer --image YOUR_IMAGE.jpg --mode haar"
echo "  python app.py webcam --mode haar"
echo ""
echo "For more information, see QUICKSTART.md or README.md"
