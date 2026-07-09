#!/bin/bash
# Run this once to create the virtual environment and install dependencies.
# Usage: bash setup.sh

set -e  # stop immediately if any command fails

echo "Creating virtual environment..."
python3.11 -m venv .venv

echo "Activating virtual environment..."
source .venv/bin/activate

echo "Upgrading pip..."
pip install --upgrade pip

echo "Installing dependencies..."
pip install -r requirements.txt

echo ""
echo "Done! To activate the environment in future sessions, run:"
echo "  source .venv/bin/activate"
