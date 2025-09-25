#!/bin/bash
# Quick setup script for Dysarthria Detection Model using uv
# =========================================================

set -e  # Exit on any error

echo "🚀 Setting up Dysarthria Detection Model with uv..."
echo "=================================================="

# Check if uv is installed
if ! command -v uv &> /dev/null; then
    echo "❌ uv is not installed. Please install it first:"
    echo "   curl -LsSf https://astral.sh/uv/install.sh | sh"
    echo "   # Or using pip: pip install uv"
    exit 1
fi

echo "✅ uv found: $(uv --version)"

# Install dependencies
echo ""
echo "📦 Installing dependencies..."
uv sync

echo ""
echo "✅ Dependencies installed successfully!"

# Check if data directories exist
echo ""
echo "📂 Checking data structure..."

if [ ! -d "labels" ]; then
    echo "⚠️  Warning: 'labels' directory not found"
    echo "   Make sure you have:"
    echo "   - labels/arraymic_labels.csv"
    echo "   - labels/headmic_labels.csv"
fi

if [ ! -d "torgo-dataset" ]; then
    echo "⚠️  Warning: 'torgo-dataset' directory not found"
    echo "   Make sure you have the TORGO dataset extracted"
fi

echo ""
echo "🎯 Setup complete! You can now:"
echo "================================"
echo ""
echo "1. Train the model:"
echo "   uv run python dysarthria_detection_model.py"
echo ""
echo "2. Run usage examples:"
echo "   uv run python usage_example.py"
echo ""
echo "3. Or activate the environment and use python directly:"
echo "   source .venv/bin/activate  # On Windows: .venv\\Scripts\\activate"
echo "   python dysarthria_detection_model.py"
echo ""
echo "📚 For more information, see README.md"