#!/bin/bash
# Download Models Script for AI Buddy Agentic
# Downloads Vietnamese Embedding and BM25 models

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo "=========================================="
echo "AI Buddy Agentic - Download Models"
echo "=========================================="

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

print_status() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if Python is installed
check_python() {
    if command -v python3 &> /dev/null; then
        PYTHON=python3
    elif command -v python &> /dev/null; then
        PYTHON=python
    else
        print_error "Python is not installed. Please install Python 3.8+."
        exit 1
    fi

    print_status "Using Python: $($PYTHON --version)"
}

# Install required Python packages
install_requirements() {
    print_status "Installing required Python packages..."

    $PYTHON -m pip install --upgrade pip
    $PYTHON -m pip install sentence-transformers fastembed huggingface_hub

    print_status "Python packages installed successfully!"
}

# Download Vietnamese Embedding Model
download_vietnamese_embedding() {
    print_status "Downloading Vietnamese Embedding model..."
    print_status "Model: AITeamVN/Vietnamese_Embedding"

    $PYTHON << EOF
from sentence_transformers import SentenceTransformer
import os

model_name = "AITeamVN/Vietnamese_Embedding"
models_dir = "$PROJECT_ROOT/models"
save_path = os.path.join(models_dir, "Vietnamese_Embedding")
cache_dir = os.path.join(models_dir, ".hf_cache")

os.makedirs(cache_dir, exist_ok=True)
os.environ["HF_HOME"] = cache_dir
os.environ["TRANSFORMERS_CACHE"] = cache_dir

print(f"Downloading model to: {save_path}")

# Download and save the model
model = SentenceTransformer(model_name, cache_folder=cache_dir)
model.save(save_path)

# Test the model
test_text = "Xin chào, đây là một bài kiểm tra embedding tiếng Việt."
embedding = model.encode(test_text)

print(f"Model downloaded successfully!")
print(f"Embedding dimension: {len(embedding)}")
print(f"Test embedding (first 5 values): {embedding[:5]}")
EOF

    print_status "Vietnamese Embedding model downloaded successfully!"
}

# Download BM25 Model for Sparse Vectors
download_bm25_model() {
    print_status "Downloading BM25 model for sparse vectors..."
    print_status "Model: Qdrant/bm25"

    $PYTHON << EOF
from fastembed import SparseTextEmbedding
import os

model_name = "Qdrant/bm25"
cache_dir = "$PROJECT_ROOT/models/cache"

os.makedirs(cache_dir, exist_ok=True)

print(f"Downloading BM25 model to: {cache_dir}")

# Download and initialize the model
model = SparseTextEmbedding(model_name=model_name, cache_dir=cache_dir)

# Test the model to ensure fully downloaded
test_text = "Xin chào, đây là một bài kiểm tra BM25 tiếng Việt."
embeddings = list(model.embed([test_text]))

print(f"BM25 model downloaded successfully!")
print(f"Number of non-zero values: {len(embeddings[0].indices)}")
EOF

    print_status "BM25 model downloaded successfully!"
}

# Cleanup HuggingFace cache
cleanup_cache() {
    print_status "Cleaning up HuggingFace cache..."

    HF_CACHE="$PROJECT_ROOT/models/.hf_cache"
    if [ -d "$HF_CACHE" ]; then
        CACHE_SIZE=$(du -sh "$HF_CACHE" 2>/dev/null | cut -f1)
        print_status "Removing cache ($CACHE_SIZE)..."
        rm -rf "$HF_CACHE"
        print_status "Cache cleaned!"
    else
        print_status "No cache to clean."
    fi
}

# Main execution
main() {
    print_status "Starting model download..."

    check_python
    install_requirements
    download_vietnamese_embedding
    download_bm25_model
    cleanup_cache

    echo ""
    print_status "=========================================="
    print_status "All models downloaded successfully!"
    print_status "=========================================="
    echo ""
    print_status "Models are saved in:"
    echo "  - Vietnamese Embedding: $PROJECT_ROOT/models/Vietnamese_Embedding/"
    echo "  - BM25 Sparse: $PROJECT_ROOT/models/cache/"
    echo ""
}

# Run main function
main "$@"
