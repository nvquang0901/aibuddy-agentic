#!/bin/bash
# Setup Infrastructure Script for AI Buddy Agentic
# This script prepares all necessary directories and downloads required models

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo "=========================================="
echo "AI Buddy Agentic - Infrastructure Setup"
echo "=========================================="

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Create necessary directories
create_directories() {
    print_status "Creating necessary directories..."

    mkdir -p "$PROJECT_ROOT/infrastructure/qdrant"
    mkdir -p "$PROJECT_ROOT/infrastructure/redis"
    mkdir -p "$PROJECT_ROOT/infrastructure/minio/policies"
    mkdir -p "$PROJECT_ROOT/infrastructure/prometheus"
    mkdir -p "$PROJECT_ROOT/infrastructure/grafana/provisioning/datasources"
    mkdir -p "$PROJECT_ROOT/infrastructure/grafana/provisioning/dashboards"
    mkdir -p "$PROJECT_ROOT/infrastructure/grafana/dashboards"
    mkdir -p "$PROJECT_ROOT/models/Vietnamese_Embedding"
    mkdir -p "$PROJECT_ROOT/models/Qdrant/bm25"
    mkdir -p "$PROJECT_ROOT/data/qdrant"
    mkdir -p "$PROJECT_ROOT/data/redis"
    mkdir -p "$PROJECT_ROOT/data/minio"
    mkdir -p "$PROJECT_ROOT/data/prometheus"
    mkdir -p "$PROJECT_ROOT/data/grafana"

    print_status "Directories created successfully!"
}

# Create .env file from .env.example if not exists
setup_env_file() {
    print_status "Setting up environment file..."

    if [ ! -f "$PROJECT_ROOT/.env" ]; then
        if [ -f "$PROJECT_ROOT/.env.example" ]; then
            cp "$PROJECT_ROOT/.env.example" "$PROJECT_ROOT/.env"
            print_status ".env file created from .env.example"
            print_warning "Please update .env with your actual API keys!"
        else
            print_error ".env.example not found!"
            exit 1
        fi
    else
        print_status ".env file already exists"
    fi
}

# Download Vietnamese Embedding Model
download_vietnamese_embedding() {
    print_status "Checking Vietnamese Embedding model..."

    MODEL_DIR="$PROJECT_ROOT/models/Vietnamese_Embedding"

    if [ -d "$MODEL_DIR" ] && [ "$(ls -A $MODEL_DIR 2>/dev/null)" ]; then
        print_status "Vietnamese Embedding model already exists"
    else
        print_status "Vietnamese Embedding model will be downloaded on first use"
        print_warning "Model: bkai-foundation-models/vietnamese-bi-encoder"
        print_warning "The model will be cached by HuggingFace on first run"
    fi
}

# Download BM25 Sparse Model for FastEmbed
download_bm25_model() {
    print_status "Checking BM25 model for sparse vectors..."

    BM25_DIR="$PROJECT_ROOT/models/Qdrant/bm25"

    if [ -d "$BM25_DIR" ] && [ "$(ls -A $BM25_DIR 2>/dev/null)" ]; then
        print_status "BM25 model directory exists"
    else
        print_status "BM25 model will be downloaded by FastEmbed on first use"
        print_warning "Model: Qdrant/bm25"
    fi
}

# Verify Docker and Docker Compose
check_docker() {
    print_status "Checking Docker installation..."

    if ! command -v docker &> /dev/null; then
        print_error "Docker is not installed. Please install Docker first."
        exit 1
    fi

    if ! command -v docker-compose &> /dev/null && ! docker compose version &> /dev/null; then
        print_error "Docker Compose is not installed. Please install Docker Compose."
        exit 1
    fi

    print_status "Docker is installed and running"
}

# Pull required Docker images
pull_docker_images() {
    print_status "Pulling required Docker images..."

    docker pull mongo:7
    docker pull redis:7-alpine
    docker pull apache/kafka:3.7.0
    docker pull qdrant/qdrant:latest
    docker pull minio/minio:latest
    docker pull minio/mc:latest
    docker pull prom/prometheus:latest
    docker pull grafana/grafana:latest
    docker pull oliver006/redis_exporter:latest

    print_status "Docker images pulled successfully!"
}

# Main execution
main() {
    print_status "Starting infrastructure setup..."

    check_docker
    create_directories
    setup_env_file
    download_vietnamese_embedding
    download_bm25_model

    echo ""
    print_status "=========================================="
    print_status "Infrastructure setup complete!"
    print_status "=========================================="
    echo ""
    print_status "Next steps:"
    echo "  1. Update .env file with your API keys"
    echo "  2. Run: docker-compose up -d"
    echo "  3. Wait for all services to be healthy"
    echo "  4. Access services:"
    echo "     - Qdrant: http://localhost:6333"
    echo "     - MinIO Console: http://localhost:9001"
    echo "     - Prometheus: http://localhost:9090"
    echo "     - Grafana: http://localhost:3001"
    echo "     - Frontend: http://localhost:3000"
    echo ""
}

# Run main function
main "$@"
