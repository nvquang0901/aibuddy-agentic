#!/bin/bash
# ============================================
# Docker Build Script with BuildKit Optimization
# ============================================
# Usage: ./scripts/docker-build.sh [service|all]
# Examples:
#   ./scripts/docker-build.sh orchestrator
#   ./scripts/docker-build.sh agent-ttnt
#   ./scripts/docker-build.sh all
# ============================================

set -e

# Enable BuildKit
export DOCKER_BUILDKIT=1
export COMPOSE_DOCKER_CLI_BUILD=1

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_ROOT"

echo -e "${YELLOW}========================================${NC}"
echo -e "${YELLOW}AI Buddy Agentic - Docker Build${NC}"
echo -e "${YELLOW}========================================${NC}"
echo ""

# List of all services
ALL_SERVICES=(
    "orchestrator"
    "mcp-gateway"
    "mcp-tools-internal"
    "mcp-tools-external"
    "mcp-tools-learning"
    "agent-router"
    "agent-tutor"
    "agent-ttnt"
    "agent-vhnt"
    "agent-htlt"
    "agent-sd"
    "agent-block"
    "learning-adaptation"
    "goal-tracking"
    "api-streaming"
    "frontend"
)

# Function to build a single service
build_service() {
    local service=$1
    echo -e "${GREEN}Building ${service}...${NC}"

    # Use docker-compose build with BuildKit
    docker-compose build --progress=plain "$service"

    if [ $? -eq 0 ]; then
        echo -e "${GREEN}✓ ${service} built successfully${NC}"
    else
        echo -e "${RED}✗ ${service} build failed${NC}"
        return 1
    fi
}

# Function to build all services
build_all() {
    echo -e "${YELLOW}Building all services...${NC}"
    echo ""

    local failed=()

    for service in "${ALL_SERVICES[@]}"; do
        if ! build_service "$service"; then
            failed+=("$service")
        fi
        echo ""
    done

    echo ""
    echo -e "${YELLOW}========================================${NC}"
    echo -e "${YELLOW}Build Summary${NC}"
    echo -e "${YELLOW}========================================${NC}"

    if [ ${#failed[@]} -eq 0 ]; then
        echo -e "${GREEN}All services built successfully!${NC}"
    else
        echo -e "${RED}Failed services:${NC}"
        for service in "${failed[@]}"; do
            echo -e "${RED}  - ${service}${NC}"
        done
        exit 1
    fi
}

# Function to build base images
build_base_images() {
    echo -e "${YELLOW}Building base images...${NC}"

    echo -e "${GREEN}Building aibuddy-base...${NC}"
    docker build -f docker/base.Dockerfile -t aibuddy-base:latest .

    echo -e "${GREEN}Building aibuddy-base-ml...${NC}"
    docker build -f docker/base-ml.Dockerfile -t aibuddy-base-ml:latest .

    echo -e "${GREEN}✓ Base images built successfully${NC}"
}

# Main script logic
case "${1:-all}" in
    "all")
        build_all
        ;;
    "base")
        build_base_images
        ;;
    "help"|"-h"|"--help")
        echo "Usage: $0 [service|all|base|help]"
        echo ""
        echo "Commands:"
        echo "  all       Build all services (default)"
        echo "  base      Build base images only"
        echo "  help      Show this help message"
        echo ""
        echo "Available services:"
        for service in "${ALL_SERVICES[@]}"; do
            echo "  - $service"
        done
        ;;
    *)
        if [[ " ${ALL_SERVICES[*]} " =~ " ${1} " ]]; then
            build_service "$1"
        else
            echo -e "${RED}Unknown service: $1${NC}"
            echo "Run '$0 help' for available services"
            exit 1
        fi
        ;;
esac

echo ""
echo -e "${GREEN}Done!${NC}"
