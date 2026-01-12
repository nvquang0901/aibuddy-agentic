#!/bin/bash
# Health Check Script for AI Buddy Agentic
# Verifies all infrastructure services are healthy

set -e

echo "=========================================="
echo "AI Buddy Agentic - Health Check"
echo "=========================================="

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Counters
TOTAL=0
PASSED=0
FAILED=0

# Function to check service health
check_service() {
    local name=$1
    local url=$2
    local expected_code=${3:-200}

    TOTAL=$((TOTAL + 1))

    printf "Checking %-20s ... " "$name"

    if curl -s -o /dev/null -w "%{http_code}" "$url" | grep -q "$expected_code"; then
        echo -e "${GREEN}OK${NC}"
        PASSED=$((PASSED + 1))
    else
        echo -e "${RED}FAILED${NC}"
        FAILED=$((FAILED + 1))
    fi
}

# Function to check Redis
check_redis() {
    TOTAL=$((TOTAL + 1))
    printf "Checking %-20s ... " "Redis"

    if docker exec ai-buddy-redis redis-cli ping 2>/dev/null | grep -q "PONG"; then
        echo -e "${GREEN}OK${NC}"
        PASSED=$((PASSED + 1))
    else
        echo -e "${RED}FAILED${NC}"
        FAILED=$((FAILED + 1))
    fi
}

# Function to check MongoDB
check_mongodb() {
    TOTAL=$((TOTAL + 1))
    printf "Checking %-20s ... " "MongoDB"

    if docker exec ai-buddy-mongodb mongosh --eval "db.runCommand('ping').ok" --quiet 2>/dev/null | grep -q "1"; then
        echo -e "${GREEN}OK${NC}"
        PASSED=$((PASSED + 1))
    else
        echo -e "${RED}FAILED${NC}"
        FAILED=$((FAILED + 1))
    fi
}

# Function to check Kafka
check_kafka() {
    TOTAL=$((TOTAL + 1))
    printf "Checking %-20s ... " "Kafka"

    if docker exec ai-buddy-kafka /opt/kafka/bin/kafka-broker-api-versions.sh --bootstrap-server localhost:9092 2>/dev/null | grep -q "ApiVersion"; then
        echo -e "${GREEN}OK${NC}"
        PASSED=$((PASSED + 1))
    else
        echo -e "${RED}FAILED${NC}"
        FAILED=$((FAILED + 1))
    fi
}

echo ""
echo "Infrastructure Services:"
echo "------------------------"

# Check infrastructure services
check_service "Qdrant" "http://localhost:6333/health"
check_service "MinIO" "http://localhost:9000/minio/health/live"
check_service "MinIO Console" "http://localhost:9001" "200\|301\|302"
check_service "Prometheus" "http://localhost:9090/-/healthy"
check_service "Grafana" "http://localhost:3001/api/health"
check_redis
check_mongodb
check_kafka

echo ""
echo "Application Services:"
echo "---------------------"

# Check application services
check_service "Orchestrator" "http://localhost:8000/health"
check_service "Agent Tutor" "http://localhost:8010/health"
check_service "MCP Gateway" "http://localhost:8001/health"
check_service "MCP Internal" "http://localhost:8002/health"
check_service "MCP External" "http://localhost:8003/health"
check_service "MCP Learning" "http://localhost:8004/health"
check_service "Learning Service" "http://localhost:8020/health"
check_service "Goal Tracking" "http://localhost:8021/health"
check_service "Frontend" "http://localhost:3000" "200\|301\|302"

echo ""
echo "=========================================="
echo "Health Check Summary"
echo "=========================================="
echo -e "Total:  $TOTAL"
echo -e "Passed: ${GREEN}$PASSED${NC}"
echo -e "Failed: ${RED}$FAILED${NC}"
echo ""

if [ $FAILED -eq 0 ]; then
    echo -e "${GREEN}All services are healthy!${NC}"
    exit 0
else
    echo -e "${RED}Some services are unhealthy. Please check the logs.${NC}"
    exit 1
fi
