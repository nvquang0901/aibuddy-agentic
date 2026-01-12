/**
 * Endurance Test (24-hour stability)
 * Task 4.1.3: Test long-running stability with mixed workload.
 *
 * Usage:
 *   k6 run tests/load/endurance_test.js
 *
 * Environment variables:
 *   BASE_URL: API base URL (default: http://localhost:8000)
 *   WS_URL: WebSocket URL (default: ws://localhost:8000/ws/chat)
 *   DURATION: Test duration (default: 24h)
 */

import http from 'k6/http';
import ws from 'k6/ws';
import { check, sleep } from 'k6';
import { Counter, Gauge, Rate, Trend } from 'k6/metrics';

// Custom metrics
const memoryUsage = new Gauge('memory_usage_mb');
const activeWsConnections = new Gauge('active_ws_connections');
const httpLatency = new Trend('endurance_http_latency_ms');
const wsLatency = new Trend('endurance_ws_latency_ms');
const errorRate = new Rate('endurance_error_rate');
const totalOperations = new Counter('endurance_operations_total');

// Configuration
const BASE_URL = __ENV.BASE_URL || 'http://localhost:8000';
const WS_URL = __ENV.WS_URL || 'ws://localhost:8000/ws/chat';
const DURATION = __ENV.DURATION || '24h';

export const options = {
    scenarios: {
        // HTTP traffic (sustained load)
        http_load: {
            executor: 'constant-vus',
            vus: 100,
            duration: DURATION,
            exec: 'httpScenario',
        },
        // WebSocket connections (rotating pool)
        ws_load: {
            executor: 'constant-vus',
            vus: 50,
            duration: DURATION,
            exec: 'wsScenario',
        },
        // Memory monitoring
        monitor: {
            executor: 'constant-vus',
            vus: 1,
            duration: DURATION,
            exec: 'monitorScenario',
        },
    },
    thresholds: {
        'endurance_http_latency_ms': ['p95<1000'],
        'endurance_ws_latency_ms': ['p95<500'],
        'endurance_error_rate': ['rate<0.01'],
    },
};

let wsConnectionCount = 0;

export function httpScenario() {
    const endpoints = ['/health', '/ws/health', '/metrics'];
    const endpoint = endpoints[Math.floor(Math.random() * endpoints.length)];
    const url = `${BASE_URL}${endpoint}`;

    const startTime = Date.now();
    const res = http.get(url, { timeout: '10s' });
    const latency = Date.now() - startTime;

    httpLatency.add(latency);
    totalOperations.add(1);

    const success = check(res, {
        'HTTP status 200': (r) => r.status === 200,
    });

    errorRate.add(success ? 0 : 1);

    sleep(Math.random() * 2 + 1); // 1-3 seconds between requests
}

export function wsScenario() {
    const sessionId = `endurance-${__VU}-${Date.now()}`;
    const url = `${WS_URL}?session_id=${sessionId}&user_id=endurance`;

    const res = ws.connect(url, { timeout: '30s' }, function (socket) {
        wsConnectionCount++;
        activeWsConnections.add(wsConnectionCount);

        const connectTime = Date.now();

        socket.on('open', function () {
            socket.send(JSON.stringify({ type: 'ping' }));
        });

        socket.on('message', function (msg) {
            const latency = Date.now() - connectTime;
            wsLatency.add(latency);
            totalOperations.add(1);

            // Send periodic pings
            if (Math.random() < 0.1) {
                socket.send(JSON.stringify({ type: 'ping' }));
            }
        });

        socket.on('close', function () {
            wsConnectionCount--;
            activeWsConnections.add(wsConnectionCount);
        });

        socket.on('error', function () {
            errorRate.add(1);
        });

        // Hold connection for 5-15 minutes
        const holdTime = (Math.random() * 10 + 5) * 60 * 1000;
        socket.setTimeout(function () {
            socket.close();
        }, holdTime);
    });

    if (!res || res.status !== 101) {
        errorRate.add(1);
    } else {
        errorRate.add(0);
    }

    sleep(10); // Wait before creating new connection
}

export function monitorScenario() {
    // Poll metrics endpoint to track memory
    const res = http.get(`${BASE_URL}/metrics`, { timeout: '5s' });

    if (res.status === 200) {
        // Parse Prometheus metrics for memory info
        const body = res.body;
        const memMatch = body.match(/process_resident_memory_bytes\s+(\d+)/);
        if (memMatch) {
            const memoryMb = parseInt(memMatch[1]) / (1024 * 1024);
            memoryUsage.add(memoryMb);
        }
    }

    sleep(60); // Check every minute
}

export function handleSummary(data) {
    const metrics = data.metrics;
    const duration = data.state?.testRunDurationMs / 1000 / 3600 || 1; // hours

    let output = '\n=== Endurance Test Results ===\n\n';

    output += `Test Duration: ${duration.toFixed(2)} hours\n`;
    output += `Total Operations: ${metrics.endurance_operations_total?.values?.count || 0}\n`;
    output += `Error Rate: ${((metrics.endurance_error_rate?.values?.rate || 0) * 100).toFixed(4)}%\n\n`;

    if (metrics.memory_usage_mb) {
        output += `Memory Usage:\n`;
        output += `  - Initial: ${metrics.memory_usage_mb.values.min?.toFixed(2) || 'N/A'}MB\n`;
        output += `  - Final: ${metrics.memory_usage_mb.values.max?.toFixed(2) || 'N/A'}MB\n`;
        const growth = ((metrics.memory_usage_mb.values.max - metrics.memory_usage_mb.values.min) /
                       metrics.memory_usage_mb.values.min * 100) || 0;
        output += `  - Growth: ${growth.toFixed(2)}%\n\n`;
    }

    if (metrics.endurance_http_latency_ms) {
        output += `HTTP Latency:\n`;
        output += `  - p50: ${metrics.endurance_http_latency_ms.values.med?.toFixed(2)}ms\n`;
        output += `  - p95: ${metrics.endurance_http_latency_ms.values['p(95)']?.toFixed(2)}ms\n`;
        output += `  - p99: ${metrics.endurance_http_latency_ms.values['p(99)']?.toFixed(2)}ms\n\n`;
    }

    if (metrics.endurance_ws_latency_ms) {
        output += `WebSocket Latency:\n`;
        output += `  - p50: ${metrics.endurance_ws_latency_ms.values.med?.toFixed(2)}ms\n`;
        output += `  - p95: ${metrics.endurance_ws_latency_ms.values['p(95)']?.toFixed(2)}ms\n`;
        output += `  - p99: ${metrics.endurance_ws_latency_ms.values['p(99)']?.toFixed(2)}ms\n`;
    }

    output += '\n=== Stability Assessment ===\n';
    const memGrowth = metrics.memory_usage_mb ?
        ((metrics.memory_usage_mb.values.max - metrics.memory_usage_mb.values.min) /
         metrics.memory_usage_mb.values.min * 100) : 0;
    const errorPercent = (metrics.endurance_error_rate?.values?.rate || 0) * 100;

    if (memGrowth < 5 && errorPercent < 0.1) {
        output += 'PASSED: System is stable for production\n';
    } else if (memGrowth < 10 && errorPercent < 1) {
        output += 'WARNING: Minor stability concerns, investigate memory growth\n';
    } else {
        output += 'FAILED: System shows instability, do not deploy\n';
    }

    return {
        'stdout': output,
        'endurance_results.json': JSON.stringify(data, null, 2),
    };
}
