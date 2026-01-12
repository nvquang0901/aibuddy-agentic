/**
 * HTTP Throughput Test
 * Task 4.1.2: Test sustained 50K requests/second.
 *
 * Usage:
 *   k6 run tests/load/http_throughput_test.js
 *
 * Environment variables:
 *   BASE_URL: API base URL (default: http://localhost:8000)
 */

import http from 'k6/http';
import { check, sleep } from 'k6';
import { Counter, Rate, Trend } from 'k6/metrics';

// Custom metrics
const requestLatency = new Trend('http_request_latency_ms');
const errorRate = new Rate('http_error_rate');
const requestsPerSecond = new Counter('http_requests_total');

// Configuration
const BASE_URL = __ENV.BASE_URL || 'http://localhost:8000';

export const options = {
    scenarios: {
        throughput_test: {
            executor: 'constant-arrival-rate',
            rate: 50000,           // 50K requests per second
            timeUnit: '1s',
            duration: '5m',
            preAllocatedVUs: 1000,
            maxVUs: 5000,
        },
    },
    thresholds: {
        'http_req_duration': ['p95<500', 'p99<1000'],  // p95 < 500ms, p99 < 1s
        'http_error_rate': ['rate<0.01'],              // Less than 1% errors
    },
};

const endpoints = [
    { path: '/health', weight: 0.4 },
    { path: '/ws/health', weight: 0.3 },
    { path: '/metrics', weight: 0.2 },
    { path: '/api/v1/status', weight: 0.1 },
];

function selectEndpoint() {
    const rand = Math.random();
    let cumulative = 0;
    for (const endpoint of endpoints) {
        cumulative += endpoint.weight;
        if (rand < cumulative) {
            return endpoint.path;
        }
    }
    return endpoints[0].path;
}

export default function () {
    const endpoint = selectEndpoint();
    const url = `${BASE_URL}${endpoint}`;

    const startTime = Date.now();
    const res = http.get(url, {
        timeout: '10s',
    });
    const latency = Date.now() - startTime;

    requestLatency.add(latency);
    requestsPerSecond.add(1);

    const success = check(res, {
        'status is 200': (r) => r.status === 200,
        'response time < 500ms': (r) => r.timings.duration < 500,
    });

    if (!success) {
        errorRate.add(1);
    } else {
        errorRate.add(0);
    }
}

export function handleSummary(data) {
    const metrics = data.metrics;
    let output = '\n=== HTTP Throughput Test Results ===\n\n';

    const duration = data.state?.testRunDurationMs / 1000 || 1;
    const totalRequests = metrics.http_requests_total?.values?.count || 0;
    const rps = totalRequests / duration;

    output += `Total Requests: ${totalRequests}\n`;
    output += `Requests/Second: ${rps.toFixed(2)}\n`;
    output += `Error Rate: ${((metrics.http_error_rate?.values?.rate || 0) * 100).toFixed(2)}%\n\n`;

    if (metrics.http_req_duration) {
        output += `Request Latency:\n`;
        output += `  - p50: ${metrics.http_req_duration.values.med.toFixed(2)}ms\n`;
        output += `  - p95: ${metrics.http_req_duration.values['p(95)'].toFixed(2)}ms\n`;
        output += `  - p99: ${metrics.http_req_duration.values['p(99)'].toFixed(2)}ms\n`;
        output += `  - max: ${metrics.http_req_duration.values.max.toFixed(2)}ms\n`;
    }

    return {
        'stdout': output,
        'http_throughput_results.json': JSON.stringify(data, null, 2),
    };
}
