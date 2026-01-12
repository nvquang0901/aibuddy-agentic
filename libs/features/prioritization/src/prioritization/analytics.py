"""
Priority Analytics Module

SLA tracking, priority effectiveness metrics, and reporting.
"""

import json
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import structlog

from .models import (
    AnalyticsReport,
    PriorityEvent,
    PriorityLevel,
    PriorityMetrics,
    SLADefinition,
    SLAMetrics,
    SLAStatus,
)

logger = structlog.get_logger()


# ============================================================
# Data Collection
# ============================================================


@dataclass
class ItemRecord:
    """Record of a processed item."""

    item_id: str
    priority_level: PriorityLevel
    priority_score: float
    created_at: datetime
    scheduled_at: datetime | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    sla_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def wait_time(self) -> timedelta | None:
        """Time from creation to start."""
        if self.started_at:
            return self.started_at - self.created_at
        return None

    @property
    def processing_time(self) -> timedelta | None:
        """Time from start to completion."""
        if self.started_at and self.completed_at:
            return self.completed_at - self.started_at
        return None

    @property
    def total_time(self) -> timedelta | None:
        """Time from creation to completion."""
        if self.completed_at:
            return self.completed_at - self.created_at
        return None


class DataCollector:
    """Collects data for analytics."""

    def __init__(self, max_records: int = 100000):
        self.max_records = max_records
        self._records: dict[str, ItemRecord] = {}
        self._events: list[PriorityEvent] = []
        self._sla_definitions: dict[str, SLADefinition] = {}

    def register_sla(self, sla: SLADefinition) -> None:
        """Register an SLA definition."""
        self._sla_definitions[sla.sla_id] = sla

    def record_created(
        self,
        item_id: str,
        priority_level: PriorityLevel,
        priority_score: float,
        sla_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ItemRecord:
        """Record item creation."""
        record = ItemRecord(
            item_id=item_id,
            priority_level=priority_level,
            priority_score=priority_score,
            created_at=datetime.now(),
            sla_id=sla_id,
            metadata=metadata or {},
        )
        self._records[item_id] = record

        # Trim if needed
        if len(self._records) > self.max_records:
            self._trim_records()

        return record

    def record_scheduled(self, item_id: str) -> None:
        """Record item scheduling."""
        if item_id in self._records:
            self._records[item_id].scheduled_at = datetime.now()

    def record_started(self, item_id: str) -> None:
        """Record item processing start."""
        if item_id in self._records:
            self._records[item_id].started_at = datetime.now()

    def record_completed(self, item_id: str) -> None:
        """Record item completion."""
        if item_id in self._records:
            self._records[item_id].completed_at = datetime.now()

    def record_event(self, event: PriorityEvent) -> None:
        """Record a priority event."""
        self._events.append(event)

        # Trim if needed
        if len(self._events) > self.max_records:
            self._events = self._events[-self.max_records // 2:]

    def get_records(
        self,
        start: datetime | None = None,
        end: datetime | None = None,
        priority_level: PriorityLevel | None = None,
    ) -> list[ItemRecord]:
        """Get filtered records."""
        records = list(self._records.values())

        if start:
            records = [r for r in records if r.created_at >= start]
        if end:
            records = [r for r in records if r.created_at <= end]
        if priority_level:
            records = [r for r in records if r.priority_level == priority_level]

        return records

    def get_completed_records(
        self,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> list[ItemRecord]:
        """Get only completed records."""
        records = [r for r in self._records.values() if r.completed_at]

        if start:
            records = [r for r in records if r.completed_at >= start]
        if end:
            records = [r for r in records if r.completed_at <= end]

        return records

    def _trim_records(self) -> None:
        """Trim old records to stay within limit."""
        sorted_records = sorted(
            self._records.items(),
            key=lambda x: x[1].created_at,
        )
        # Keep newest half
        keep_count = self.max_records // 2
        self._records = dict(sorted_records[-keep_count:])


# ============================================================
# SLA Analytics
# ============================================================


class SLAAnalyzer:
    """Analyzes SLA compliance."""

    def __init__(self, collector: DataCollector):
        self.collector = collector

    def calculate_sla_metrics(
        self,
        sla: SLADefinition,
        start: datetime,
        end: datetime,
    ) -> SLAMetrics:
        """Calculate SLA metrics for a period."""
        records = [
            r for r in self.collector.get_completed_records(start, end)
            if r.priority_level == sla.priority_level or r.sla_id == sla.sla_id
        ]

        if not records:
            return SLAMetrics(
                sla_id=sla.sla_id,
                period_start=start,
                period_end=end,
            )

        compliant = 0
        violated = 0
        total_wait = timedelta()
        total_execution = timedelta()

        for record in records:
            wait = record.wait_time
            if wait:
                total_wait += wait
                if wait <= sla.max_wait_time:
                    compliant += 1
                else:
                    violated += 1

            execution = record.processing_time
            if execution:
                total_execution += execution

        total = compliant + violated
        compliance_rate = compliant / total if total > 0 else 1.0

        # Determine status
        if compliance_rate >= sla.target_completion_rate:
            status = SLAStatus.COMPLIANT
        elif compliance_rate >= sla.target_completion_rate * 0.9:
            status = SLAStatus.WARNING
        elif compliance_rate >= sla.target_completion_rate * 0.8:
            status = SLAStatus.AT_RISK
        else:
            status = SLAStatus.VIOLATED

        return SLAMetrics(
            sla_id=sla.sla_id,
            period_start=start,
            period_end=end,
            total_items=total,
            compliant_items=compliant,
            violated_items=violated,
            avg_wait_time=total_wait / total if total > 0 else timedelta(),
            avg_execution_time=total_execution / total if total > 0 else timedelta(),
            compliance_rate=compliance_rate,
            status=status,
        )

    def get_all_sla_metrics(
        self,
        start: datetime,
        end: datetime,
    ) -> list[SLAMetrics]:
        """Get metrics for all registered SLAs."""
        metrics = []
        for sla in self.collector._sla_definitions.values():
            metrics.append(self.calculate_sla_metrics(sla, start, end))
        return metrics

    def get_sla_trend(
        self,
        sla: SLADefinition,
        start: datetime,
        end: datetime,
        interval: timedelta = timedelta(hours=1),
    ) -> list[SLAMetrics]:
        """Get SLA metrics trend over time."""
        trend = []
        current = start

        while current < end:
            period_end = min(current + interval, end)
            metrics = self.calculate_sla_metrics(sla, current, period_end)
            trend.append(metrics)
            current = period_end

        return trend


# ============================================================
# Priority Analytics
# ============================================================


class PriorityAnalyzer:
    """Analyzes priority effectiveness."""

    def __init__(self, collector: DataCollector):
        self.collector = collector

    def calculate_priority_metrics(
        self,
        priority_level: PriorityLevel,
        start: datetime,
        end: datetime,
    ) -> PriorityMetrics:
        """Calculate metrics for a priority level."""
        records = self.collector.get_records(start, end, priority_level)
        completed = [r for r in records if r.completed_at]

        if not records:
            return PriorityMetrics(
                priority_level=priority_level,
                period_start=start,
                period_end=end,
            )

        # Calculate statistics
        scores = [r.priority_score for r in records]
        avg_score = sum(scores) / len(scores)

        wait_times = [r.wait_time.total_seconds() for r in completed if r.wait_time]
        avg_wait = sum(wait_times) / len(wait_times) if wait_times else 0

        processing_times = [r.processing_time.total_seconds() for r in completed if r.processing_time]
        avg_processing = sum(processing_times) / len(processing_times) if processing_times else 0

        # Calculate throughput
        period_hours = (end - start).total_seconds() / 3600
        throughput = len(completed) / period_hours if period_hours > 0 else 0

        # Count starvation (wait > 2x average for higher priorities)
        starvation = 0
        if wait_times:
            threshold = np.percentile(wait_times, 95) if len(wait_times) >= 20 else max(wait_times) * 1.5
            starvation = sum(1 for w in wait_times if w > threshold)

        return PriorityMetrics(
            priority_level=priority_level,
            period_start=start,
            period_end=end,
            total_items=len(records),
            completed_items=len(completed),
            avg_score=avg_score,
            avg_wait_time_seconds=avg_wait,
            avg_processing_time_seconds=avg_processing,
            throughput_per_hour=throughput,
            starvation_incidents=starvation,
        )

    def get_all_priority_metrics(
        self,
        start: datetime,
        end: datetime,
    ) -> list[PriorityMetrics]:
        """Get metrics for all priority levels."""
        metrics = []
        for level in PriorityLevel:
            metrics.append(self.calculate_priority_metrics(level, start, end))
        return metrics

    def calculate_score_distribution(
        self,
        start: datetime,
        end: datetime,
        bins: int = 10,
    ) -> dict[str, int]:
        """Calculate score distribution."""
        records = self.collector.get_records(start, end)
        scores = [r.priority_score for r in records]

        if not scores:
            return {}

        # Create bins
        bin_edges = np.linspace(0, 100, bins + 1)
        distribution = {}

        for i in range(bins):
            low, high = bin_edges[i], bin_edges[i + 1]
            count = sum(1 for s in scores if low <= s < high)
            distribution[f"{int(low)}-{int(high)}"] = count

        return distribution

    def calculate_wait_time_percentiles(
        self,
        start: datetime,
        end: datetime,
        percentiles: list[int] | None = None,
    ) -> dict[str, float]:
        """Calculate wait time percentiles."""
        percentiles = percentiles or [50, 90, 95, 99]
        completed = self.collector.get_completed_records(start, end)
        wait_times = [r.wait_time.total_seconds() for r in completed if r.wait_time]

        if not wait_times:
            return {f"p{p}": 0 for p in percentiles}

        result = {}
        for p in percentiles:
            result[f"p{p}"] = np.percentile(wait_times, p)

        return result


# ============================================================
# Report Generator
# ============================================================


class ReportGenerator:
    """Generates analytics reports."""

    def __init__(
        self,
        collector: DataCollector,
        sla_analyzer: SLAAnalyzer | None = None,
        priority_analyzer: PriorityAnalyzer | None = None,
    ):
        self.collector = collector
        self.sla_analyzer = sla_analyzer or SLAAnalyzer(collector)
        self.priority_analyzer = priority_analyzer or PriorityAnalyzer(collector)

    def generate_report(
        self,
        start: datetime,
        end: datetime,
        report_id: str | None = None,
    ) -> AnalyticsReport:
        """Generate comprehensive analytics report."""
        report_id = report_id or f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        # Gather metrics
        sla_metrics = self.sla_analyzer.get_all_sla_metrics(start, end)
        priority_metrics = self.priority_analyzer.get_all_priority_metrics(start, end)
        score_distribution = self.priority_analyzer.calculate_score_distribution(start, end)

        # Calculate totals
        completed = self.collector.get_completed_records(start, end)
        all_records = self.collector.get_records(start, end)

        # Conflict count from events
        events = [e for e in self.collector._events
                  if e.event_type == "conflict_detected" and start <= e.timestamp <= end]
        conflict_count = len(events)

        # Preemption count
        preemption_events = [e for e in self.collector._events
                            if e.event_type == "item_preempted" and start <= e.timestamp <= end]
        preemption_count = len(preemption_events)

        # Average priority score
        scores = [r.priority_score for r in all_records]
        avg_score = sum(scores) / len(scores) if scores else 0

        # Generate recommendations
        recommendations = self._generate_recommendations(
            sla_metrics, priority_metrics, score_distribution
        )

        return AnalyticsReport(
            report_id=report_id,
            period_start=start,
            period_end=end,
            sla_metrics=sla_metrics,
            priority_metrics=priority_metrics,
            total_processed=len(completed),
            total_conflicts=conflict_count,
            total_preemptions=preemption_count,
            avg_priority_score=avg_score,
            score_distribution=score_distribution,
            recommendations=recommendations,
        )

    def _generate_recommendations(
        self,
        sla_metrics: list[SLAMetrics],
        priority_metrics: list[PriorityMetrics],
        score_distribution: dict[str, int],
    ) -> list[str]:
        """Generate recommendations based on metrics."""
        recommendations = []

        # SLA-based recommendations
        for sla in sla_metrics:
            if sla.status == SLAStatus.VIOLATED:
                recommendations.append(
                    f"SLA '{sla.sla_id}' is violated with {sla.compliance_rate:.1%} compliance. "
                    f"Consider increasing capacity or adjusting SLA targets."
                )
            elif sla.status == SLAStatus.WARNING:
                recommendations.append(
                    f"SLA '{sla.sla_id}' is at warning level ({sla.compliance_rate:.1%}). "
                    f"Monitor closely and consider preventive measures."
                )

        # Priority-based recommendations
        for pm in priority_metrics:
            if pm.starvation_incidents > 0:
                recommendations.append(
                    f"Priority level '{pm.priority_level.value}' has {pm.starvation_incidents} "
                    f"starvation incidents. Consider adjusting queue weights or aging settings."
                )

        # Distribution-based recommendations
        total = sum(score_distribution.values())
        if total > 0:
            high_priority_ratio = sum(
                score_distribution.get(k, 0)
                for k in score_distribution
                if int(k.split("-")[0]) >= 70
            ) / total

            if high_priority_ratio > 0.3:
                recommendations.append(
                    f"High priority items ({high_priority_ratio:.1%}) are overrepresented. "
                    f"Consider reviewing priority scoring criteria to prevent priority inflation."
                )

        if not recommendations:
            recommendations.append("System is operating within normal parameters.")

        return recommendations

    def export_json(
        self,
        report: AnalyticsReport,
        path: str,
    ) -> None:
        """Export report to JSON file."""
        data = {
            "report_id": report.report_id,
            "period_start": report.period_start.isoformat(),
            "period_end": report.period_end.isoformat(),
            "generated_at": report.generated_at.isoformat(),
            "summary": {
                "total_processed": report.total_processed,
                "total_conflicts": report.total_conflicts,
                "total_preemptions": report.total_preemptions,
                "avg_priority_score": report.avg_priority_score,
            },
            "sla_metrics": [
                {
                    "sla_id": m.sla_id,
                    "total_items": m.total_items,
                    "compliant": m.compliant_items,
                    "violated": m.violated_items,
                    "compliance_rate": m.compliance_rate,
                    "status": m.status.value,
                    "avg_wait_seconds": m.avg_wait_time.total_seconds(),
                }
                for m in report.sla_metrics
            ],
            "priority_metrics": [
                {
                    "level": m.priority_level.value,
                    "total_items": m.total_items,
                    "completed": m.completed_items,
                    "avg_score": m.avg_score,
                    "avg_wait_seconds": m.avg_wait_time_seconds,
                    "throughput_per_hour": m.throughput_per_hour,
                    "starvation_incidents": m.starvation_incidents,
                }
                for m in report.priority_metrics
            ],
            "score_distribution": report.score_distribution,
            "recommendations": report.recommendations,
        }

        with open(path, "w") as f:
            json.dump(data, f, indent=2)

        logger.info("report_exported", path=path)


# ============================================================
# Real-time Dashboard
# ============================================================


class DashboardMetrics:
    """Real-time dashboard metrics."""

    def __init__(self, collector: DataCollector):
        self.collector = collector
        self._last_update = datetime.now()

    def get_current_metrics(self) -> dict[str, Any]:
        """Get current real-time metrics."""
        now = datetime.now()
        last_hour = now - timedelta(hours=1)
        last_day = now - timedelta(days=1)

        # Recent records
        hour_records = self.collector.get_records(last_hour, now)
        day_records = self.collector.get_records(last_day, now)
        hour_completed = self.collector.get_completed_records(last_hour, now)

        # Queue depth by priority
        pending = [r for r in self.collector._records.values() if not r.completed_at]
        queue_by_priority = defaultdict(int)
        for r in pending:
            queue_by_priority[r.priority_level.value] += 1

        # Throughput
        throughput_hour = len(hour_completed)
        throughput_day = len(self.collector.get_completed_records(last_day, now))

        # Average wait time (last hour)
        wait_times = [r.wait_time.total_seconds() for r in hour_completed if r.wait_time]
        avg_wait = sum(wait_times) / len(wait_times) if wait_times else 0

        # Priority score distribution (last hour)
        scores = [r.priority_score for r in hour_records]
        avg_score = sum(scores) / len(scores) if scores else 0

        return {
            "timestamp": now.isoformat(),
            "queue_depth": len(pending),
            "queue_by_priority": dict(queue_by_priority),
            "throughput_last_hour": throughput_hour,
            "throughput_last_day": throughput_day,
            "avg_wait_seconds_last_hour": avg_wait,
            "avg_priority_score_last_hour": avg_score,
            "total_in_period": len(hour_records),
        }

    def get_trend_data(
        self,
        hours: int = 24,
        interval_minutes: int = 60,
    ) -> list[dict[str, Any]]:
        """Get trend data for charting."""
        end = datetime.now()
        start = end - timedelta(hours=hours)
        interval = timedelta(minutes=interval_minutes)

        trend = []
        current = start

        while current < end:
            period_end = current + interval
            records = self.collector.get_completed_records(current, period_end)

            wait_times = [r.wait_time.total_seconds() for r in records if r.wait_time]

            trend.append({
                "timestamp": current.isoformat(),
                "throughput": len(records),
                "avg_wait": sum(wait_times) / len(wait_times) if wait_times else 0,
            })

            current = period_end

        return trend


# ============================================================
# Priority Effectiveness Score
# ============================================================


class EffectivenessCalculator:
    """Calculates overall priority system effectiveness."""

    def __init__(self, collector: DataCollector):
        self.collector = collector

    def calculate_effectiveness_score(
        self,
        start: datetime,
        end: datetime,
    ) -> dict[str, Any]:
        """Calculate overall effectiveness score (0-100)."""
        completed = self.collector.get_completed_records(start, end)

        if not completed:
            return {"score": 0, "components": {}, "grade": "N/A"}

        # Component scores
        components = {}

        # 1. Priority Ordering (higher priority should have lower wait time)
        priority_wait_correlation = self._calculate_priority_wait_correlation(completed)
        components["priority_ordering"] = max(0, min(100, 50 + priority_wait_correlation * 50))

        # 2. SLA Compliance (from registered SLAs)
        sla_compliance = self._calculate_sla_compliance(start, end)
        components["sla_compliance"] = sla_compliance * 100

        # 3. Throughput Efficiency
        throughput_score = self._calculate_throughput_score(completed, start, end)
        components["throughput"] = throughput_score

        # 4. Fairness (starvation prevention)
        fairness_score = self._calculate_fairness_score(completed)
        components["fairness"] = fairness_score

        # 5. Response Time
        response_score = self._calculate_response_score(completed)
        components["response_time"] = response_score

        # Weighted average
        weights = {
            "priority_ordering": 0.25,
            "sla_compliance": 0.25,
            "throughput": 0.20,
            "fairness": 0.15,
            "response_time": 0.15,
        }

        total_score = sum(
            components.get(k, 0) * w for k, w in weights.items()
        )

        # Grade
        if total_score >= 90:
            grade = "A"
        elif total_score >= 80:
            grade = "B"
        elif total_score >= 70:
            grade = "C"
        elif total_score >= 60:
            grade = "D"
        else:
            grade = "F"

        return {
            "score": round(total_score, 1),
            "components": {k: round(v, 1) for k, v in components.items()},
            "grade": grade,
        }

    def _calculate_priority_wait_correlation(
        self,
        completed: list[ItemRecord],
    ) -> float:
        """Calculate correlation between priority and wait time (negative is good)."""
        if len(completed) < 2:
            return 0

        priorities = [r.priority_score for r in completed]
        wait_times = [r.wait_time.total_seconds() if r.wait_time else 0 for r in completed]

        # Pearson correlation
        mean_p = sum(priorities) / len(priorities)
        mean_w = sum(wait_times) / len(wait_times)

        numerator = sum((p - mean_p) * (w - mean_w) for p, w in zip(priorities, wait_times))
        denom_p = sum((p - mean_p) ** 2 for p in priorities) ** 0.5
        denom_w = sum((w - mean_w) ** 2 for w in wait_times) ** 0.5

        if denom_p * denom_w == 0:
            return 0

        correlation = numerator / (denom_p * denom_w)
        # Negative correlation means higher priority = lower wait (good)
        return -correlation

    def _calculate_sla_compliance(
        self,
        start: datetime,
        end: datetime,
    ) -> float:
        """Calculate overall SLA compliance rate."""
        sla_analyzer = SLAAnalyzer(self.collector)
        metrics = sla_analyzer.get_all_sla_metrics(start, end)

        if not metrics:
            return 1.0

        total_items = sum(m.total_items for m in metrics)
        total_compliant = sum(m.compliant_items for m in metrics)

        return total_compliant / total_items if total_items > 0 else 1.0

    def _calculate_throughput_score(
        self,
        completed: list[ItemRecord],
        start: datetime,
        end: datetime,
    ) -> float:
        """Calculate throughput efficiency score."""
        period_hours = (end - start).total_seconds() / 3600
        if period_hours == 0:
            return 0

        throughput = len(completed) / period_hours

        # Score based on assumed baseline of 10/hour
        baseline = 10
        ratio = throughput / baseline
        return min(100, ratio * 50 + 50)

    def _calculate_fairness_score(
        self,
        completed: list[ItemRecord],
    ) -> float:
        """Calculate fairness score based on wait time variance."""
        if not completed:
            return 100

        wait_times = [r.wait_time.total_seconds() if r.wait_time else 0 for r in completed]

        if not wait_times:
            return 100

        mean = sum(wait_times) / len(wait_times)
        variance = sum((w - mean) ** 2 for w in wait_times) / len(wait_times)
        std_dev = variance ** 0.5

        # Lower coefficient of variation is better
        cv = std_dev / mean if mean > 0 else 0

        # Score: CV of 0 = 100, CV of 1 = 50, CV of 2 = 0
        return max(0, min(100, 100 - cv * 50))

    def _calculate_response_score(
        self,
        completed: list[ItemRecord],
    ) -> float:
        """Calculate response time score."""
        wait_times = [r.wait_time.total_seconds() if r.wait_time else 0 for r in completed]

        if not wait_times:
            return 100

        # 95th percentile wait time
        p95 = np.percentile(wait_times, 95)

        # Score based on target of 60 seconds
        target = 60
        if p95 <= target:
            return 100
        elif p95 <= target * 5:
            return 100 - ((p95 - target) / (target * 4)) * 50
        else:
            return max(0, 50 - ((p95 - target * 5) / (target * 5)) * 50)


# ============================================================
# Global Instance & Convenience Functions
# ============================================================


_default_collector: DataCollector | None = None
_default_report_generator: ReportGenerator | None = None


def get_data_collector() -> DataCollector:
    """Get the default data collector."""
    global _default_collector
    if _default_collector is None:
        _default_collector = DataCollector()
    return _default_collector


def get_report_generator() -> ReportGenerator:
    """Get the default report generator."""
    global _default_report_generator
    if _default_report_generator is None:
        _default_report_generator = ReportGenerator(get_data_collector())
    return _default_report_generator


def record_item_created(
    item_id: str,
    priority_level: PriorityLevel,
    priority_score: float,
) -> ItemRecord:
    """Record item creation."""
    return get_data_collector().record_created(item_id, priority_level, priority_score)


def record_item_completed(item_id: str) -> None:
    """Record item completion."""
    get_data_collector().record_completed(item_id)


def generate_analytics_report(
    start: datetime | None = None,
    end: datetime | None = None,
) -> AnalyticsReport:
    """Generate an analytics report."""
    end = end or datetime.now()
    start = start or (end - timedelta(days=1))
    return get_report_generator().generate_report(start, end)
