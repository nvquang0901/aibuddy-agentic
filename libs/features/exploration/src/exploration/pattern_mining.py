"""
Pattern Mining Module

Frequent pattern mining, anomaly detection, and trend discovery.
"""

from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Iterator
from uuid import uuid4

import numpy as np
import structlog

from .models import (
    Anomaly,
    AnomalyType,
    AssociationRule,
    Pattern,
    PatternType,
    Trend,
    TrendDirection,
)

logger = structlog.get_logger()


# ============================================================
# Frequent Pattern Mining
# ============================================================


class FrequentPatternMiner:
    """Mines frequent patterns using Apriori-like algorithm."""

    def __init__(
        self,
        min_support: float = 0.1,
        min_confidence: float = 0.5,
        max_pattern_length: int = 5,
    ):
        self.min_support = min_support
        self.min_confidence = min_confidence
        self.max_pattern_length = max_pattern_length

    def mine(
        self,
        transactions: list[list[Any]],
    ) -> list[Pattern]:
        """Mine frequent patterns from transactions."""
        num_transactions = len(transactions)
        if num_transactions == 0:
            return []

        min_count = int(self.min_support * num_transactions)

        # Find frequent 1-itemsets
        item_counts = Counter()
        for transaction in transactions:
            for item in set(transaction):
                item_counts[item] += 1

        frequent_1 = {
            frozenset([item]): count
            for item, count in item_counts.items()
            if count >= min_count
        }

        # Iteratively find larger itemsets
        all_frequent: dict[frozenset, int] = dict(frequent_1)
        current_frequent = frequent_1

        for k in range(2, self.max_pattern_length + 1):
            candidates = self._generate_candidates(current_frequent.keys(), k)
            if not candidates:
                break

            # Count candidate support
            candidate_counts: dict[frozenset, int] = defaultdict(int)
            for transaction in transactions:
                transaction_set = frozenset(transaction)
                for candidate in candidates:
                    if candidate.issubset(transaction_set):
                        candidate_counts[candidate] += 1

            # Filter by support
            current_frequent = {
                itemset: count
                for itemset, count in candidate_counts.items()
                if count >= min_count
            }

            all_frequent.update(current_frequent)

            if not current_frequent:
                break

        # Convert to Pattern objects
        patterns = []
        for itemset, count in all_frequent.items():
            support = count / num_transactions
            pattern = Pattern(
                pattern_id=str(uuid4()),
                pattern_type=PatternType.FREQUENT,
                items=list(itemset),
                support=support,
                occurrences=count,
            )
            patterns.append(pattern)

        # Sort by support
        patterns.sort(key=lambda p: p.support, reverse=True)

        logger.info("frequent_patterns_mined", count=len(patterns))
        return patterns

    def _generate_candidates(
        self,
        frequent_itemsets: Iterator[frozenset],
        k: int,
    ) -> list[frozenset]:
        """Generate candidate itemsets of size k."""
        frequent_list = list(frequent_itemsets)
        candidates = []

        for i, itemset1 in enumerate(frequent_list):
            for itemset2 in frequent_list[i + 1:]:
                union = itemset1 | itemset2
                if len(union) == k:
                    candidates.append(union)

        return list(set(candidates))


class AssociationRuleMiner:
    """Mines association rules from frequent patterns."""

    def __init__(
        self,
        min_confidence: float = 0.5,
        min_lift: float = 1.0,
    ):
        self.min_confidence = min_confidence
        self.min_lift = min_lift

    def mine(
        self,
        patterns: list[Pattern],
        transactions: list[list[Any]],
    ) -> list[AssociationRule]:
        """Generate association rules from frequent patterns."""
        num_transactions = len(transactions)
        if num_transactions == 0:
            return []

        # Build support lookup
        support_lookup: dict[frozenset, float] = {}
        for pattern in patterns:
            key = frozenset(pattern.items)
            support_lookup[key] = pattern.support

        rules = []

        for pattern in patterns:
            if len(pattern.items) < 2:
                continue

            itemset = frozenset(pattern.items)

            # Generate all non-empty subsets as antecedents
            for antecedent in self._generate_subsets(itemset):
                if not antecedent or antecedent == itemset:
                    continue

                consequent = itemset - antecedent

                # Calculate confidence
                antecedent_support = support_lookup.get(antecedent, 0)
                if antecedent_support == 0:
                    continue

                confidence = pattern.support / antecedent_support

                if confidence < self.min_confidence:
                    continue

                # Calculate lift
                consequent_support = support_lookup.get(consequent, 0)
                if consequent_support == 0:
                    continue

                lift = confidence / consequent_support

                if lift < self.min_lift:
                    continue

                # Calculate conviction
                if confidence < 1:
                    conviction = (1 - consequent_support) / (1 - confidence)
                else:
                    conviction = float("inf")

                rule = AssociationRule(
                    rule_id=str(uuid4()),
                    antecedent=list(antecedent),
                    consequent=list(consequent),
                    support=pattern.support,
                    confidence=confidence,
                    lift=lift,
                    conviction=conviction,
                )
                rules.append(rule)

        # Sort by confidence
        rules.sort(key=lambda r: r.confidence, reverse=True)

        logger.info("association_rules_mined", count=len(rules))
        return rules

    def _generate_subsets(self, itemset: frozenset) -> Iterator[frozenset]:
        """Generate all non-empty proper subsets."""
        items = list(itemset)
        n = len(items)
        for i in range(1, 2 ** n - 1):
            subset = frozenset(items[j] for j in range(n) if i & (1 << j))
            yield subset


class SequentialPatternMiner:
    """Mines sequential patterns."""

    def __init__(
        self,
        min_support: float = 0.1,
        max_gap: int = 3,
        max_length: int = 5,
    ):
        self.min_support = min_support
        self.max_gap = max_gap
        self.max_length = max_length

    def mine(
        self,
        sequences: list[list[Any]],
    ) -> list[Pattern]:
        """Mine sequential patterns."""
        num_sequences = len(sequences)
        if num_sequences == 0:
            return []

        min_count = int(self.min_support * num_sequences)

        # Find frequent 1-sequences
        item_counts = Counter()
        for sequence in sequences:
            for item in set(sequence):
                item_counts[item] += 1

        frequent_1 = [
            ([item], count)
            for item, count in item_counts.items()
            if count >= min_count
        ]

        all_patterns = []

        # Convert to patterns
        for items, count in frequent_1:
            pattern = Pattern(
                pattern_id=str(uuid4()),
                pattern_type=PatternType.SEQUENTIAL,
                items=items,
                support=count / num_sequences,
                occurrences=count,
            )
            all_patterns.append(pattern)

        # Extend patterns
        current_patterns = frequent_1
        for length in range(2, self.max_length + 1):
            next_patterns = []

            for pattern, _ in current_patterns:
                for item, _ in frequent_1:
                    candidate = pattern + item
                    count = self._count_sequential_support(
                        candidate, sequences
                    )

                    if count >= min_count:
                        next_patterns.append((candidate, count))

                        p = Pattern(
                            pattern_id=str(uuid4()),
                            pattern_type=PatternType.SEQUENTIAL,
                            items=candidate,
                            support=count / num_sequences,
                            occurrences=count,
                        )
                        all_patterns.append(p)

            if not next_patterns:
                break

            current_patterns = next_patterns

        logger.info("sequential_patterns_mined", count=len(all_patterns))
        return all_patterns

    def _count_sequential_support(
        self,
        pattern: list[Any],
        sequences: list[list[Any]],
    ) -> int:
        """Count sequences containing the pattern with max gap constraint."""
        count = 0

        for sequence in sequences:
            if self._contains_pattern(sequence, pattern):
                count += 1

        return count

    def _contains_pattern(
        self,
        sequence: list[Any],
        pattern: list[Any],
    ) -> bool:
        """Check if sequence contains pattern with gap constraint."""
        if not pattern:
            return True

        pattern_idx = 0
        last_match = -1

        for i, item in enumerate(sequence):
            if item == pattern[pattern_idx]:
                if last_match >= 0 and i - last_match > self.max_gap:
                    # Gap too large, restart
                    pattern_idx = 0
                    last_match = -1
                    if item == pattern[0]:
                        pattern_idx = 1
                        last_match = i
                else:
                    pattern_idx += 1
                    last_match = i

                if pattern_idx == len(pattern):
                    return True

        return False


# ============================================================
# Anomaly Detection
# ============================================================


class AnomalyDetector(ABC):
    """Abstract base class for anomaly detectors."""

    @abstractmethod
    def fit(self, data: list[float]) -> None:
        """Fit the detector to normal data."""
        pass

    @abstractmethod
    def detect(self, value: float) -> Anomaly | None:
        """Detect if a value is anomalous."""
        pass


class ZScoreDetector(AnomalyDetector):
    """Detects anomalies using Z-score."""

    def __init__(self, threshold: float = 3.0):
        self.threshold = threshold
        self.mean: float = 0.0
        self.std: float = 1.0

    def fit(self, data: list[float]) -> None:
        """Calculate mean and standard deviation."""
        if not data:
            return

        self.mean = np.mean(data)
        self.std = np.std(data)
        if self.std == 0:
            self.std = 1.0

    def detect(self, value: float) -> Anomaly | None:
        """Detect anomaly using Z-score."""
        z_score = abs(value - self.mean) / self.std

        if z_score > self.threshold:
            severity = min(1.0, z_score / (self.threshold * 2))
            return Anomaly(
                anomaly_id=str(uuid4()),
                anomaly_type=AnomalyType.POINT,
                data_point=value,
                severity=severity,
                z_score=z_score,
                explanation=f"Z-score {z_score:.2f} exceeds threshold {self.threshold}",
            )

        return None


class IQRDetector(AnomalyDetector):
    """Detects anomalies using Interquartile Range."""

    def __init__(self, multiplier: float = 1.5):
        self.multiplier = multiplier
        self.q1: float = 0.0
        self.q3: float = 0.0
        self.iqr: float = 0.0
        self.lower_bound: float = 0.0
        self.upper_bound: float = 0.0

    def fit(self, data: list[float]) -> None:
        """Calculate IQR bounds."""
        if not data:
            return

        sorted_data = sorted(data)
        n = len(sorted_data)
        self.q1 = sorted_data[n // 4]
        self.q3 = sorted_data[3 * n // 4]
        self.iqr = self.q3 - self.q1

        self.lower_bound = self.q1 - self.multiplier * self.iqr
        self.upper_bound = self.q3 + self.multiplier * self.iqr

    def detect(self, value: float) -> Anomaly | None:
        """Detect anomaly using IQR."""
        if value < self.lower_bound or value > self.upper_bound:
            distance = max(
                abs(value - self.lower_bound) if value < self.lower_bound else 0,
                abs(value - self.upper_bound) if value > self.upper_bound else 0,
            )
            severity = min(1.0, distance / (self.iqr + 1e-10))

            return Anomaly(
                anomaly_id=str(uuid4()),
                anomaly_type=AnomalyType.POINT,
                data_point=value,
                severity=severity,
                context={"lower_bound": self.lower_bound, "upper_bound": self.upper_bound},
                explanation=f"Value {value:.2f} outside IQR bounds [{self.lower_bound:.2f}, {self.upper_bound:.2f}]",
            )

        return None


class MovingAverageDetector(AnomalyDetector):
    """Detects anomalies using moving average deviation."""

    def __init__(self, window_size: int = 10, threshold: float = 2.0):
        self.window_size = window_size
        self.threshold = threshold
        self.window: list[float] = []

    def fit(self, data: list[float]) -> None:
        """Initialize window with recent data."""
        self.window = list(data[-self.window_size:])

    def detect(self, value: float) -> Anomaly | None:
        """Detect anomaly using moving average."""
        if len(self.window) < 2:
            self.window.append(value)
            return None

        ma = np.mean(self.window)
        std = np.std(self.window)
        if std == 0:
            std = 1.0

        deviation = abs(value - ma) / std

        # Update window
        self.window.append(value)
        if len(self.window) > self.window_size:
            self.window.pop(0)

        if deviation > self.threshold:
            return Anomaly(
                anomaly_id=str(uuid4()),
                anomaly_type=AnomalyType.CONTEXTUAL,
                data_point=value,
                severity=min(1.0, deviation / (self.threshold * 2)),
                context={"moving_average": ma, "moving_std": std},
                explanation=f"Value deviates {deviation:.2f} std from moving average",
            )

        return None


class CollectiveAnomalyDetector:
    """Detects collective anomalies in sequences."""

    def __init__(
        self,
        window_size: int = 5,
        deviation_threshold: float = 2.0,
    ):
        self.window_size = window_size
        self.deviation_threshold = deviation_threshold
        self.baseline_mean: float = 0.0
        self.baseline_std: float = 1.0

    def fit(self, data: list[float]) -> None:
        """Fit baseline statistics."""
        if len(data) < self.window_size:
            return

        # Calculate window means
        window_means = []
        for i in range(len(data) - self.window_size + 1):
            window = data[i:i + self.window_size]
            window_means.append(np.mean(window))

        self.baseline_mean = np.mean(window_means)
        self.baseline_std = np.std(window_means)
        if self.baseline_std == 0:
            self.baseline_std = 1.0

    def detect(self, sequence: list[float]) -> Anomaly | None:
        """Detect collective anomaly in a sequence."""
        if len(sequence) < self.window_size:
            return None

        window_mean = np.mean(sequence[-self.window_size:])
        deviation = abs(window_mean - self.baseline_mean) / self.baseline_std

        if deviation > self.deviation_threshold:
            return Anomaly(
                anomaly_id=str(uuid4()),
                anomaly_type=AnomalyType.COLLECTIVE,
                data_point=sequence[-self.window_size:],
                severity=min(1.0, deviation / (self.deviation_threshold * 2)),
                context={
                    "window_mean": window_mean,
                    "baseline_mean": self.baseline_mean,
                },
                explanation=f"Collective deviation: window mean {window_mean:.2f} vs baseline {self.baseline_mean:.2f}",
            )

        return None


# ============================================================
# Trend Detection
# ============================================================


class TrendDetector:
    """Detects trends in time series data."""

    def __init__(
        self,
        min_trend_length: int = 5,
        significance_threshold: float = 0.7,
    ):
        self.min_trend_length = min_trend_length
        self.significance_threshold = significance_threshold

    def detect(
        self,
        timestamps: list[datetime],
        values: list[float],
    ) -> list[Trend]:
        """Detect trends in time series."""
        if len(timestamps) < self.min_trend_length:
            return []

        trends = []

        # Convert timestamps to numeric
        t0 = timestamps[0]
        x = np.array([(t - t0).total_seconds() for t in timestamps])
        y = np.array(values)

        # Detect overall trend
        overall_trend = self._fit_trend(x, y, timestamps[0], timestamps[-1])
        if overall_trend and abs(overall_trend.r_squared) >= self.significance_threshold:
            trends.append(overall_trend)

        # Detect sub-trends using sliding window
        window_size = max(self.min_trend_length, len(timestamps) // 5)

        for i in range(0, len(timestamps) - window_size + 1, window_size // 2):
            end_idx = min(i + window_size, len(timestamps))
            window_x = x[i:end_idx]
            window_y = y[i:end_idx]

            sub_trend = self._fit_trend(
                window_x - window_x[0],
                window_y,
                timestamps[i],
                timestamps[end_idx - 1],
            )

            if sub_trend and abs(sub_trend.r_squared) >= self.significance_threshold:
                # Check if significantly different from overall
                if overall_trend and abs(sub_trend.slope - overall_trend.slope) > 0.1:
                    trends.append(sub_trend)

        logger.info("trends_detected", count=len(trends))
        return trends

    def _fit_trend(
        self,
        x: np.ndarray,
        y: np.ndarray,
        start_time: datetime,
        end_time: datetime,
    ) -> Trend | None:
        """Fit a linear trend."""
        if len(x) < 2:
            return None

        # Linear regression
        n = len(x)
        sum_x = np.sum(x)
        sum_y = np.sum(y)
        sum_xy = np.sum(x * y)
        sum_x2 = np.sum(x ** 2)

        denom = n * sum_x2 - sum_x ** 2
        if denom == 0:
            return None

        slope = (n * sum_xy - sum_x * sum_y) / denom
        intercept = (sum_y - slope * sum_x) / n

        # Calculate R-squared
        y_pred = slope * x + intercept
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)

        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

        # Determine direction
        if abs(slope) < 0.001:
            direction = TrendDirection.STABLE
        elif slope > 0:
            direction = TrendDirection.INCREASING
        else:
            direction = TrendDirection.DECREASING

        # Check for cyclic pattern
        if self._detect_cyclic(y):
            direction = TrendDirection.CYCLIC

        # Check for volatility
        if self._detect_volatility(y):
            direction = TrendDirection.VOLATILE

        return Trend(
            trend_id=str(uuid4()),
            direction=direction,
            start_time=start_time,
            end_time=end_time,
            slope=float(slope),
            r_squared=float(r_squared),
            data_points=list(zip([start_time + timedelta(seconds=float(xi)) for xi in x], y.tolist())),
        )

    def _detect_cyclic(self, y: np.ndarray, threshold: float = 0.3) -> bool:
        """Detect cyclic patterns using autocorrelation."""
        if len(y) < 10:
            return False

        # Simple autocorrelation check
        y_centered = y - np.mean(y)
        autocorr = np.correlate(y_centered, y_centered, mode="full")
        autocorr = autocorr[len(autocorr) // 2:]
        autocorr = autocorr / autocorr[0]

        # Look for peaks in autocorrelation
        peaks = 0
        for i in range(1, len(autocorr) - 1):
            if autocorr[i] > autocorr[i - 1] and autocorr[i] > autocorr[i + 1]:
                if autocorr[i] > threshold:
                    peaks += 1

        return peaks >= 2

    def _detect_volatility(self, y: np.ndarray, threshold: float = 0.5) -> bool:
        """Detect high volatility."""
        if len(y) < 5:
            return False

        returns = np.diff(y) / (np.abs(y[:-1]) + 1e-10)
        volatility = np.std(returns)

        return volatility > threshold


# ============================================================
# Pattern Mining Engine
# ============================================================


class PatternMiningEngine:
    """Main engine for pattern mining."""

    def __init__(self):
        self.frequent_miner = FrequentPatternMiner()
        self.rule_miner = AssociationRuleMiner()
        self.sequential_miner = SequentialPatternMiner()
        self.anomaly_detectors: list[AnomalyDetector] = [
            ZScoreDetector(),
            IQRDetector(),
        ]
        self.trend_detector = TrendDetector()

    def mine_frequent_patterns(
        self,
        transactions: list[list[Any]],
        min_support: float = 0.1,
    ) -> list[Pattern]:
        """Mine frequent patterns."""
        self.frequent_miner.min_support = min_support
        return self.frequent_miner.mine(transactions)

    def mine_association_rules(
        self,
        transactions: list[list[Any]],
        min_support: float = 0.1,
        min_confidence: float = 0.5,
    ) -> list[AssociationRule]:
        """Mine association rules."""
        patterns = self.mine_frequent_patterns(transactions, min_support)
        self.rule_miner.min_confidence = min_confidence
        return self.rule_miner.mine(patterns, transactions)

    def mine_sequential_patterns(
        self,
        sequences: list[list[Any]],
        min_support: float = 0.1,
    ) -> list[Pattern]:
        """Mine sequential patterns."""
        self.sequential_miner.min_support = min_support
        return self.sequential_miner.mine(sequences)

    def detect_anomalies(
        self,
        data: list[float],
        training_data: list[float] | None = None,
    ) -> list[Anomaly]:
        """Detect anomalies in data."""
        training = training_data or data[:-1]

        # Fit detectors
        for detector in self.anomaly_detectors:
            detector.fit(training)

        # Detect anomalies
        anomalies = []
        for value in data:
            for detector in self.anomaly_detectors:
                anomaly = detector.detect(value)
                if anomaly:
                    anomalies.append(anomaly)
                    break  # One anomaly per value

        logger.info("anomalies_detected", count=len(anomalies))
        return anomalies

    def detect_trends(
        self,
        timestamps: list[datetime],
        values: list[float],
    ) -> list[Trend]:
        """Detect trends in time series."""
        return self.trend_detector.detect(timestamps, values)

    def discover_all(
        self,
        transactions: list[list[Any]] | None = None,
        sequences: list[list[Any]] | None = None,
        time_series: tuple[list[datetime], list[float]] | None = None,
    ) -> dict[str, Any]:
        """Run all pattern mining operations."""
        results: dict[str, Any] = {}

        if transactions:
            results["frequent_patterns"] = self.mine_frequent_patterns(transactions)
            results["association_rules"] = self.mine_association_rules(transactions)

        if sequences:
            results["sequential_patterns"] = self.mine_sequential_patterns(sequences)

        if time_series:
            timestamps, values = time_series
            results["trends"] = self.detect_trends(timestamps, values)
            results["anomalies"] = self.detect_anomalies(values)

        return results


# ============================================================
# Global Instance & Convenience Functions
# ============================================================


_default_engine: PatternMiningEngine | None = None


def get_pattern_mining_engine() -> PatternMiningEngine:
    """Get the default pattern mining engine."""
    global _default_engine
    if _default_engine is None:
        _default_engine = PatternMiningEngine()
    return _default_engine


def mine_patterns(
    transactions: list[list[Any]],
    min_support: float = 0.1,
) -> list[Pattern]:
    """Mine frequent patterns."""
    return get_pattern_mining_engine().mine_frequent_patterns(transactions, min_support)


def detect_anomalies(
    data: list[float],
) -> list[Anomaly]:
    """Detect anomalies."""
    return get_pattern_mining_engine().detect_anomalies(data)


def detect_trends(
    timestamps: list[datetime],
    values: list[float],
) -> list[Trend]:
    """Detect trends."""
    return get_pattern_mining_engine().detect_trends(timestamps, values)
