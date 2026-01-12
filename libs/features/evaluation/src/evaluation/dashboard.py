"""
Dashboard & Reporting Module

Provides visualization, reporting, and export capabilities for evaluation results.
Features:
- Interactive dashboards
- Report generation (HTML, PDF, JSON)
- Metric visualization
- Trend analysis
- Export functionality
"""

import json
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

import structlog

from .models import (
    BenchmarkRun,
    ComparisonResult,
    ExperimentResult,
    QualityResult,
    Report,
    ReportFormat,
    TestSuite,
)

logger = structlog.get_logger()


class ChartType(str, Enum):
    """Types of charts available."""

    LINE = "line"
    BAR = "bar"
    SCATTER = "scatter"
    HEATMAP = "heatmap"
    RADAR = "radar"
    PIE = "pie"
    BOX = "box"
    HISTOGRAM = "histogram"


class MetricType(str, Enum):
    """Types of metrics for visualization."""

    QUALITY = "quality"
    LATENCY = "latency"
    COST = "cost"
    ACCURACY = "accuracy"
    HALLUCINATION = "hallucination"
    CUSTOM = "custom"


@dataclass
class ChartConfig:
    """Configuration for a chart."""

    chart_type: ChartType
    title: str
    x_label: str = ""
    y_label: str = ""
    legend: bool = True
    width: int = 800
    height: int = 600
    colors: list[str] | None = None


@dataclass
class ChartData:
    """Data for rendering a chart."""

    labels: list[str]
    datasets: list[dict[str, Any]]
    config: ChartConfig


@dataclass
class DashboardWidget:
    """A widget in the dashboard."""

    widget_id: str
    title: str
    widget_type: str
    data: dict[str, Any]
    position: tuple[int, int] = (0, 0)
    size: tuple[int, int] = (1, 1)


@dataclass
class DashboardConfig:
    """Configuration for a dashboard."""

    title: str
    description: str = ""
    refresh_interval: int = 60  # seconds
    layout: str = "grid"  # grid, flow
    columns: int = 3
    theme: str = "light"


@dataclass
class DashboardState:
    """State of a dashboard."""

    config: DashboardConfig
    widgets: list[DashboardWidget] = field(default_factory=list)
    filters: dict[str, Any] = field(default_factory=dict)
    last_updated: datetime | None = None


# ============================================================
# Chart Generators
# ============================================================


class ChartGenerator(ABC):
    """Abstract base class for chart generators."""

    @abstractmethod
    def generate(self, data: ChartData) -> str:
        """Generate chart HTML/SVG."""
        pass


class PlotlyChartGenerator(ChartGenerator):
    """Generate charts using Plotly."""

    def generate(self, data: ChartData) -> str:
        """Generate Plotly chart HTML."""
        try:
            import plotly.graph_objects as go
            from plotly.io import to_html
        except ImportError:
            return self._generate_fallback(data)

        fig = go.Figure()

        for dataset in data.datasets:
            if data.config.chart_type == ChartType.LINE:
                fig.add_trace(go.Scatter(
                    x=data.labels,
                    y=dataset.get("values", []),
                    name=dataset.get("label", ""),
                    mode="lines+markers",
                ))
            elif data.config.chart_type == ChartType.BAR:
                fig.add_trace(go.Bar(
                    x=data.labels,
                    y=dataset.get("values", []),
                    name=dataset.get("label", ""),
                ))
            elif data.config.chart_type == ChartType.SCATTER:
                fig.add_trace(go.Scatter(
                    x=dataset.get("x", []),
                    y=dataset.get("y", []),
                    name=dataset.get("label", ""),
                    mode="markers",
                ))
            elif data.config.chart_type == ChartType.PIE:
                fig.add_trace(go.Pie(
                    labels=data.labels,
                    values=dataset.get("values", []),
                ))
            elif data.config.chart_type == ChartType.BOX:
                fig.add_trace(go.Box(
                    y=dataset.get("values", []),
                    name=dataset.get("label", ""),
                ))
            elif data.config.chart_type == ChartType.HEATMAP:
                fig.add_trace(go.Heatmap(
                    x=data.labels,
                    y=dataset.get("y_labels", []),
                    z=dataset.get("values", []),
                ))

        fig.update_layout(
            title=data.config.title,
            xaxis_title=data.config.x_label,
            yaxis_title=data.config.y_label,
            showlegend=data.config.legend,
            width=data.config.width,
            height=data.config.height,
        )

        return to_html(fig, full_html=False, include_plotlyjs="cdn")

    def _generate_fallback(self, data: ChartData) -> str:
        """Generate fallback HTML table when Plotly is not available."""
        html = f"<h3>{data.config.title}</h3>"
        html += "<table border='1' style='border-collapse: collapse;'>"
        html += "<tr><th>Label</th>"

        for dataset in data.datasets:
            html += f"<th>{dataset.get('label', 'Value')}</th>"
        html += "</tr>"

        for i, label in enumerate(data.labels):
            html += f"<tr><td>{label}</td>"
            for dataset in data.datasets:
                values = dataset.get("values", [])
                value = values[i] if i < len(values) else ""
                html += f"<td>{value}</td>"
            html += "</tr>"

        html += "</table>"
        return html


class MatplotlibChartGenerator(ChartGenerator):
    """Generate charts using Matplotlib."""

    def generate(self, data: ChartData) -> str:
        """Generate Matplotlib chart as base64 image."""
        try:
            import base64
            import io
            import matplotlib.pyplot as plt
        except ImportError:
            return f"<p>Matplotlib not available. Chart: {data.config.title}</p>"

        fig, ax = plt.subplots(figsize=(
            data.config.width / 100,
            data.config.height / 100
        ))

        for dataset in data.datasets:
            values = dataset.get("values", [])
            label = dataset.get("label", "")

            if data.config.chart_type == ChartType.LINE:
                ax.plot(data.labels, values, label=label, marker="o")
            elif data.config.chart_type == ChartType.BAR:
                ax.bar(data.labels, values, label=label)
            elif data.config.chart_type == ChartType.SCATTER:
                ax.scatter(dataset.get("x", []), dataset.get("y", []), label=label)

        ax.set_title(data.config.title)
        ax.set_xlabel(data.config.x_label)
        ax.set_ylabel(data.config.y_label)

        if data.config.legend and len(data.datasets) > 1:
            ax.legend()

        # Convert to base64
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", bbox_inches="tight")
        buffer.seek(0)
        img_data = base64.b64encode(buffer.read()).decode()
        plt.close(fig)

        return f'<img src="data:image/png;base64,{img_data}" alt="{data.config.title}">'


# ============================================================
# Report Generators
# ============================================================


class ReportGenerator(ABC):
    """Abstract base class for report generators."""

    @abstractmethod
    def generate(self, report: Report) -> str:
        """Generate report in specific format."""
        pass

    @abstractmethod
    def save(self, report: Report, path: Path) -> None:
        """Save report to file."""
        pass


class HTMLReportGenerator(ReportGenerator):
    """Generate HTML reports."""

    def __init__(self, chart_generator: ChartGenerator | None = None):
        self.chart_generator = chart_generator or PlotlyChartGenerator()

    def generate(self, report: Report) -> str:
        """Generate HTML report."""
        html = self._get_html_template()

        # Replace placeholders
        html = html.replace("{{title}}", report.title)
        html = html.replace("{{description}}", report.description or "")
        html = html.replace("{{generated_at}}", report.generated_at.isoformat())

        # Build summary section
        summary_html = self._build_summary(report.summary)
        html = html.replace("{{summary}}", summary_html)

        # Build charts section
        charts_html = self._build_charts(report.charts)
        html = html.replace("{{charts}}", charts_html)

        # Build metrics section
        metrics_html = self._build_metrics(report.metrics)
        html = html.replace("{{metrics}}", metrics_html)

        # Build recommendations section
        recs_html = self._build_recommendations(report.recommendations)
        html = html.replace("{{recommendations}}", recs_html)

        return html

    def save(self, report: Report, path: Path) -> None:
        """Save HTML report to file."""
        content = self.generate(report)
        path.write_text(content, encoding="utf-8")
        logger.info("report_saved", path=str(path), format="html")

    def _get_html_template(self) -> str:
        """Get HTML report template."""
        return """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{{title}}</title>
    <style>
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            line-height: 1.6;
            color: #333;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background: #f5f5f5;
        }
        .report-header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
            border-radius: 10px;
            margin-bottom: 30px;
        }
        .report-header h1 {
            margin: 0 0 10px 0;
        }
        .section {
            background: white;
            padding: 20px;
            border-radius: 10px;
            margin-bottom: 20px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        .section h2 {
            color: #667eea;
            border-bottom: 2px solid #667eea;
            padding-bottom: 10px;
        }
        .metric-card {
            display: inline-block;
            background: #f8f9fa;
            padding: 15px 25px;
            border-radius: 8px;
            margin: 5px;
            text-align: center;
        }
        .metric-value {
            font-size: 2em;
            font-weight: bold;
            color: #667eea;
        }
        .metric-label {
            color: #666;
            font-size: 0.9em;
        }
        .recommendation {
            background: #e8f4fd;
            border-left: 4px solid #667eea;
            padding: 15px;
            margin: 10px 0;
        }
        .chart-container {
            margin: 20px 0;
        }
        table {
            width: 100%;
            border-collapse: collapse;
            margin: 10px 0;
        }
        th, td {
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }
        th {
            background: #667eea;
            color: white;
        }
        tr:hover {
            background: #f5f5f5;
        }
        .timestamp {
            color: #999;
            font-size: 0.9em;
        }
    </style>
</head>
<body>
    <div class="report-header">
        <h1>{{title}}</h1>
        <p>{{description}}</p>
        <p class="timestamp">Generated: {{generated_at}}</p>
    </div>

    <div class="section">
        <h2>Summary</h2>
        {{summary}}
    </div>

    <div class="section">
        <h2>Key Metrics</h2>
        {{metrics}}
    </div>

    <div class="section">
        <h2>Charts</h2>
        {{charts}}
    </div>

    <div class="section">
        <h2>Recommendations</h2>
        {{recommendations}}
    </div>
</body>
</html>"""

    def _build_summary(self, summary: dict[str, Any]) -> str:
        """Build summary HTML."""
        if not summary:
            return "<p>No summary available.</p>"

        html = "<div class='summary-grid'>"
        for key, value in summary.items():
            html += f"""
            <div class='metric-card'>
                <div class='metric-value'>{self._format_value(value)}</div>
                <div class='metric-label'>{key.replace('_', ' ').title()}</div>
            </div>
            """
        html += "</div>"
        return html

    def _build_charts(self, charts: list[dict[str, Any]]) -> str:
        """Build charts HTML."""
        if not charts:
            return "<p>No charts available.</p>"

        html = ""
        for chart_data in charts:
            chart_config = ChartConfig(
                chart_type=ChartType(chart_data.get("type", "bar")),
                title=chart_data.get("title", "Chart"),
                x_label=chart_data.get("x_label", ""),
                y_label=chart_data.get("y_label", ""),
            )
            data = ChartData(
                labels=chart_data.get("labels", []),
                datasets=chart_data.get("datasets", []),
                config=chart_config,
            )
            html += f"<div class='chart-container'>{self.chart_generator.generate(data)}</div>"

        return html

    def _build_metrics(self, metrics: dict[str, Any]) -> str:
        """Build metrics HTML."""
        if not metrics:
            return "<p>No metrics available.</p>"

        html = "<div class='metrics-grid'>"
        for key, value in metrics.items():
            html += f"""
            <div class='metric-card'>
                <div class='metric-value'>{self._format_value(value)}</div>
                <div class='metric-label'>{key.replace('_', ' ').title()}</div>
            </div>
            """
        html += "</div>"
        return html

    def _build_recommendations(self, recommendations: list[str]) -> str:
        """Build recommendations HTML."""
        if not recommendations:
            return "<p>No recommendations available.</p>"

        html = ""
        for rec in recommendations:
            html += f"<div class='recommendation'>{rec}</div>"
        return html

    def _format_value(self, value: Any) -> str:
        """Format a value for display."""
        if isinstance(value, float):
            if value < 1:
                return f"{value:.2%}"
            return f"{value:.2f}"
        return str(value)


class JSONReportGenerator(ReportGenerator):
    """Generate JSON reports."""

    def generate(self, report: Report) -> str:
        """Generate JSON report."""
        data = {
            "title": report.title,
            "description": report.description,
            "generated_at": report.generated_at.isoformat(),
            "summary": report.summary,
            "metrics": report.metrics,
            "charts": report.charts,
            "recommendations": report.recommendations,
            "metadata": report.metadata,
        }
        return json.dumps(data, indent=2, default=str)

    def save(self, report: Report, path: Path) -> None:
        """Save JSON report to file."""
        content = self.generate(report)
        path.write_text(content, encoding="utf-8")
        logger.info("report_saved", path=str(path), format="json")


class MarkdownReportGenerator(ReportGenerator):
    """Generate Markdown reports."""

    def generate(self, report: Report) -> str:
        """Generate Markdown report."""
        lines = [
            f"# {report.title}",
            "",
            f"*Generated: {report.generated_at.isoformat()}*",
            "",
        ]

        if report.description:
            lines.extend([report.description, ""])

        # Summary
        lines.extend(["## Summary", ""])
        for key, value in report.summary.items():
            lines.append(f"- **{key.replace('_', ' ').title()}**: {value}")
        lines.append("")

        # Metrics
        lines.extend(["## Metrics", ""])
        lines.append("| Metric | Value |")
        lines.append("|--------|-------|")
        for key, value in report.metrics.items():
            formatted = f"{value:.2%}" if isinstance(value, float) and value < 1 else value
            lines.append(f"| {key.replace('_', ' ').title()} | {formatted} |")
        lines.append("")

        # Recommendations
        if report.recommendations:
            lines.extend(["## Recommendations", ""])
            for i, rec in enumerate(report.recommendations, 1):
                lines.append(f"{i}. {rec}")
            lines.append("")

        return "\n".join(lines)

    def save(self, report: Report, path: Path) -> None:
        """Save Markdown report to file."""
        content = self.generate(report)
        path.write_text(content, encoding="utf-8")
        logger.info("report_saved", path=str(path), format="markdown")


# ============================================================
# Dashboard Builder
# ============================================================


class DashboardBuilder:
    """Builder for creating dashboards."""

    def __init__(self, title: str):
        self.config = DashboardConfig(title=title)
        self.widgets: list[DashboardWidget] = []
        self._widget_counter = 0

    def description(self, desc: str) -> "DashboardBuilder":
        """Set dashboard description."""
        self.config.description = desc
        return self

    def theme(self, theme: str) -> "DashboardBuilder":
        """Set dashboard theme."""
        self.config.theme = theme
        return self

    def columns(self, cols: int) -> "DashboardBuilder":
        """Set number of columns."""
        self.config.columns = cols
        return self

    def refresh_interval(self, seconds: int) -> "DashboardBuilder":
        """Set refresh interval."""
        self.config.refresh_interval = seconds
        return self

    def add_metric_widget(
        self,
        title: str,
        value: Any,
        unit: str = "",
        trend: float | None = None,
        position: tuple[int, int] | None = None,
    ) -> "DashboardBuilder":
        """Add a metric widget."""
        self._widget_counter += 1
        widget = DashboardWidget(
            widget_id=f"metric_{self._widget_counter}",
            title=title,
            widget_type="metric",
            data={
                "value": value,
                "unit": unit,
                "trend": trend,
            },
            position=position or (0, 0),
        )
        self.widgets.append(widget)
        return self

    def add_chart_widget(
        self,
        title: str,
        chart_type: ChartType,
        labels: list[str],
        datasets: list[dict[str, Any]],
        position: tuple[int, int] | None = None,
        size: tuple[int, int] = (2, 1),
    ) -> "DashboardBuilder":
        """Add a chart widget."""
        self._widget_counter += 1
        widget = DashboardWidget(
            widget_id=f"chart_{self._widget_counter}",
            title=title,
            widget_type="chart",
            data={
                "chart_type": chart_type.value,
                "labels": labels,
                "datasets": datasets,
            },
            position=position or (0, 0),
            size=size,
        )
        self.widgets.append(widget)
        return self

    def add_table_widget(
        self,
        title: str,
        columns: list[str],
        rows: list[list[Any]],
        position: tuple[int, int] | None = None,
        size: tuple[int, int] = (2, 1),
    ) -> "DashboardBuilder":
        """Add a table widget."""
        self._widget_counter += 1
        widget = DashboardWidget(
            widget_id=f"table_{self._widget_counter}",
            title=title,
            widget_type="table",
            data={
                "columns": columns,
                "rows": rows,
            },
            position=position or (0, 0),
            size=size,
        )
        self.widgets.append(widget)
        return self

    def add_text_widget(
        self,
        title: str,
        content: str,
        position: tuple[int, int] | None = None,
    ) -> "DashboardBuilder":
        """Add a text widget."""
        self._widget_counter += 1
        widget = DashboardWidget(
            widget_id=f"text_{self._widget_counter}",
            title=title,
            widget_type="text",
            data={"content": content},
            position=position or (0, 0),
        )
        self.widgets.append(widget)
        return self

    def build(self) -> DashboardState:
        """Build the dashboard."""
        return DashboardState(
            config=self.config,
            widgets=self.widgets,
            last_updated=datetime.now(),
        )


# ============================================================
# Dashboard Renderer
# ============================================================


class DashboardRenderer:
    """Renders dashboards to HTML."""

    def __init__(self, chart_generator: ChartGenerator | None = None):
        self.chart_generator = chart_generator or PlotlyChartGenerator()

    def render(self, dashboard: DashboardState) -> str:
        """Render dashboard to HTML."""
        html = self._get_dashboard_template()

        html = html.replace("{{title}}", dashboard.config.title)
        html = html.replace("{{description}}", dashboard.config.description)
        html = html.replace("{{theme}}", dashboard.config.theme)
        html = html.replace("{{columns}}", str(dashboard.config.columns))
        html = html.replace(
            "{{last_updated}}",
            dashboard.last_updated.isoformat() if dashboard.last_updated else "Never"
        )

        # Render widgets
        widgets_html = self._render_widgets(dashboard.widgets)
        html = html.replace("{{widgets}}", widgets_html)

        return html

    def _get_dashboard_template(self) -> str:
        """Get dashboard HTML template."""
        return """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{{title}}</title>
    <style>
        :root {
            --primary: #667eea;
            --secondary: #764ba2;
            --bg: #f5f5f5;
            --card-bg: white;
            --text: #333;
        }
        body.dark {
            --bg: #1a1a2e;
            --card-bg: #16213e;
            --text: #eee;
        }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: var(--bg);
            color: var(--text);
            margin: 0;
            padding: 20px;
        }
        .dashboard-header {
            background: linear-gradient(135deg, var(--primary) 0%, var(--secondary) 100%);
            color: white;
            padding: 20px 30px;
            border-radius: 10px;
            margin-bottom: 20px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .dashboard-grid {
            display: grid;
            grid-template-columns: repeat({{columns}}, 1fr);
            gap: 20px;
        }
        .widget {
            background: var(--card-bg);
            border-radius: 10px;
            padding: 20px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        .widget-title {
            font-size: 0.9em;
            color: #888;
            margin-bottom: 10px;
            text-transform: uppercase;
        }
        .metric-widget .value {
            font-size: 2.5em;
            font-weight: bold;
            color: var(--primary);
        }
        .metric-widget .unit {
            font-size: 1em;
            color: #888;
        }
        .metric-widget .trend {
            font-size: 0.9em;
            margin-top: 5px;
        }
        .trend.up { color: #4caf50; }
        .trend.down { color: #f44336; }
        .span-2 { grid-column: span 2; }
        .span-3 { grid-column: span 3; }
        table {
            width: 100%;
            border-collapse: collapse;
        }
        th, td {
            padding: 10px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }
        th {
            background: var(--primary);
            color: white;
        }
        .timestamp {
            font-size: 0.8em;
            opacity: 0.8;
        }
    </style>
</head>
<body class="{{theme}}">
    <div class="dashboard-header">
        <div>
            <h1 style="margin: 0;">{{title}}</h1>
            <p style="margin: 5px 0 0 0; opacity: 0.9;">{{description}}</p>
        </div>
        <div class="timestamp">Last updated: {{last_updated}}</div>
    </div>

    <div class="dashboard-grid">
        {{widgets}}
    </div>
</body>
</html>"""

    def _render_widgets(self, widgets: list[DashboardWidget]) -> str:
        """Render all widgets to HTML."""
        html = ""
        for widget in widgets:
            html += self._render_widget(widget)
        return html

    def _render_widget(self, widget: DashboardWidget) -> str:
        """Render a single widget."""
        span_class = ""
        if widget.size[0] > 1:
            span_class = f"span-{widget.size[0]}"

        if widget.widget_type == "metric":
            return self._render_metric_widget(widget, span_class)
        elif widget.widget_type == "chart":
            return self._render_chart_widget(widget, span_class)
        elif widget.widget_type == "table":
            return self._render_table_widget(widget, span_class)
        elif widget.widget_type == "text":
            return self._render_text_widget(widget, span_class)

        return ""

    def _render_metric_widget(self, widget: DashboardWidget, span_class: str) -> str:
        """Render metric widget."""
        data = widget.data
        value = data.get("value", 0)
        unit = data.get("unit", "")
        trend = data.get("trend")

        trend_html = ""
        if trend is not None:
            trend_class = "up" if trend >= 0 else "down"
            trend_symbol = "↑" if trend >= 0 else "↓"
            trend_html = f'<div class="trend {trend_class}">{trend_symbol} {abs(trend):.1%}</div>'

        return f"""
        <div class="widget metric-widget {span_class}">
            <div class="widget-title">{widget.title}</div>
            <div class="value">{value}<span class="unit">{unit}</span></div>
            {trend_html}
        </div>
        """

    def _render_chart_widget(self, widget: DashboardWidget, span_class: str) -> str:
        """Render chart widget."""
        data = widget.data
        chart_config = ChartConfig(
            chart_type=ChartType(data.get("chart_type", "bar")),
            title=widget.title,
        )
        chart_data = ChartData(
            labels=data.get("labels", []),
            datasets=data.get("datasets", []),
            config=chart_config,
        )
        chart_html = self.chart_generator.generate(chart_data)

        return f"""
        <div class="widget {span_class}">
            <div class="widget-title">{widget.title}</div>
            {chart_html}
        </div>
        """

    def _render_table_widget(self, widget: DashboardWidget, span_class: str) -> str:
        """Render table widget."""
        data = widget.data
        columns = data.get("columns", [])
        rows = data.get("rows", [])

        headers = "".join(f"<th>{col}</th>" for col in columns)
        body_rows = ""
        for row in rows:
            cells = "".join(f"<td>{cell}</td>" for cell in row)
            body_rows += f"<tr>{cells}</tr>"

        return f"""
        <div class="widget {span_class}">
            <div class="widget-title">{widget.title}</div>
            <table>
                <thead><tr>{headers}</tr></thead>
                <tbody>{body_rows}</tbody>
            </table>
        </div>
        """

    def _render_text_widget(self, widget: DashboardWidget, span_class: str) -> str:
        """Render text widget."""
        content = widget.data.get("content", "")
        return f"""
        <div class="widget {span_class}">
            <div class="widget-title">{widget.title}</div>
            <div>{content}</div>
        </div>
        """


# ============================================================
# Report Builder
# ============================================================


class ReportBuilder:
    """Builder for creating evaluation reports."""

    def __init__(self, title: str):
        self.title = title
        self.description: str | None = None
        self.summary: dict[str, Any] = {}
        self.metrics: dict[str, Any] = {}
        self.charts: list[dict[str, Any]] = []
        self.recommendations: list[str] = []
        self.metadata: dict[str, Any] = {}

    def with_description(self, desc: str) -> "ReportBuilder":
        """Set report description."""
        self.description = desc
        return self

    def add_summary(self, key: str, value: Any) -> "ReportBuilder":
        """Add summary item."""
        self.summary[key] = value
        return self

    def add_metric(self, key: str, value: Any) -> "ReportBuilder":
        """Add metric."""
        self.metrics[key] = value
        return self

    def add_chart(
        self,
        title: str,
        chart_type: ChartType,
        labels: list[str],
        datasets: list[dict[str, Any]],
        x_label: str = "",
        y_label: str = "",
    ) -> "ReportBuilder":
        """Add chart."""
        self.charts.append({
            "title": title,
            "type": chart_type.value,
            "labels": labels,
            "datasets": datasets,
            "x_label": x_label,
            "y_label": y_label,
        })
        return self

    def add_recommendation(self, rec: str) -> "ReportBuilder":
        """Add recommendation."""
        self.recommendations.append(rec)
        return self

    def add_metadata(self, key: str, value: Any) -> "ReportBuilder":
        """Add metadata."""
        self.metadata[key] = value
        return self

    def from_quality_results(
        self,
        results: list[QualityResult],
    ) -> "ReportBuilder":
        """Build report from quality evaluation results."""
        if not results:
            return self

        # Calculate aggregate metrics
        avg_scores: dict[str, list[float]] = defaultdict(list)
        for result in results:
            for score in result.scores:
                avg_scores[score.dimension.value].append(score.score)

        for dim, scores in avg_scores.items():
            avg = sum(scores) / len(scores)
            self.add_metric(f"avg_{dim}", avg)

        # Summary
        self.add_summary("total_evaluations", len(results))
        overall_scores = [r.overall_score for r in results if r.overall_score]
        if overall_scores:
            self.add_summary("avg_overall_score", sum(overall_scores) / len(overall_scores))

        # Chart
        if avg_scores:
            self.add_chart(
                title="Quality Dimensions",
                chart_type=ChartType.BAR,
                labels=list(avg_scores.keys()),
                datasets=[{
                    "label": "Average Score",
                    "values": [sum(s) / len(s) for s in avg_scores.values()],
                }],
                y_label="Score",
            )

        return self

    def from_experiment_result(
        self,
        result: ExperimentResult,
    ) -> "ReportBuilder":
        """Build report from A/B test experiment result."""
        self.add_summary("experiment", result.experiment_id)
        self.add_summary("status", result.status.value)
        self.add_summary("duration", str(result.duration) if result.duration else "N/A")

        # Variant metrics
        for variant_id, metrics in result.variant_metrics.items():
            for metric_name, value in metrics.items():
                self.add_metric(f"{variant_id}_{metric_name}", value)

        # Winner
        if result.winner:
            self.add_summary("winner", result.winner)
            self.add_recommendation(f"Adopt variant '{result.winner}' as the new default")

        # Statistical significance
        self.add_metric("statistically_significant", result.statistically_significant)
        if result.p_value:
            self.add_metric("p_value", result.p_value)

        return self

    def from_benchmark_run(
        self,
        run: BenchmarkRun,
    ) -> "ReportBuilder":
        """Build report from benchmark run."""
        self.add_summary("benchmark", run.benchmark_id)
        self.add_summary("model", run.model_id)
        self.add_summary("total_cases", run.total_cases)
        self.add_summary("passed_cases", run.passed_cases)

        # Metrics
        for metric_name, value in run.metrics.items():
            self.add_metric(metric_name, value)

        # Pass rate
        pass_rate = run.passed_cases / run.total_cases if run.total_cases > 0 else 0
        self.add_metric("pass_rate", pass_rate)

        # Chart for metrics
        if run.metrics:
            self.add_chart(
                title="Benchmark Metrics",
                chart_type=ChartType.BAR,
                labels=list(run.metrics.keys()),
                datasets=[{
                    "label": run.model_id,
                    "values": list(run.metrics.values()),
                }],
            )

        return self

    def from_comparison_result(
        self,
        result: ComparisonResult,
    ) -> "ReportBuilder":
        """Build report from model comparison result."""
        self.add_summary("models_compared", len(result.models))

        for model in result.models:
            self.add_summary(f"{model.model_id}_provider", model.provider)

        # Metrics comparison chart
        if result.metrics:
            models = [m.model_id for m in result.models]
            for metric_name, model_values in result.metrics.items():
                self.add_chart(
                    title=f"{metric_name.title()} Comparison",
                    chart_type=ChartType.BAR,
                    labels=models,
                    datasets=[{
                        "label": metric_name,
                        "values": [model_values.get(m, 0) for m in models],
                    }],
                )

        # Winner
        if result.winner:
            self.add_summary("overall_winner", result.winner)

        # Recommendations
        for rec in result.recommendations:
            self.add_recommendation(rec)

        return self

    def build(self) -> Report:
        """Build the report."""
        return Report(
            title=self.title,
            description=self.description,
            format=ReportFormat.HTML,
            generated_at=datetime.now(),
            summary=self.summary,
            metrics=self.metrics,
            charts=self.charts,
            recommendations=self.recommendations,
            metadata=self.metadata,
        )


# ============================================================
# Export Functions
# ============================================================


def export_report(
    report: Report,
    path: Path,
    format: ReportFormat | None = None,
) -> None:
    """Export report to file."""
    format = format or report.format

    generators: dict[ReportFormat, ReportGenerator] = {
        ReportFormat.HTML: HTMLReportGenerator(),
        ReportFormat.JSON: JSONReportGenerator(),
        ReportFormat.MARKDOWN: MarkdownReportGenerator(),
    }

    generator = generators.get(format)
    if not generator:
        raise ValueError(f"Unsupported format: {format}")

    # Ensure correct extension
    extensions = {
        ReportFormat.HTML: ".html",
        ReportFormat.JSON: ".json",
        ReportFormat.MARKDOWN: ".md",
    }

    if path.suffix != extensions[format]:
        path = path.with_suffix(extensions[format])

    generator.save(report, path)


def export_dashboard(
    dashboard: DashboardState,
    path: Path,
) -> None:
    """Export dashboard to HTML file."""
    renderer = DashboardRenderer()
    html = renderer.render(dashboard)
    path.write_text(html, encoding="utf-8")
    logger.info("dashboard_exported", path=str(path))


# ============================================================
# Convenience Functions
# ============================================================


def create_quality_report(
    results: list[QualityResult],
    title: str = "Quality Evaluation Report",
) -> Report:
    """Create a quality evaluation report."""
    return (
        ReportBuilder(title)
        .with_description("Automated quality evaluation results")
        .from_quality_results(results)
        .build()
    )


def create_experiment_report(
    result: ExperimentResult,
    title: str | None = None,
) -> Report:
    """Create an A/B experiment report."""
    title = title or f"Experiment Report: {result.experiment_id}"
    return (
        ReportBuilder(title)
        .with_description("A/B testing experiment results")
        .from_experiment_result(result)
        .build()
    )


def create_benchmark_report(
    run: BenchmarkRun,
    title: str | None = None,
) -> Report:
    """Create a benchmark report."""
    title = title or f"Benchmark Report: {run.benchmark_id}"
    return (
        ReportBuilder(title)
        .with_description("Benchmark evaluation results")
        .from_benchmark_run(run)
        .build()
    )


def create_comparison_report(
    result: ComparisonResult,
    title: str = "Model Comparison Report",
) -> Report:
    """Create a model comparison report."""
    return (
        ReportBuilder(title)
        .with_description("Side-by-side model comparison results")
        .from_comparison_result(result)
        .build()
    )


def create_evaluation_dashboard(
    title: str = "Evaluation Dashboard",
    quality_results: list[QualityResult] | None = None,
    experiment_results: list[ExperimentResult] | None = None,
    benchmark_runs: list[BenchmarkRun] | None = None,
) -> DashboardState:
    """Create a comprehensive evaluation dashboard."""
    builder = DashboardBuilder(title).description("Real-time evaluation metrics")

    # Quality metrics
    if quality_results:
        avg_quality = sum(
            r.overall_score for r in quality_results if r.overall_score
        ) / len(quality_results) if quality_results else 0

        builder.add_metric_widget(
            title="Average Quality",
            value=f"{avg_quality:.2f}",
            unit="/1.0",
        )
        builder.add_metric_widget(
            title="Total Evaluations",
            value=len(quality_results),
        )

    # Experiment metrics
    if experiment_results:
        active = sum(1 for e in experiment_results if e.status.value == "running")
        builder.add_metric_widget(
            title="Active Experiments",
            value=active,
        )

    # Benchmark metrics
    if benchmark_runs:
        avg_pass_rate = sum(
            r.passed_cases / r.total_cases if r.total_cases > 0 else 0
            for r in benchmark_runs
        ) / len(benchmark_runs)

        builder.add_metric_widget(
            title="Benchmark Pass Rate",
            value=f"{avg_pass_rate:.1%}",
            trend=0.05,  # Example trend
        )

        # Benchmark comparison chart
        builder.add_chart_widget(
            title="Benchmark Results",
            chart_type=ChartType.BAR,
            labels=[r.benchmark_id for r in benchmark_runs],
            datasets=[{
                "label": "Pass Rate",
                "values": [
                    r.passed_cases / r.total_cases if r.total_cases > 0 else 0
                    for r in benchmark_runs
                ],
            }],
            size=(2, 1),
        )

    return builder.build()


# ============================================================
# Global Instances
# ============================================================


_html_generator: HTMLReportGenerator | None = None
_json_generator: JSONReportGenerator | None = None
_markdown_generator: MarkdownReportGenerator | None = None
_dashboard_renderer: DashboardRenderer | None = None


def get_html_generator() -> HTMLReportGenerator:
    """Get singleton HTML report generator."""
    global _html_generator
    if _html_generator is None:
        _html_generator = HTMLReportGenerator()
    return _html_generator


def get_json_generator() -> JSONReportGenerator:
    """Get singleton JSON report generator."""
    global _json_generator
    if _json_generator is None:
        _json_generator = JSONReportGenerator()
    return _json_generator


def get_markdown_generator() -> MarkdownReportGenerator:
    """Get singleton Markdown report generator."""
    global _markdown_generator
    if _markdown_generator is None:
        _markdown_generator = MarkdownReportGenerator()
    return _markdown_generator


def get_dashboard_renderer() -> DashboardRenderer:
    """Get singleton dashboard renderer."""
    global _dashboard_renderer
    if _dashboard_renderer is None:
        _dashboard_renderer = DashboardRenderer()
    return _dashboard_renderer
