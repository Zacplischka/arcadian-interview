# Report Phase - Detailed Design

> Part of the [Keyword Analysis Pipeline](./2026-02-02-keyword-analysis-design.md)

## Overview

The report phase transforms preprocessed data (ChromaDB) and agent-generated insights into a polished, self-contained HTML report. The report should be viewable offline in any browser and provide actionable intelligence for marketers.

## Input Data Structures

**From Preprocessing Phase:**
```python
@dataclass
class ClusterSummary:
    cluster_id: int
    cluster_name: str
    description: str
    keyword_count: int
    total_impressions: int
    total_clicks: int
    avg_position: float
    avg_ctr: float
    avg_opportunity_score: float
    top_keywords: list[str]  # top 5 by opportunity score

@dataclass
class KeywordData:
    keyword: str
    cluster_id: int
    cluster_name: str
    impressions: int
    clicks: int
    avg_position: float
    ctr: float
    opportunity_score: float
    pages: list[str]
    trend: list[dict]  # [{date, impressions, clicks, position}]
```

**From Agent Phase:**
```python
@dataclass
class Insight:
    id: str
    title: str  # 5-10 word summary
    observation: str  # What the agent observed
    why_it_matters: str  # Business impact
    suggested_action: str  # Concrete next step
    supporting_data: dict  # Keywords, clusters, metrics referenced
    priority: str  # "high", "medium", "low"
    category: str  # "quick-win", "content-gap", "optimization", "trend", "anomaly"
```

**Report Context Object:**
```python
@dataclass
class ReportContext:
    # Metadata
    generated_at: datetime
    date_range: tuple[date, date]

    # Summary stats
    total_keywords: int
    unique_keywords: int
    total_clusters: int
    total_impressions: int
    total_clicks: int

    # Core data
    clusters: list[ClusterSummary]
    top_opportunities: list[KeywordData]  # top 50
    striking_distance: list[KeywordData]  # positions 4-20, high impressions
    ctr_gaps: list[KeywordData]  # underperforming CTR
    insights: list[Insight]

    # Recommendations
    additional_data_recommendations: list[dict]
```

## File Structure

```
scripts/
├── report/
│   ├── __init__.py
│   ├── generator.py          # Main report generation logic
│   ├── data_collector.py     # Gathers data from ChromaDB for report
│   └── templates/
│       ├── base.html         # Base template with CSS/JS
│       ├── components/
│       │   ├── header.html
│       │   ├── summary_cards.html
│       │   ├── insight_card.html
│       │   ├── cluster_table.html
│       │   ├── keyword_table.html
│       │   └── recommendations.html
│       └── report.html       # Main template composing components

outputs/
├── report_YYYY-MM-DD.html    # Generated reports
└── report_latest.html        # Symlink to most recent
```

## Report Generator Module

```python
# generator.py

class ReportGenerator:
    """Generates HTML report from processed data and agent insights."""

    def __init__(self, chromadb_path: str, output_dir: str):
        self.db = chromadb.PersistentClient(path=chromadb_path)
        self.output_dir = Path(output_dir)
        self.env = Environment(
            loader=FileSystemLoader("scripts/report/templates"),
            autoescape=True
        )

    def generate(self, insights: list[Insight]) -> Path:
        """Generate full HTML report."""
        context = self._build_context(insights)
        html = self._render(context)
        return self._write_report(html)

    def _build_context(self, insights: list[Insight]) -> ReportContext:
        """Collect all data needed for report."""
        collector = DataCollector(self.db)
        return ReportContext(
            generated_at=datetime.now(),
            date_range=collector.get_date_range(),
            total_keywords=collector.count_keywords(),
            unique_keywords=collector.count_unique_keywords(),
            total_clusters=collector.count_clusters(),
            total_impressions=collector.sum_impressions(),
            total_clicks=collector.sum_clicks(),
            clusters=collector.get_cluster_summaries(),
            top_opportunities=collector.get_top_opportunities(limit=50),
            striking_distance=collector.get_striking_distance(limit=30),
            ctr_gaps=collector.get_ctr_gaps(limit=30),
            insights=insights,
            additional_data_recommendations=self._get_recommendations()
        )

    def _render(self, context: ReportContext) -> str:
        """Render Jinja2 template with context."""
        template = self.env.get_template("report.html")
        return template.render(ctx=context)

    def _write_report(self, html: str) -> Path:
        """Write report to file and update latest symlink."""
        timestamp = datetime.now().strftime("%Y-%m-%d_%H%M")
        filename = f"report_{timestamp}.html"
        filepath = self.output_dir / filename
        filepath.write_text(html)

        # Update latest symlink
        latest = self.output_dir / "report_latest.html"
        if latest.exists():
            latest.unlink()
        latest.symlink_to(filename)

        return filepath
```

## Template Architecture

**Base Template (`base.html`):**
- Self-contained: all CSS and JS inlined (no external dependencies)
- Responsive: works on desktop and mobile
- Print-friendly: optimized `@media print` styles

**CSS Framework:**
- No external CSS frameworks (keeps file self-contained)
- CSS variables for theming
- Minimal, clean design inspired by Notion/Linear

```css
:root {
    --color-bg: #ffffff;
    --color-text: #1a1a1a;
    --color-text-muted: #6b7280;
    --color-border: #e5e7eb;
    --color-accent: #2563eb;
    --color-success: #059669;
    --color-warning: #d97706;
    --color-danger: #dc2626;
    --radius: 8px;
    --shadow: 0 1px 3px rgba(0,0,0,0.1);
}
```

**JavaScript (Vanilla JS, no dependencies):**
- Table sorting (click column headers)
- Table filtering (search box)
- Cluster expansion (click to see keywords)
- Copy-to-clipboard for insight actions

## Component Specifications

### 1. Summary Dashboard (`summary_cards.html`)

Four key metric cards in a row:

| Card | Value | Subtext |
|------|-------|---------|
| Keywords Analyzed | `{{ ctx.unique_keywords \| format_number }}` | "across {{ ctx.total_clusters }} clusters" |
| Total Impressions | `{{ ctx.total_impressions \| format_number }}` | "{{ ctx.date_range[0] }} - {{ ctx.date_range[1] }}" |
| Quick Win Opportunities | count of position 4-10 keywords | "in striking distance" |
| Top Opportunity Score | max score | keyword name |

### 2. Insight Cards (`insight_card.html`)

Each insight rendered as a card with:

```html
<div class="insight-card insight-{{ insight.priority }}">
    <div class="insight-header">
        <span class="insight-category">{{ insight.category }}</span>
        <span class="insight-priority">{{ insight.priority }}</span>
    </div>
    <h3>{{ insight.title }}</h3>
    <div class="insight-body">
        <div class="insight-section">
            <h4>Observation</h4>
            <p>{{ insight.observation }}</p>
        </div>
        <div class="insight-section">
            <h4>Why It Matters</h4>
            <p>{{ insight.why_it_matters }}</p>
        </div>
        <div class="insight-section">
            <h4>Suggested Action</h4>
            <p>{{ insight.suggested_action }}</p>
            <button onclick="copyAction(this)" data-action="{{ insight.suggested_action }}">
                Copy Action
            </button>
        </div>
    </div>
    {% if insight.supporting_data %}
    <div class="insight-data">
        <details>
            <summary>Supporting Data</summary>
            <!-- Render keywords/metrics referenced -->
        </details>
    </div>
    {% endif %}
</div>
```

**Priority Styling:**
- High: left border in red, subtle red background
- Medium: left border in orange
- Low: left border in gray

### 3. Cluster Overview Table (`cluster_table.html`)

Sortable table with expandable rows:

| Column | Description | Sortable |
|--------|-------------|----------|
| Cluster Name | Name + description tooltip | Yes |
| Keywords | Count | Yes |
| Impressions | Sum, formatted | Yes |
| Clicks | Sum, formatted | Yes |
| Avg Position | 1 decimal | Yes |
| Avg CTR | Percentage | Yes |
| Opportunity | Avg score, bar chart | Yes |

**Row Expansion:** Click row to expand and show top 10 keywords in that cluster.

```html
<tr class="cluster-row" data-cluster-id="{{ cluster.cluster_id }}">
    <td>
        <span class="expand-icon">▶</span>
        {{ cluster.cluster_name }}
    </td>
    <!-- ... other cells ... -->
</tr>
<tr class="cluster-keywords hidden" id="keywords-{{ cluster.cluster_id }}">
    <td colspan="7">
        <table class="nested-table">
            {% for kw in cluster.top_keywords %}
            <tr>
                <td>{{ kw.keyword }}</td>
                <td>{{ kw.impressions }}</td>
                <td>{{ kw.avg_position | round(1) }}</td>
                <td>{{ kw.opportunity_score | round(1) }}</td>
            </tr>
            {% endfor %}
        </table>
    </td>
</tr>
```

### 4. Top Opportunities Table (`keyword_table.html`)

Flat table with all opportunity keywords:

| Column | Format |
|--------|--------|
| Keyword | Text with link to page |
| Cluster | Name with color indicator |
| Impressions | Formatted number |
| Position | Number with position tier badge |
| CTR | Percentage + expected CTR comparison |
| Opportunity Score | Number with visual bar |
| Pages | Count with expandable list |

**Position Tier Badges:**
- Positions 1-3: Green "Top 3"
- Positions 4-10: Blue "Page 1"
- Positions 11-20: Yellow "Page 2"
- Positions 21+: Gray

**CTR Comparison:**
Show actual vs expected with arrow indicator:
- `3.2% ▼ (expected 4.8%)`

### 5. Recommendations Section (`recommendations.html`)

Static content about additional data sources, formatted as cards:

```html
{% for rec in ctx.additional_data_recommendations %}
<div class="recommendation-card">
    <h4>{{ rec.source }}</h4>
    <p class="rec-description">{{ rec.description }}</p>
    <div class="rec-details">
        <span class="rec-connection">{{ rec.how_it_connects }}</span>
        <span class="rec-value">{{ rec.value_added }}</span>
    </div>
</div>
{% endfor %}
```

## Interactivity Specification

**Table Sorting:**
```javascript
function sortTable(table, column, asc = true) {
    const tbody = table.querySelector('tbody');
    const rows = Array.from(tbody.querySelectorAll('tr.data-row'));

    rows.sort((a, b) => {
        const aVal = a.cells[column].dataset.value || a.cells[column].textContent;
        const bVal = b.cells[column].dataset.value || b.cells[column].textContent;
        return asc ? compare(aVal, bVal) : compare(bVal, aVal);
    });

    rows.forEach(row => tbody.appendChild(row));
}
```

**Table Filtering:**
```javascript
function filterTable(table, query) {
    const rows = table.querySelectorAll('tbody tr.data-row');
    const q = query.toLowerCase();

    rows.forEach(row => {
        const text = row.textContent.toLowerCase();
        row.style.display = text.includes(q) ? '' : 'none';
    });
}
```

**Cluster Expansion:**
```javascript
document.querySelectorAll('.cluster-row').forEach(row => {
    row.addEventListener('click', () => {
        const id = row.dataset.clusterId;
        const keywords = document.getElementById(`keywords-${id}`);
        keywords.classList.toggle('hidden');
        row.querySelector('.expand-icon').textContent =
            keywords.classList.contains('hidden') ? '▶' : '▼';
    });
});
```

## Jinja2 Filters

Custom filters for the template engine:

```python
def format_number(value):
    """Format large numbers with K/M suffix."""
    if value >= 1_000_000:
        return f"{value/1_000_000:.1f}M"
    if value >= 1_000:
        return f"{value/1_000:.1f}K"
    return str(value)

def format_percent(value):
    """Format as percentage."""
    return f"{value * 100:.1f}%"

def format_position(value):
    """Format position with tier indicator."""
    return f"{value:.1f}"

def position_tier(value):
    """Return position tier name."""
    if value <= 3: return "top3"
    if value <= 10: return "page1"
    if value <= 20: return "page2"
    return "deep"

# Register filters
env.filters['format_number'] = format_number
env.filters['format_percent'] = format_percent
env.filters['position_tier'] = position_tier
```

## Output Specifications

**File Size Target:** < 2MB (including all inlined CSS/JS)

**Browser Support:**
- Chrome 90+
- Firefox 90+
- Safari 14+
- Edge 90+

**Accessibility:**
- Semantic HTML5 elements
- ARIA labels on interactive elements
- Keyboard navigation for tables
- Color contrast ratio >= 4.5:1

**Print Stylesheet:**
- Hide interactive elements
- Expand all collapsed sections
- Page breaks before major sections
- Optimized for A4/Letter

## Generation Flow

```
┌─────────────────────────────────────────────────────────────────────────┐
│ 1. Collect Data from ChromaDB                                           │
│    └── DataCollector queries clusters, keywords, metrics                │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 2. Merge with Agent Insights                                            │
│    └── Combine Insight objects with supporting data references          │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 3. Build ReportContext                                                  │
│    └── Compute aggregates, sort/limit lists, add recommendations        │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 4. Render Templates                                                     │
│    └── Jinja2 renders base.html → components → final HTML               │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 5. Write Output                                                         │
│    └── Save timestamped file, update latest symlink                     │
└─────────────────────────────────────────────────────────────────────────┘
```

## Entry Point

```python
# scripts/generate_report.py

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="./data/chromadb")
    parser.add_argument("--insights", required=True, help="JSON file from agent")
    parser.add_argument("--output", default="./outputs")
    args = parser.parse_args()

    # Load insights from agent output
    with open(args.insights) as f:
        insights_data = json.load(f)
    insights = [Insight(**i) for i in insights_data]

    # Generate report
    generator = ReportGenerator(args.db, args.output)
    report_path = generator.generate(insights)

    print(f"Report generated: {report_path}")

if __name__ == "__main__":
    main()
```

## Testing Strategy

| Test | Description |
|------|-------------|
| Template rendering | Mock context, verify HTML structure |
| Filter functions | Unit tests for number/percent formatting |
| Data collector | Integration tests against test ChromaDB |
| Full generation | End-to-end with sample data |
| Browser rendering | Manual check in target browsers |
