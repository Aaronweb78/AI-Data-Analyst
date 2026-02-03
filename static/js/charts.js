/**
 * Chart rendering functions using Chart.js
 */

// Color palette for charts
const CHART_COLORS = [
    'rgba(59, 130, 246, 0.8)',   // Blue
    'rgba(16, 185, 129, 0.8)',   // Green
    'rgba(245, 158, 11, 0.8)',   // Yellow
    'rgba(239, 68, 68, 0.8)',    // Red
    'rgba(99, 102, 241, 0.8)',   // Indigo
    'rgba(236, 72, 153, 0.8)',   // Pink
    'rgba(34, 211, 238, 0.8)',   // Cyan
    'rgba(168, 85, 247, 0.8)',   // Purple
];

const CHART_BORDERS = CHART_COLORS.map(c => c.replace('0.8', '1'));

/**
 * Render a chart from visualization data
 * @param {string} canvasId - ID of the canvas element
 * @param {object} vizData - Visualization data from API
 * @returns {Chart} The Chart.js instance
 */
export function renderChart(canvasId, vizData) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) {
        console.error(`Canvas not found: ${canvasId}`);
        return null;
    }

    const ctx = canvas.getContext('2d');

    // Prepare datasets with colors
    const datasets = vizData.data.datasets.map((ds, i) => ({
        ...ds,
        backgroundColor: CHART_COLORS[i % CHART_COLORS.length],
        borderColor: CHART_BORDERS[i % CHART_BORDERS.length],
        borderWidth: 1,
    }));

    // Chart configuration based on type
    const config = {
        type: vizData.chart_type,
        data: {
            labels: vizData.data.labels,
            datasets: datasets,
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                title: {
                    display: true,
                    text: vizData.title,
                    font: {
                        size: 14,
                        weight: '600',
                    },
                },
                legend: {
                    display: datasets.length > 1,
                    position: 'bottom',
                },
            },
            ...getChartTypeOptions(vizData.chart_type),
            ...vizData.options,
        },
    };

    return new Chart(ctx, config);
}

/**
 * Get type-specific chart options
 * @param {string} chartType - Type of chart
 * @returns {object} Chart options
 */
function getChartTypeOptions(chartType) {
    switch (chartType) {
        case 'bar':
            return {
                scales: {
                    y: {
                        beginAtZero: true,
                    },
                },
            };

        case 'line':
            return {
                scales: {
                    y: {
                        beginAtZero: false,
                    },
                },
                elements: {
                    line: {
                        tension: 0.3,
                    },
                },
            };

        case 'pie':
        case 'doughnut':
            return {
                plugins: {
                    legend: {
                        display: true,
                        position: 'right',
                    },
                },
            };

        case 'scatter':
            return {
                scales: {
                    x: {
                        type: 'linear',
                        position: 'bottom',
                    },
                },
            };

        default:
            return {};
    }
}

/**
 * Render a simple bar chart
 * @param {string} canvasId - Canvas element ID
 * @param {string[]} labels - X-axis labels
 * @param {number[]} data - Y-axis values
 * @param {string} title - Chart title
 * @param {string} label - Dataset label
 */
export function renderBarChart(canvasId, labels, data, title = '', label = 'Value') {
    return renderChart(canvasId, {
        chart_type: 'bar',
        title: title,
        data: {
            labels: labels,
            datasets: [{
                label: label,
                data: data,
            }],
        },
    });
}

/**
 * Render a simple line chart
 * @param {string} canvasId - Canvas element ID
 * @param {string[]} labels - X-axis labels
 * @param {number[]} data - Y-axis values
 * @param {string} title - Chart title
 * @param {string} label - Dataset label
 */
export function renderLineChart(canvasId, labels, data, title = '', label = 'Value') {
    return renderChart(canvasId, {
        chart_type: 'line',
        title: title,
        data: {
            labels: labels,
            datasets: [{
                label: label,
                data: data,
                fill: false,
            }],
        },
    });
}

/**
 * Render a pie chart
 * @param {string} canvasId - Canvas element ID
 * @param {string[]} labels - Segment labels
 * @param {number[]} data - Segment values
 * @param {string} title - Chart title
 */
export function renderPieChart(canvasId, labels, data, title = '') {
    return renderChart(canvasId, {
        chart_type: 'pie',
        title: title,
        data: {
            labels: labels,
            datasets: [{
                data: data,
                backgroundColor: CHART_COLORS.slice(0, labels.length),
            }],
        },
    });
}

/**
 * Destroy a chart instance
 * @param {Chart} chart - Chart instance to destroy
 */
export function destroyChart(chart) {
    if (chart && typeof chart.destroy === 'function') {
        chart.destroy();
    }
}
