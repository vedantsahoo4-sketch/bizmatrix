/**
 * BizMetrics – Interactive Dashboard Charts (Chart.js)
 * Renders:
 *  1. Bar Chart      – Revenue by Product
 *  2. Pie Chart      – Revenue Distribution by Category
 *  3. Line Chart     – Sales Trends Over Time
 *  4. Doughnut Chart – Order Distribution by Category
 */

document.addEventListener("DOMContentLoaded", function () {
    const dataElement = document.getElementById("bizmetricsChartData");
    if (!dataElement) {
        return;
    }

    if (typeof Chart === "undefined") {
        console.warn("Chart.js library failed to load.");
        return;
    }

    let chartPayload;
    try {
        chartPayload = JSON.parse(dataElement.textContent);
    } catch (err) {
        console.error("Failed to parse chart JSON payload:", err);
        return;
    }

    const PALETTE = [
        "#0ea5e9", // Light Blue
        "#0b1930", // Dark Navy
        "#38bdf8", // Sky Blue
        "#1d4ed8", // Royal Blue
        "#0284c7", // Deep Sky
        "#10b981", // Emerald
        "#6366f1", // Indigo
        "#f59e0b", // Amber
        "#64748b", // Slate
        "#14b8a6", // Teal
    ];

    const currencyFormatter = new Intl.NumberFormat("en-US", {
        style: "currency",
        currency: "USD",
        maximumFractionDigits: 2,
    });

    Chart.defaults.font.family = '"Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, Arial, sans-serif';
    Chart.defaults.color = "#475569";

    function buildColorList(count) {
        const colors = [];
        for (let i = 0; i < count; i++) {
            colors.push(PALETTE[i % PALETTE.length]);
        }
        return colors;
    }

    // 1. Bar Chart: Revenue by Product
    const prodCanvas = document.getElementById("productRevenueChart");
    if (prodCanvas && chartPayload.product_revenue && chartPayload.product_revenue.available) {
        const prod = chartPayload.product_revenue;
        new Chart(prodCanvas, {
            type: "bar",
            data: {
                labels: prod.labels,
                datasets: [
                    {
                        label: "Revenue ($)",
                        data: prod.values,
                        backgroundColor: "#0ea5e9",
                        hoverBackgroundColor: "#0b1930",
                        borderRadius: 6,
                        maxBarThickness: 44,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        callbacks: {
                            label: function (ctx) {
                                return " Revenue: " + currencyFormatter.format(ctx.parsed.y);
                            },
                        },
                    },
                },
                scales: {
                    x: {
                        grid: { display: false },
                        ticks: {
                            maxRotation: 35,
                            minRotation: 0,
                        },
                    },
                    y: {
                        beginAtZero: true,
                        grid: { color: "#e2e8f0" },
                        ticks: {
                            callback: function (value) {
                                return "$" + Number(value).toLocaleString();
                            },
                        },
                    },
                },
            },
        });
    }

    // 2. Pie Chart: Revenue Distribution by Category
    const catRevCanvas = document.getElementById("categoryRevenueChart");
    if (catRevCanvas && chartPayload.category_revenue && chartPayload.category_revenue.available) {
        const catRev = chartPayload.category_revenue;
        new Chart(catRevCanvas, {
            type: "pie",
            data: {
                labels: catRev.labels,
                datasets: [
                    {
                        data: catRev.values,
                        backgroundColor: buildColorList(catRev.labels.length),
                        borderColor: "#ffffff",
                        borderWidth: 2,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        position: "bottom",
                        labels: { padding: 14, usePointStyle: true },
                    },
                    tooltip: {
                        callbacks: {
                            label: function (ctx) {
                                const total = ctx.dataset.data.reduce((a, b) => a + b, 0);
                                const pct = total > 0 ? ((ctx.parsed / total) * 100).toFixed(1) : "0.0";
                                return " " + ctx.label + ": " + currencyFormatter.format(ctx.parsed) + " (" + pct + "%)";
                            },
                        },
                    },
                },
            },
        });
    }

    // 3. Line Chart: Sales Trends Over Time
    const trendCanvas = document.getElementById("salesTrendChart");
    if (trendCanvas && chartPayload.sales_trend && chartPayload.sales_trend.available) {
        const trend = chartPayload.sales_trend;
        new Chart(trendCanvas, {
            type: "line",
            data: {
                labels: trend.labels,
                datasets: [
                    {
                        label: "Sales Revenue ($)",
                        data: trend.values,
                        borderColor: "#0b1930",
                        backgroundColor: "rgba(56, 189, 248, 0.22)",
                        pointBackgroundColor: "#0ea5e9",
                        pointBorderColor: "#ffffff",
                        pointBorderWidth: 2,
                        pointRadius: 4,
                        pointHoverRadius: 6,
                        borderWidth: 2.5,
                        fill: true,
                        tension: 0.28,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        callbacks: {
                            label: function (ctx) {
                                return " Revenue: " + currencyFormatter.format(ctx.parsed.y);
                            },
                        },
                    },
                },
                scales: {
                    x: {
                        grid: { display: false },
                        ticks: {
                            maxTicksLimit: 10,
                            maxRotation: 35,
                        },
                    },
                    y: {
                        beginAtZero: true,
                        grid: { color: "#e2e8f0" },
                        ticks: {
                            callback: function (value) {
                                return "$" + Number(value).toLocaleString();
                            },
                        },
                    },
                },
            },
        });
    }

    // 4. Doughnut Chart: Order Distribution by Category
    const catOrdCanvas = document.getElementById("categoryOrdersChart");
    if (catOrdCanvas && chartPayload.category_orders && chartPayload.category_orders.available) {
        const catOrd = chartPayload.category_orders;
        new Chart(catOrdCanvas, {
            type: "doughnut",
            data: {
                labels: catOrd.labels,
                datasets: [
                    {
                        data: catOrd.values,
                        backgroundColor: buildColorList(catOrd.labels.length),
                        borderColor: "#ffffff",
                        borderWidth: 2,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                cutout: "58%",
                plugins: {
                    legend: {
                        position: "bottom",
                        labels: { padding: 14, usePointStyle: true },
                    },
                    tooltip: {
                        callbacks: {
                            label: function (ctx) {
                                const total = ctx.dataset.data.reduce((a, b) => a + b, 0);
                                const pct = total > 0 ? ((ctx.parsed / total) * 100).toFixed(1) : "0.0";
                                return " " + ctx.label + ": " + ctx.parsed + " orders (" + pct + "%)";
                            },
                        },
                    },
                },
            },
        });
    }
});
