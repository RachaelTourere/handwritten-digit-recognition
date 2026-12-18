export const MODEL_COLORS = {
    knn_1: "#818cf8",
    knn_3: "#6366f1",
    knn_5: "#a5b4fc",
    naive_bayes: "#34d399",
    linear: "#fbbf24",
    mlp: "#ec4899",
    cnn: "#a855f7",
};

export const CHART_COLORS = {
    baseline: "#818cf8",
    optimized: "#ec4899",
    training: "#a855f7",
    validation: "#34d399",
    corrected: "#34d399",
    persistent: "#fb7185",
    newErrors: "#fbbf24",
    bothCorrect: "#818cf8",
    grid: "#302442",
    muted: "#a39ab8",
};

export const CHART_TOOLTIP = {
    background: "#1a1428",
    border: "1px solid #302442",
    borderRadius: "12px",
    color: "#f5f3ff",
};

export const CHART_TICK = {
    fill: "#a39ab8",
    fontSize: 11,
};

export function formatPercent(value, digits = 2) {
    if (value === null || value === undefined) {
        return "N/A";
    }

    return `${(value * 100).toFixed(digits)}%`;
}

export function formatNumber(value, digits = 0) {
    if (value === null || value === undefined) {
        return "N/A";
    }

    return Number(value).toLocaleString("en-US", {
        minimumFractionDigits: digits,
        maximumFractionDigits: digits,
    });
}

export function formatGain(value, digits = 2) {
    if (value === null || value === undefined) {
        return "N/A";
    }

    const normalized =
        Math.abs(value) < 0.000001 ? 0 : value;

    const sign = normalized > 0 ? "+" : "";

    return `${sign}${normalized.toFixed(digits)} pp`;
}