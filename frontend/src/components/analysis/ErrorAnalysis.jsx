import { useState } from "react";

import {
    CheckCircle2,
    AlertTriangle,
    TrendingDown,
    Activity,
    BarChart3,
} from "lucide-react";

import {
    BarChart,
    Bar,
    XAxis,
    YAxis,
    CartesianGrid,
    Tooltip,
    Legend,
    ResponsiveContainer,
} from "recharts";

import errorData from "../../data/errorAnalysis.json";

import {
    AnalysisPanel,
    AnalysisStat,
    AnalysisNotice,
    AnalysisSelector,
} from "./AnalysisShared";

import {
    CHART_COLORS,
    CHART_TOOLTIP,
    CHART_TICK,
    formatNumber,
    formatPercent,
} from "./analysisUtils";

export default function ErrorAnalysis() {
    const [modelId, setModelId] = useState("cnn");

    const [metric, setMetric] = useState("recall");

    const model = errorData.classifiers.find(
        item => item.id === modelId
    );

    const transitions = model.transitions;

    const transitionData = errorData.classifiers.map(item => ({
        name: item.name,
        corrected: item.transitions.corrected,
        persistent: item.transitions.persistent_errors,
        newErrors: item.transitions.new_errors,
    }));

    const digitData = model.baseline.digit_metrics.map(item => {
        const optimized = model.optimized.digit_metrics.find(
            digit => digit.digit === item.digit
        );

        return {
            digit: String(item.digit),
            baseline: item[metric] * 100,
            optimized: optimized[metric] * 100,
        };
    });

    const metricOptions = [
        { id: "precision", label: "Precision" },
        { id: "recall", label: "Recall" },
        { id: "f1_score", label: "F1-Score" },
    ];

    const transitionCards = [
        {
            label: "Correct in Both",
            value: transitions.both_correct,
            color: CHART_COLORS.bothCorrect,
        },
        {
            label: "Corrected Errors",
            value: transitions.corrected,
            color: CHART_COLORS.corrected,
        },
        {
            label: "Persistent Errors",
            value: transitions.persistent_errors,
            color: CHART_COLORS.persistent,
        },
        {
            label: "New Errors",
            value: transitions.new_errors,
            color: CHART_COLORS.newErrors,
        },
    ];

    return (
        <div className="analysis-section">

            <AnalysisPanel
                title="Classification Error Investigation"
                description="Explore how individual classification outcomes changed after optimization."
                icon={Activity}
            >
                <div className="analysis-controls">

                    <AnalysisSelector
                        label="Classifier"
                        value={modelId}
                        options={errorData.classifiers}
                        onChange={setModelId}
                    />

                </div>

                <div className="analysis-stat-grid three">

                    <AnalysisStat
                        label="Baseline Errors"
                        value={formatNumber(
                            transitions.baseline_errors
                        )}
                        icon={AlertTriangle}
                        color="#fb7185"
                    />

                    <AnalysisStat
                        label="Optimized Errors"
                        value={formatNumber(
                            transitions.optimized_errors
                        )}
                        icon={TrendingDown}
                        color="#818cf8"
                    />

                    <AnalysisStat
                        label="Net Errors Removed"
                        value={formatNumber(
                            transitions.net_errors_removed
                        )}
                        icon={CheckCircle2}
                        color="#34d399"
                    />

                </div>

                <div className="error-transition-track">

                    {transitionCards.map(item => (
                        <div
                            key={item.label}
                            style={{
                                width: `${
                                    item.value /
                                    transitions.total_samples * 100
                                }%`,
                                background: item.color,
                            }}
                            title={`${item.label}: ${item.value}`}
                        />
                    ))}

                </div>

                <div className="error-transition-grid">

                    {transitionCards.map(item => (
                        <div
                            className="error-transition-card"
                            key={item.label}
                            style={{
                                "--transition-color": item.color,
                            }}
                        >
                            <span>{item.label}</span>

                            <strong>
                                {formatNumber(item.value)}
                            </strong>

                            <small>
                                {formatPercent(
                                    item.value /
                                    transitions.total_samples
                                )}
                                {" of validation images"}
                            </small>
                        </div>
                    ))}

                </div>

                <AnalysisNotice>
                    Net errors removed equals corrected errors
                    minus newly introduced errors. A model can
                    improve overall while still misclassifying
                    some previously correct examples.
                </AnalysisNotice>

            </AnalysisPanel>

            <AnalysisPanel
                title="Error Transitions Across Classifiers"
                description="Compare corrected, persistent, and newly introduced errors."
                icon={BarChart3}
            >
                <div className="analysis-chart tall">

                    <ResponsiveContainer width="100%" height="100%">

                        <BarChart
                            data={transitionData}
                            margin={{
                                top: 20,
                                right: 15,
                                bottom: 45,
                                left: 0,
                            }}
                        >
                            <CartesianGrid
                                stroke={CHART_COLORS.grid}
                                strokeDasharray="4 4"
                                vertical={false}
                            />

                            <XAxis
                                dataKey="name"
                                tick={CHART_TICK}
                                interval={0}
                                angle={-18}
                                textAnchor="end"
                            />

                            <YAxis tick={CHART_TICK} />

                            <Tooltip contentStyle={CHART_TOOLTIP} />

                            <Legend />

                            <Bar
                                dataKey="corrected"
                                name="Corrected"
                                stackId="errors"
                                fill={CHART_COLORS.corrected}
                            />

                            <Bar
                                dataKey="persistent"
                                name="Persistent"
                                stackId="errors"
                                fill={CHART_COLORS.persistent}
                            />

                            <Bar
                                dataKey="newErrors"
                                name="New Errors"
                                stackId="errors"
                                fill={CHART_COLORS.newErrors}
                            />

                        </BarChart>

                    </ResponsiveContainer>

                </div>

                <AnalysisNotice>
                    Each stacked bar represents images that were
                    classified incorrectly in at least one of the
                    two configurations.
                </AnalysisNotice>

            </AnalysisPanel>

            <AnalysisPanel
                title={`Per-Digit Performance — ${model.name}`}
                description="Investigate classification performance across all ten handwritten digit classes."
                icon={Activity}
            >
                <div className="analysis-controls">

                    <AnalysisSelector
                        label="Evaluation Metric"
                        value={metric}
                        options={metricOptions}
                        onChange={setMetric}
                    />

                </div>

                <div className="analysis-chart">

                    <ResponsiveContainer width="100%" height="100%">

                        <BarChart data={digitData}>

                            <CartesianGrid
                                stroke={CHART_COLORS.grid}
                                strokeDasharray="4 4"
                                vertical={false}
                            />

                            <XAxis
                                dataKey="digit"
                                tick={CHART_TICK}
                            />

                            <YAxis
                                domain={[0, 100]}
                                tick={CHART_TICK}
                                tickFormatter={value => `${value}%`}
                            />

                            <Tooltip
                                contentStyle={CHART_TOOLTIP}
                                formatter={value =>
                                    `${Number(value).toFixed(2)}%`
                                }
                            />

                            <Legend />

                            <Bar
                                dataKey="baseline"
                                name="Baseline"
                                fill={CHART_COLORS.baseline}
                                radius={[4, 4, 0, 0]}
                            />

                            <Bar
                                dataKey="optimized"
                                name="Optimized"
                                fill={CHART_COLORS.optimized}
                                radius={[4, 4, 0, 0]}
                            />

                        </BarChart>

                    </ResponsiveContainer>

                </div>
            </AnalysisPanel>

            <AnalysisPanel
                title="Shared Classification Errors"
                description="Distribution of validation images misclassified by multiple classifier variants."
                icon={BarChart3}
            >
                <div className="analysis-chart">

                    <ResponsiveContainer width="100%" height="100%">

                        <BarChart
                            data={errorData.shared_error_distribution}
                        >
                            <CartesianGrid
                                stroke={CHART_COLORS.grid}
                                strokeDasharray="4 4"
                                vertical={false}
                            />

                            <XAxis
                                dataKey="incorrect_classifiers"
                                tick={CHART_TICK}
                            />

                            <YAxis tick={CHART_TICK} />

                            <Tooltip contentStyle={CHART_TOOLTIP} />

                            <Legend />

                            <Bar
                                dataKey="baseline"
                                name="Baseline"
                                fill={CHART_COLORS.baseline}
                                radius={[4, 4, 0, 0]}
                            />

                            <Bar
                                dataKey="optimized"
                                name="Optimized"
                                fill={CHART_COLORS.optimized}
                                radius={[4, 4, 0, 0]}
                            />

                        </BarChart>

                    </ResponsiveContainer>

                </div>

                <AnalysisNotice>
                    The horizontal axis represents the number
                    of classifier variants that incorrectly
                    classified an image. Zero means every variant
                    classified it correctly. Three KNN configurations
                    are included separately, so the seven variants
                    are not seven independent classifier families.
                </AnalysisNotice>

            </AnalysisPanel>

        </div>
    );
}