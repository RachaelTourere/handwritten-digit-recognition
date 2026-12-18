import { TrendingUp, Target, CheckCircle2, BarChart3 } from "lucide-react";

import {
    BarChart,
    Bar,
    XAxis,
    YAxis,
    CartesianGrid,
    Tooltip,
    Legend,
    ResponsiveContainer,
    Cell,
} from "recharts";

import optimizationData from "../../data/optimizationResults.json";

import {
    AnalysisPanel,
    AnalysisStat,
    AnalysisNotice,
} from "./AnalysisShared";

import {
    CHART_COLORS,
    CHART_TOOLTIP,
    CHART_TICK,
    MODEL_COLORS,
    formatPercent,
    formatGain,
    formatNumber,
} from "./analysisUtils";

export default function OptimizationAnalysis() {
    const models = optimizationData.classifiers;

    const ranked = [...models].sort(
        (a, b) =>
            b.accuracy_gain_percentage_points -
            a.accuracy_gain_percentage_points
    );

    const best = ranked[0];

    const chartData = models.map(model => ({
        ...model,
        baseline: model.baseline_accuracy * 100,
        optimized: model.optimized_accuracy * 100,
    }));

    const improvedCount = models.filter(
        model => model.accuracy_gain_percentage_points > 0
    ).length;

    return (
        <div className="analysis-section">

            <div className="analysis-stat-grid three">

                <AnalysisStat
                    label="Largest Accuracy Gain"
                    value={formatGain(
                        best.accuracy_gain_percentage_points
                    )}
                    description={best.name}
                    icon={TrendingUp}
                    color="#34d399"
                />

                <AnalysisStat
                    label="Optimized CNN Accuracy"
                    value={formatPercent(
                        models.find(model => model.id === "cnn")
                            .optimized_accuracy
                    )}
                    description="Quick validation experiment"
                    icon={Target}
                    color="#a855f7"
                    index={1}
                />

                <AnalysisStat
                    label="Improved Classifier Variants"
                    value={`${improvedCount}/${models.length}`}
                    description="Across both configurations"
                    icon={CheckCircle2}
                    color="#ec4899"
                    index={2}
                />

            </div>

            <AnalysisPanel
                title="Baseline vs. Optimized Performance"
                description="Validation accuracy before and after adjustments to training configurations."
                icon={BarChart3}
            >
                <div className="analysis-chart tall">

                    <ResponsiveContainer width="100%" height="100%">

                        <BarChart
                            data={chartData}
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
                                radius={[5, 5, 0, 0]}
                                animationDuration={750}
                            />

                            <Bar
                                dataKey="optimized"
                                name="Optimized"
                                fill={CHART_COLORS.optimized}
                                radius={[5, 5, 0, 0]}
                                animationDuration={900}
                            />

                        </BarChart>

                    </ResponsiveContainer>

                </div>

                <AnalysisNotice>
                    Both configurations use 5,000 training images
                    and 1,000 validation images. These results are
                    separate from the development-mode experiments.
                </AnalysisNotice>

            </AnalysisPanel>

            <AnalysisPanel
                title="Accuracy Improvement Ranking"
                description="Absolute accuracy improvements measured in percentage points."
                icon={TrendingUp}
            >
                <div className="analysis-chart tall">

                    <ResponsiveContainer width="100%" height="100%">

                        <BarChart
                            data={ranked}
                            layout="vertical"
                            margin={{
                                top: 15,
                                right: 25,
                                bottom: 10,
                                left: 15,
                            }}
                        >
                            <CartesianGrid
                                stroke={CHART_COLORS.grid}
                                strokeDasharray="4 4"
                                horizontal={false}
                            />

                            <XAxis
                                type="number"
                                tick={CHART_TICK}
                                tickFormatter={value => `${value} pp`}
                            />

                            <YAxis
                                type="category"
                                dataKey="name"
                                width={115}
                                tick={CHART_TICK}
                            />

                            <Tooltip
                                contentStyle={CHART_TOOLTIP}
                                formatter={value =>
                                    formatGain(Number(value))
                                }
                            />

                            <Bar
                                dataKey="accuracy_gain_percentage_points"
                                name="Accuracy Gain"
                                radius={[0, 5, 5, 0]}
                                animationDuration={850}
                            >
                                {ranked.map(model => (
                                    <Cell
                                        key={model.id}
                                        fill={MODEL_COLORS[model.id]}
                                    />
                                ))}
                            </Bar>

                        </BarChart>

                    </ResponsiveContainer>

                </div>
            </AnalysisPanel>

            <AnalysisPanel
                title="Optimization Results"
                description="Detailed accuracy and classification error measurements."
                icon={Target}
            >
                <div className="research-table-wrapper">

                    <table className="research-table">

                        <thead>
                            <tr>
                                <th>Classifier</th>
                                <th>Baseline</th>
                                <th>Optimized</th>
                                <th>Accuracy Gain</th>
                                <th>Errors Removed</th>
                                <th>Error Reduction</th>
                            </tr>
                        </thead>

                        <tbody>
                            {ranked.map(model => (
                                <tr key={model.id}>

                                    <td>
                                        <span
                                            className="research-model-dot"
                                            style={{
                                                background:
                                                    MODEL_COLORS[model.id],
                                            }}
                                        />

                                        {model.name}
                                    </td>

                                    <td>
                                        {formatPercent(
                                            model.baseline_accuracy
                                        )}
                                    </td>

                                    <td>
                                        {formatPercent(
                                            model.optimized_accuracy
                                        )}
                                    </td>

                                    <td
                                        className={
                                            model.accuracy_gain_percentage_points > 0
                                                ? "analysis-positive"
                                                : ""
                                        }
                                    >
                                        {formatGain(
                                            model.accuracy_gain_percentage_points
                                        )}
                                    </td>

                                    <td>
                                        {formatNumber(
                                            model.net_errors_removed
                                        )}
                                    </td>

                                    <td>
                                        {model.relative_error_reduction_percent === null
                                            ? "N/A"
                                            : `${model.relative_error_reduction_percent.toFixed(2)}%`}
                                    </td>

                                </tr>
                            ))}
                        </tbody>

                    </table>

                </div>

                <AnalysisNotice warning>
                    Multiple training settings were changed together.
                    These experiments demonstrate the combined effect
                    of configuration adjustments rather than isolating
                    the contribution of an individual hyperparameter.
                </AnalysisNotice>

            </AnalysisPanel>

            <AnalysisPanel
                title="Research Findings"
                icon={TrendingUp}
            >
                <div className="analysis-findings-grid">

                    <div className="analysis-finding">
                        <span>01 — CONVOLUTIONAL LEARNING</span>
                        <h3>Largest Performance Improvement</h3>
                        <p>
                            CNN validation accuracy increased from
                            53.90% to 97.60%, demonstrating the
                            importance of appropriate neural network
                            training configurations.
                        </p>
                    </div>

                    <div className="analysis-finding">
                        <span>02 — LINEAR OPTIMIZATION</span>
                        <h3>Improved Parameter Learning</h3>
                        <p>
                            The linear classifier gained 35.90
                            percentage points following adjustments
                            to its learning rate and training budget.
                        </p>
                    </div>

                    <div className="analysis-finding">
                        <span>03 — NONLINEAR LEARNING</span>
                        <h3>Stronger MLP Performance</h3>
                        <p>
                            The MLP improved from 74.10% to 94.10%,
                            approaching the performance of the
                            distance-based classifiers.
                        </p>
                    </div>

                    <div className="analysis-finding">
                        <span>04 — CLASSICAL BASELINES</span>
                        <h3>Consistent Reference Models</h3>
                        <p>
                            KNN and Naive Bayes retained their
                            original configurations and produced
                            unchanged validation accuracy.
                        </p>
                    </div>

                </div>
            </AnalysisPanel>

        </div>
    );
}