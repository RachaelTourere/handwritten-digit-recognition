import { useState } from "react";

import {
    GitCompareArrows,
    Target,
    TrendingUp,
    Layers,
    Award,
    Activity,
    CheckCircle2,
    Info,
} from "lucide-react";

import {
    ScatterChart,
    Scatter,
    XAxis,
    YAxis,
    CartesianGrid,
    Tooltip,
    ResponsiveContainer,
    Cell,
    Legend,
    ZAxis,
} from "recharts";

import benchmarkData from "../../data/benchmarkResults.json";

import {
    AnalysisPanel,
    AnalysisStat,
    AnalysisNotice,
    AnalysisSelector,
    ConfigurationSelector,
} from "./AnalysisShared";

import {
    MODEL_COLORS,
    CHART_COLORS,
    CHART_TOOLTIP,
    CHART_TICK,
    formatNumber,
    formatPercent,
} from "./analysisUtils";


const OBJECTIVES = [
    {
        id: "latency",
        label: "Accuracy vs. Latency",
        xKey: "latency",
        xLabel: "Inference Latency (ms)",
        direction: "minimize",
        scale: "log",
        metrics: ["accuracy", "latency"],
        description:
            "Identify classifiers that balance recognition accuracy " +
            "with low individual inference latency.",
    },
    {
        id: "throughput",
        label: "Accuracy vs. Throughput",
        xKey: "throughput",
        xLabel: "Throughput (images/s)",
        direction: "maximize",
        scale: "log",
        metrics: ["accuracy", "throughput"],
        description:
            "Identify classifiers that balance recognition accuracy " +
            "with high batch-processing throughput.",
    },
    {
        id: "training",
        label: "Accuracy vs. Training Cost",
        xKey: "training",
        xLabel: "Training Time (seconds)",
        direction: "minimize",
        scale: "linear",
        metrics: ["accuracy", "training"],
        description:
            "Identify classifiers that balance recognition accuracy " +
            "with low recorded training cost.",
    },
    {
        id: "multi",
        label: "Multi-Objective Analysis",
        xKey: "latency",
        xLabel: "Inference Latency (ms)",
        direction: "multiple",
        scale: "log",
        metrics: [
            "accuracy",
            "latency",
            "throughput",
            "training",
        ],
        description:
            "Evaluate accuracy, latency, throughput, and training " +
            "cost simultaneously to identify non-dominated classifiers.",
    },
];


const METRIC_DIRECTIONS = {
    accuracy: "maximize",
    latency: "minimize",
    throughput: "maximize",
    training: "minimize",
};


function dominates(first, second, metrics) {
    const atLeastAsGood = metrics.every(metric => {
        if (METRIC_DIRECTIONS[metric] === "maximize") {
            return first[metric] >= second[metric];
        }

        return first[metric] <= second[metric];
    });

    const strictlyBetter = metrics.some(metric => {
        if (METRIC_DIRECTIONS[metric] === "maximize") {
            return first[metric] > second[metric];
        }

        return first[metric] < second[metric];
    });

    return atLeastAsGood && strictlyBetter;
}


function extractMeasurements(classifiers) {
    return classifiers.map(model => ({
        id: model.id,

        name: model.name,

        accuracy:
            model.measurements.accuracy.mean,

        latency:
            model.measurements
                .mean_individual_latency_milliseconds.mean,

        throughput:
            model.measurements
                .throughput_images_per_second.mean,

        training:
            model.measurements
                .training_time_seconds.mean,
    }));
}


function calculateParetoFront(models, metrics) {
    return models.filter(candidate =>
        !models.some(other =>
            other.id !== candidate.id &&
            dominates(other, candidate, metrics)
        )
    );
}


function calculateMembership(models) {
    return models.map(model => {
        const membership = {};

        OBJECTIVES.forEach(objective => {
            membership[objective.id] =
                !models.some(other =>
                    other.id !== model.id &&
                    dominates(
                        other,
                        model,
                        objective.metrics
                    )
                );
        });

        return {
            ...model,
            membership,

            membershipCount:
                Object.values(membership)
                    .filter(Boolean).length,
        };
    });
}


function formatAxisValue(value) {
    if (value > 0 && value < 0.01) {
        return value.toExponential(1);
    }

    if (value >= 1000000) {
        return `${(value / 1000000).toFixed(1)}M`;
    }

    if (value >= 1000) {
        return `${(value / 1000).toFixed(1)}K`;
    }

    return formatNumber(
        value,
        value < 1 ? 3 : 0
    );
}


function ParetoTooltip({
    active,
    payload,
}) {
    if (!active || !payload?.length) {
        return null;
    }

    const model = payload[0].payload;

    return (
        <div className="pareto-tooltip">

            <strong>{model.name}</strong>

            <span>
                Accuracy:{" "}
                {formatPercent(model.accuracy)}
            </span>

            <span>
                Latency:{" "}
                {formatNumber(model.latency, 6)} ms
            </span>

            <span>
                Throughput:{" "}
                {formatNumber(model.throughput)}
                {" images/s"}
            </span>

            <span>
                Training:{" "}
                {formatNumber(model.training, 4)} s
            </span>

            <span
                className={
                    model.isPareto
                        ? "analysis-positive"
                        : "analysis-negative"
                }
            >
                {model.isPareto
                    ? "Pareto-optimal"
                    : "Dominated"}
            </span>

        </div>
    );
}


export default function ParetoAnalysis() {
    const [configuration, setConfiguration] =
        useState("optimized");

    const [objectiveId, setObjectiveId] =
        useState("latency");

    const [selectedModelId, setSelectedModelId] =
        useState("cnn");

    const objective = OBJECTIVES.find(
        item => item.id === objectiveId
    );

    const models = extractMeasurements(
        benchmarkData.configurations[
            configuration
        ].classifiers
    );

    const baselineModels = extractMeasurements(
        benchmarkData.configurations
            .baseline.classifiers
    );

    const optimizedModels = extractMeasurements(
        benchmarkData.configurations
            .optimized.classifiers
    );

    const paretoFront = calculateParetoFront(
        models,
        objective.metrics
    );

    const paretoIds = new Set(
        paretoFront.map(model => model.id)
    );

    const chartData = models.map(model => ({
        ...model,

        x: model[objective.xKey],

        y: model.accuracy * 100,

        isPareto: paretoIds.has(model.id),
    }));

    const optimalPoints = chartData.filter(
        model => model.isPareto
    );

    const dominatedPoints = chartData.filter(
        model => !model.isPareto
    );

    const membership = calculateMembership(models);

    const baselineMembership =
        calculateMembership(baselineModels);

    const optimizedMembership =
        calculateMembership(optimizedModels);

    const selectedModel = models.find(
        model => model.id === selectedModelId
    );

    const dominatingModels = models.filter(
        model =>
            model.id !== selectedModelId &&
            dominates(
                model,
                selectedModel,
                objective.metrics
            )
    );

    const dominatedBySelected = models.filter(
        model =>
            model.id !== selectedModelId &&
            dominates(
                selectedModel,
                model,
                objective.metrics
            )
    );

    const allObjectiveMembers = membership.filter(
        model =>
            model.membershipCount ===
            OBJECTIVES.length
    );

    const xMinimum = Math.min(
        ...chartData.map(model => model.x)
    );

    const xMaximum = Math.max(
        ...chartData.map(model => model.x)
    );

    const xDomain =
        objective.scale === "log"
            ? [
                Math.pow(
                    10,
                    Math.floor(Math.log10(xMinimum))
                ),

                Math.pow(
                    10,
                    Math.ceil(Math.log10(xMaximum))
                ),
            ]
            : [0, "auto"];

    const accuracyMinimum = Math.min(
        ...chartData.map(model => model.y)
    );

    const yMinimum = Math.max(
        0,
        Math.floor(accuracyMinimum / 10) * 10 - 5
    );

    return (
        <div className="analysis-section">

            {/* Pareto overview */}

            <AnalysisPanel
                title="Multi-Objective Performance Laboratory"
                description="Investigate classifier trade-offs using Pareto dominance and computational performance measurements."
                icon={GitCompareArrows}
            >
                <div className="analysis-controls">

                    <ConfigurationSelector
                        value={configuration}
                        onChange={setConfiguration}
                    />

                    <AnalysisSelector
                        label="Optimization Objectives"
                        value={objectiveId}
                        options={OBJECTIVES}
                        onChange={setObjectiveId}
                    />

                </div>

                <div className="analysis-stat-grid four">

                    <AnalysisStat
                        label="Evaluated Variants"
                        value={models.length}
                        icon={Layers}
                    />

                    <AnalysisStat
                        label="Pareto-Optimal"
                        value={paretoFront.length}
                        description="Non-dominated classifiers"
                        icon={Award}
                        color="#34d399"
                        index={1}
                    />

                    <AnalysisStat
                        label="Dominated"
                        value={
                            models.length -
                            paretoFront.length
                        }
                        description="Outperformed on selected objectives"
                        icon={Activity}
                        color="#fb7185"
                        index={2}
                    />

                    <AnalysisStat
                        label="Active Objectives"
                        value={objective.metrics.length}
                        icon={Target}
                        color="#818cf8"
                        index={3}
                    />

                </div>

                <AnalysisNotice>
                    Pareto-optimality does not identify a single
                    universally superior classifier. It identifies
                    models that cannot be improved upon across all
                    selected objectives simultaneously by another
                    evaluated classifier.
                </AnalysisNotice>

            </AnalysisPanel>


            {/* Interactive Pareto scatter plot */}

            <AnalysisPanel
                title={objective.label}
                description={objective.description}
                icon={TrendingUp}
            >
                <div className="pareto-direction-banner">

                    <div>

                        <span>ACCURACY</span>

                        <strong>Higher is better ↑</strong>

                    </div>

                    <div>

                        <span>COMPUTATIONAL OBJECTIVE</span>

                        <strong>
                            {objective.direction === "maximize"
                                ? "Higher is better →"
                                : objective.direction === "minimize"
                                    ? "← Lower is better"
                                    : "Multiple optimization directions"}
                        </strong>

                    </div>

                </div>

                <div className="analysis-chart extra-tall">

                    <ResponsiveContainer
                        width="100%"
                        height="100%"
                    >
                        <ScatterChart
                            margin={{
                                top: 30,
                                right: 30,
                                bottom: 40,
                                left: 20,
                            }}
                        >
                            <CartesianGrid
                                stroke={CHART_COLORS.grid}
                                strokeDasharray="4 4"
                            />

                            <XAxis
                                type="number"
                                dataKey="x"
                                name={objective.xLabel}
                                scale={objective.scale}
                                domain={xDomain}
                                allowDataOverflow={
                                    objective.scale === "log"
                                }
                                tick={CHART_TICK}
                                tickFormatter={formatAxisValue}
                                label={{
                                    value: objective.xLabel,
                                    position: "insideBottom",
                                    offset: -20,
                                    fill: CHART_COLORS.muted,
                                }}
                            />

                            <YAxis
                                type="number"
                                dataKey="y"
                                name="Validation Accuracy"
                                domain={[yMinimum, 100]}
                                tick={CHART_TICK}
                                tickFormatter={
                                    value => `${value}%`
                                }
                                label={{
                                    value: "Validation Accuracy",
                                    angle: -90,
                                    position: "insideLeft",
                                    fill: CHART_COLORS.muted,
                                }}
                            />

                            <ZAxis
                                range={[180, 180]}
                            />

                            <Tooltip
                                content={<ParetoTooltip />}
                                contentStyle={CHART_TOOLTIP}
                            />

                            <Legend
                                verticalAlign="top"
                                height={40}
                            />

                            <Scatter
                                name="Dominated Classifiers"
                                data={dominatedPoints}
                                fill="#766781"
                                shape="circle"
                                animationDuration={650}
                            >
                                {dominatedPoints.map(model => (
                                    <Cell
                                        key={model.id}
                                        fill={
                                            MODEL_COLORS[model.id]
                                        }
                                        fillOpacity={0.35}
                                        stroke="#766781"
                                        strokeWidth={1}
                                    />
                                ))}
                            </Scatter>

                            <Scatter
                                name="Pareto-Optimal Classifiers"
                                data={optimalPoints}
                                fill="#34d399"
                                shape="diamond"
                                animationDuration={850}
                            >
                                {optimalPoints.map(model => (
                                    <Cell
                                        key={model.id}
                                        fill={
                                            MODEL_COLORS[model.id]
                                        }
                                        stroke="#34d399"
                                        strokeWidth={2}
                                    />
                                ))}
                            </Scatter>

                        </ScatterChart>

                    </ResponsiveContainer>

                </div>

                <div className="pareto-model-legend">

                    {models.map(model => (
                        <button
                            type="button"
                            key={model.id}
                            className={
                                `pareto-model-chip ${
                                    selectedModelId === model.id
                                        ? "selected"
                                        : ""
                                }`
                            }
                            aria-pressed={
                                selectedModelId === model.id
                            }
                            onClick={() =>
                                setSelectedModelId(model.id)
                            }
                        >
                            <i
                                style={{
                                    background:
                                        MODEL_COLORS[model.id],
                                }}
                            />

                            {model.name}

                            {paretoIds.has(model.id) && (
                                <CheckCircle2 size={14} />
                            )}

                        </button>
                    ))}

                </div>

                {objectiveId === "multi" && (
                    <AnalysisNotice>
                        This scatter plot displays accuracy and
                        latency for visualization purposes.
                        Pareto membership is calculated using
                        all four objectives, including throughput
                        and training time.
                    </AnalysisNotice>
                )}

                {objectiveId === "training" && (
                    <AnalysisNotice>
                        Training time uses a linear scale because
                        KNN has zero recorded separate training time.
                        This does not account for all memory and
                        data preparation requirements.
                    </AnalysisNotice>
                )}

            </AnalysisPanel>


            {/* Selected classifier investigation */}

            <AnalysisPanel
                title="Classifier Dominance Investigation"
                description="Explore which classifiers dominate or are dominated by the selected model."
                icon={Target}
            >
                <div className="analysis-controls">

                    <AnalysisSelector
                        label="Investigate Classifier"
                        value={selectedModelId}
                        options={models}
                        onChange={setSelectedModelId}
                    />

                </div>

                <div className="pareto-selected-model">

                    <div
                        className="pareto-model-symbol"
                        style={{
                            "--model-color":
                                MODEL_COLORS[selectedModelId],
                        }}
                    >
                        <Target size={30} />
                    </div>

                    <div>

                        <span>SELECTED CLASSIFIER</span>

                        <h3>{selectedModel.name}</h3>

                    </div>

                    <span
                        className={
                            `pareto-status ${
                                paretoIds.has(selectedModelId)
                                    ? "optimal"
                                    : "dominated"
                            }`
                        }
                    >
                        {paretoIds.has(selectedModelId)
                            ? "Pareto-optimal"
                            : "Dominated"}
                    </span>

                </div>

                <div className="analysis-stat-grid four">

                    <AnalysisStat
                        label="Validation Accuracy"
                        value={formatPercent(
                            selectedModel.accuracy
                        )}
                    />

                    <AnalysisStat
                        label="Inference Latency"
                        value={
                            `${formatNumber(
                                selectedModel.latency,
                                6
                            )} ms`
                        }
                        color="#34d399"
                    />

                    <AnalysisStat
                        label="Batch Throughput"
                        value={formatNumber(
                            selectedModel.throughput
                        )}
                        description="Images per second"
                        color="#ec4899"
                    />

                    <AnalysisStat
                        label="Training Time"
                        value={
                            `${formatNumber(
                                selectedModel.training,
                                4
                            )} s`
                        }
                        color="#818cf8"
                    />

                </div>

                <div className="pareto-dominance-grid">

                    <div className="pareto-dominance-card">

                        <h3>
                            Dominated By
                            <span>
                                {dominatingModels.length}
                            </span>
                        </h3>

                        {dominatingModels.length === 0 ? (
                            <p>
                                No evaluated classifier dominates
                                this model across the selected
                                objectives.
                            </p>
                        ) : (
                            <div className="pareto-dominance-list">

                                {dominatingModels.map(model => (
                                    <div key={model.id}>

                                        <i
                                            style={{
                                                background:
                                                    MODEL_COLORS[
                                                        model.id
                                                    ],
                                            }}
                                        />

                                        {model.name}

                                    </div>
                                ))}

                            </div>
                        )}

                    </div>

                    <div className="pareto-dominance-card">

                        <h3>
                            Dominates
                            <span>
                                {dominatedBySelected.length}
                            </span>
                        </h3>

                        {dominatedBySelected.length === 0 ? (
                            <p>
                                This model does not dominate
                                another evaluated classifier
                                across the selected objectives.
                            </p>
                        ) : (
                            <div className="pareto-dominance-list">

                                {dominatedBySelected.map(model => (
                                    <div key={model.id}>

                                        <i
                                            style={{
                                                background:
                                                    MODEL_COLORS[
                                                        model.id
                                                    ],
                                            }}
                                        />

                                        {model.name}

                                    </div>
                                ))}

                            </div>
                        )}

                    </div>

                </div>

            </AnalysisPanel>


            {/* Pareto membership matrix */}

            <AnalysisPanel
                title="Pareto Membership Matrix"
                description="Determine which classifiers remain non-dominated across different objective combinations."
                icon={Layers}
            >
                <div className="research-table-wrapper">

                    <table className="research-table">

                        <thead>

                            <tr>

                                <th>Classifier</th>

                                <th>Accuracy / Latency</th>

                                <th>Accuracy / Throughput</th>

                                <th>Accuracy / Training</th>

                                <th>Multi-Objective</th>

                                <th>Membership</th>

                            </tr>

                        </thead>

                        <tbody>

                            {membership.map(model => (
                                <tr key={model.id}>

                                    <td>

                                        <span
                                            className="research-model-dot"
                                            style={{
                                                background:
                                                    MODEL_COLORS[
                                                        model.id
                                                    ],
                                            }}
                                        />

                                        {model.name}

                                    </td>

                                    {OBJECTIVES.map(item => (
                                        <td key={item.id}>

                                            <span
                                                className={
                                                    `pareto-membership-badge ${
                                                        model.membership[item.id]
                                                            ? "optimal"
                                                            : "dominated"
                                                    }`
                                                }
                                            >
                                                {model.membership[item.id]
                                                    ? "Optimal"
                                                    : "Dominated"}
                                            </span>

                                        </td>
                                    ))}

                                    <td>

                                        <strong>
                                            {model.membershipCount}/
                                            {OBJECTIVES.length}
                                        </strong>

                                    </td>

                                </tr>
                            ))}

                        </tbody>

                    </table>

                </div>

                <AnalysisNotice>
                    Membership counts summarize the number of
                    evaluated objective combinations in which a
                    classifier is Pareto-optimal. They are not
                    accuracy scores or universal model rankings.
                </AnalysisNotice>

            </AnalysisPanel>


            {/* Baseline and optimized comparison */}

            <AnalysisPanel
                title="Optimization Impact on Pareto Membership"
                description="Compare how training configuration adjustments affected computational trade-offs."
                icon={GitCompareArrows}
            >
                <div className="research-table-wrapper">

                    <table className="research-table">

                        <thead>

                            <tr>

                                <th>Classifier</th>

                                <th>Baseline Membership</th>

                                <th>Optimized Membership</th>

                                <th>Change</th>

                            </tr>

                        </thead>

                        <tbody>

                            {baselineMembership.map(baseline => {
                                const optimized =
                                    optimizedMembership.find(
                                        model =>
                                            model.id === baseline.id
                                    );

                                const change =
                                    optimized.membershipCount -
                                    baseline.membershipCount;

                                return (
                                    <tr key={baseline.id}>

                                        <td>

                                            <span
                                                className="research-model-dot"
                                                style={{
                                                    background:
                                                        MODEL_COLORS[
                                                            baseline.id
                                                        ],
                                                }}
                                            />

                                            {baseline.name}

                                        </td>

                                        <td>
                                            {baseline.membershipCount}/4
                                        </td>

                                        <td>
                                            {optimized.membershipCount}/4
                                        </td>

                                        <td
                                            className={
                                                change > 0
                                                    ? "analysis-positive"
                                                    : change < 0
                                                        ? "analysis-negative"
                                                        : ""
                                            }
                                        >
                                            {change > 0 ? "+" : ""}
                                            {change}
                                        </td>

                                    </tr>
                                );
                            })}

                        </tbody>

                    </table>

                </div>

            </AnalysisPanel>


            {/* Research interpretation */}

            <AnalysisPanel
                title="Pareto Research Findings"
                icon={Award}
            >
                <div className="analysis-findings-grid">

                    <div className="analysis-finding">

                        <span>01 — PERFORMANCE TRADE-OFFS</span>

                        <h3>No Universal Best Model</h3>

                        <p>
                            Classifier selection depends on
                            application requirements. Higher
                            accuracy may require greater training
                            cost or increased inference latency.
                        </p>

                    </div>

                    <div className="analysis-finding">

                        <span>02 — NON-DOMINATED MODELS</span>

                        <h3>
                            {paretoFront.length} Pareto-Optimal Variants
                        </h3>

                        <p>
                            The selected objective combination
                            identifies{" "}
                            {paretoFront
                                .map(model => model.name)
                                .join(", ")}{" "}
                            as non-dominated within the evaluated
                            classifier set.
                        </p>

                    </div>

                    <div className="analysis-finding">

                        <span>03 — OBJECTIVE MEMBERSHIP</span>

                        <h3>Consistent Pareto Performance</h3>

                        <p>
                            {allObjectiveMembers.length > 0
                                ? (
                                    allObjectiveMembers
                                        .map(model => model.name)
                                        .join(", ") +
                                    " achieved Pareto membership " +
                                    "across all four evaluated " +
                                    "objective combinations."
                                )
                                : (
                                    "No classifier achieved Pareto " +
                                    "membership across all four " +
                                    "evaluated objective combinations."
                                )}
                        </p>

                    </div>

                    <div className="analysis-finding">

                        <span>04 — EXPERIMENTAL SCOPE</span>

                        <h3>Relative Performance Evaluation</h3>

                        <p>
                            Pareto membership is relative to the
                            evaluated models, dataset, configurations,
                            and recorded computational measurements.
                            Additional classifiers or experimental
                            conditions could change the results.
                        </p>

                    </div>

                </div>

                <AnalysisNotice warning>
                    Dominance is calculated using benchmark mean
                    measurements without incorporating statistical
                    uncertainty. Small timing differences may
                    reflect measurement variability rather than
                    meaningful computational advantages.
                </AnalysisNotice>

            </AnalysisPanel>


            {/* Methodology */}

            <AnalysisPanel
                title="Pareto Dominance Methodology"
                icon={Info}
            >
                <div className="analysis-findings-grid">

                    <div className="analysis-finding">

                        <span>MAXIMIZATION OBJECTIVES</span>

                        <h3>Accuracy and Throughput</h3>

                        <p>
                            Higher validation accuracy and higher
                            batch-processing throughput are treated
                            as preferred performance measurements.
                        </p>

                    </div>

                    <div className="analysis-finding">

                        <span>MINIMIZATION OBJECTIVES</span>

                        <h3>Latency and Training Cost</h3>

                        <p>
                            Lower individual inference latency and
                            lower recorded training time are treated
                            as preferred computational measurements.
                        </p>

                    </div>

                    <div className="analysis-finding">

                        <span>DOMINANCE CONDITION</span>

                        <h3>Non-Inferiority</h3>

                        <p>
                            A dominating classifier must perform
                            at least as well as another classifier
                            across every selected objective.
                        </p>

                    </div>

                    <div className="analysis-finding">

                        <span>STRICT IMPROVEMENT</span>

                        <h3>At Least One Better Objective</h3>

                        <p>
                            A dominating classifier must also
                            perform strictly better in at least
                            one selected objective. Identical
                            measurements do not establish dominance.
                        </p>

                    </div>

                </div>

            </AnalysisPanel>

        </div>
    );
}