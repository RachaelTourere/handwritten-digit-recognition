import { useState } from "react";

import {
    Timer,
    Zap,
    Activity,
    Target,
    Cpu,
    BarChart3,
    FlaskConical,
    Layers,
} from "lucide-react";

import {
    BarChart,
    Bar,
    XAxis,
    YAxis,
    CartesianGrid,
    Tooltip,
    ResponsiveContainer,
    Cell,
    ErrorBar,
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


const METRICS = [
    {
        id: "accuracy",
        label: "Validation Accuracy",
        unit: "%",
        multiplier: 100,
        digits: 2,
        higherIsBetter: true,
        description:
            "Mean classification accuracy across repeated trials.",
    },
    {
        id: "training_time_seconds",
        label: "Training Time",
        unit: "s",
        multiplier: 1,
        digits: 4,
        higherIsBetter: false,
        description:
            "Mean time required to prepare or train each classifier.",
    },
    {
        id: "batch_prediction_time_seconds",
        label: "Batch Prediction Time",
        unit: "s",
        multiplier: 1,
        digits: 6,
        higherIsBetter: false,
        description:
            "Mean time required to classify the complete validation batch.",
    },
    {
        id: "throughput_images_per_second",
        label: "Prediction Throughput",
        unit: "images/s",
        multiplier: 1,
        digits: 2,
        higherIsBetter: true,
        description:
            "Mean number of images classified per second during batch prediction.",
    },
    {
        id: "mean_individual_latency_milliseconds",
        label: "Individual Inference Latency",
        unit: "ms",
        multiplier: 1,
        digits: 6,
        higherIsBetter: false,
        description:
            "Mean individual prediction latency across benchmark trials.",
    },
];


function formatMeasurement(value, metric) {
    if (value === null || value === undefined) {
        return "N/A";
    }

    const formatted = formatNumber(
        value * metric.multiplier,
        metric.digits
    );

    return metric.unit === "%"
        ? `${formatted}%`
        : `${formatted} ${metric.unit}`;
}


function calculateCV(statistics) {
    if (
        statistics.mean === 0 ||
        statistics.standard_deviation === null ||
        statistics.standard_deviation === undefined
    ) {
        return null;
    }

    return (
        statistics.standard_deviation /
        Math.abs(statistics.mean)
    );
}


export default function BenchmarkAnalysis() {
    const [configuration, setConfiguration] =
        useState("optimized");

    const [metricId, setMetricId] = useState(
        "mean_individual_latency_milliseconds"
    );

    const [scale, setScale] = useState("linear");

    const [showErrorBars, setShowErrorBars] =
        useState(true);

    const experiment =
        benchmarkData.configurations[configuration];

    const models = experiment.classifiers;

    const metric = METRICS.find(
        item => item.id === metricId
    );

    const ranked = [...models].sort((a, b) => {
        const first = a.measurements[metricId].mean;
        const second = b.measurements[metricId].mean;

        return metric.higherIsBetter
            ? second - first
            : first - second;
    });

    const bestModel = ranked[0];

    const bestAccuracy = [...models].sort(
        (a, b) =>
            b.measurements.accuracy.mean -
            a.measurements.accuracy.mean
    )[0];

    const fastestModel = [...models].sort(
        (a, b) =>
            a.measurements
                .mean_individual_latency_milliseconds.mean -
            b.measurements
                .mean_individual_latency_milliseconds.mean
    )[0];

    const highestThroughput = [...models].sort(
        (a, b) =>
            b.measurements
                .throughput_images_per_second.mean -
            a.measurements
                .throughput_images_per_second.mean
    )[0];

    const chartData = ranked.map(model => {
        const statistics = model.measurements[metricId];

        return {
            id: model.id,
            name: model.name,

            mean:
                statistics.mean * metric.multiplier,

            deviation:
                (statistics.standard_deviation ?? 0) *
                metric.multiplier,
        };
    });

    const hasZeroValues = chartData.some(
        item => item.mean <= 0
    );

    const canUseLogScale =
        !hasZeroValues && metricId !== "accuracy";

    const effectiveScale =
        canUseLogScale ? scale : "linear";

    const displayErrorBars =
        showErrorBars && effectiveScale === "linear";

    const chartMinimum = Math.min(
        ...chartData.map(item => item.mean)
    );

    const chartMaximum = Math.max(
        ...chartData.map(item => item.mean)
    );

    const logMinimum =
        chartMinimum > 0
            ? Math.pow(
                10,
                Math.floor(Math.log10(chartMinimum))
            )
            : 0.000001;

    const logMaximum =
        chartMaximum > 0
            ? Math.pow(
                10,
                Math.ceil(Math.log10(chartMaximum))
            )
            : 1;

    function changeMetric(value) {
        setMetricId(value);
        setScale("linear");
    }

    return (
        <div className="analysis-section">

            {/* Benchmark overview */}

            <AnalysisPanel
                title="Computational Performance Laboratory"
                description="Investigate computational efficiency using repeated, controlled benchmark trials."
                icon={Cpu}
            >
                <div className="analysis-controls">

                    <ConfigurationSelector
                        value={configuration}
                        onChange={setConfiguration}
                    />

                </div>

                <div className="analysis-stat-grid four">

                    <AnalysisStat
                        label="Highest Validation Accuracy"
                        value={formatPercent(
                            bestAccuracy.measurements
                                .accuracy.mean
                        )}
                        description={bestAccuracy.name}
                        icon={Target}
                        color="#a855f7"
                    />

                    <AnalysisStat
                        label="Lowest Inference Latency"
                        value={`${
                            formatNumber(
                                fastestModel.measurements
                                    .mean_individual_latency_milliseconds.mean,
                                4
                            )
                        } ms`}
                        description={fastestModel.name}
                        icon={Timer}
                        color="#34d399"
                        index={1}
                    />

                    <AnalysisStat
                        label="Highest Batch Throughput"
                        value={formatNumber(
                            highestThroughput.measurements
                                .throughput_images_per_second.mean
                        )}
                        description={
                            `${highestThroughput.name} · images/s`
                        }
                        icon={Zap}
                        color="#ec4899"
                        index={2}
                    />

                    <AnalysisStat
                        label="Trials per Classifier"
                        value={experiment.trial_count}
                        description="Repeated measurements"
                        icon={FlaskConical}
                        color="#818cf8"
                        index={3}
                    />

                </div>

                <AnalysisNotice>
                    These benchmarks measure classifier computation,
                    excluding image preprocessing, HTTP requests,
                    network transmission, and frontend rendering.
                    They should not be interpreted as end-to-end
                    application response times.
                </AnalysisNotice>

            </AnalysisPanel>


            {/* Interactive benchmark chart */}

            <AnalysisPanel
                title="Interactive Performance Comparison"
                description={metric.description}
                icon={BarChart3}
            >
                <div className="analysis-controls">

                    <AnalysisSelector
                        label="Computational Metric"
                        value={metricId}
                        options={METRICS}
                        onChange={changeMetric}
                    />

                    <AnalysisSelector
                        label="Chart Scale"
                        value={effectiveScale}
                        options={
                            canUseLogScale
                                ? [
                                    {
                                        id: "linear",
                                        label: "Linear",
                                    },
                                    {
                                        id: "log",
                                        label: "Logarithmic",
                                    },
                                ]
                                : [
                                    {
                                        id: "linear",
                                        label: "Linear",
                                    },
                                ]
                        }
                        onChange={setScale}
                    />

                    <label className="analysis-checkbox">

                        <input
                            type="checkbox"
                            checked={displayErrorBars}
                            disabled={
                                effectiveScale === "log"
                            }
                            onChange={event =>
                                setShowErrorBars(
                                    event.target.checked
                                )
                            }
                        />

                        Show standard deviation

                    </label>

                </div>

                <div className="analysis-stat-grid three">

                    <AnalysisStat
                        label="Best Mean Performance"
                        value={formatMeasurement(
                            bestModel.measurements[metricId].mean,
                            metric
                        )}
                        description={bestModel.name}
                        color="#34d399"
                    />

                    <AnalysisStat
                        label="Optimization Direction"
                        value={
                            metric.higherIsBetter
                                ? "Higher"
                                : "Lower"
                        }
                        description="Preferred metric value"
                        color="#818cf8"
                    />

                    <AnalysisStat
                        label="Measurement Scale"
                        value={
                            effectiveScale === "log"
                                ? "Logarithmic"
                                : "Linear"
                        }
                        description={metric.unit}
                        color="#ec4899"
                    />

                </div>

                <div className="analysis-chart tall">

                    <ResponsiveContainer
                        width="100%"
                        height="100%"
                    >
                        <BarChart
                            data={chartData}
                            margin={{
                                top: 25,
                                right: 25,
                                bottom: 45,
                                left: 20,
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
                                scale={effectiveScale}
                                domain={
                                    effectiveScale === "log"
                                        ? [
                                            logMinimum,
                                            logMaximum === logMinimum
                                                ? logMaximum * 10
                                                : logMaximum,
                                        ]
                                        : [0, "auto"]
                                }
                                allowDataOverflow={
                                    effectiveScale === "log"
                                }
                                tick={CHART_TICK}
                                tickFormatter={value => {
                                    if (metricId === "accuracy") {
                                        return `${value}%`;
                                    }

                                    if (
                                        value > 0 &&
                                        value < 0.01
                                    ) {
                                        return value.toExponential(1);
                                    }

                                    return formatNumber(
                                        value,
                                        value < 1 ? 3 : 0
                                    );
                                }}
                            />

                            <Tooltip
                                contentStyle={CHART_TOOLTIP}
                                formatter={value =>
                                    `${formatNumber(
                                        Number(value),
                                        metric.digits
                                    )} ${metric.unit}`
                                }
                            />

                            <Bar
                                dataKey="mean"
                                name={metric.label}
                                radius={[5, 5, 0, 0]}
                                animationDuration={850}
                            >
                                {chartData.map(model => (
                                    <Cell
                                        key={model.id}
                                        fill={
                                            MODEL_COLORS[model.id]
                                        }
                                    />
                                ))}

                                {displayErrorBars && (
                                    <ErrorBar
                                        dataKey="deviation"
                                        width={5}
                                        stroke="#f5f3ff"
                                        strokeWidth={1.5}
                                    />
                                )}

                            </Bar>

                        </BarChart>

                    </ResponsiveContainer>

                </div>

                <AnalysisNotice>
                    {effectiveScale === "log"
                        ? (
                            "A logarithmic scale makes measurements " +
                            "with large differences in magnitude easier " +
                            "to compare. Error bars are hidden in this " +
                            "view but remain available in the statistics table."
                        )
                        : (
                            "Error bars represent one sample standard " +
                            "deviation above and below the mean. They " +
                            "describe observed measurement variability, " +
                            "not confidence intervals."
                        )}
                </AnalysisNotice>

                {hasZeroValues && (
                    <AnalysisNotice>
                        Logarithmic scaling is unavailable for
                        this metric because at least one recorded
                        measurement is zero.
                    </AnalysisNotice>
                )}

            </AnalysisPanel>


            {/* Detailed statistical results */}

            <AnalysisPanel
                title="Statistical Benchmark Results"
                description={`Detailed repeated-trial statistics for ${metric.label.toLowerCase()}.`}
                icon={Activity}
            >
                <div className="research-table-wrapper">

                    <table className="research-table">

                        <thead>
                            <tr>
                                <th>Classifier</th>
                                <th>Mean</th>
                                <th>Median</th>
                                <th>Std. Deviation</th>
                                <th>Minimum</th>
                                <th>Maximum</th>
                                <th>CV</th>
                                <th>Trials</th>
                            </tr>
                        </thead>

                        <tbody>

                            {ranked.map(model => {
                                const statistics =
                                    model.measurements[metricId];

                                return (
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

                                        <td
                                            className={
                                                model.id === bestModel.id
                                                    ? "analysis-positive"
                                                    : ""
                                            }
                                        >
                                            {formatMeasurement(
                                                statistics.mean,
                                                metric
                                            )}
                                        </td>

                                        <td>
                                            {formatMeasurement(
                                                statistics.median,
                                                metric
                                            )}
                                        </td>

                                        <td>
                                            {formatMeasurement(
                                                statistics.standard_deviation,
                                                metric
                                            )}
                                        </td>

                                        <td>
                                            {formatMeasurement(
                                                statistics.minimum,
                                                metric
                                            )}
                                        </td>

                                        <td>
                                            {formatMeasurement(
                                                statistics.maximum,
                                                metric
                                            )}
                                        </td>

                                        <td>
                                            {formatPercent(
                                                calculateCV(statistics)
                                            )}
                                        </td>

                                        <td>
                                            {statistics.count}
                                        </td>

                                    </tr>
                                );
                            })}

                        </tbody>

                    </table>

                </div>

                <AnalysisNotice>
                    The coefficient of variation (CV) expresses
                    standard deviation relative to the mean.
                    It provides a normalized measure of variability.
                    CV is undefined when the mean is zero.
                </AnalysisNotice>

            </AnalysisPanel>


            {/* Complete computational comparison */}

            <AnalysisPanel
                title="Computational Efficiency Summary"
                description="Compare the principal computational measurements for every classifier."
                icon={Layers}
            >
                <div className="research-table-wrapper">

                    <table className="research-table">

                        <thead>
                            <tr>
                                <th>Classifier</th>
                                <th>Accuracy</th>
                                <th>Training (s)</th>
                                <th>Batch Prediction (s)</th>
                                <th>Throughput (images/s)</th>
                                <th>Latency (ms)</th>
                            </tr>
                        </thead>

                        <tbody>

                            {models.map(model => (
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

                                    <td>
                                        {formatPercent(
                                            model.measurements
                                                .accuracy.mean
                                        )}
                                    </td>

                                    <td>
                                        {formatNumber(
                                            model.measurements
                                                .training_time_seconds.mean,
                                            4
                                        )}
                                    </td>

                                    <td>
                                        {formatNumber(
                                            model.measurements
                                                .batch_prediction_time_seconds.mean,
                                            6
                                        )}
                                    </td>

                                    <td>
                                        {formatNumber(
                                            model.measurements
                                                .throughput_images_per_second.mean,
                                            2
                                        )}
                                    </td>

                                    <td>
                                        {formatNumber(
                                            model.measurements
                                                .mean_individual_latency_milliseconds.mean,
                                            6
                                        )}
                                    </td>

                                </tr>
                            ))}

                        </tbody>

                    </table>

                </div>

                <AnalysisNotice>
                    KNN does not perform a separate iterative
                    training procedure in these benchmarks.
                    Its recorded zero training time does not
                    imply zero storage or data preparation costs.
                </AnalysisNotice>

            </AnalysisPanel>


            {/* Benchmark methodology */}

            <AnalysisPanel
                title="Experimental Benchmark Methodology"
                description="Conditions and controls used during computational performance measurement."
                icon={FlaskConical}
            >
                <div className="analysis-stat-grid three">

                    <AnalysisStat
                        label="Training Images"
                        value={formatNumber(
                            benchmarkData.training_samples
                        )}
                    />

                    <AnalysisStat
                        label="Validation Images"
                        value={formatNumber(
                            benchmarkData.validation_samples
                        )}
                    />

                    <AnalysisStat
                        label="Classifier Variants"
                        value={models.length}
                    />

                    <AnalysisStat
                        label="Repeated Trials"
                        value={experiment.trial_count}
                    />

                    <AnalysisStat
                        label="Latency Samples per Trial"
                        value={experiment.latency_samples}
                    />

                    <AnalysisStat
                        label="Warmup Predictions"
                        value={experiment.warmup_count}
                    />

                    <AnalysisStat
                        label="Requested Thread Limit"
                        value={experiment.requested_thread_limit}
                        description="Not a universal CPU thread cap"
                    />

                    <AnalysisStat
                        label="Execution Device"
                        value="CPU"
                    />

                    <AnalysisStat
                        label="Experiment Mode"
                        value="Quick"
                    />

                </div>

                <div className="analysis-findings-grid">

                    <div className="analysis-finding">

                        <span>01 — REPEATED MEASUREMENTS</span>

                        <h3>Statistical Variability</h3>

                        <p>
                            Each classifier was benchmarked across
                            repeated trials. Mean, median, standard
                            deviation, minimum, and maximum values
                            characterize observed computational
                            performance.
                        </p>

                    </div>

                    <div className="analysis-finding">

                        <span>02 — WARMUP PROCEDURE</span>

                        <h3>Individual Inference Timing</h3>

                        <p>
                            Warmup predictions were performed before
                            collecting individual latency measurements
                            to reduce the influence of initial
                            execution overhead.
                        </p>

                    </div>

                    <div className="analysis-finding">

                        <span>03 — REPRODUCIBILITY</span>

                        <h3>Controlled Experimental Conditions</h3>

                        <p>
                            Fixed random seeds, consistent dataset
                            partitions, and requested thread limits
                            were used to improve experimental
                            comparability.
                        </p>

                    </div>

                    <div className="analysis-finding">

                        <span>04 — PRIVACY</span>

                        <h3>Curated Research Measurements</h3>

                        <p>
                            The public dashboard uses aggregate
                            experimental measurements without
                            exposing local filesystem paths,
                            machine identifiers, or raw computer
                            environment records.
                        </p>

                    </div>

                </div>

                <AnalysisNotice warning>
                    Fixed seeds and repeated use of the same
                    validation dataset do not measure generalization
                    variability. Computational measurements are
                    environment-dependent and may differ on other
                    systems.
                </AnalysisNotice>

            </AnalysisPanel>


            {/* Research interpretation */}

            <AnalysisPanel
                title="Computational Research Findings"
                icon={Zap}
            >
                <div className="analysis-findings-grid">

                    <div className="analysis-finding">

                        <span>01 — ACCURACY</span>

                        <h3>{bestAccuracy.name}</h3>

                        <p>
                            Achieved the highest mean validation
                            accuracy in the selected configuration
                            at{" "}
                            {formatPercent(
                                bestAccuracy.measurements
                                    .accuracy.mean
                            )}.
                        </p>

                    </div>

                    <div className="analysis-finding">

                        <span>02 — RESPONSE LATENCY</span>

                        <h3>{fastestModel.name}</h3>

                        <p>
                            Produced the lowest mean individual
                            inference latency at{" "}
                            {formatNumber(
                                fastestModel.measurements
                                    .mean_individual_latency_milliseconds.mean,
                                6
                            )}{" "}
                            milliseconds.
                        </p>

                    </div>

                    <div className="analysis-finding">

                        <span>03 — BATCH PROCESSING</span>

                        <h3>{highestThroughput.name}</h3>

                        <p>
                            Achieved the highest mean batch
                            throughput at{" "}
                            {formatNumber(
                                highestThroughput.measurements
                                    .throughput_images_per_second.mean
                            )}{" "}
                            images per second.
                        </p>

                    </div>

                    <div className="analysis-finding">

                        <span>04 — COMPUTATIONAL TRADE-OFFS</span>

                        <h3>No Universal Best Classifier</h3>

                        <p>
                            Accuracy, training cost, individual
                            latency, and batch throughput describe
                            different aspects of classifier
                            performance. The preferred model depends
                            on the application's requirements.
                        </p>

                    </div>

                </div>

                <AnalysisNotice>
                    KNN benchmark timings include repeated training
                    data preparation. The interactive Recognition
                    Studio uses cached training data, so its live
                    inference measurements are not directly
                    equivalent to these historical benchmarks.
                </AnalysisNotice>

            </AnalysisPanel>

        </div>
    );
}