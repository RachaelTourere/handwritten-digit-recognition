import { useState } from "react";

import {
    Activity,
    TrendingUp,
    Target,
    Layers,
    ChartNoAxesCombined,
    GitCompareArrows,
} from "lucide-react";

import {
    LineChart,
    Line,
    XAxis,
    YAxis,
    CartesianGrid,
    Tooltip,
    Legend,
    ResponsiveContainer,
    ReferenceLine,
} from "recharts";

import convergenceData from "../../data/convergenceResults.json";

import {
    AnalysisPanel,
    AnalysisStat,
    AnalysisNotice,
    AnalysisSelector,
    ConfigurationSelector,
} from "./AnalysisShared";

import {
    CHART_COLORS,
    CHART_TOOLTIP,
    CHART_TICK,
    formatPercent,
    formatNumber,
    formatGain,
} from "./analysisUtils";


const MODEL_FINDINGS = {
    linear: {
        title: "Linear Parameter Optimization",

        description:
            "The optimized linear classifier demonstrates improved " +
            "learning through an increased training budget and adjusted " +
            "learning rate. Its linear decision boundaries still limit " +
            "its ability to represent complex handwritten digit patterns.",

        method:
            "Full-batch gradient descent with mean squared error.",
    },

    mlp: {
        title: "Nonlinear Feature Learning",

        description:
            "The optimized multilayer perceptron learns substantially " +
            "more effective nonlinear representations. A widening gap " +
            "between training and validation performance during later " +
            "epochs suggests potential overfitting.",

        method:
            "Stochastic gradient descent with cross-entropy loss.",
    },

    cnn: {
        title: "Spatial Feature Learning",

        description:
            "The optimized convolutional neural network achieves " +
            "substantially stronger validation performance by learning " +
            "spatial features. Later training epochs demonstrate why " +
            "validation loss should be monitored alongside accuracy.",

        method:
            "Stochastic gradient descent with cross-entropy loss.",
    },
};


export default function TrainingConvergence() {
    const [modelId, setModelId] = useState("cnn");

    const [configuration, setConfiguration] =
        useState("optimized");

    const model = convergenceData.classifiers.find(
        item => item.id === modelId
    );

    const result = model.configurations[configuration];

    const summary = result.summary;

    const finding = MODEL_FINDINGS[modelId];

    const accuracyData = result.epochs.map(epoch => ({
        epoch: epoch.epoch,

        training: epoch.train_accuracy * 100,

        validation: epoch.val_accuracy * 100,
    }));

    const lossData = result.epochs.map(epoch => ({
        epoch: epoch.epoch,

        training: epoch.train_loss,

        validation: epoch.val_loss,
    }));

    const accuracyGap =
        summary.final_accuracy_gap_percentage_points;

    const baselineSummary =
        model.configurations.baseline.summary;

    const optimizedSummary =
        model.configurations.optimized.summary;

    const accuracyImprovement = (
        optimizedSummary.final_validation_accuracy -
        baselineSummary.final_validation_accuracy
    ) * 100;

    const finalLossIncrease =
        summary.final_validation_loss -
        summary.minimum_validation_loss;

    return (
        <div className="analysis-section">

            <AnalysisPanel
                title="Training Convergence Investigation"
                description="Explore how iterative classifiers learn and generalize throughout training."
                icon={Activity}
            >
                <div className="analysis-controls">

                    <AnalysisSelector
                        label="Classifier"
                        value={modelId}
                        options={convergenceData.classifiers}
                        onChange={setModelId}
                    />

                    <ConfigurationSelector
                        value={configuration}
                        onChange={setConfiguration}
                    />

                </div>

                <div className="analysis-stat-grid four">

                    <AnalysisStat
                        label="Training Epochs"
                        value={formatNumber(result.epoch_count)}
                        description={configuration}
                        icon={Layers}
                    />

                    <AnalysisStat
                        label="Best Validation Accuracy"
                        value={formatPercent(
                            summary.best_validation_accuracy
                        )}
                        description={
                            `Epoch ${summary.best_validation_accuracy_epoch}`
                        }
                        icon={Target}
                        color="#34d399"
                        index={1}
                    />

                    <AnalysisStat
                        label="Minimum Validation Loss"
                        value={formatNumber(
                            summary.minimum_validation_loss,
                            4
                        )}
                        description={
                            `Epoch ${summary.minimum_validation_loss_epoch}`
                        }
                        icon={TrendingUp}
                        color="#ec4899"
                        index={2}
                    />

                    <AnalysisStat
                        label="Final Accuracy Gap"
                        value={formatGain(accuracyGap)}
                        description="Training minus validation"
                        icon={GitCompareArrows}
                        color="#818cf8"
                        index={3}
                    />

                </div>

                <AnalysisNotice>
                    Training convergence is available for the
                    Linear Classifier, MLP, and CNN. KNN and
                    Naive Bayes do not use iterative epoch-based
                    training in our implementations.
                </AnalysisNotice>

            </AnalysisPanel>


            {/* Accuracy convergence */}

            <AnalysisPanel
                title={`Accuracy Convergence — ${model.name}`}
                description="Training and validation classification accuracy across successive epochs."
                icon={ChartNoAxesCombined}
            >
                <div className="analysis-chart tall">

                    <ResponsiveContainer
                        width="100%"
                        height="100%"
                    >
                        <LineChart
                            data={accuracyData}
                            margin={{
                                top: 25,
                                right: 25,
                                bottom: 20,
                                left: 5,
                            }}
                        >
                            <CartesianGrid
                                stroke={CHART_COLORS.grid}
                                strokeDasharray="4 4"
                                vertical={false}
                            />

                            <XAxis
                                dataKey="epoch"
                                type="number"
                                domain={[1, result.epoch_count]}
                                tick={CHART_TICK}
                                allowDecimals={false}
                                label={{
                                    value: "Training Epoch",
                                    position: "insideBottom",
                                    offset: -12,
                                    fill: CHART_COLORS.muted,
                                }}
                            />

                            <YAxis
                                domain={[0, 100]}
                                tick={CHART_TICK}
                                tickFormatter={
                                    value => `${value}%`
                                }
                            />

                            <Tooltip
                                contentStyle={CHART_TOOLTIP}
                                labelFormatter={
                                    value => `Epoch ${value}`
                                }
                                formatter={
                                    value =>
                                        `${Number(value).toFixed(2)}%`
                                }
                            />

                            <Legend
                                verticalAlign="top"
                                height={35}
                            />

                            <ReferenceLine
                                x={
                                    summary.best_validation_accuracy_epoch
                                }
                                stroke="#34d399"
                                strokeDasharray="5 5"
                                label={{
                                    value: "Best validation",
                                    fill: "#34d399",
                                    fontSize: 11,
                                    position: "insideTopRight",
                                }}
                            />

                            <Line
                                type="linear"
                                dataKey="training"
                                name="Training Accuracy"
                                stroke={CHART_COLORS.training}
                                strokeWidth={2.5}
                                dot={false}
                                activeDot={{ r: 5 }}
                                animationDuration={850}
                            />

                            <Line
                                type="linear"
                                dataKey="validation"
                                name="Validation Accuracy"
                                stroke={CHART_COLORS.validation}
                                strokeWidth={2.5}
                                dot={false}
                                activeDot={{ r: 5 }}
                                animationDuration={1000}
                            />

                        </LineChart>

                    </ResponsiveContainer>

                </div>

                <div className="analysis-stat-grid three">

                    <AnalysisStat
                        label="Final Training Accuracy"
                        value={formatPercent(
                            summary.final_training_accuracy
                        )}
                        color="#a855f7"
                    />

                    <AnalysisStat
                        label="Final Validation Accuracy"
                        value={formatPercent(
                            summary.final_validation_accuracy
                        )}
                        color="#34d399"
                    />

                    <AnalysisStat
                        label="Optimization Improvement"
                        value={formatGain(
                            accuracyImprovement
                        )}
                        description="Final validation accuracy"
                        color="#ec4899"
                    />

                </div>

            </AnalysisPanel>


            {/* Loss convergence */}

            <AnalysisPanel
                title={`Loss Convergence — ${model.name}`}
                description={`Training and validation ${model.loss_function.toLowerCase()} throughout the selected experiment.`}
                icon={Activity}
            >
                <div className="analysis-chart tall">

                    <ResponsiveContainer
                        width="100%"
                        height="100%"
                    >
                        <LineChart
                            data={lossData}
                            margin={{
                                top: 25,
                                right: 25,
                                bottom: 20,
                                left: 5,
                            }}
                        >
                            <CartesianGrid
                                stroke={CHART_COLORS.grid}
                                strokeDasharray="4 4"
                                vertical={false}
                            />

                            <XAxis
                                dataKey="epoch"
                                type="number"
                                domain={[1, result.epoch_count]}
                                tick={CHART_TICK}
                                allowDecimals={false}
                                label={{
                                    value: "Training Epoch",
                                    position: "insideBottom",
                                    offset: -12,
                                    fill: CHART_COLORS.muted,
                                }}
                            />

                            <YAxis
                                domain={[0, "auto"]}
                                tick={CHART_TICK}
                                tickFormatter={
                                    value => Number(value).toFixed(2)
                                }
                            />

                            <Tooltip
                                contentStyle={CHART_TOOLTIP}
                                labelFormatter={
                                    value => `Epoch ${value}`
                                }
                                formatter={
                                    value => Number(value).toFixed(5)
                                }
                            />

                            <Legend
                                verticalAlign="top"
                                height={35}
                            />

                            <ReferenceLine
                                x={
                                    summary.minimum_validation_loss_epoch
                                }
                                stroke="#ec4899"
                                strokeDasharray="5 5"
                                label={{
                                    value: "Minimum loss",
                                    fill: "#ec4899",
                                    fontSize: 11,
                                    position: "insideTopRight",
                                }}
                            />

                            <Line
                                type="linear"
                                dataKey="training"
                                name="Training Loss"
                                stroke={CHART_COLORS.training}
                                strokeWidth={2.5}
                                dot={false}
                                activeDot={{ r: 5 }}
                                animationDuration={850}
                            />

                            <Line
                                type="linear"
                                dataKey="validation"
                                name="Validation Loss"
                                stroke={CHART_COLORS.validation}
                                strokeWidth={2.5}
                                dot={false}
                                activeDot={{ r: 5 }}
                                animationDuration={1000}
                            />

                        </LineChart>

                    </ResponsiveContainer>

                </div>

                <div className="analysis-stat-grid three">

                    <AnalysisStat
                        label="Final Training Loss"
                        value={formatNumber(
                            summary.final_training_loss,
                            5
                        )}
                        color="#a855f7"
                    />

                    <AnalysisStat
                        label="Final Validation Loss"
                        value={formatNumber(
                            summary.final_validation_loss,
                            5
                        )}
                        color="#34d399"
                    />

                    <AnalysisStat
                        label="Loss Above Minimum"
                        value={formatNumber(
                            Math.max(0, finalLossIncrease),
                            5
                        )}
                        description="Final validation loss minus minimum"
                        color="#ec4899"
                    />

                </div>

                <AnalysisNotice warning>
                    Lower training loss does not necessarily
                    indicate better generalization. Increasing
                    validation loss alongside decreasing training
                    loss can indicate overfitting. Loss values
                    from different objective functions should
                    not be directly compared.
                </AnalysisNotice>

            </AnalysisPanel>


            {/* Baseline and optimized comparison */}

            <AnalysisPanel
                title="Training Configuration Comparison"
                description="Compare convergence measurements from the baseline and optimized experiments."
                icon={GitCompareArrows}
            >
                <div className="research-table-wrapper">

                    <table className="research-table">

                        <thead>
                            <tr>
                                <th>Measurement</th>
                                <th>Baseline</th>
                                <th>Optimized</th>
                            </tr>
                        </thead>

                        <tbody>

                            <tr>
                                <td>Training Epochs</td>

                                <td>
                                    {formatNumber(
                                        model.configurations
                                            .baseline.epoch_count
                                    )}
                                </td>

                                <td>
                                    {formatNumber(
                                        model.configurations
                                            .optimized.epoch_count
                                    )}
                                </td>
                            </tr>

                            <tr>
                                <td>Best Validation Accuracy</td>

                                <td>
                                    {formatPercent(
                                        baselineSummary
                                            .best_validation_accuracy
                                    )}
                                </td>

                                <td>
                                    {formatPercent(
                                        optimizedSummary
                                            .best_validation_accuracy
                                    )}
                                </td>
                            </tr>

                            <tr>
                                <td>Best Accuracy Epoch</td>

                                <td>
                                    {baselineSummary
                                        .best_validation_accuracy_epoch}
                                </td>

                                <td>
                                    {optimizedSummary
                                        .best_validation_accuracy_epoch}
                                </td>
                            </tr>

                            <tr>
                                <td>Minimum Validation Loss</td>

                                <td>
                                    {formatNumber(
                                        baselineSummary
                                            .minimum_validation_loss,
                                        5
                                    )}
                                </td>

                                <td>
                                    {formatNumber(
                                        optimizedSummary
                                            .minimum_validation_loss,
                                        5
                                    )}
                                </td>
                            </tr>

                            <tr>
                                <td>Minimum Loss Epoch</td>

                                <td>
                                    {baselineSummary
                                        .minimum_validation_loss_epoch}
                                </td>

                                <td>
                                    {optimizedSummary
                                        .minimum_validation_loss_epoch}
                                </td>
                            </tr>

                            <tr>
                                <td>Final Training Accuracy</td>

                                <td>
                                    {formatPercent(
                                        baselineSummary
                                            .final_training_accuracy
                                    )}
                                </td>

                                <td>
                                    {formatPercent(
                                        optimizedSummary
                                            .final_training_accuracy
                                    )}
                                </td>
                            </tr>

                            <tr>
                                <td>Final Validation Accuracy</td>

                                <td>
                                    {formatPercent(
                                        baselineSummary
                                            .final_validation_accuracy
                                    )}
                                </td>

                                <td>
                                    {formatPercent(
                                        optimizedSummary
                                            .final_validation_accuracy
                                    )}
                                </td>
                            </tr>

                            <tr>
                                <td>Final Accuracy Gap</td>

                                <td>
                                    {formatGain(
                                        baselineSummary
                                            .final_accuracy_gap_percentage_points
                                    )}
                                </td>

                                <td>
                                    {formatGain(
                                        optimizedSummary
                                            .final_accuracy_gap_percentage_points
                                    )}
                                </td>
                            </tr>

                        </tbody>

                    </table>

                </div>

            </AnalysisPanel>


            {/* Research interpretation */}

            <AnalysisPanel
                title="Convergence Findings"
                icon={TrendingUp}
            >
                <div className="analysis-findings-grid">

                    <div className="analysis-finding">

                        <span>01 — LEARNING BEHAVIOR</span>

                        <h3>{finding.title}</h3>

                        <p>{finding.description}</p>

                    </div>

                    <div className="analysis-finding">

                        <span>02 — OPTIMIZATION METHOD</span>

                        <h3>{model.loss_function}</h3>

                        <p>{finding.method}</p>

                    </div>

                    <div className="analysis-finding">

                        <span>03 — GENERALIZATION</span>

                        <h3>Training-Validation Gap</h3>

                        <p>
                            The selected experiment finishes with
                            a training-validation accuracy gap of{" "}
                            {formatGain(accuracyGap)}.
                            This measurement helps characterize
                            generalization but does not independently
                            establish overfitting.
                        </p>

                    </div>

                    <div className="analysis-finding">

                        <span>04 — MODEL SELECTION</span>

                        <h3>Checkpoint Evaluation</h3>

                        <p>
                            The highest validation accuracy occurs
                            at epoch{" "}
                            {summary.best_validation_accuracy_epoch},
                            while minimum validation loss occurs
                            at epoch{" "}
                            {summary.minimum_validation_loss_epoch}.
                            These measurements can inform future
                            checkpoint selection and early stopping.
                        </p>

                    </div>

                </div>

                <AnalysisNotice>
                    These curves describe the quick-mode experiments
                    using 5,000 training images and 1,000 validation
                    images. They do not represent the training
                    histories of the development-mode models
                    currently deployed in the Recognition Studio.
                </AnalysisNotice>

            </AnalysisPanel>

        </div>
    );
}