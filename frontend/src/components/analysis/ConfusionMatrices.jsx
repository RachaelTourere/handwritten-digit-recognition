import { useState } from "react";
import { motion } from "motion/react";

import {
    Grid3X3,
    Target,
    AlertTriangle,
    CheckCircle2,
    Activity,
} from "lucide-react";

import errorData from "../../data/errorAnalysis.json";

import {
    AnalysisPanel,
    AnalysisStat,
    AnalysisNotice,
    AnalysisSelector,
    ConfigurationSelector,
} from "./AnalysisShared";

import {
    formatPercent,
    formatNumber,
} from "./analysisUtils";

const DIGITS = Array.from(
    { length: 10 },
    (_, index) => index
);

export default function ConfusionMatrices() {
    const [modelId, setModelId] = useState("cnn");

    const [configuration, setConfiguration] =
        useState("optimized");

    const [displayMode, setDisplayMode] =
        useState("count");

    const [selectedCell, setSelectedCell] =
        useState(null);

    const model = errorData.classifiers.find(
        item => item.id === modelId
    );

    const result = model[configuration];

    const matrix = result.confusion_matrix;

    const total = matrix.reduce(
        (sum, row) =>
            sum + row.reduce(
                (rowSum, value) => rowSum + value,
                0
            ),
        0
    );

    const correct = matrix.reduce(
        (sum, row, index) => sum + row[index],
        0
    );

    const incorrect = total - correct;

    const maximum = Math.max(...matrix.flat(), 1);

    const confusionPairs = [...result.confusion_pairs]
        .sort((a, b) => b.count - a.count)
        .slice(0, 8);

    function getRowTotal(row) {
        return matrix[row].reduce(
            (sum, value) => sum + value,
            0
        );
    }

    function getCellFraction(row, column) {
        const rowTotal = getRowTotal(row);

        return rowTotal > 0
            ? matrix[row][column] / rowTotal
            : 0;
    }

    function getCellColor(row, column) {
        const count = matrix[row][column];

        const intensity = displayMode === "count"
            ? count / maximum
            : getCellFraction(row, column);

        if (count === 0) {
            return "rgba(255,255,255,0.025)";
        }

        const opacity = 0.12 + intensity * 0.78;

        return row === column
            ? `rgba(52,211,153,${opacity})`
            : `rgba(236,72,153,${opacity})`;
    }

    function getCellLabel(row, column) {
        if (displayMode === "percentage") {
            return `${(
                getCellFraction(row, column) * 100
            ).toFixed(1)}%`;
        }

        return matrix[row][column];
    }

    function changeModel(value) {
        setModelId(value);
        setSelectedCell(null);
    }

    function changeConfiguration(value) {
        setConfiguration(value);
        setSelectedCell(null);
    }

    return (
        <div className="analysis-section">

            <AnalysisPanel
                title="Interactive Confusion Matrix"
                description="Examine the relationship between actual and predicted digit classes."
                icon={Grid3X3}
            >
                <div className="analysis-controls">

                    <AnalysisSelector
                        label="Classifier"
                        value={modelId}
                        options={errorData.classifiers}
                        onChange={changeModel}
                    />

                    <ConfigurationSelector
                        value={configuration}
                        onChange={changeConfiguration}
                    />

                    <AnalysisSelector
                        label="Display Mode"
                        value={displayMode}
                        options={[
                            {
                                id: "count",
                                label: "Classification Counts",
                            },
                            {
                                id: "percentage",
                                label: "Row Percentages",
                            },
                        ]}
                        onChange={setDisplayMode}
                    />

                </div>

                <div className="analysis-stat-grid three">

                    <AnalysisStat
                        label="Validation Accuracy"
                        value={formatPercent(correct / total)}
                        icon={Target}
                    />

                    <AnalysisStat
                        label="Correct Predictions"
                        value={formatNumber(correct)}
                        icon={CheckCircle2}
                        color="#34d399"
                    />

                    <AnalysisStat
                        label="Incorrect Predictions"
                        value={formatNumber(incorrect)}
                        icon={AlertTriangle}
                        color="#fb7185"
                    />

                </div>

                <div className="confusion-matrix-scroll">

                    <div className="confusion-matrix-layout">

                        <div className="confusion-x-title">
                            Predicted Digit
                        </div>

                        <div className="confusion-y-title">
                            Actual Digit
                        </div>

                        <div className="confusion-matrix-grid">

                            <div />

                            {DIGITS.map(digit => (
                                <div
                                    key={`column-${digit}`}
                                    className="confusion-axis-label"
                                >
                                    {digit}
                                </div>
                            ))}

                            {DIGITS.map(row => (
                                <MatrixRow
                                    key={row}
                                    row={row}
                                    getCellLabel={getCellLabel}
                                    getCellColor={getCellColor}
                                    matrix={matrix}
                                    selectedCell={selectedCell}
                                    onSelect={setSelectedCell}
                                />
                            ))}

                        </div>

                    </div>

                </div>

                <div className="confusion-legend">

                    <span>
                        <i className="correct" />
                        Correct classifications
                    </span>

                    <span>
                        <i className="incorrect" />
                        Incorrect classifications
                    </span>

                    <span>
                        <i className="empty" />
                        No classifications
                    </span>

                </div>

                <div className="confusion-cell-details">

                    {selectedCell ? (
                        <>
                            <strong>
                                Actual {selectedCell.row}
                                {" → "}
                                Predicted {selectedCell.column}
                            </strong>

                            <span>
                                {matrix[
                                    selectedCell.row
                                ][
                                    selectedCell.column
                                ]} classifications
                            </span>

                            <span>
                                {formatPercent(
                                    getCellFraction(
                                        selectedCell.row,
                                        selectedCell.column
                                    )
                                )}
                                {" of actual digit "}
                                {selectedCell.row}
                            </span>
                        </>
                    ) : (
                        <span>
                            Select a matrix cell to investigate
                            its classification count and percentage.
                        </span>
                    )}

                </div>

                <AnalysisNotice>
                    Rows represent actual digits and columns
                    represent predicted digits. Green diagonal
                    cells indicate correct predictions. Pink
                    off-diagonal cells indicate classification
                    errors. Row percentages are normalized by
                    the number of actual examples in each digit class.
                </AnalysisNotice>

            </AnalysisPanel>

            <AnalysisPanel
                title="Most Frequent Digit Confusions"
                description={`Common classification errors for ${model.name} in the ${configuration} configuration.`}
                icon={AlertTriangle}
            >
                <div className="confusion-pair-list">

                    {confusionPairs.length === 0 && (
                        <p>No incorrect classification pairs recorded.</p>
                    )}

                    {confusionPairs.map(pair => (
                        <div
                            className="confusion-pair"
                            key={`${pair.actual_digit}-${pair.predicted_digit}`}
                        >
                            <div className="confusion-pair-digits">

                                <strong>{pair.actual_digit}</strong>

                                <span>→</span>

                                <strong>{pair.predicted_digit}</strong>

                            </div>

                            <div className="confusion-pair-track">

                                <motion.div
                                    initial={{ width: 0 }}
                                    animate={{
                                        width: `${
                                            pair.count /
                                            Math.max(
                                                confusionPairs[0].count,
                                                1
                                            ) * 100
                                        }%`,
                                    }}
                                    transition={{ duration: 0.6 }}
                                />

                            </div>

                            <span>
                                {pair.count} errors
                            </span>

                        </div>
                    ))}

                </div>
            </AnalysisPanel>

            <AnalysisPanel
                title="Per-Digit Classification Statistics"
                icon={Activity}
            >
                <div className="research-table-wrapper">

                    <table className="research-table">

                        <thead>
                            <tr>
                                <th>Digit</th>
                                <th>Support</th>
                                <th>Correct</th>
                                <th>Incorrect</th>
                                <th>Precision</th>
                                <th>Recall</th>
                                <th>F1-Score</th>
                            </tr>
                        </thead>

                        <tbody>
                            {result.digit_metrics.map(item => (
                                <tr key={item.digit}>

                                    <td>{item.digit}</td>

                                    <td>{item.support}</td>

                                    <td className="analysis-positive">
                                        {item.correct}
                                    </td>

                                    <td className="analysis-negative">
                                        {item.incorrect}
                                    </td>

                                    <td>
                                        {formatPercent(item.precision)}
                                    </td>

                                    <td>
                                        {formatPercent(item.recall)}
                                    </td>

                                    <td>
                                        {formatPercent(item.f1_score)}
                                    </td>

                                </tr>
                            ))}
                        </tbody>

                    </table>

                </div>
            </AnalysisPanel>

        </div>
    );
}

function MatrixRow({
    row,
    getCellLabel,
    getCellColor,
    matrix,
    selectedCell,
    onSelect,
}) {
    return (
        <>
            <div className="confusion-axis-label">
                {row}
            </div>

            {DIGITS.map(column => {
                const selected =
                    selectedCell?.row === row &&
                    selectedCell?.column === column;

                return (
                    <button
                        type="button"
                        key={`${row}-${column}`}
                        className={`confusion-cell ${
                            selected ? "selected" : ""
                        }`}
                        style={{
                            background: getCellColor(row, column),
                        }}
                        aria-pressed={selected}
                        aria-label={
                            `Actual ${row}, predicted ${column}, ` +
                            `${matrix[row][column]} classifications`
                        }
                        title={
                            `Actual: ${row} | Predicted: ${column} | ` +
                            `Count: ${matrix[row][column]}`
                        }
                        onClick={() =>
                            onSelect({ row, column })
                        }
                    >
                        {getCellLabel(row, column)}
                    </button>
                );
            })}
        </>
    );
}