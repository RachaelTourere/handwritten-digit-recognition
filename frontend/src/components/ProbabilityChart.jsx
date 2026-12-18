import { motion, useReducedMotion } from "motion/react";

import {
    BarChart3,
    Info,
} from "lucide-react";

const CHART_INFORMATION = {
    uncalibrated_softmax: {
        title: "Softmax Distribution",
        description:
            "Normalized neural network outputs across all ten digit classes.",
    },
    estimated_posterior: {
        title: "Estimated Posterior Distribution",
        description:
            "Estimated class probabilities under the Bernoulli Naive Bayes model.",
    },
    neighbor_vote_fraction: {
        title: "Neighbor Vote Distribution",
        description:
            "The fraction of nearest neighbors belonging to each digit class.",
    },
    raw_scores: {
        title: "Raw Classification Scores",
        description:
            "Linear model outputs for each digit. Negative and positive scores are displayed relative to zero.",
    },
};

export default function ProbabilityChart({ result }) {
    const reducedMotion = useReducedMotion();

    const scoreType =
        result?.score_type || "uncalibrated_softmax";

    const information =
        CHART_INFORMATION[scoreType];

    const isRawScore =
        scoreType === "raw_scores";

    const scores = result?.class_scores ||
        Array.from({ length: 10 }, (_, digit) => ({
            digit,
            score: 0,
        }));

    const maximumMagnitude = Math.max(
        ...scores.map(item => Math.abs(item.score)),
        0.0001
    );

    return (
        <section className="studio-panel probability-panel">

            <div className="panel-heading">
                <BarChart3 size={20} />

                <h2>
                    {result
                        ? information.title
                        : "Class Score Distribution"}
                </h2>
            </div>

            <p className="panel-description">
                {result
                    ? information.description
                    : "Classification scores will appear after prediction."}
            </p>

            {isRawScore && (
                <div className="raw-score-axis">

                    <span>Negative</span>
                    <span>0</span>
                    <span>Positive</span>

                </div>
            )}

            <div className="class-score-chart">

                {scores.map(({ digit, score }, index) => {
                    const predicted =
                        result?.predicted_digit === digit;

                    const percentage = isRawScore
                        ? Math.abs(score) / maximumMagnitude * 50
                        : score * 100;

                    return (
                        <div
                            className={`class-score-row ${
                                predicted ? "predicted" : ""
                            }`}
                            key={digit}
                        >

                            <span className="class-score-digit">
                                {digit}
                            </span>

                            <div
                                className={`class-score-track ${
                                    isRawScore ? "raw-score-track" : ""
                                }`}
                            >

                                {isRawScore && (
                                    <div className="raw-score-zero-line" />
                                )}

                                <motion.div
                                    className={`class-score-fill ${
                                        predicted ? "predicted" : ""
                                    } ${
                                        isRawScore && score < 0
                                            ? "negative-score"
                                            : ""
                                    }`}
                                    style={
                                        isRawScore
                                            ? score < 0
                                                ? { right: "50%" }
                                                : { left: "50%" }
                                            : { left: 0 }
                                    }
                                    initial={
                                        reducedMotion
                                            ? false
                                            : { width: 0 }
                                    }
                                    animate={{
                                        width: `${percentage}%`,
                                    }}
                                    transition={{
                                        duration: reducedMotion ? 0 : 0.65,
                                        delay: reducedMotion
                                            ? 0
                                            : index * 0.035,
                                    }}
                                />

                            </div>

                            <span className="class-score-value">

                                {isRawScore
                                    ? score.toFixed(4)
                                    : `${(score * 100).toFixed(2)}%`}

                            </span>

                        </div>
                    );
                })}

            </div>

            {result && (
                <div className="score-explanation">

                    <Info size={16} />

                    <p>
                        {isRawScore
                            ? "The digit with the highest raw score is selected. Bar lengths are scaled to the largest absolute score."
                            : "The highlighted digit has the highest class score. These values should not be interpreted as guaranteed prediction accuracy."}
                    </p>

                </div>
            )}

        </section>
    );
}