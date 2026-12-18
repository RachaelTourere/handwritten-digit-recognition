import { motion, useReducedMotion } from "motion/react";

import {
    BrainCircuit,
    Layers3,
    CheckCircle2,
    AlertCircle,
    Timer,
    Target,
    Info,
    Sparkles,
} from "lucide-react";

import InferenceChart from "./InferenceChart";

const SCORE_LABELS = {
    uncalibrated_softmax: "Softmax score",
    estimated_posterior: "Estimated posterior",
    raw_scores: "Raw score",
    neighbor_vote_fraction: "Neighbor votes",
};

function formatScore(prediction) {
    if (prediction.score_type === "raw_scores") {
        return prediction.model_score.toFixed(4);
    }

    return `${(prediction.model_score * 100).toFixed(2)}%`;
}

export default function ComparisonResults({ result, loading }) {
    const reducedMotion = useReducedMotion();

    if (loading) {
        return (
            <section className="studio-panel comparison-loading-panel">

                <div className="prediction-empty">

                    <div className="processing-orb">
                        <Layers3 size={38} />
                    </div>

                    <h3>Comparing classifiers</h3>

                    <p>
                        Running inference across all seven model variants...
                    </p>

                </div>

            </section>
        );
    }

    if (!result) {
        return (
            <section className="studio-panel comparison-empty-panel">

                <div className="panel-heading">
                    <Layers3 size={20} />
                    <h2>Model Comparison</h2>
                </div>

                <div className="prediction-empty">

                    <div className="empty-orb">
                        <Sparkles size={36} />
                    </div>

                    <h3>Awaiting comparison</h3>

                    <p>
                        Draw or upload a digit to compare all
                        seven model variants.
                    </p>

                </div>

            </section>
        );
    }

    const agreement = result.agreement_fraction * 100;

    return (
        <div className="comparison-results">

            <section className="studio-panel agreement-panel">

                <div className="panel-heading">
                    <BrainCircuit size={20} />
                    <h2>Model Agreement</h2>
                </div>

                <div className="agreement-summary">

                    <div className="agreement-digit-section">

                        <span className="agreement-label">
                            {result.tied
                                ? "TIED LEADING DIGITS"
                                : "LEADING PREDICTION"}
                        </span>

                        <motion.div
                            className={`agreement-digit ${
                                result.tied ? "tied" : ""
                            }`}
                            initial={
                                reducedMotion
                                    ? false
                                    : { scale: 0.7, opacity: 0 }
                            }
                            animate={{ scale: 1, opacity: 1 }}
                        >
                            {result.tied
                                ? result.leading_digits.join(" / ")
                                : result.consensus_digit}
                        </motion.div>

                        <span className="agreement-status">

                            {result.unanimous ? (
                                <>
                                    <CheckCircle2 size={16} />
                                    Unanimous agreement
                                </>
                            ) : result.tied ? (
                                <>
                                    <AlertCircle size={16} />
                                    No unique leading digit
                                </>
                            ) : (
                                <>
                                    <Info size={16} />
                                    Partial agreement
                                </>
                            )}

                        </span>

                    </div>

                    <div className="agreement-ring-section">

                        <div className="agreement-ring">

                            <svg viewBox="0 0 160 160">

                                <defs>
                                    <linearGradient
                                        id="agreement-gradient"
                                        x1="0%"
                                        y1="0%"
                                        x2="100%"
                                        y2="100%"
                                    >
                                        <stop
                                            offset="0%"
                                            stopColor="#A855F7"
                                        />

                                        <stop
                                            offset="100%"
                                            stopColor="#EC4899"
                                        />
                                    </linearGradient>
                                </defs>

                                <circle
                                    cx="80"
                                    cy="80"
                                    r="69"
                                    className="ring-background"
                                />

                                <motion.circle
                                    cx="80"
                                    cy="80"
                                    r="69"
                                    fill="none"
                                    stroke="url(#agreement-gradient)"
                                    strokeWidth="7"
                                    strokeLinecap="round"
                                    transform="rotate(-90 80 80)"
                                    initial={{
                                        pathLength: reducedMotion
                                            ? result.agreement_fraction
                                            : 0,
                                    }}
                                    animate={{
                                        pathLength: result.agreement_fraction,
                                    }}
                                    transition={{
                                        duration: reducedMotion ? 0 : 0.9,
                                    }}
                                />

                            </svg>

                            <div className="agreement-ring-content">

                                <strong>
                                    {agreement.toFixed(1)}%
                                </strong>

                                <span>Agreement</span>

                            </div>

                        </div>

                        <p>
                            {result.agreement_count} of{" "}
                            {result.model_count} variants
                        </p>

                    </div>

                </div>

                <div className="agreement-vote-distribution">

                    {result.vote_distribution.map(({ digit, votes }) => (
                        <div
                            className={`agreement-vote ${
                                result.leading_digits.includes(digit)
                                    ? "leading"
                                    : ""
                            }`}
                            key={digit}
                        >
                            <span>{digit}</span>

                            <motion.div
                                className="agreement-vote-track"
                            >
                                <motion.div
                                    className="agreement-vote-fill"
                                    initial={
                                        reducedMotion
                                            ? false
                                            : { height: 0 }
                                    }
                                    animate={{
                                        height: `${
                                            votes / result.model_count * 100
                                        }%`,
                                    }}
                                    transition={{
                                        duration: reducedMotion ? 0 : 0.65,
                                    }}
                                />
                            </motion.div>

                            <strong>{votes}</strong>
                        </div>
                    ))}

                </div>

                <div className="agreement-disclaimer">
                    <Info size={16} />

                    <span>
                        Agreement measures the proportion of model
                        variants supporting a leading digit. KNN
                        contributes three variants. Agreement is not
                        a probability of correctness.
                    </span>
                </div>

            </section>

            <section className="comparison-models-section">

                <div className="section-heading">

                    <span className="eyebrow">
                        LIVE CLASSIFIER RESULTS
                    </span>

                    <h2>Individual Predictions</h2>

                    <p>
                        Examine how each model interpreted the same input.
                    </p>

                </div>

                <div className="comparison-result-grid">

                    {result.predictions.map((prediction, index) => {
                        const agrees =
                            result.leading_digits.includes(
                                prediction.predicted_digit
                            );

                        return (
                            <motion.article
                                className={`comparison-result-card ${
                                    agrees ? "agrees" : "disagrees"
                                }`}
                                key={prediction.model_id}
                                initial={
                                    reducedMotion
                                        ? false
                                        : { opacity: 0, y: 15 }
                                }
                                animate={{ opacity: 1, y: 0 }}
                                transition={{
                                    duration: reducedMotion ? 0 : 0.35,
                                    delay: reducedMotion ? 0 : index * 0.07,
                                }}
                            >
                                <div className="comparison-card-header">

                                    <BrainCircuit size={19} />

                                    <strong>{prediction.model}</strong>

                                    {agrees ? (
                                        <CheckCircle2
                                            size={17}
                                            className="agreement-icon"
                                        />
                                    ) : (
                                        <AlertCircle
                                            size={17}
                                            className="disagreement-icon"
                                        />
                                    )}

                                </div>

                                <motion.div
                                    className="comparison-predicted-digit"
                                    initial={
                                        reducedMotion
                                            ? false
                                            : { scale: 0.75 }
                                    }
                                    animate={{ scale: 1 }}
                                >
                                    {prediction.predicted_digit}
                                </motion.div>

                                <div className="comparison-model-score">

                                    <strong>
                                        {formatScore(prediction)}
                                    </strong>

                                    <span>
                                        {SCORE_LABELS[prediction.score_type]}
                                    </span>

                                </div>

                                <div className="comparison-card-metadata">

                                    <div>
                                        <Timer size={15} />
                                        <span>Inference</span>

                                        <strong>
                                            {prediction.prediction_time_ms
                                                .toFixed(4)} ms
                                        </strong>
                                    </div>

                                    <div>
                                        <Target size={15} />
                                        <span>Validation</span>

                                        <strong>
                                            {(
                                                prediction.validation_accuracy
                                                * 100
                                            ).toFixed(2)}%
                                        </strong>
                                    </div>

                                </div>

                                <div className="comparison-card-status">

                                    {agrees
                                        ? result.tied
                                            ? "Supports a tied leader"
                                            : "Supports leading prediction"
                                        : "Different prediction"}

                                </div>

                            </motion.article>
                        );
                    })}

                </div>

                <p className="chart-footnote">
                    Model scores have different mathematical meanings
                    and should not be directly compared as confidence
                    estimates.
                </p>

            </section>

            <InferenceChart predictions={result.predictions} />

            <div className="comparison-total-time">

                <Timer size={18} />

                <span>Total model comparison time</span>

                <strong>
                    {result.comparison_time_ms.toFixed(4)} ms
                </strong>

            </div>

        </div>
    );
}