import { motion, useReducedMotion } from "motion/react";

import {
    BrainCircuit,
    Sparkles,
    Timer,
    Target,
    Info,
    Activity,
} from "lucide-react";

const SCORE_INFORMATION = {
    uncalibrated_softmax: {
        label: "Softmax Score",
        description:
            "An uncalibrated softmax output, not a guaranteed probability of correctness.",
    },
    estimated_posterior: {
        label: "Estimated Posterior",
        description:
            "An estimated class probability under the Naive Bayes assumptions. It may be overconfident.",
    },
    neighbor_vote_fraction: {
        label: "Neighbor Vote Fraction",
        description:
            "The fraction of nearest neighbors supporting the predicted digit, not a probability of correctness.",
    },
    raw_scores: {
        label: "Raw Classification Score",
        description:
            "The numerical output of the linear classifier. Raw scores are not probabilities and may be negative.",
    },
};

export default function PredictionResult({ result, loading }) {
    const reducedMotion = useReducedMotion();

    return (
        <section className="studio-panel prediction-panel">

            <div className="panel-heading">
                <BrainCircuit size={20} />
                <h2>Prediction Result</h2>
            </div>

            {loading ? (
                <div className="prediction-empty">

                    <div className="processing-orb">
                        <BrainCircuit size={38} />
                    </div>

                    <h3>Analyzing your digit</h3>

                    <p>
                        The selected classifier is processing your input...
                    </p>

                </div>
            ) : !result ? (
                <div className="prediction-empty">

                    <div className="empty-orb">
                        <Sparkles size={36} />
                    </div>

                    <h3>Awaiting prediction</h3>

                    <p>
                        Draw or upload a handwritten digit to begin.
                    </p>

                </div>
            ) : (
                <PredictionContent
                    result={result}
                    reducedMotion={reducedMotion}
                />
            )}

        </section>
    );
}

function PredictionContent({ result, reducedMotion }) {
    const scoreInformation =
        SCORE_INFORMATION[result.score_type];

    const isRawScore =
        result.score_type === "raw_scores";

    const score = result.model_score;

    return (
        <motion.div
            className="prediction-content"
            initial={
                reducedMotion
                    ? false
                    : { opacity: 0, y: 8 }
            }
            animate={{ opacity: 1, y: 0 }}
        >

            <div className="prediction-main-result">

                <div className="prediction-digit-section">

                    <span className="prediction-result-label">
                        PREDICTED DIGIT
                    </span>

                    <motion.div
                        className="predicted-digit"
                        initial={
                            reducedMotion
                                ? false
                                : { scale: 0.65, opacity: 0 }
                        }
                        animate={{ scale: 1, opacity: 1 }}
                        transition={{
                            type: "spring",
                            stiffness: 180,
                            damping: 16,
                        }}
                    >
                        {result.predicted_digit}
                    </motion.div>

                    <span className="prediction-model-name">
                        {result.model}
                    </span>

                </div>

                {isRawScore ? (
                    <div className="raw-score-display">

                        <Activity size={26} />

                        <motion.strong
                            initial={
                                reducedMotion
                                    ? false
                                    : { opacity: 0, scale: 0.8 }
                            }
                            animate={{ opacity: 1, scale: 1 }}
                        >
                            {score.toFixed(4)}
                        </motion.strong>

                        <span>Raw Score</span>

                        <small>Not a probability</small>

                    </div>
                ) : (
                    <div className="model-score-ring">

                        <svg viewBox="0 0 160 160">

                            <defs>
                                <linearGradient
                                    id="prediction-score-gradient"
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
                                stroke="url(#prediction-score-gradient)"
                                strokeWidth="7"
                                strokeLinecap="round"
                                transform="rotate(-90 80 80)"
                                initial={{
                                    pathLength: reducedMotion
                                        ? score
                                        : 0,
                                }}
                                animate={{
                                    pathLength: score,
                                }}
                                transition={{
                                    duration: reducedMotion ? 0 : 0.9,
                                }}
                            />

                        </svg>

                        <div className="model-score-ring-content">

                            <strong>
                                {(score * 100).toFixed(2)}%
                            </strong>

                            <span>
                                {scoreInformation.label}
                            </span>

                        </div>

                    </div>
                )}

            </div>

            <div className="prediction-detail-grid">

                <div className="prediction-detail-card">

                    <Timer size={19} />

                    <span>Inference Time</span>

                    <strong>
                        {result.prediction_time_ms.toFixed(4)} ms
                    </strong>

                </div>

                <div className="prediction-detail-card">

                    <Target size={19} />

                    <span>Validation Accuracy</span>

                    <strong>
                        {(result.validation_accuracy * 100).toFixed(2)}%
                    </strong>

                </div>

            </div>

            <div className="score-explanation">

                <Info size={17} />

                <p>{scoreInformation.description}</p>

            </div>

        </motion.div>
    );
}