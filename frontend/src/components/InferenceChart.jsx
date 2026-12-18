import { motion, useReducedMotion } from "motion/react";

import {
    Timer,
    Zap,
} from "lucide-react";

export default function InferenceChart({ predictions = [] }) {
    const reducedMotion = useReducedMotion();

    if (predictions.length === 0) {
        return null;
    }

    const sortedPredictions = [...predictions].sort(
        (first, second) =>
            first.prediction_time_ms - second.prediction_time_ms
    );

    const fastestModel = sortedPredictions[0];

    const maximumTime = Math.max(
        ...predictions.map(
            prediction => prediction.prediction_time_ms
        ),
        0.0001
    );

    return (
        <section className="studio-panel inference-chart-panel">

            <div className="panel-heading">
                <Timer size={20} />
                <h2>Inference Time Comparison</h2>
            </div>

            <p className="panel-description">
                Observed model inference time for the current input.
                Shorter times indicate faster inference.
            </p>

            <div className="fastest-model-banner">

                <div className="fastest-model-icon">
                    <Zap size={22} />
                </div>

                <div>
                    <span>FASTEST IN THIS REQUEST</span>
                    <strong>{fastestModel.model}</strong>
                </div>

                <strong className="fastest-model-time">
                    {fastestModel.prediction_time_ms.toFixed(4)} ms
                </strong>

            </div>

            <div className="inference-chart">

                {sortedPredictions.map((prediction, index) => {
                    const percentage =
                        prediction.prediction_time_ms /
                        maximumTime * 100;

                    const fastest =
                        prediction.model_id === fastestModel.model_id;

                    return (
                        <div
                            className={`inference-chart-row ${
                                fastest ? "fastest" : ""
                            }`}
                            key={prediction.model_id}
                        >
                            <span className="inference-chart-label">
                                {prediction.model}
                            </span>

                            <div className="inference-chart-track">

                                <motion.div
                                    className="inference-chart-fill"
                                    initial={
                                        reducedMotion
                                            ? false
                                            : { width: 0 }
                                    }
                                    animate={{
                                        width: `${percentage}%`,
                                    }}
                                    transition={{
                                        duration: reducedMotion ? 0 : 0.7,
                                        delay: reducedMotion ? 0 : index * 0.06,
                                    }}
                                />

                            </div>

                            <span className="inference-chart-value">
                                {prediction.prediction_time_ms.toFixed(4)} ms
                            </span>

                        </div>
                    );
                })}

            </div>

            <p className="chart-footnote">
                These measurements represent one live request,
                not controlled benchmark averages. Image preprocessing,
                network transfer, and browser rendering are excluded.
            </p>

        </section>
    );
}