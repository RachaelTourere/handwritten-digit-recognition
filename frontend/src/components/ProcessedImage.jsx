import { motion, useReducedMotion } from "motion/react";
import { ScanLine } from "lucide-react";

export default function ProcessedImage({ result }) {
    const reducedMotion = useReducedMotion();

    const pixels = result?.processed_image?.flat() ??
        Array(784).fill(0);

    return (
        <section className="studio-panel preprocessing-panel">

            <div className="panel-heading">
                <ScanLine size={20} />
                <h2>Image Preprocessing</h2>
            </div>

            <p className="panel-description">
                View the normalized image supplied to the model.
            </p>

            <div className="preprocessing-content">

                <div
                    className="processed-pixel-grid"
                    role="img"
                    aria-label={
                        result
                            ? "Preprocessed grayscale digit"
                            : "Awaiting preprocessed image"
                    }
                >
                    {pixels.map((intensity, index) => (
                        <motion.div
                            key={index}
                            className="processed-pixel"
                            initial={false}
                            animate={{
                                backgroundColor:
                                    `rgb(${Math.round(intensity * 255)},
                                         ${Math.round(intensity * 255)},
                                         ${Math.round(intensity * 255)})`,
                            }}
                            transition={{
                                duration: reducedMotion ? 0 : 0.25,
                                delay: reducedMotion
                                    ? 0
                                    : (index % 28) * 0.008,
                            }}
                        />
                    ))}
                </div>

                <div className="preprocessing-details">

                    <div>
                        <span>Resolution</span>
                        <strong>28 × 28</strong>
                    </div>

                    <div>
                        <span>Input features</span>
                        <strong>784</strong>
                    </div>

                    <div>
                        <span>Channels</span>
                        <strong>1 — Grayscale</strong>
                    </div>

                    <div>
                        <span>Normalization</span>
                        <strong>[0, 1]</strong>
                    </div>

                </div>

            </div>

        </section>
    );
}