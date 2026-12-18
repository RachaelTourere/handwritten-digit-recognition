import { useEffect, useState } from "react";
import { motion, useReducedMotion } from "motion/react";

const DIGITS = ["8", "3", "7", "2", "5", "9"];

function createDigitPixels(digit) {
    const canvas = document.createElement("canvas");

    canvas.width = 28;
    canvas.height = 28;

    const context = canvas.getContext("2d");

    context.fillStyle = "#000000";
    context.fillRect(0, 0, 28, 28);

    context.fillStyle = "#ffffff";
    context.font = "bold 25px monospace";
    context.textAlign = "center";
    context.textBaseline = "middle";

    context.fillText(digit, 14, 15);

    const imageData = context.getImageData(0, 0, 28, 28);

    return Array.from(
        { length: 784 },
        (_, index) => imageData.data[index * 4] / 255
    );
}

export default function AnimatedDigit() {
    const [digitIndex, setDigitIndex] = useState(0);
    const reducedMotion = useReducedMotion();

    const digit = DIGITS[digitIndex];
    const pixels = createDigitPixels(digit);

    useEffect(() => {
        if (reducedMotion) {
            return;
        }

        const interval = setInterval(() => {
            setDigitIndex(
                previous => (previous + 1) % DIGITS.length
            );
        }, 3200);

        return () => clearInterval(interval);
    }, [reducedMotion]);

    return (
        <div className="digit-visualization">

            <div className="visualization-header">
                <span className="visualization-label">
                    INPUT REPRESENTATION
                </span>

                <span className="visualization-badge">
                    28 × 28
                </span>
            </div>

            <div
                className="animated-pixel-grid"
                role="img"
                aria-label={`Illustrative pixel representation of digit ${digit}`}
            >
                {pixels.map((intensity, index) => (
                    <motion.div
                        key={index}
                        className="animated-pixel"
                        initial={false}
                        animate={{
                            backgroundColor:
                                intensity > 0.05
                                    ? `rgba(192, 132, 252, ${intensity})`
                                    : "rgba(168, 85, 247, 0.035)",
                        }}
                        transition={{
                            duration: reducedMotion ? 0 : 0.45,
                            delay: reducedMotion
                                ? 0
                                : (index % 28) * 0.008,
                        }}
                    />
                ))}
            </div>

            <div className="visualization-footer">
                <div>
                    <span>DIMENSIONS</span>
                    <strong>28 × 28</strong>
                </div>

                <div>
                    <span>PIXELS</span>
                    <strong>784</strong>
                </div>

                <div>
                    <span>CLASSES</span>
                    <strong>10</strong>
                </div>
            </div>

        </div>
    );
}