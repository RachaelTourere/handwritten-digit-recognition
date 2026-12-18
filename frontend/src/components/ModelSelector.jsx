import { motion } from "motion/react";

import {
    BrainCircuit,
    Layers3,
    SlidersHorizontal,
    ChevronDown,
    Target,
    Info,
} from "lucide-react";

const SCORE_LABELS = {
    uncalibrated_softmax: "Softmax scores",
    estimated_posterior: "Estimated posterior",
    raw_scores: "Raw classification scores",
    neighbor_vote_fraction: "Neighbor vote fractions",
};

export default function ModelSelector({
    models,
    selectedModel,
    onModelChange,
    predictionMode,
    onModeChange,
    disabled,
}) {
    const activeModel = models.find(
        model => model.id === selectedModel
    );

    const modes = [
        {
            id: "single",
            label: "Single Model",
            description: "Explore an individual classifier",
            icon: BrainCircuit,
        },
        {
            id: "compare",
            label: "Compare All Models",
            description: "Compare all seven model variants",
            icon: Layers3,
        },
    ];

    return (
        <section className="studio-panel model-selector-panel">

            <div className="panel-heading">
                <SlidersHorizontal size={20} />
                <h2>Classification Settings</h2>
            </div>

            <p className="panel-description">
                Choose how PatternLab analyzes your handwritten digit.
            </p>

            <div className="classification-mode-grid">

                {modes.map(({ id, label, description, icon: Icon }) => (
                    <button
                        type="button"
                        key={id}
                        className={`classification-mode ${
                            predictionMode === id ? "active" : ""
                        }`}
                        onClick={() => onModeChange(id)}
                        disabled={disabled}
                        aria-pressed={predictionMode === id}
                    >
                        {predictionMode === id && (
                            <motion.div
                                layoutId="classification-mode-background"
                                className="mode-selection-background"
                                transition={{
                                    type: "spring",
                                    stiffness: 300,
                                    damping: 30,
                                }}
                            />
                        )}

                        <div className="classification-mode-icon">
                            <Icon size={24} />
                        </div>

                        <div className="classification-mode-copy">
                            <strong>{label}</strong>
                            <span>{description}</span>
                        </div>

                        <span className="mode-radio-indicator" />

                    </button>
                ))}

            </div>

            {predictionMode === "single" ? (
                <motion.div
                    className="classifier-selection"
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                >
                    <div className="classifier-dropdown-container">

                        <label htmlFor="classifier-select">
                            SELECT CLASSIFIER
                        </label>

                        <div className="classifier-dropdown-wrapper">

                            <BrainCircuit size={19} />

                            <select
                                id="classifier-select"
                                value={selectedModel}
                                onChange={event =>
                                    onModelChange(event.target.value)
                                }
                                disabled={disabled || models.length === 0}
                            >
                                {models.length === 0 && (
                                    <option value="">
                                        No classifiers available
                                    </option>
                                )}

                                {models.map(model => (
                                    <option
                                        key={model.id}
                                        value={model.id}
                                        disabled={!model.available}
                                    >
                                        {model.name}
                                    </option>
                                ))}
                            </select>

                            <ChevronDown
                                size={17}
                                className="dropdown-chevron"
                            />

                        </div>

                    </div>

                    {activeModel && (
                        <motion.div
                            key={activeModel.id}
                            className="selected-model-details"
                            initial={{ opacity: 0, y: 5 }}
                            animate={{ opacity: 1, y: 0 }}
                        >
                            <div>
                                <Target size={17} />

                                <span>Validation Accuracy</span>

                                <strong>
                                    {(
                                        activeModel.validation_accuracy * 100
                                    ).toFixed(2)}%
                                </strong>
                            </div>

                            <div>
                                <Layers3 size={17} />

                                <span>Score Representation</span>

                                <strong>
                                    {SCORE_LABELS[activeModel.score_type]}
                                </strong>
                            </div>

                        </motion.div>
                    )}

                </motion.div>
            ) : (
                <motion.div
                    className="comparison-mode-information"
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                >
                    <Info size={19} />

                    <div>
                        <strong>Seven variants. One input.</strong>

                        <p>
                            All classifiers receive the same preprocessed
                            image. Compare their predictions, model-specific
                            scores, inference times, and agreement.
                        </p>
                    </div>

                </motion.div>
            )}

        </section>
    );
}