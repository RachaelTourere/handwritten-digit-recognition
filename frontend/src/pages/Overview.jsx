import { Link } from "react-router-dom";
import { motion } from "motion/react";

import {
    ArrowUpRight,
    ArrowRight,
    BrainCircuit,
    Database,
    Layers3,
    Target,
    FlaskConical,
    PenLine,
    FileText,
    Network,
    Binary,
    ChartNoAxesCombined,
    Workflow,
} from "lucide-react";

import AnimatedDigit from "../components/AnimatedDigit";

const statistics = [
    {
        label: "Training Images",
        value: "51,000",
        description: "Development training partition",
        icon: Database,
    },
    {
        label: "Classifier Types",
        value: "5",
        description: "Seven evaluated model variants",
        icon: Layers3,
    },
    {
        label: "CNN Validation Accuracy",
        value: "96.81%",
        description: "Baseline development experiment",
        icon: Target,
    },
    {
        label: "Integrity Tests",
        value: "18/18",
        description: "Dataset fingerprint regression tests",
        icon: FlaskConical,
    },
];

const models = [
    {
        abbreviation: "KNN",
        name: "K-Nearest Neighbors",
        description:
            "Instance-based classification using distances between handwritten images.",
        icon: Network,
        color: "purple",
    },
    {
        abbreviation: "NB",
        name: "Naive Bayes",
        description:
            "Probabilistic classification using pixel likelihoods and class priors.",
        icon: Binary,
        color: "pink",
    },
    {
        abbreviation: "LC",
        name: "Linear Classifier",
        description:
            "Linear decision functions trained using gradient-based optimization.",
        icon: ChartNoAxesCombined,
        color: "blue",
    },
    {
        abbreviation: "MLP",
        name: "Multilayer Perceptron",
        description:
            "A fully connected neural network that learns nonlinear representations.",
        icon: Workflow,
        color: "pink",
    },
    {
        abbreviation: "CNN",
        name: "Convolutional Neural Network",
        description:
            "Spatial feature extraction using convolutional layers for image classification.",
        icon: BrainCircuit,
        color: "purple",
    },
];

export default function Overview() {
    return (
        <div className="page overview-page">

            <section className="overview-hero">

                <motion.div
                    className="hero-copy"
                    initial={{ opacity: 0, y: 15 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.45 }}
                >
                    <div className="hero-badge">
                        <span className="badge-dot" />
                        MACHINE LEARNING STUDIO
                    </div>

                    <h1>
                        Handwritten
                        <br />
                        Digit <span className="gradient-text">
                            Recognition.
                        </span>
                    </h1>

                    <p className="hero-description">
                        Explore how machines interpret handwritten
                        digits through interactive classification,
                        neural networks, and comparative machine
                        learning experiments.
                    </p>

                    <div className="hero-actions">

                        <Link
                            to="/recognition"
                            className="button button-primary"
                        >
                            <PenLine size={18} />
                            Launch Studio
                            <ArrowUpRight size={18} />
                        </Link>

                        <Link
                            to="/report"
                            className="button button-secondary"
                        >
                            <FileText size={18} />
                            Research Report
                        </Link>

                    </div>

                    <div className="hero-tags">
                        <span>Python</span>
                        <span>PyTorch</span>
                        <span>MNIST</span>
                        <span>FastAPI</span>
                        <span>React</span>
                    </div>

                </motion.div>

                <motion.div
                    className="hero-visual"
                    initial={{ opacity: 0, scale: 0.96 }}
                    animate={{ opacity: 1, scale: 1 }}
                    transition={{ duration: 0.5 }}
                >
                    <AnimatedDigit />
                </motion.div>

            </section>

            <section className="statistics-grid">

                {statistics.map(
                    ({ label, value, description, icon: Icon }, index) => (
                        <motion.article
                            className="stat-card"
                            key={label}
                            initial={{ opacity: 0, y: 15 }}
                            animate={{ opacity: 1, y: 0 }}
                            transition={{
                                duration: 0.35,
                                delay: index * 0.08,
                            }}
                        >
                            <div className="stat-icon">
                                <Icon size={21} />
                            </div>

                            <p className="stat-label">{label}</p>

                            <h2>{value}</h2>

                            <p className="stat-description">
                                {description}
                            </p>
                        </motion.article>
                    )
                )}

            </section>

            <section className="overview-research-grid">

                <article className="studio-panel background-panel">

                    <span className="eyebrow">
                        PROJECT BACKGROUND
                    </span>

                    <h2>
                        From coursework to
                        <span className="gradient-text">
                            {" "}interactive research.
                        </span>
                    </h2>

                    <p>
                        Originally developed for CSC 4444:
                        Artificial Intelligence at Louisiana State
                        University, this project was independently
                        expanded into an interactive machine learning
                        application and experimental research platform.
                    </p>

                    <p>
                        The project investigates predictive performance,
                        computational efficiency, model optimization,
                        error patterns, and experimental reproducibility
                        across five classification approaches.
                    </p>

                    <Link to="/report" className="text-link">
                        Explore the research
                        <ArrowRight size={16} />
                    </Link>

                </article>

                <article className="studio-panel highlight-panel">

                    <span className="eyebrow">
                        EXPERIMENTAL HIGHLIGHT
                    </span>

                    <div className="highlight-value">
                        +43.70
                        <span> pp</span>
                    </div>

                    <h3>CNN accuracy improvement</h3>

                    <p>
                        Quick-mode validation accuracy increased
                        from 53.90% to 97.60% between the baseline
                        and optimized configurations.
                    </p>

                    <div className="highlight-comparison">

                        <div>
                            <span>Baseline</span>
                            <strong>53.90%</strong>
                        </div>

                        <ArrowRight size={20} />

                        <div>
                            <span>Optimized</span>
                            <strong>97.60%</strong>
                        </div>

                    </div>

                    <Link to="/analysis" className="text-link">
                        View experimental analysis
                        <ArrowRight size={16} />
                    </Link>

                </article>

            </section>

            <section className="models-section">

                <div className="section-heading">
                    <span className="eyebrow">
                        CLASSIFICATION METHODS
                    </span>

                    <h2>Five approaches. One problem.</h2>

                    <p>
                        Explore the algorithms behind handwritten
                        digit classification.
                    </p>
                </div>

                <div className="model-card-grid">

                    {models.map(
                        ({
                            abbreviation,
                            name,
                            description,
                            icon: Icon,
                            color,
                        }) => (
                            <Link
                                to="/comparison"
                                className={`model-card model-${color}`}
                                key={abbreviation}
                            >
                                <div className="model-card-top">
                                    <div className="model-icon">
                                        <Icon size={23} />
                                    </div>

                                    <ArrowUpRight
                                        size={17}
                                        className="model-arrow"
                                    />
                                </div>

                                <span className="model-abbreviation">
                                    {abbreviation}
                                </span>

                                <h3>{name}</h3>

                                <p>{description}</p>
                            </Link>
                        )
                    )}

                </div>

            </section>

        </div>
    );
}