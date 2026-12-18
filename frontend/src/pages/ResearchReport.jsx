import { motion } from "motion/react";
import { Link } from "react-router-dom";

import {
    BookOpen,
    GraduationCap,
    Brain,
    Database,
    Target,
    TrendingUp,
    Activity,
    Clock,
    ShieldCheck,
    FlaskConical,
    Layers,
    ArrowRight,
    FileText,
    CheckCircle2,
    Info,
    Lightbulb,
    BarChart3,
    Cpu,
    Download,
} from "lucide-react";

import optimizationData from "../data/optimizationResults.json";
import integrityData from "../data/datasetIntegrity.json";

import "../styles/report.css";

const cnnResults = optimizationData.classifiers.find(
    (model) => model.id === "cnn"
);

const formatPercent = (value) =>
    `${(value * 100).toFixed(2)}%`;

const highlights = [
    {
        icon: Brain,
        value: "7",
        label: "Classifier Variants",
        description: "Across five machine learning families",
        color: "#a855f7",
    },
    {
        icon: Target,
        value: formatPercent(cnnResults.optimized_accuracy),
        label: "Optimized CNN Accuracy",
        description: "Quick validation experiment",
        color: "#ec4899",
    },
    {
        icon: TrendingUp,
        value: `+${cnnResults.accuracy_gain_percentage_points.toFixed(2)} pp`,
        label: "CNN Accuracy Improvement",
        description: "Baseline to optimized configuration",
        color: "#34d399",
    },
    {
        icon: ShieldCheck,
        value: "18/18",
        label: "Integrity Tests Passed",
        description: "Automated dataset verification tests",
        color: "#818cf8",
    },
];

const objectives = [
    "Compare the recognition accuracy of different machine learning classifiers.",
    "Investigate how training settings influence model performance.",
    "Identify common classification errors and difficult handwritten digits.",
    "Examine how models balance accuracy, training time, and prediction speed.",
    "Improve experimental reliability through consistent datasets and verification.",
    "Connect experimental research with a practical interactive application.",
];

const classifiers = [
    {
        name: "K-Nearest Neighbors",
        abbreviation: "KNN",
        color: "#818cf8",
        icon: Target,
        description:
            "Recognizes digits by comparing an input image with similar labeled training images.",
        strength:
            "Competitive accuracy with little traditional training.",
        limitation:
            "Prediction cost increases with the amount of stored training data.",
        detail: "Three variants: k = 1, 3, and 5",
    },
    {
        name: "Naive Bayes",
        abbreviation: "NB",
        color: "#34d399",
        icon: BarChart3,
        description:
            "Uses learned pixel probabilities to determine which digit is most likely to match an image.",
        strength:
            "Simple probabilistic approach with fast training.",
        limitation:
            "Makes simplifying assumptions about relationships between pixels.",
        detail: "Bernoulli model with Laplace smoothing",
    },
    {
        name: "Linear Classifier",
        abbreviation: "LC",
        color: "#fbbf24",
        icon: Activity,
        description:
            "Learns numerical weights that connect image pixels to the ten possible digit classes.",
        strength:
            "Computationally efficient individual predictions.",
        limitation:
            "Limited ability to learn complicated nonlinear patterns.",
        detail: "Mean Squared Error and gradient descent",
    },
    {
        name: "Multilayer Perceptron",
        abbreviation: "MLP",
        color: "#ec4899",
        icon: Layers,
        description:
            "Uses a hidden neural network layer to learn more complicated relationships between pixels.",
        strength:
            "Strong recognition performance and batch prediction speed.",
        limitation:
            "Does not directly preserve the spatial structure of images.",
        detail: "784 inputs, 64 hidden neurons, 10 outputs",
    },
    {
        name: "Convolutional Neural Network",
        abbreviation: "CNN",
        color: "#a855f7",
        icon: Brain,
        description:
            "Learns image features such as edges, curves, and shapes by examining neighboring pixels.",
        strength:
            "Strong accuracy with a compact image-focused architecture.",
        limitation:
            "Performance depends on training settings and input preparation.",
        detail: "Two convolutional layers",
    },
];

const findings = [
    {
        icon: TrendingUp,
        color: "#ec4899",
        title: "Training Settings Matter",
        description:
            "The Linear Classifier, MLP, and CNN all improved substantially after their training configurations were adjusted. The CNN experienced the largest improvement.",
        metric: `+${cnnResults.accuracy_gain_percentage_points.toFixed(2)} pp`,
        metricLabel: "CNN validation accuracy improvement",
        link: "/analysis",
        linkLabel: "Explore optimization analysis",
    },
    {
        icon: Target,
        color: "#34d399",
        title: "Accuracy Does Not Tell the Whole Story",
        description:
            "Examining individual predictions revealed which mistakes were corrected, which remained, and which new mistakes appeared after optimization.",
        metric: `${cnnResults.relative_error_reduction_percent.toFixed(2)}%`,
        metricLabel: "CNN relative error reduction",
        link: "/analysis",
        linkLabel: "Explore classification errors",
    },
    {
        icon: Activity,
        color: "#818cf8",
        title: "More Training Is Not Always Better",
        description:
            "Training convergence showed that additional learning can improve recognition, but validation performance may eventually stop improving even as training accuracy increases.",
        metric: "3",
        metricLabel: "Trainable classifiers studied",
        link: "/analysis",
        linkLabel: "Explore training convergence",
    },
    {
        icon: Clock,
        color: "#fbbf24",
        title: "Different Models Have Different Strengths",
        description:
            "The Linear Classifier achieved the lowest individual prediction latency, the MLP achieved the highest batch throughput, and the CNN achieved the highest accuracy in the optimized quick benchmarks.",
        metric: "5",
        metricLabel: "Benchmark trials per configuration",
        link: "/analysis",
        linkLabel: "Explore computational benchmarks",
    },
];

const considerations = [
    {
        title: "Classification Evaluation",
        description:
            "Classification performance was measured using validation images that were not used during training.",
    },
    {
        title: "Experimental Configurations",
        description:
            "Quick and development experiments use different dataset sizes to explore model behavior under different conditions.",
    },
    {
        title: "Training Configuration",
        description:
            "Learning rates, training epochs, and batch sizes were adjusted together where applicable. The results reflect the combined effect of these changes.",
    },
    {
        title: "Computational Environment",
        description:
            "Training times and prediction speeds reflect the experimental environment and may vary across different systems.",
    },
    {
        title: "Handwriting Variability",
        description:
            "Individual handwriting styles, image positioning, and stroke thickness can influence classification results.",
    },
    {
        title: "Understanding Model Scores",
        description:
            "Each classifier produces scores differently. These scores help explain predictions but do not guarantee correctness.",
    },
];

const researchExtensions = [
    "Explore additional machine learning architectures.",
    "Investigate alternative training and optimization strategies.",
    "Explore advanced image preprocessing techniques.",
    "Study handwriting variations across different datasets.",
    "Investigate model confidence and probability calibration.",
    "Explore recognition of more complex handwritten characters.",
];

function ReportSection({
    number,
    title,
    description,
    icon: Icon,
    children,
}) {
    return (
        <motion.section
            className="report-section"
            initial={{ opacity: 0, y: 18 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true, amount: 0.08 }}
            transition={{ duration: 0.45 }}
        >
            <div className="report-section-heading">
                <div className="report-section-icon">
                    <Icon size={23} />
                </div>

                <div>
                    <span className="report-section-number">
                        SECTION {number}
                    </span>

                    <h2>{title}</h2>

                    {description && (
                        <p>{description}</p>
                    )}
                </div>
            </div>

            {children}
        </motion.section>
    );
}

function ResearchHighlight({ item, index }) {
    const Icon = item.icon;

    return (
        <motion.article
            className="report-highlight"
            style={{ "--report-accent": item.color }}
            initial={{ opacity: 0, y: 16 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: index * 0.09 }}
            whileHover={{ y: -4 }}
        >
            <div className="report-highlight-icon">
                <Icon size={21} />
            </div>

            <strong>{item.value}</strong>
            <h3>{item.label}</h3>
            <p>{item.description}</p>
        </motion.article>
    );
}

function DatasetPartition() {
    const partitions = [
        {
            name: "Training",
            count: 51000,
            percentage: (51000 / 70000) * 100,
            color: "#a855f7",
            description: "Used to train the classifiers",
        },
        {
            name: "Validation",
            count: 9000,
            percentage: (9000 / 70000) * 100,
            color: "#ec4899",
            description: "Used to evaluate development performance",
        },
        {
            name: "Official Test",
            count: 10000,
            percentage: (10000 / 70000) * 100,
            color: "#818cf8",
            description: "Separate official MNIST test partition",
        },
    ];

    return (
        <div className="report-dataset">
            <div className="report-dataset-heading">
                <div>
                    <span className="report-kicker">
                        DATASET OVERVIEW
                    </span>

                    <h3>70,000 Handwritten Digits</h3>
                </div>

                <Database size={28} />
            </div>

            <div className="report-partition-track">
                {partitions.map((partition) => (
                    <motion.div
                        key={partition.name}
                        className="report-partition-segment"
                        style={{
                            background: partition.color,
                        }}
                        initial={{ width: 0 }}
                        whileInView={{
                            width: `${partition.percentage}%`,
                        }}
                        viewport={{ once: true }}
                        transition={{ duration: 0.9 }}
                        title={`${partition.name}: ${partition.count.toLocaleString()} images`}
                    />
                ))}
            </div>

            <div className="report-partition-grid">
                {partitions.map((partition) => (
                    <div
                        key={partition.name}
                        className="report-partition-card"
                        style={{
                            "--report-accent": partition.color,
                        }}
                    >
                        <span className="report-partition-label">
                            <i />
                            {partition.name}
                        </span>

                        <strong>
                            {partition.count.toLocaleString()}
                        </strong>

                        <p>{partition.description}</p>
                    </div>
                ))}
            </div>
        </div>
    );
}

function ClassifierCard({ classifier }) {
    const Icon = classifier.icon;

    return (
        <motion.article
            className="report-classifier-card"
            style={{
                "--report-accent": classifier.color,
            }}
            whileHover={{ y: -3 }}
        >
            <div className="report-classifier-top">
                <div className="report-classifier-icon">
                    <Icon size={23} />
                </div>

                <span className="report-classifier-tag">
                    {classifier.abbreviation}
                </span>
            </div>

            <h3>{classifier.name}</h3>

            <p>{classifier.description}</p>

            <div className="report-classifier-detail">
                {classifier.detail}
            </div>

            <div className="report-classifier-point">
                <CheckCircle2 size={17} />

                <div>
                    <strong>Strength</strong>
                    <p>{classifier.strength}</p>
                </div>
            </div>

            <div className="report-classifier-point limitation">
                <Info size={17} />

                <div>
                    <strong>Consideration</strong>
                    <p>{classifier.limitation}</p>
                </div>
            </div>
        </motion.article>
    );
}

function OptimizationTable() {
    return (
        <div className="report-table-wrapper">
            <table className="report-table">
                <thead>
                    <tr>
                        <th>Classifier</th>
                        <th>Baseline</th>
                        <th>Optimized</th>
                        <th>Improvement</th>
                    </tr>
                </thead>

                <tbody>
                    {optimizationData.classifiers.map(
                        (model) => (
                            <tr key={model.id}>
                                <td>{model.name}</td>

                                <td>
                                    {formatPercent(
                                        model.baseline_accuracy
                                    )}
                                </td>

                                <td>
                                    {formatPercent(
                                        model.optimized_accuracy
                                    )}
                                </td>

                                <td
                                    className={
                                        model.accuracy_gain_percentage_points > 0
                                            ? "report-positive"
                                            : ""
                                    }
                                >
                                    {model.accuracy_gain_percentage_points > 0
                                        ? "+"
                                        : ""}
                                    {model.accuracy_gain_percentage_points.toFixed(2)}
                                    {" pp"}
                                </td>
                            </tr>
                        )
                    )}
                </tbody>
            </table>
        </div>
    );
}

export default function ResearchReport() {
    const verification =
        integrityData.development_benchmark.verification;

    return (
        <div className="page report-page">

            {/* Research Hero */}

            <motion.header
                className="report-hero"
                initial={{ opacity: 0, y: 15 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.5 }}
            >
                <div className="report-hero-content">
                    <span className="report-hero-badge">
                        <BookOpen size={16} />
                        RESEARCH DOCUMENTATION
                    </span>

                    <h1>
                        Behind the
                        <span> Recognition.</span>
                    </h1>

                    <p className="report-hero-subtitle">
                        A Comparative Study of Machine Learning
                        Classifiers for Handwritten Digit Recognition
                    </p>

                    <p className="report-hero-description">
                        Exploring how machine learning classifiers
                        recognize handwritten digits, how their
                        performance can be improved, and what their
                        results reveal about accuracy, efficiency,
                        and reliability.
                    </p>

                    <div className="report-hero-tags">
                        <span>MNIST Dataset</span>
                        <span>Machine Learning</span>
                        <span>Experimental Research</span>
                    </div>

                    <div className="report-actions">
                        <a
                            href="#full-report"
                            className="report-button primary"
                        >
                            <FileText size={18} />
                            Full Research Report
                            <ArrowRight size={17} />
                        </a>

                        <Link
                            to="/analysis"
                            className="report-button secondary"
                        >
                            <BarChart3 size={18} />
                            Explore Analysis
                        </Link>
                    </div>
                </div>

                <div
                    className="report-hero-visual"
                    aria-hidden="true"
                >
                    <div className="report-orbit orbit-one" />
                    <div className="report-orbit orbit-two" />
                    <div className="report-orbit orbit-three" />

                    <motion.div
                        className="report-visual-core"
                        animate={{ y: [0, -8, 0] }}
                        transition={{
                            duration: 5,
                            repeat: Infinity,
                            ease: "easeInOut",
                        }}
                    >
                        <FileText size={65} strokeWidth={1.3} />
                    </motion.div>

                    <div className="report-visual-node node-one">
                        <Brain size={23} />
                    </div>

                    <div className="report-visual-node node-two">
                        <Database size={23} />
                    </div>

                    <div className="report-visual-node node-three">
                        <TrendingUp size={23} />
                    </div>

                    <div className="report-visual-node node-four">
                        <ShieldCheck size={23} />
                    </div>
                </div>
            </motion.header>

            {/* Research Highlights */}

            <div className="report-highlight-grid">
                {highlights.map((item, index) => (
                    <ResearchHighlight
                        key={item.label}
                        item={item}
                        index={index}
                    />
                ))}
            </div>

            {/* Project Background */}

            <ReportSection
                number="01"
                title="From Classroom to Independent Research"
                description="The motivation and development behind PatternLab."
                icon={GraduationCap}
            >
                <div className="report-background-grid">
                    <article className="report-card report-prose">
                        <span className="report-kicker">
                            WHERE IT STARTED
                        </span>

                        <h3>Beyond the Original Assignment</h3>

                        <p>
                            This project originally began as an
                            assignment for CSC 4444 — Artificial
                            Intelligence at Louisiana State University.
                            The assignment introduced several machine
                            learning algorithms and required their
                            implementation and evaluation using
                            handwritten digit images.
                        </p>

                        <p>
                            After completing the original assignment,
                            I wanted to continue exploring machine
                            learning beyond the classroom requirements.
                            Rather than simply comparing which
                            classifier achieved the highest accuracy,
                            I wanted to understand why certain models
                            performed better than others, how their
                            performance could be improved, and what
                            limitations each model presented.
                        </p>

                        <p>
                            PatternLab was developed as an independent
                            extension of that original project,
                            combining machine learning implementation,
                            experimental research, data visualization,
                            and full-stack application development.
                        </p>
                    </article>

                    <article className="report-card">
                        <span className="report-kicker">
                            PROJECT EVOLUTION
                        </span>

                        <div className="report-timeline">
                            {[
                                {
                                    title: "Course Assignment",
                                    description:
                                        "Implement and evaluate handwritten digit classifiers.",
                                },
                                {
                                    title: "Independent Extension",
                                    description:
                                        "Expand the original implementations and experimental procedures.",
                                },
                                {
                                    title: "Research and Analysis",
                                    description:
                                        "Investigate optimization, classification errors, efficiency, and reproducibility.",
                                },
                                {
                                    title: "PatternLab",
                                    description:
                                        "Connect the research with an interactive machine learning application.",
                                },
                            ].map((item, index) => (
                                <div
                                    className="report-timeline-item"
                                    key={item.title}
                                >
                                    <span className="report-timeline-number">
                                        {index + 1}
                                    </span>

                                    <div>
                                        <h4>{item.title}</h4>
                                        <p>{item.description}</p>
                                    </div>
                                </div>
                            ))}
                        </div>
                    </article>
                </div>
            </ReportSection>

            {/* Research Objectives */}

            <ReportSection
                number="02"
                title="Research Objectives"
                description="Understanding more than which classifier achieves the highest accuracy."
                icon={Target}
            >
                <div className="report-objective-grid">
                    {objectives.map((objective, index) => (
                        <motion.article
                            className="report-objective"
                            key={objective}
                            whileHover={{ y: -3 }}
                        >
                            <span>
                                {String(index + 1).padStart(2, "0")}
                            </span>

                            <p>{objective}</p>
                        </motion.article>
                    ))}
                </div>
            </ReportSection>

            {/* Dataset and Methodology */}

            <ReportSection
                number="03"
                title="Dataset and Experimental Methodology"
                description="Preparing consistent data and evaluating classifiers under defined experimental conditions."
                icon={Database}
            >
                <DatasetPartition />

                <div className="report-method-grid">
                    <article className="report-card report-prose">
                        <span className="report-kicker">
                            DATA PREPARATION
                        </span>

                        <h3>Preparing the Images</h3>

                        <p>
                            MNIST contains grayscale images of
                            handwritten digits ranging from zero
                            through nine. Each image contains
                            28 × 28 pixels.
                        </p>

                        <p>
                            Pixel values were normalized to a range
                            between zero and one. Images were flattened
                            into 784 numerical features where required,
                            while the CNN retained the original
                            two-dimensional image structure.
                        </p>
                    </article>

                    <article className="report-card report-prose">
                        <span className="report-kicker">
                            EXPERIMENTAL CONFIGURATIONS
                        </span>

                        <h3>Quick and Development Experiments</h3>

                        <p>
                            The quick configuration used 5,000
                            training images and 1,000 validation
                            images to explore model behavior and
                            training settings efficiently.
                        </p>

                        <p>
                            The development configuration used
                            51,000 training images and 9,000
                            validation images to evaluate the
                            baseline classifiers on a larger
                            dataset.
                        </p>
                    </article>

                    <article className="report-card report-prose">
                        <span className="report-kicker">
                            PERFORMANCE EVALUATION
                        </span>

                        <h3>Measuring Model Performance</h3>

                        <p>
                            Accuracy, precision, recall, and F1-score
                            were used to evaluate classification
                            performance using images that were not
                            included in model training.
                        </p>

                        <p>
                            Additional experiments examined individual
                            classification errors, training convergence,
                            prediction speed, training time, and
                            computational trade-offs.
                        </p>
                    </article>
                </div>
            </ReportSection>

            {/* Classifier Implementations */}

            <ReportSection
                number="04"
                title="Classifier Implementations"
                description="Five different approaches to the same handwritten digit recognition problem."
                icon={Brain}
            >
                <div className="report-classifier-grid">
                    {classifiers.map((classifier) => (
                        <ClassifierCard
                            key={classifier.abbreviation}
                            classifier={classifier}
                        />
                    ))}
                </div>

                <Link
                    to="/comparison"
                    className="report-text-link"
                >
                    Explore the complete model comparison
                    <ArrowRight size={17} />
                </Link>
            </ReportSection>

            {/* Experimental Findings */}

            <ReportSection
                number="05"
                title="Experimental Findings"
                description="What the experiments revealed about model performance, learning, and efficiency."
                icon={FlaskConical}
            >
                <div className="report-card">
                    <span className="report-kicker">
                        HYPERPARAMETER OPTIMIZATION
                    </span>

                    <h3>Baseline vs. Optimized Performance</h3>

                    <p className="report-card-description">
                        Quick experiments using 5,000 training
                        images and 1,000 validation images.
                    </p>

                    <OptimizationTable />

                    <div className="report-table-note">
                        <Lightbulb size={18} />

                        <p>
                            The unchanged KNN and Naive Bayes results
                            are expected because their configurations
                            were not modified. The other classifiers
                            received changes to their training settings.
                        </p>
                    </div>
                </div>

                <div className="report-findings-grid">
                    {findings.map((finding) => {
                        const Icon = finding.icon;

                        return (
                            <article
                                key={finding.title}
                                className="report-finding-card"
                                style={{
                                    "--report-accent": finding.color,
                                }}
                            >
                                <div className="report-finding-icon">
                                    <Icon size={23} />
                                </div>

                                <h3>{finding.title}</h3>

                                <p>{finding.description}</p>

                                <div className="report-finding-metric">
                                    <strong>{finding.metric}</strong>
                                    <span>{finding.metricLabel}</span>
                                </div>

                                <Link
                                    to={finding.link}
                                    className="report-text-link"
                                >
                                    {finding.linkLabel}
                                    <ArrowRight size={16} />
                                </Link>
                            </article>
                        );
                    })}
                </div>

                <article className="report-card report-prose">
                    <span className="report-kicker">
                        ACCURACY AND EFFICIENCY
                    </span>

                    <h3>Understanding Computational Trade-Offs</h3>

                    <p>
                        A classifier that achieves the highest
                        accuracy is not necessarily the fastest
                        or most computationally efficient.
                    </p>

                    <p>
                        Pareto analysis was used to investigate
                        these trade-offs. A model is considered
                        Pareto-optimal when no other model can
                        improve upon its performance in one area
                        without performing worse in another.
                    </p>

                    <p>
                        The optimized CNN appeared on the Pareto
                        frontier across all four evaluated objective
                        combinations in the quick benchmark analysis.
                        This demonstrates its competitive balance
                        between recognition accuracy and computational
                        performance under those experimental conditions.
                    </p>
                </article>
            </ReportSection>

            {/* Reproducibility */}

            <ReportSection
                number="06"
                title="Research Reliability and Reproducibility"
                description="Ensuring that experimental comparisons use consistent recorded datasets."
                icon={ShieldCheck}
            >
                <div className="report-integrity-grid">
                    <article className="report-card report-prose">
                        <span className="report-kicker">
                            DATASET INTEGRITY
                        </span>

                        <h3>SHA-256 Fingerprint Verification</h3>

                        <p>
                            Dataset fingerprints provide a way to
                            detect changes in the contents of
                            experimental data.
                        </p>

                        <p>
                            PatternLab records fingerprints for
                            training, validation, and evaluation
                            images and labels. These fingerprints
                            can be compared to identify dataset
                            mismatches before benchmark results
                            are compared.
                        </p>

                        <p>
                            Fingerprint verification was introduced
                            as part of the project's reproducibility
                            improvements and was validated through
                            development benchmark experiments.
                            Earlier quick benchmarks predate this
                            verification system.
                        </p>

                        <Link
                            to="/analysis"
                            className="report-text-link"
                        >
                            Explore dataset integrity
                            <ArrowRight size={17} />
                        </Link>
                    </article>

                    <article className="report-verification-card">
                        <ShieldCheck size={43} />

                        <span className="report-kicker">
                            VERIFICATION RESULTS
                        </span>

                        <strong>18/18</strong>

                        <h3>Automated Unit Tests Passed</h3>

                        <div className="report-verification-divider" />

                        <strong>
                            {verification.fingerprints_checked}/6
                        </strong>

                        <h3>Matching Dataset Fingerprints</h3>

                        <p>
                            Development Naive Bayes benchmark
                            verification.
                        </p>

                        <span className="report-verified-badge">
                            <CheckCircle2 size={16} />

                            {verification.verified
                                ? "Verified"
                                : "Unverified"}
                        </span>
                    </article>
                </div>
            </ReportSection>

            {/* Interactive Application */}

            <ReportSection
                number="07"
                title="From Research to Application"
                description="Connecting experimental findings with a practical machine learning demonstration."
                icon={Cpu}
            >
                <div className="report-card report-prose">
                    <h3>The PatternLab Recognition Studio</h3>

                    <p>
                        PatternLab includes an interactive application
                        that allows users to draw or upload handwritten
                        digits and generate predictions using the
                        trained classifiers.
                    </p>

                    <p>
                        Users can explore individual model predictions,
                        compare all seven classifier variants, examine
                        the processed input image, and view model scores
                        and prediction times.
                    </p>

                    <p>
                        The application brings together the research
                        and implementation, allowing visitors to
                        investigate how different classifiers respond
                        to the same handwritten input.
                    </p>

                    <Link
                        to="/recognition"
                        className="report-button primary"
                    >
                        <Brain size={18} />
                        Launch Recognition Studio
                        <ArrowRight size={17} />
                    </Link>
                </div>
            </ReportSection>

            {/* Research Considerations */}

            <ReportSection
                number="08"
                title="Research Considerations"
                description="Understanding the factors that influence machine learning performance and experimental results."
                icon={Info}
            >
                <div className="report-limitations-grid">
                    {considerations.map((consideration) => (
                        <article
                            key={consideration.title}
                            className="report-limitation-card"
                        >
                            <Info size={20} />

                            <div>
                                <h3>{consideration.title}</h3>
                                <p>{consideration.description}</p>
                            </div>
                        </article>
                    ))}
                </div>

                <article className="report-card">
                    <span className="report-kicker">
                        RESEARCH EXTENSIONS
                    </span>

                    <h3>Beyond Handwritten Digit Recognition</h3>

                    <p className="report-card-description">
                        The concepts explored in PatternLab can also
                        serve as a foundation for other machine
                        learning research and applications.
                    </p>

                    <div className="report-future-grid">
                        {researchExtensions.map((item) => (
                            <div
                                className="report-future-item"
                                key={item}
                            >
                                <ArrowRight size={17} />
                                <p>{item}</p>
                            </div>
                        ))}
                    </div>
                </article>
            </ReportSection>

            {/* Conclusion */}

            <ReportSection
                number="09"
                title="Conclusion"
                description="What this project demonstrates and what I learned throughout its development."
                icon={Lightbulb}
            >
                <article className="report-card report-conclusion report-prose">
                    <p>
                        PatternLab demonstrates how different machine
                        learning classifiers approach handwritten digit
                        recognition and how their performance can be
                        evaluated beyond classification accuracy alone.
                    </p>

                    <p>
                        The experiments showed that relatively simple
                        algorithms can achieve competitive recognition
                        accuracy, while neural networks can benefit
                        significantly from improved training settings.
                    </p>

                    <p>
                        The research also demonstrated the importance
                        of examining classification errors, training
                        convergence, computational efficiency, and
                        dataset consistency when evaluating machine
                        learning systems.
                    </p>

                    <p>
                        Developing PatternLab allowed me to expand upon
                        concepts introduced in my Artificial Intelligence
                        course and apply them within a larger independent
                        project.
                    </p>

                    <p className="report-conclusion-highlight">
                        By combining machine learning research with an
                        interactive application, PatternLab provides a
                        platform for exploring not only what a classifier
                        predicts, but also how its performance,
                        limitations, and computational requirements
                        compare with other approaches.
                    </p>
                </article>
            </ReportSection>

            {/* Full Research Report */}

            <motion.section
                id="full-report"
                className="report-document-card"
                initial={{ opacity: 0, y: 15 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true }}
            >
                <div className="report-document-icon">
                    <FileText size={42} strokeWidth={1.5} />
                </div>

                <div className="report-document-content">
                    <span className="report-kicker">
                        COMPLETE RESEARCH DOCUMENTATION
                    </span>

                    <h2>Read the Full Research Report</h2>

                    <p>
                        A comprehensive look at the methodology,
                        classifier implementations, experimental
                        figures, performance comparisons, and
                        research findings behind PatternLab.
                    </p>

                    <div className="report-document-tags">
                        <span>Research Methodology</span>
                        <span>Experimental Figures</span>
                        <span>Performance Analysis</span>
                        <span>References</span>
                    </div>

                    <div className="report-actions">
                        <a
                            href={`${import.meta.env.BASE_URL}PatternLab_Research_Report.pdf`}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="report-button primary"
                        >
                            <Download size={18} />
                            View Full Research Report
                        </a>

                        <Link
                            to="/analysis"
                            className="report-button secondary"
                        >
                            Explore Interactive Analysis
                            <ArrowRight size={17} />
                        </Link>
                    </div>
                </div>
            </motion.section>

        </div>
    );
}