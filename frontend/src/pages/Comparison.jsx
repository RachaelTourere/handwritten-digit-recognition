import { useState } from "react";
import { Link } from "react-router-dom";
import { motion, AnimatePresence } from "motion/react";

import {
    Layers3,
    Database,
    Target,
    BrainCircuit,
    BarChart3,
    ChevronDown,
    ArrowRight,
    ArrowDown,
    ArrowUp,
    CheckCircle2,
    AlertTriangle,
    Info,
    Trophy,
    Cpu,
    Network,
    FlaskConical,
    Activity,
} from "lucide-react";

import {
    BarChart,
    Bar,
    XAxis,
    YAxis,
    CartesianGrid,
    Tooltip,
    Legend,
    ResponsiveContainer,
} from "recharts";

import researchData from "../data/modelPerformance.json";
import { classifierProfiles } from "../data/classifierProfiles";

const METRICS = [
    {
        id: "accuracy",
        label: "Accuracy",
        color: "#a855f7",
        description: "Fraction of correctly classified images.",
    },
    {
        id: "precision",
        label: "Precision",
        color: "#ec4899",
        description: "Macro-averaged precision across digit classes.",
    },
    {
        id: "recall",
        label: "Recall",
        color: "#818cf8",
        description: "Macro-averaged recall across digit classes.",
    },
    {
        id: "f1_score",
        label: "F1-Score",
        color: "#34d399",
        description: "Macro-averaged F1-score across digit classes.",
    },
];

const EXPERIMENTS = [
    {
        id: "development_baseline",
        label: "Development Baseline",
        description: "Full training partition",
    },
    {
        id: "quick_baseline",
        label: "Quick Baseline",
        description: "Initial training configuration",
    },
    {
        id: "quick_optimized",
        label: "Quick Optimized",
        description: "Adjusted training configuration",
    },
];

const MODEL_COLORS = {
    knn_1: "#818cf8",
    knn_3: "#818cf8",
    knn_5: "#818cf8",
    naive_bayes: "#34d399",
    linear: "#fbbf24",
    mlp: "#ec4899",
    cnn: "#a855f7",
};

function formatPercentage(value) {
    return `${(value * 100).toFixed(2)}%`;
}

function formatNumber(value) {
    return value.toLocaleString();
}

export default function Comparison() {
    const [experimentId, setExperimentId] = useState(
        "development_baseline"
    );

    const [selectedMetric, setSelectedMetric] = useState(
        "accuracy"
    );

    const [expandedProfile, setExpandedProfile] = useState(
        "cnn"
    );

    const [sortField, setSortField] = useState("accuracy");
    const [sortDirection, setSortDirection] = useState("desc");

    const experiment = researchData.experiments[experimentId];

    const models = experiment.classifiers;

    const metric = METRICS.find(
        item => item.id === selectedMetric
    );

    const rankedModels = [...models].sort(
        (a, b) => b[selectedMetric] - a[selectedMetric]
    );

    const sortedModels = [...models].sort((a, b) => {
        const direction = sortDirection === "asc" ? 1 : -1;

        if (sortField === "name") {
            return direction * a.name.localeCompare(b.name);
        }

        return direction * (a[sortField] - b[sortField]);
    });

    const chartData = models.map(model => ({
        name: model.name,
        accuracy: model.accuracy * 100,
        precision: model.precision * 100,
        recall: model.recall * 100,
        f1_score: model.f1_score * 100,
    }));

    const statistics = [
        {
            label: "Classifier Families",
            value: researchData.classifier_family_count,
            icon: BrainCircuit,
        },
        {
            label: "Evaluated Variants",
            value: researchData.classifier_variant_count,
            icon: Layers3,
        },
        {
            label: "Training Images",
            value: experiment.configuration.train_size,
            icon: Database,
        },
        {
            label: "Validation Images",
            value: experiment.configuration.val_size,
            icon: Target,
        },
    ];

    function handleSort(field) {
        if (field === sortField) {
            setSortDirection(current =>
                current === "asc" ? "desc" : "asc"
            );
        } else {
            setSortField(field);
            setSortDirection(field === "name" ? "asc" : "desc");
        }
    }

    function renderSortIndicator(field) {
        if (sortField !== field) {
            return null;
        }

        return sortDirection === "asc"
            ? <ArrowUp size={13} />
            : <ArrowDown size={13} />;
    }

    return (
        <div className="page research-models-page">

            <div className="page-heading research-page-heading">
                <div>
                    <span className="eyebrow">
                        COMPARATIVE MACHINE LEARNING
                    </span>

                    <h1>
                        Classifier{" "}
                        <span className="gradient-text">
                            Research
                        </span>
                    </h1>

                    <p>
                        Explore five machine learning approaches,
                        seven classifier variants, and their
                        experimentally measured performance.
                    </p>
                </div>

                <div className="research-heading-badge">
                    <FlaskConical size={20} />
                    <span>MNIST Research</span>
                </div>
            </div>

            <div className="research-stat-grid">
                {statistics.map((stat, index) => (
                    <ResearchStat
                        key={stat.label}
                        stat={stat}
                        index={index}
                    />
                ))}
            </div>

            <section className="studio-panel experiment-panel">

                <div className="panel-heading">
                    <FlaskConical size={20} />
                    <h2>Experimental Configuration</h2>
                </div>

                <p className="panel-description">
                    Select an experiment to explore its measured
                    validation performance.
                </p>

                <div className="experiment-option-grid">
                    {EXPERIMENTS.map(option => (
                        <button
                            key={option.id}
                            type="button"
                            aria-pressed={experimentId === option.id}
                            className={`experiment-option ${
                                experimentId === option.id
                                    ? "active"
                                    : ""
                            }`}
                            onClick={() =>
                                setExperimentId(option.id)
                            }
                        >
                            <FlaskConical size={19} />

                            <strong>{option.label}</strong>

                            <span>{option.description}</span>

                            {experimentId === option.id && (
                                <motion.div
                                    layoutId="active-experiment"
                                    className="experiment-active-line"
                                />
                            )}
                        </button>
                    ))}
                </div>

                <div className="research-notice">
                    <Info size={17} />

                    <p>
                        All displayed measurements are validation
                        results. Quick experiments use smaller
                        dataset partitions and should not be treated
                        as directly equivalent to development
                        experiments.
                    </p>
                </div>
            </section>

            <section className="studio-panel leaderboard-panel">

                <div className="panel-heading">
                    <Trophy size={20} />
                    <h2>Performance Leaderboard</h2>
                </div>

                <p className="panel-description">
                    Rank classifiers by their measured
                    classification performance.
                </p>

                <div className="research-metric-tabs">
                    {METRICS.map(item => (
                        <button
                            type="button"
                            key={item.id}
                            aria-pressed={
                                selectedMetric === item.id
                            }
                            className={`research-metric-tab ${
                                selectedMetric === item.id
                                    ? "active"
                                    : ""
                            }`}
                            onClick={() =>
                                setSelectedMetric(item.id)
                            }
                        >
                            {item.label}
                        </button>
                    ))}
                </div>

                <div className="leaderboard-highlight">
                    <div className="leaderboard-trophy">
                        <Trophy size={26} />
                    </div>

                    <div>
                        <span>HIGHEST {metric.label.toUpperCase()}</span>

                        <h3>{rankedModels[0].name}</h3>
                    </div>

                    <motion.strong
                        key={`${experimentId}-${selectedMetric}`}
                        initial={{ opacity: 0, y: 5 }}
                        animate={{ opacity: 1, y: 0 }}
                    >
                        {formatPercentage(
                            rankedModels[0][selectedMetric]
                        )}
                    </motion.strong>
                </div>

                <div className="research-leaderboard">
                    {rankedModels.map((model, index) => (
                        <motion.div
                            layout
                            key={model.id}
                            className="leaderboard-row"
                            transition={{
                                layout: {
                                    duration: 0.35,
                                },
                            }}
                        >
                            <span
                                className={`leaderboard-rank ${
                                    index === 0 ? "first" : ""
                                }`}
                            >
                                {String(index + 1).padStart(2, "0")}
                            </span>

                            <span className="leaderboard-model-name">
                                {model.name}

                                {model.id === "cnn" && (
                                    <small>DEFAULT</small>
                                )}
                            </span>

                            <div className="leaderboard-track">
                                <motion.div
                                    className="leaderboard-fill"
                                    style={{
                                        background:
                                            MODEL_COLORS[model.id],
                                    }}
                                    initial={{ width: 0 }}
                                    animate={{
                                        width: `${
                                            model[selectedMetric] * 100
                                        }%`,
                                    }}
                                    transition={{
                                        duration: 0.65,
                                        ease: "easeOut",
                                    }}
                                />
                            </div>

                            <strong>
                                {formatPercentage(
                                    model[selectedMetric]
                                )}
                            </strong>
                        </motion.div>
                    ))}
                </div>

                <div className="research-notice">
                    <Info size={17} />
                    <p>{metric.description}</p>
                </div>
            </section>

            <section className="studio-panel research-chart-panel">

                <div className="panel-heading">
                    <BarChart3 size={20} />
                    <h2>Multi-Metric Comparison</h2>
                </div>

                <p className="panel-description">
                    Compare accuracy, macro precision,
                    macro recall, and macro F1-score.
                </p>

                <div className="research-grouped-chart">
                    <ResponsiveContainer
                        width="100%"
                        height="100%"
                    >
                        <BarChart
                            data={chartData}
                            margin={{
                                top: 20,
                                right: 15,
                                bottom: 45,
                                left: 0,
                            }}
                        >
                            <CartesianGrid
                                stroke="#302442"
                                strokeDasharray="4 4"
                                vertical={false}
                            />

                            <XAxis
                                dataKey="name"
                                tick={{
                                    fill: "#a39ab8",
                                    fontSize: 11,
                                }}
                                interval={0}
                                angle={-18}
                                textAnchor="end"
                                tickLine={false}
                                axisLine={false}
                            />

                            <YAxis
                                domain={[0, 100]}
                                tickFormatter={value =>
                                    `${value}%`
                                }
                                tick={{
                                    fill: "#a39ab8",
                                    fontSize: 11,
                                }}
                                tickLine={false}
                                axisLine={false}
                            />

                            <Tooltip
                                cursor={{
                                    fill: "rgba(168,85,247,0.06)",
                                }}
                                contentStyle={{
                                    background: "#1a1428",
                                    border: "1px solid #302442",
                                    borderRadius: "12px",
                                    color: "#f5f3ff",
                                }}
                                labelStyle={{
                                    color: "#f5f3ff",
                                }}
                                formatter={value =>
                                    `${Number(value).toFixed(2)}%`
                                }
                            />

                            <Legend
                                wrapperStyle={{
                                    fontSize: "12px",
                                }}
                            />

                            {METRICS.map(item => (
                                <Bar
                                    key={item.id}
                                    dataKey={item.id}
                                    name={item.label}
                                    fill={item.color}
                                    radius={[4, 4, 0, 0]}
                                    animationDuration={750}
                                />
                            ))}
                        </BarChart>
                    </ResponsiveContainer>
                </div>
            </section>

            <section className="classifier-profiles-section">

                <div className="research-section-heading">
                    <span className="eyebrow">
                        UNDERSTANDING THE ALGORITHMS
                    </span>

                    <h2>Classifier Architectures</h2>

                    <p>
                        Explore the methodology, strengths,
                        limitations, and computational
                        characteristics of each classifier.
                    </p>
                </div>

                <div className="classifier-profile-list">
                    {classifierProfiles.map(profile => (
                        <ClassifierProfile
                            key={profile.id}
                            profile={profile}
                            models={models}
                            expanded={
                                expandedProfile === profile.id
                            }
                            onToggle={() =>
                                setExpandedProfile(current =>
                                    current === profile.id
                                        ? null
                                        : profile.id
                                )
                            }
                        />
                    ))}
                </div>

                <p className="complexity-footnote">
                    Complexity notation: N = training examples,
                    D = input features, C = classes,
                    E = training epochs, P = model parameters.
                    Expressions describe simplified dominant
                    computational costs.
                </p>
            </section>

            <section className="studio-panel research-table-panel">

                <div className="panel-heading">
                    <Activity size={20} />
                    <h2>Detailed Evaluation Results</h2>
                </div>

                <p className="panel-description">
                    Select a column heading to sort the
                    experimental measurements.
                </p>

                <div className="research-table-wrapper">
                    <table className="research-table">
                        <thead>
                            <tr>
                                <th>
                                    <button
                                        onClick={() =>
                                            handleSort("name")
                                        }
                                    >
                                        Classifier
                                        {renderSortIndicator("name")}
                                    </button>
                                </th>

                                {METRICS.map(item => (
                                    <th key={item.id}>
                                        <button
                                            onClick={() =>
                                                handleSort(item.id)
                                            }
                                        >
                                            {item.label}

                                            {renderSortIndicator(
                                                item.id
                                            )}
                                        </button>
                                    </th>
                                ))}

                                <th>Samples</th>
                            </tr>
                        </thead>

                        <tbody>
                            {sortedModels.map(model => (
                                <tr key={model.id}>
                                    <td>
                                        <span
                                            className="research-model-dot"
                                            style={{
                                                background:
                                                    MODEL_COLORS[
                                                        model.id
                                                    ],
                                            }}
                                        />

                                        {model.name}
                                    </td>

                                    {METRICS.map(item => (
                                        <td key={item.id}>
                                            {formatPercentage(
                                                model[item.id]
                                            )}
                                        </td>
                                    ))}

                                    <td>
                                        {formatNumber(
                                            model.sample_count
                                        )}
                                    </td>
                                </tr>
                            ))}
                        </tbody>
                    </table>
                </div>
            </section>

            <section className="studio-panel model-rationale-panel">

                <div className="panel-heading">
                    <BrainCircuit size={20} />
                    <h2>Why CNN Is the Default</h2>
                </div>

                <p className="panel-description">
                    Model selection involves more than choosing
                    the highest accuracy.
                </p>

                <div className="rationale-model-grid">
                    <div className="rationale-model-card">
                        <Trophy size={24} />

                        <span>DEVELOPMENT ACCURACY LEADER</span>

                        <h3>KNN (k=1)</h3>

                        <strong>
                            {formatPercentage(
                                researchData.experiments
                                    .development_baseline
                                    .classifiers.find(
                                        model =>
                                            model.id === "knn_1"
                                    ).accuracy
                            )}
                        </strong>

                        <p>
                            Highest measured development
                            validation accuracy, but requires
                            stored training examples and
                            distance calculations during inference.
                        </p>
                    </div>

                    <div className="rationale-model-card preferred">
                        <BrainCircuit size={24} />

                        <span>PATTERNLAB DEFAULT</span>

                        <h3>CNN</h3>

                        <strong>
                            {formatPercentage(
                                researchData.experiments
                                    .development_baseline
                                    .classifiers.find(
                                        model =>
                                            model.id === "cnn"
                                    ).accuracy
                            )}
                        </strong>

                        <p>
                            Compact architecture with 9,098
                            learned parameters and spatial
                            feature extraction, making it
                            suitable for interactive inference.
                        </p>
                    </div>
                </div>

                <div className="rationale-benefits">
                    <div>
                        <Cpu size={20} />
                        <strong>Efficient Inference</strong>
                        <p>
                            Avoids searching the entire
                            training dataset for each prediction.
                        </p>
                    </div>

                    <div>
                        <Network size={20} />
                        <strong>Spatial Learning</strong>
                        <p>
                            Learns local image features through
                            convolutional operations.
                        </p>
                    </div>

                    <div>
                        <Database size={20} />
                        <strong>Compact Model</strong>
                        <p>
                            Stores learned parameters rather
                            than retaining training examples
                            for inference.
                        </p>
                    </div>
                </div>

                <Link
                    to="/recognition"
                    className="button button-primary"
                >
                    Explore Live Predictions
                    <ArrowRight size={18} />
                </Link>
            </section>

            <section className="studio-panel methodology-panel">

                <div className="panel-heading">
                    <Info size={20} />
                    <h2>Experimental Methodology</h2>
                </div>

                <div className="methodology-stat-grid">
                    <div>
                        <span>Dataset</span>
                        <strong>MNIST</strong>
                    </div>

                    <div>
                        <span>Image Resolution</span>
                        <strong>28 × 28</strong>
                    </div>

                    <div>
                        <span>Input Features</span>
                        <strong>784</strong>
                    </div>

                    <div>
                        <span>Digit Classes</span>
                        <strong>10</strong>
                    </div>
                </div>

                <div className="methodology-notes">
                    {researchData.methodology.notes.map(note => (
                        <div key={note}>
                            <Info size={16} />
                            <p>{note}</p>
                        </div>
                    ))}
                </div>

                <div className="research-limitation">
                    <AlertTriangle size={20} />

                    <div>
                        <strong>Evaluation Limitation</strong>

                        <p>
                            Classification performance was measured
                            using separate validation datasets,
                            allowing each classifier to be evaluated
                            on images not used during training.
                        </p>
                    </div>
                </div>
            </section>
        </div>
    );
}

function ResearchStat({ stat, index }) {
    const Icon = stat.icon;

    return (
        <motion.div
            className="research-stat-card"
            initial={{ opacity: 0, y: 15 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: index * 0.08 }}
        >
            <div className="research-stat-icon">
                <Icon size={22} />
            </div>

            <motion.strong
                key={stat.value}
                initial={{ opacity: 0, y: 5 }}
                animate={{ opacity: 1, y: 0 }}
            >
                {formatNumber(stat.value)}
            </motion.strong>

            <span>{stat.label}</span>
        </motion.div>
    );
}

function ClassifierProfile({
    profile,
    models,
    expanded,
    onToggle,
}) {
    const variants = models.filter(model =>
        profile.variants.includes(model.id)
    );

    return (
        <article
            className={`classifier-profile ${
                expanded ? "expanded" : ""
            }`}
            style={{
                "--profile-color": profile.color,
            }}
        >
            <button
                type="button"
                className="classifier-profile-header"
                onClick={onToggle}
                aria-expanded={expanded}
            >
                <div className="classifier-profile-icon">
                    {profile.abbreviation}
                </div>

                <div className="classifier-profile-title">
                    <span>{profile.category}</span>
                    <h3>{profile.name}</h3>
                </div>

                {profile.isDefault && (
                    <span className="profile-default-badge">
                        DEFAULT
                    </span>
                )}

                <motion.div
                    animate={{
                        rotate: expanded ? 180 : 0,
                    }}
                >
                    <ChevronDown size={21} />
                </motion.div>
            </button>

            <AnimatePresence initial={false}>
                {expanded && (
                    <motion.div
                        className="classifier-profile-collapse"
                        initial={{ height: 0, opacity: 0 }}
                        animate={{ height: "auto", opacity: 1 }}
                        exit={{ height: 0, opacity: 0 }}
                        transition={{ duration: 0.3 }}
                    >
                        <div className="classifier-profile-content">

                            <p>{profile.description}</p>

                            <div className="profile-architecture">
                                {profile.architecture.map(
                                    (stage, index) => (
                                        <div
                                            className="architecture-step"
                                            key={stage}
                                        >
                                            <span>{stage}</span>

                                            {index <
                                                profile.architecture
                                                    .length - 1 && (
                                                <ArrowRight size={16} />
                                            )}
                                        </div>
                                    )
                                )}
                            </div>

                            <h4>Training Methodology</h4>

                            <p>{profile.methodology}</p>

                            <div className="profile-variant-grid">
                                {variants.map(model => (
                                    <div
                                        className="profile-variant"
                                        key={model.id}
                                    >
                                        <span>{model.name}</span>

                                        <strong>
                                            {formatPercentage(
                                                model.accuracy
                                            )}
                                        </strong>

                                        <small>
                                            Validation Accuracy
                                        </small>
                                    </div>
                                ))}
                            </div>

                            <div className="profile-pros-cons">
                                <div>
                                    <h4>
                                        <CheckCircle2 size={18} />
                                        Strengths
                                    </h4>

                                    {profile.strengths.map(item => (
                                        <p key={item}>{item}</p>
                                    ))}
                                </div>

                                <div>
                                    <h4>
                                        <AlertTriangle size={18} />
                                        Limitations
                                    </h4>

                                    {profile.limitations.map(item => (
                                        <p key={item}>{item}</p>
                                    ))}
                                </div>
                            </div>

                            <h4>Computational Characteristics</h4>

                            <div className="profile-complexity-grid">
                                {Object.entries(
                                    profile.complexity
                                ).map(([label, value]) => (
                                    <div key={label}>
                                        <span>{label}</span>
                                        <strong>{value}</strong>
                                    </div>
                                ))}

                                {profile.parameters && (
                                    <div>
                                        <span>Parameters</span>

                                        <strong>
                                            {formatNumber(
                                                profile.parameters
                                            )}
                                        </strong>
                                    </div>
                                )}
                            </div>

                            <Link
                                to="/recognition"
                                className="button button-secondary"
                            >
                                Try in Recognition Studio
                                <ArrowRight size={16} />
                            </Link>
                        </div>
                    </motion.div>
                )}
            </AnimatePresence>
        </article>
    );
}