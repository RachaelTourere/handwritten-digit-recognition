import { useState } from "react";

import {
    motion,
    AnimatePresence,
} from "motion/react";

import {
    FlaskConical,
    TrendingUp,
    Target,
    ShieldCheck,
    Activity,
    Grid3X3,
    ChartNoAxesCombined,
    Cpu,
    GitCompareArrows,
    ArrowUpRight,
    Database,
    Layers,
    BarChart3,
} from "lucide-react";

import { Link } from "react-router-dom";

import OptimizationAnalysis from "../components/analysis/OptimizationAnalysis";
import ErrorAnalysis from "../components/analysis/ErrorAnalysis";
import ConfusionMatrices from "../components/analysis/ConfusionMatrices";
import TrainingConvergence from "../components/analysis/TrainingConvergence";
import BenchmarkAnalysis from "../components/analysis/BenchmarkAnalysis";
import ParetoAnalysis from "../components/analysis/ParetoAnalysis";
import DatasetIntegrity from "../components/analysis/DatasetIntegrity";

import {
    AnalysisStat,
    AnalysisNotice,
} from "../components/analysis/AnalysisShared";

import {
    formatPercent,
    formatGain,
} from "../components/analysis/analysisUtils";

import optimizationData from "../data/optimizationResults.json";

import "../styles/analysis.css";


const RESEARCH_TABS = [
    {
        id: "optimization",
        label: "Optimization",
        icon: TrendingUp,
        component: OptimizationAnalysis,
        description:
            "Investigate the impact of training configuration adjustments on classifier performance.",
    },
    {
        id: "errors",
        label: "Error Analysis",
        icon: Activity,
        component: ErrorAnalysis,
        description:
            "Explore corrected errors, persistent errors, and newly introduced classification errors.",
    },
    {
        id: "confusion",
        label: "Confusion Matrices",
        icon: Grid3X3,
        component: ConfusionMatrices,
        description:
            "Examine relationships between actual and predicted handwritten digit classes.",
    },
    {
        id: "convergence",
        label: "Training Convergence",
        icon: ChartNoAxesCombined,
        component: TrainingConvergence,
        description:
            "Investigate learning behavior, validation performance, and generalization.",
    },
    {
        id: "benchmarking",
        label: "Benchmarking",
        icon: Cpu,
        component: BenchmarkAnalysis,
        description:
            "Compare computational efficiency using repeated experimental measurements.",
    },
    {
        id: "pareto",
        label: "Pareto Analysis",
        icon: GitCompareArrows,
        component: ParetoAnalysis,
        description:
            "Explore multi-objective trade-offs between accuracy and computational efficiency.",
    },
    {
        id: "integrity",
        label: "Dataset Integrity",
        icon: ShieldCheck,
        component: DatasetIntegrity,
        description:
            "Investigate cryptographic fingerprinting, dataset consistency, and research reproducibility.",
    },
];


export default function Analysis() {
    const [activeTab, setActiveTab] =
        useState("optimization");

    const selectedTab = RESEARCH_TABS.find(
        tab => tab.id === activeTab
    );

    const ActiveComponent = selectedTab.component;

    const ActiveIcon = selectedTab.icon;

    const classifiers = optimizationData.classifiers;

    const bestImprovement = [...classifiers].sort(
        (first, second) =>
            second.accuracy_gain_percentage_points -
            first.accuracy_gain_percentage_points
    )[0];

    const cnn = classifiers.find(
        model => model.id === "cnn"
    );

    const activeIndex = RESEARCH_TABS.findIndex(
        tab => tab.id === activeTab
    );

    function navigateResearch(direction) {
        const nextIndex = activeIndex + direction;

        if (
            nextIndex >= 0 &&
            nextIndex < RESEARCH_TABS.length
        ) {
            setActiveTab(RESEARCH_TABS[nextIndex].id);

            document
                .getElementById("research-navigation")
                ?.scrollIntoView({
                    block: "start",
                });
        }
    }

    return (
        <div className="analysis-page">

            {/* Research header */}

            <motion.section
                className="analysis-hero"
                initial={{ opacity: 0, y: 15 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.4 }}
            >

                <div className="analysis-hero-content">

                    <div className="analysis-hero-badge">

                        <FlaskConical size={16} />

                        EXPERIMENTAL RESEARCH LABORATORY

                    </div>

                    <h1>
                        Beyond{" "}
                        <span className="gradient-text">
                            Accuracy.
                        </span>
                    </h1>

                    <p>
                        Explore the experimental research behind
                        PatternLab. Investigate classification
                        performance, optimization, learning behavior,
                        computational efficiency, and dataset
                        reproducibility across seven machine learning
                        classifier variants.
                    </p>

                    <div className="analysis-hero-tags">

                        <span>
                            <Database size={15} />
                            MNIST Dataset
                        </span>

                        <span>
                            <Layers size={15} />
                            5 Classifier Families
                        </span>

                        <span>
                            <BarChart3 size={15} />
                            7 Research Sections
                        </span>

                    </div>

                    <Link
                        to="/report"
                        className="button button-secondary"
                    >
                        Explore Research Report

                        <ArrowUpRight size={17} />
                    </Link>

                </div>

                <div
                    className="analysis-hero-visual"
                    aria-hidden="true"
                >

                    <div className="research-orbit orbit-one" />

                    <div className="research-orbit orbit-two" />

                    <div className="research-orbit orbit-three" />

                    <motion.div
                        className="research-visual-core"
                        animate={{
                            y: [0, -8, 0],
                        }}
                        transition={{
                            duration: 4,
                            repeat: Infinity,
                            ease: "easeInOut",
                        }}
                    >
                        <FlaskConical size={52} />
                    </motion.div>

                    <div className="research-orbit-node node-one">
                        <TrendingUp size={23} />
                    </div>

                    <div className="research-orbit-node node-two">
                        <Cpu size={23} />
                    </div>

                    <div className="research-orbit-node node-three">
                        <ShieldCheck size={23} />
                    </div>

                    <div className="research-orbit-node node-four">
                        <Activity size={23} />
                    </div>

                    <div className="research-orbit-node node-five">
                        <Grid3X3 size={23} />
                    </div>

                </div>

            </motion.section>


            {/* Research highlights */}

            <div className="analysis-stat-grid four analysis-highlights">

                <AnalysisStat
                    label="Largest Accuracy Gain"
                    value={formatGain(
                        bestImprovement
                            .accuracy_gain_percentage_points
                    )}
                    description={
                        `${bestImprovement.name} · Quick experiment`
                    }
                    icon={TrendingUp}
                    color="#34d399"
                />

                <AnalysisStat
                    label="Optimized CNN Accuracy"
                    value={formatPercent(
                        cnn.optimized_accuracy
                    )}
                    description="Quick validation accuracy"
                    icon={Target}
                    color="#a855f7"
                    index={1}
                />

                <AnalysisStat
                    label="CNN Error Reduction"
                    value={
                        cnn.relative_error_reduction_percent == null
                            ? "N/A"
                            : `${cnn.relative_error_reduction_percent.toFixed(2)}%`
                    }
                    description="Relative reduction in validation errors"
                    icon={Activity}
                    color="#ec4899"
                    index={2}
                />

                <AnalysisStat
                    label="Integrity Tests Passed"
                    value="18/18"
                    description="Recorded automated test results"
                    icon={ShieldCheck}
                    color="#818cf8"
                    index={3}
                />

            </div>


            {/* Experimental scope */}

            <AnalysisNotice>
                Research measurements are drawn from completed
                quick-mode and development-mode experiments.
                The optimized quick-mode CNN achieved 97.60%
                validation accuracy, while the Recognition Studio
                uses development-mode baseline models.
                Official MNIST test-set evaluation remains reserved.
            </AnalysisNotice>


            {/* Research navigation */}

            <section
                id="research-navigation"
                className="analysis-navigation"
            >

                <div className="analysis-navigation-heading">

                    <div>

                        <span className="eyebrow">
                            EXPLORE THE RESEARCH
                        </span>

                        <h2>Experimental Investigation</h2>

                    </div>

                    <span className="analysis-section-counter">

                        {String(activeIndex + 1).padStart(2, "0")}

                        {" / "}

                        {String(RESEARCH_TABS.length).padStart(2, "0")}

                    </span>

                </div>

                <div
                    className="analysis-tabs"
                    role="group"
                    aria-label="Research sections"
                >

                    {RESEARCH_TABS.map(tab => {
                        const Icon = tab.icon;

                        const isActive =
                            tab.id === activeTab;

                        return (
                            <button
                                key={tab.id}
                                type="button"
                                className={
                                    `analysis-tab ${
                                        isActive ? "active" : ""
                                    }`
                                }
                                aria-pressed={isActive}
                                onClick={() =>
                                    setActiveTab(tab.id)
                                }
                            >

                                {isActive && (
                                    <motion.div
                                        layoutId="research-tab-indicator"
                                        className="analysis-tab-indicator"
                                        transition={{
                                            type: "spring",
                                            stiffness: 350,
                                            damping: 30,
                                        }}
                                    />
                                )}

                                <Icon size={18} />

                                <span>{tab.label}</span>

                            </button>
                        );
                    })}

                </div>

            </section>


            {/* Active research workspace */}

            <AnimatePresence mode="wait" initial={false}>

                <motion.div
                    key={activeTab}
                    className="analysis-workspace"
                    initial={{
                        opacity: 0,
                        y: 10,
                    }}
                    animate={{
                        opacity: 1,
                        y: 0,
                    }}
                    exit={{
                        opacity: 0,
                        y: -6,
                    }}
                    transition={{
                        duration: 0.2,
                    }}
                >

                    <div className="analysis-workspace-heading">

                        <div className="analysis-workspace-icon">

                            <ActiveIcon size={26} />

                        </div>

                        <div>

                            <span>
                                RESEARCH SECTION{" "}
                                {String(activeIndex + 1)
                                    .padStart(2, "0")}
                            </span>

                            <h2>{selectedTab.label}</h2>

                            <p>{selectedTab.description}</p>

                        </div>

                    </div>

                    <ActiveComponent />

                </motion.div>

            </AnimatePresence>


            {/* Sequential research navigation */}

            <div className="analysis-pagination">

                <button
                    type="button"
                    className="button button-secondary"
                    disabled={activeIndex === 0}
                    onClick={() =>
                        navigateResearch(-1)
                    }
                >
                    ← Previous Section
                </button>

                <span>
                    Section {activeIndex + 1} of{" "}
                    {RESEARCH_TABS.length}
                </span>

                <button
                    type="button"
                    className="button button-primary"
                    disabled={
                        activeIndex ===
                        RESEARCH_TABS.length - 1
                    }
                    onClick={() =>
                        navigateResearch(1)
                    }
                >
                    Next Section →
                </button>

            </div>


            {/* Research report callout */}

            <section className="analysis-report-callout">

                <div className="analysis-report-icon">

                    <FlaskConical size={30} />

                </div>

                <div>

                    <span>FROM EXPERIMENTS TO FINDINGS</span>

                    <h2>Explore the Complete Research</h2>

                    <p>
                        Discover the methodology, experimental
                        findings, classifier comparisons, limitations,
                        and future research directions behind
                        PatternLab.
                    </p>

                </div>

                <Link
                    to="/report"
                    className="button button-primary"
                >
                    Research Report

                    <ArrowUpRight size={17} />
                </Link>

            </section>

        </div>
    );
}