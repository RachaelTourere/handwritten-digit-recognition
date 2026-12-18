import { useState } from "react";

import {
    ShieldCheck,
    ShieldAlert,
    Database,
    Fingerprint,
    CheckCircle2,
    AlertTriangle,
    Copy,
    Check,
    ChevronDown,
    FlaskConical,
    Layers,
    LockKeyhole,
    GitCompareArrows,
    FileCheck,
} from "lucide-react";

import { motion, AnimatePresence } from "motion/react";

import integrityData from "../../data/datasetIntegrity.json";

import {
    AnalysisPanel,
    AnalysisStat,
    AnalysisNotice,
} from "./AnalysisShared";

import {
    formatNumber,
    formatPercent,
} from "./analysisUtils";


const FINGERPRINT_GROUPS = [
    {
        id: "training",
        label: "Training Dataset",
        description:
            "Images and labels used to train the classifiers.",
        sampleCount: 51000,
    },
    {
        id: "validation",
        label: "Validation Dataset",
        description:
            "Images and labels reserved for validation.",
        sampleCount: 9000,
    },
    {
        id: "evaluation",
        label: "Evaluation Dataset",
        description:
            "The validation partition used for development-mode evaluation.",
        sampleCount: 9000,
    },
];


const DATASET_PARTITIONS = [
    {
        label: "Training",
        count: 51000,
        color: "#a855f7",
        description: "Model parameter learning",
    },
    {
        label: "Validation",
        count: 9000,
        color: "#ec4899",
        description: "Development evaluation",
    },
    {
        label: "Official Test",
        count: 10000,
        color: "#818cf8",
        description: "Reserved for future final evaluation",
    },
];


const INTEGRITY_TEST_SUMMARY = {
    passed: 18,
    total: 18,
};


function VerificationBadge({ verified }) {
    const Icon = verified
        ? ShieldCheck
        : ShieldAlert;

    return (
        <span
            className={
                `integrity-badge ${
                    verified ? "verified" : "unverified"
                }`
            }
        >
            <Icon size={16} />

            {verified
                ? "Verified"
                : "Legacy — Unverified"}
        </span>
    );
}


function FingerprintValue({
    label,
    value,
}) {
    const [copyStatus, setCopyStatus] =
        useState("idle");

    async function copyFingerprint() {
        try {
            await navigator.clipboard.writeText(value);

            setCopyStatus("copied");
        } catch {
            setCopyStatus("failed");
        }
    }

    return (
        <div className="fingerprint-value">

            <div className="fingerprint-value-heading">

                <span>{label}</span>

                <button
                    type="button"
                    className="fingerprint-copy-button"
                    onClick={copyFingerprint}
                    aria-label={`Copy ${label}`}
                >
                    {copyStatus === "copied" ? (
                        <Check size={15} />
                    ) : (
                        <Copy size={15} />
                    )}

                    {copyStatus === "copied"
                        ? "Copied"
                        : "Copy"}
                </button>

            </div>

            <code>{value}</code>

            {copyStatus === "failed" && (
                <small role="status">
                    Clipboard access unavailable.
                    Select the fingerprint to copy it manually.
                </small>
            )}

        </div>
    );
}


function FingerprintGroup({
    group,
    fingerprints,
}) {
    const [expanded, setExpanded] =
        useState(false);

    const imageHash =
        fingerprints[`${group.id}_image_sha256`];

    const labelHash =
        fingerprints[`${group.id}_label_sha256`];

    const contentId =
        `fingerprint-group-${group.id}`;

    return (
        <div className="fingerprint-group">

            <button
                type="button"
                className="fingerprint-group-header"
                aria-expanded={expanded}
                aria-controls={contentId}
                onClick={() =>
                    setExpanded(previous => !previous)
                }
            >
                <div className="fingerprint-group-icon">

                    <Fingerprint size={24} />

                </div>

                <div className="fingerprint-group-title">

                    <strong>{group.label}</strong>

                    <span>
                        {formatNumber(group.sampleCount)}
                        {" samples · 2 fingerprints"}
                    </span>

                </div>

                <motion.div
                    animate={{
                        rotate: expanded ? 180 : 0,
                    }}
                    transition={{ duration: 0.2 }}
                >
                    <ChevronDown size={20} />
                </motion.div>

            </button>

            <AnimatePresence initial={false}>

                {expanded && (
                    <motion.div
                        id={contentId}
                        className="fingerprint-group-content"
                        initial={{
                            height: 0,
                            opacity: 0,
                        }}
                        animate={{
                            height: "auto",
                            opacity: 1,
                        }}
                        exit={{
                            height: 0,
                            opacity: 0,
                        }}
                        transition={{ duration: 0.25 }}
                    >
                        <p>{group.description}</p>

                        <FingerprintValue
                            label="Image Array SHA-256"
                            value={imageHash}
                        />

                        <FingerprintValue
                            label="Label Array SHA-256"
                            value={labelHash}
                        />

                    </motion.div>
                )}

            </AnimatePresence>

        </div>
    );
}


function FingerprintComparison({
    title,
    first,
    second,
}) {
    const matches = first === second;

    const Icon = matches
        ? CheckCircle2
        : AlertTriangle;

    return (
        <div className="fingerprint-comparison">

            <div
                className={
                    `fingerprint-comparison-icon ${
                        matches ? "matched" : "mismatched"
                    }`
                }
            >
                <Icon size={21} />
            </div>

            <div>

                <strong>{title}</strong>

                <span>
                    {matches
                        ? "Recorded fingerprints match"
                        : "Recorded fingerprints differ"}
                </span>

            </div>

            <span
                className={
                    matches
                        ? "analysis-positive"
                        : "analysis-negative"
                }
            >
                {matches ? "Match" : "Mismatch"}
            </span>

        </div>
    );
}


export default function DatasetIntegrity() {
    const evaluation =
        integrityData.development_evaluation;

    const development =
        integrityData.development_benchmark;

    const quick =
        integrityData.quick_benchmark;

    const fingerprints =
        development.fingerprints;

    const totalImages = DATASET_PARTITIONS.reduce(
        (sum, partition) => sum + partition.count,
        0
    );

    const fingerprintCount =
        Object.keys(fingerprints).length;

    const validFingerprintCount =
        Object.values(fingerprints).filter(
            value => /^[a-f0-9]{64}$/i.test(value)
        ).length;

    return (
        <div className="analysis-section">

            {/* Integrity overview */}

            <AnalysisPanel
                title="Dataset Integrity and Reproducibility"
                description="Investigate the cryptographic fingerprinting and verification procedures used in the experimental research."
                icon={ShieldCheck}
            >
                <div className="integrity-overview-banner">

                    <div className="integrity-overview-icon">

                        <ShieldCheck size={36} />

                    </div>

                    <div>

                        <span>RESEARCH DATA INTEGRITY</span>

                        <h3>
                            SHA-256 Fingerprint Verification
                        </h3>

                        <p>
                            Recorded dataset consistency checks
                            support reproducible experimental
                            comparisons.
                        </p>

                    </div>

                    <VerificationBadge
                        verified={
                            development.verification.verified
                        }
                    />

                </div>

                <div className="analysis-stat-grid four">

                    <AnalysisStat
                        label="Fingerprint Algorithm"
                        value={integrityData.algorithm}
                        description="256-bit cryptographic digest"
                        icon={Fingerprint}
                    />

                    <AnalysisStat
                        label="Fingerprints Checked"
                        value={
                            development.verification
                                .fingerprints_checked
                        }
                        description="Development Naive Bayes comparison"
                        icon={FileCheck}
                        color="#34d399"
                        index={1}
                    />

                    <AnalysisStat
                        label="Integrity Unit Tests"
                        value={
                            `${INTEGRITY_TEST_SUMMARY.passed}/` +
                            `${INTEGRITY_TEST_SUMMARY.total}`
                        }
                        description="Previously recorded test results"
                        icon={FlaskConical}
                        color="#ec4899"
                        index={2}
                    />

                    <AnalysisStat
                        label="Dataset Seed"
                        value={evaluation.dataset_seed}
                        description="Reproducible partitioning"
                        icon={Database}
                        color="#818cf8"
                        index={3}
                    />

                </div>

                <AnalysisNotice>
                    This dashboard displays recorded experimental
                    verification results. It does not independently
                    recalculate dataset hashes or execute the
                    Python integrity test suite.
                </AnalysisNotice>

            </AnalysisPanel>


            {/* Dataset partitioning */}

            <AnalysisPanel
                title="Dataset Partitioning"
                description="Training, validation, and reserved testing partitions used throughout the research."
                icon={Database}
            >
                <div className="analysis-stat-grid three">

                    <AnalysisStat
                        label="Total MNIST Images"
                        value={formatNumber(totalImages)}
                        icon={Database}
                    />

                    <AnalysisStat
                        label="Image Resolution"
                        value="28 × 28"
                        description="Grayscale images"
                        icon={Layers}
                        color="#ec4899"
                    />

                    <AnalysisStat
                        label="Validation Split"
                        value={formatPercent(
                            evaluation.validation_ratio,
                            0
                        )}
                        description="Of the official training set"
                        icon={GitCompareArrows}
                        color="#818cf8"
                    />

                </div>

                <div className="dataset-partition-track">

                    {DATASET_PARTITIONS.map(partition => (
                        <motion.div
                            key={partition.label}
                            initial={{ width: 0 }}
                            animate={{
                                width: `${
                                    partition.count /
                                    totalImages * 100
                                }%`,
                            }}
                            transition={{ duration: 0.8 }}
                            style={{
                                background: partition.color,
                            }}
                            title={
                                `${partition.label}: ` +
                                `${formatNumber(partition.count)} images`
                            }
                        />
                    ))}

                </div>

                <div className="dataset-partition-grid">

                    {DATASET_PARTITIONS.map(partition => (
                        <div
                            key={partition.label}
                            className="dataset-partition-card"
                            style={{
                                "--partition-color":
                                    partition.color,
                            }}
                        >
                            <span>{partition.label}</span>

                            <strong>
                                {formatNumber(partition.count)}
                            </strong>

                            <small>
                                {formatPercent(
                                    partition.count / totalImages
                                )}
                                {" of complete MNIST"}
                            </small>

                            <p>{partition.description}</p>

                        </div>
                    ))}

                </div>

                <div className="research-table-wrapper">

                    <table className="research-table">

                        <thead>
                            <tr>
                                <th>Experiment Mode</th>
                                <th>Training</th>
                                <th>Validation</th>
                                <th>Official Test</th>
                                <th>Status</th>
                            </tr>
                        </thead>

                        <tbody>

                            <tr>
                                <td>Quick</td>
                                <td>5,000</td>
                                <td>1,000</td>
                                <td>Not evaluated</td>
                                <td className="analysis-positive">
                                    Completed
                                </td>
                            </tr>

                            <tr>
                                <td>Development</td>
                                <td>51,000</td>
                                <td>9,000</td>
                                <td>Not evaluated</td>
                                <td className="analysis-positive">
                                    Baseline completed
                                </td>
                            </tr>

                            <tr>
                                <td>Full Evaluation</td>
                                <td>51,000</td>
                                <td>9,000</td>
                                <td>10,000 reserved</td>
                                <td className="analysis-pending">
                                    Planned
                                </td>
                            </tr>

                        </tbody>

                    </table>

                </div>

                <AnalysisNotice warning>
                    The official MNIST test partition remains
                    reserved for future final evaluation.
                    Current reported accuracy measurements
                    describe validation performance, not
                    official test-set performance.
                </AnalysisNotice>

            </AnalysisPanel>


            {/* Verification records */}

            <AnalysisPanel
                title="Experimental Verification Records"
                description="Distinguish verified dataset comparisons from historical experiments without recorded fingerprints."
                icon={FileCheck}
            >
                <div className="integrity-record-grid">

                    <div className="integrity-record">

                        <div className="integrity-record-heading">

                            <ShieldCheck size={26} />

                            <VerificationBadge
                                verified={
                                    development.verification
                                        .verified
                                }
                            />

                        </div>

                        <span>DEVELOPMENT BENCHMARK</span>

                        <h3>Naive Bayes Comparison</h3>

                        <p>
                            Baseline and optimized development
                            benchmark records were compared using
                            six recorded dataset fingerprints.
                        </p>

                        <div className="integrity-record-details">

                            <div>
                                <span>Algorithm</span>

                                <strong>
                                    {
                                        development.verification
                                            .fingerprint_algorithm
                                    }
                                </strong>
                            </div>

                            <div>
                                <span>Fingerprints Checked</span>

                                <strong>
                                    {
                                        development.verification
                                            .fingerprints_checked
                                    }
                                </strong>
                            </div>

                            <div>
                                <span>Verification Status</span>

                                <strong className="analysis-positive">
                                    {
                                        development.verification
                                            .status
                                    }
                                </strong>
                            </div>

                        </div>

                    </div>

                    <div className="integrity-record legacy">

                        <div className="integrity-record-heading">

                            <ShieldAlert size={26} />

                            <VerificationBadge
                                verified={
                                    quick.verification.verified
                                }
                            />

                        </div>

                        <span>HISTORICAL QUICK BENCHMARK</span>

                        <h3>All Classifier Variants</h3>

                        <p>
                            These benchmark runs were completed
                            before cryptographic dataset fingerprint
                            recording was introduced.
                        </p>

                        <div className="integrity-record-details">

                            <div>
                                <span>Algorithm</span>

                                <strong>
                                    {
                                        quick.verification
                                            .fingerprint_algorithm
                                        ?? "Not recorded"
                                    }
                                </strong>
                            </div>

                            <div>
                                <span>Fingerprints Checked</span>

                                <strong>
                                    {
                                        quick.verification
                                            .fingerprints_checked
                                    }
                                </strong>
                            </div>

                            <div>
                                <span>Verification Status</span>

                                <strong className="analysis-pending">
                                    Legacy unverified
                                </strong>
                            </div>

                        </div>

                    </div>

                </div>

                <AnalysisNotice>
                    Legacy-unverified status indicates missing
                    historical fingerprint records. It does not
                    establish that the datasets were different,
                    corrupted, or manipulated.
                </AnalysisNotice>

            </AnalysisPanel>


            {/* Cryptographic fingerprints */}

            <AnalysisPanel
                title="Cryptographic Dataset Fingerprints"
                description="Explore recorded SHA-256 digests for the development benchmark dataset arrays."
                icon={Fingerprint}
            >
                <div className="analysis-stat-grid three">

                    <AnalysisStat
                        label="Recorded Fingerprints"
                        value={fingerprintCount}
                        icon={Fingerprint}
                    />

                    <AnalysisStat
                        label="Digest Length"
                        value="256 bits"
                        description="64 hexadecimal characters"
                        icon={LockKeyhole}
                        color="#ec4899"
                    />

                    <AnalysisStat
                        label="Valid Digest Format"
                        value={
                            `${validFingerprintCount}/` +
                            `${fingerprintCount}`
                        }
                        description="Hexadecimal format check"
                        icon={CheckCircle2}
                        color="#34d399"
                    />

                </div>

                <div className="fingerprint-group-list">

                    {FINGERPRINT_GROUPS.map(group => (
                        <FingerprintGroup
                            key={group.id}
                            group={group}
                            fingerprints={fingerprints}
                        />
                    ))}

                </div>

                <AnalysisNotice>
                    These fingerprints are calculated from
                    dataset array bytes. Changes to the
                    recorded byte sequence would generally
                    produce a different SHA-256 digest.
                    Valid hexadecimal formatting alone does
                    not establish dataset integrity.
                </AnalysisNotice>

            </AnalysisPanel>


            {/* Recorded fingerprint comparisons */}

            <AnalysisPanel
                title="Recorded Fingerprint Consistency"
                description="Compare fingerprints across the development evaluation and benchmark records."
                icon={GitCompareArrows}
            >
                <div className="fingerprint-comparison-list">

                    <FingerprintComparison
                        title="Validation Images vs. Evaluation Images"
                        first={
                            fingerprints.validation_image_sha256
                        }
                        second={
                            fingerprints.evaluation_image_sha256
                        }
                    />

                    <FingerprintComparison
                        title="Validation Labels vs. Evaluation Labels"
                        first={
                            fingerprints.validation_label_sha256
                        }
                        second={
                            fingerprints.evaluation_label_sha256
                        }
                    />

                    <FingerprintComparison
                        title="Development Evaluation vs. Benchmark Images"
                        first={evaluation.image_sha256}
                        second={
                            fingerprints.evaluation_image_sha256
                        }
                    />

                    <FingerprintComparison
                        title="Development Evaluation vs. Benchmark Labels"
                        first={evaluation.label_sha256}
                        second={
                            fingerprints.evaluation_label_sha256
                        }
                    />

                </div>

                <AnalysisNotice>
                    Development-mode evaluation uses the
                    validation partition. Matching validation
                    and evaluation fingerprints are therefore
                    expected. These comparisons check recorded
                    digest strings rather than independently
                    hashing the underlying arrays.
                </AnalysisNotice>

            </AnalysisPanel>


            {/* Dataset metadata */}

            <AnalysisPanel
                title="Development Evaluation Metadata"
                description="Recorded properties of the dataset arrays used for development-mode evaluation."
                icon={Database}
            >
                <div className="research-table-wrapper">

                    <table className="research-table">

                        <thead>
                            <tr>
                                <th>Property</th>
                                <th>Recorded Value</th>
                            </tr>
                        </thead>

                        <tbody>

                            <tr>
                                <td>Dataset</td>
                                <td>{integrityData.dataset}</td>
                            </tr>

                            <tr>
                                <td>Experiment Mode</td>
                                <td>{evaluation.mode}</td>
                            </tr>

                            <tr>
                                <td>Configuration</td>
                                <td>{evaluation.configuration}</td>
                            </tr>

                            <tr>
                                <td>Random Seed</td>
                                <td>{evaluation.dataset_seed}</td>
                            </tr>

                            <tr>
                                <td>Validation Ratio</td>
                                <td>
                                    {formatPercent(
                                        evaluation.validation_ratio
                                    )}
                                </td>
                            </tr>

                            <tr>
                                <td>Evaluation Split</td>
                                <td>{evaluation.evaluation_split}</td>
                            </tr>

                            <tr>
                                <td>Evaluation Samples</td>
                                <td>
                                    {formatNumber(
                                        evaluation.sample_count
                                    )}
                                </td>
                            </tr>

                            <tr>
                                <td>Image Array Shape</td>
                                <td>
                                    ({evaluation.image_shape.join(", ")})
                                </td>
                            </tr>

                            <tr>
                                <td>Label Array Shape</td>
                                <td>
                                    ({evaluation.label_shape.join(", ")})
                                </td>
                            </tr>

                            <tr>
                                <td>Image Data Type</td>
                                <td>{evaluation.image_dtype}</td>
                            </tr>

                            <tr>
                                <td>Label Data Type</td>
                                <td>{evaluation.label_dtype}</td>
                            </tr>

                            <tr>
                                <td>Fingerprint Algorithm</td>
                                <td>{integrityData.algorithm}</td>
                            </tr>

                        </tbody>

                    </table>

                </div>

            </AnalysisPanel>


            {/* Automated testing */}

            <AnalysisPanel
                title="Automated Integrity Testing"
                description="Previously recorded results from the Python dataset fingerprint validation test suite."
                icon={FlaskConical}
            >
                <div className="integrity-test-banner">

                    <div className="integrity-test-icon">

                        <CheckCircle2 size={38} />

                    </div>

                    <div>

                        <span>RECORDED TEST SUITE RESULTS</span>

                        <h3>
                            {INTEGRITY_TEST_SUMMARY.passed} of{" "}
                            {INTEGRITY_TEST_SUMMARY.total}
                            {" tests passed"}
                        </h3>

                        <p>
                            Automated testing supports reliable
                            fingerprint comparison and validation
                            behavior.
                        </p>

                    </div>

                </div>

                <div className="analysis-stat-grid three">

                    <AnalysisStat
                        label="Total Tests"
                        value={INTEGRITY_TEST_SUMMARY.total}
                        icon={FlaskConical}
                    />

                    <AnalysisStat
                        label="Passed"
                        value={INTEGRITY_TEST_SUMMARY.passed}
                        icon={CheckCircle2}
                        color="#34d399"
                    />

                    <AnalysisStat
                        label="Failed"
                        value={
                            INTEGRITY_TEST_SUMMARY.total -
                            INTEGRITY_TEST_SUMMARY.passed
                        }
                        icon={AlertTriangle}
                        color="#fb7185"
                    />

                </div>

                <div className="analysis-findings-grid">

                    <div className="analysis-finding">

                        <span>01 — CONSISTENCY</span>

                        <h3>Matching Fingerprints</h3>

                        <p>
                            Verify that compatible records with
                            matching dataset fingerprints are
                            accepted by the comparison procedure.
                        </p>

                    </div>

                    <div className="analysis-finding">

                        <span>02 — MISMATCH DETECTION</span>

                        <h3>Inconsistent Dataset Records</h3>

                        <p>
                            Detect differing fingerprints and
                            reject incompatible experimental
                            dataset comparisons.
                        </p>

                    </div>

                    <div className="analysis-finding">

                        <span>03 — INPUT VALIDATION</span>

                        <h3>Fingerprint Record Validation</h3>

                        <p>
                            Validate required fingerprint fields,
                            supported algorithms, and expected
                            hexadecimal digest formatting.
                        </p>

                    </div>

                    <div className="analysis-finding">

                        <span>04 — LEGACY COMPATIBILITY</span>

                        <h3>Historical Experiment Handling</h3>

                        <p>
                            Distinguish permitted legacy quick-mode
                            comparisons from development comparisons
                            requiring complete fingerprint records.
                        </p>

                    </div>

                </div>

                <AnalysisNotice>
                    These are historical unit test results.
                    The dashboard does not rerun the test suite
                    when the page is opened.
                </AnalysisNotice>

            </AnalysisPanel>


            {/* Research methodology */}

            <AnalysisPanel
                title="Integrity Verification Methodology"
                description="The procedure used to record and compare experimental dataset fingerprints."
                icon={LockKeyhole}
            >
                <div className="integrity-methodology">

                    {[
                        {
                            title: "Reproducible Dataset Partitioning",
                            description:
                                "Use a fixed random seed and consistent " +
                                "partitioning procedure to prepare " +
                                "training and validation arrays.",
                        },
                        {
                            title: "Array Byte Representation",
                            description:
                                "Convert dataset arrays to contiguous " +
                                "byte representations before calculating " +
                                "cryptographic digests.",
                        },
                        {
                            title: "SHA-256 Digest Calculation",
                            description:
                                "Calculate separate SHA-256 fingerprints " +
                                "for image arrays and label arrays.",
                        },
                        {
                            title: "Experimental Metadata Recording",
                            description:
                                "Store dataset fingerprints alongside " +
                                "experimental configuration and " +
                                "evaluation metadata.",
                        },
                        {
                            title: "Fingerprint Comparison",
                            description:
                                "Compare required recorded fingerprints " +
                                "before accepting compatible " +
                                "benchmark comparisons.",
                        },
                    ].map((step, index) => (
                        <div
                            key={step.title}
                            className="integrity-methodology-step"
                        >
                            <div className="integrity-step-number">

                                {String(index + 1).padStart(2, "0")}

                            </div>

                            <div>

                                <h3>{step.title}</h3>

                                <p>{step.description}</p>

                            </div>

                        </div>
                    ))}

                </div>

            </AnalysisPanel>


            {/* Research limitations */}

            <AnalysisPanel
                title="Verification Scope and Limitations"
                description="Important distinctions when interpreting cryptographic dataset verification."
                icon={ShieldAlert}
            >
                <div className="integrity-notes-list">

                    {integrityData.methodological_notes.map(
                        (note, index) => (
                            <div
                                key={note}
                                className="integrity-note"
                            >
                                <span>
                                    {String(index + 1)
                                        .padStart(2, "0")}
                                </span>

                                <p>{note}</p>

                            </div>
                        )
                    )}

                </div>

                <AnalysisNotice warning>
                    SHA-256 fingerprint matching supports
                    dataset consistency checks but does not
                    independently establish dataset authenticity,
                    trusted provenance, absence of data leakage,
                    or protection against deliberate modification
                    of both the data and its recorded fingerprints.
                    Array shape and data type are recorded
                    separately from the byte-level digest.
                </AnalysisNotice>

            </AnalysisPanel>

        </div>
    );
}