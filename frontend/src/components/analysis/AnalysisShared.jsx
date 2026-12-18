import { motion } from "motion/react";
import { Info, AlertTriangle } from "lucide-react";

export function AnalysisPanel({
    title,
    description,
    icon: Icon,
    children,
    className = "",
}) {
    return (
        <section
            className={`studio-panel analysis-panel ${className}`}
        >
            <div className="panel-heading">
                {Icon && <Icon size={20} />}
                <h2>{title}</h2>
            </div>

            {description && (
                <p className="panel-description">
                    {description}
                </p>
            )}

            {children}
        </section>
    );
}

export function AnalysisStat({
    label,
    value,
    description,
    icon: Icon,
    color = "#a855f7",
    index = 0,
}) {
    return (
        <motion.div
            className="analysis-stat-card"
            style={{ "--stat-color": color }}
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: index * 0.06 }}
        >
            {Icon && (
                <div className="analysis-stat-icon">
                    <Icon size={22} />
                </div>
            )}

            <span className="analysis-stat-label">
                {label}
            </span>

            <motion.strong
                key={value}
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
            >
                {value}
            </motion.strong>

            {description && (
                <small>{description}</small>
            )}
        </motion.div>
    );
}

export function AnalysisNotice({
    children,
    warning = false,
}) {
    const Icon = warning ? AlertTriangle : Info;

    return (
        <div
            className={`analysis-notice ${
                warning ? "warning" : ""
            }`}
        >
            <Icon size={18} />
            <div>{children}</div>
        </div>
    );
}

export function AnalysisSelector({
    label,
    value,
    options,
    onChange,
}) {
    return (
        <label className="analysis-selector">
            <span>{label}</span>

            <select
                value={value}
                onChange={event =>
                    onChange(event.target.value)
                }
            >
                {options.map(option => (
                    <option
                        key={option.id}
                        value={option.id}
                    >
                        {option.label || option.name}
                    </option>
                ))}
            </select>
        </label>
    );
}

export function ConfigurationSelector({
    value,
    onChange,
}) {
    return (
        <div
            className="analysis-toggle-group"
            role="group"
            aria-label="Experimental configuration"
        >
            {["baseline", "optimized"].map(profile => (
                <button
                    key={profile}
                    type="button"
                    aria-pressed={value === profile}
                    className={
                        value === profile ? "active" : ""
                    }
                    onClick={() => onChange(profile)}
                >
                    {profile === "baseline"
                        ? "Baseline"
                        : "Optimized"}
                </button>
            ))}
        </div>
    );
}