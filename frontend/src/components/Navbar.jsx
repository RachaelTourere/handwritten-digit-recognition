import { NavLink } from "react-router-dom";
import { motion } from "motion/react";

import {
    BrainCircuit,
    LayoutGrid,
    PenLine,
    Layers3,
    ChartNoAxesCombined,
    FileText,
} from "lucide-react";

const navigation = [
    {
        name: "Overview",
        path: "/",
        icon: LayoutGrid,
    },
    {
        name: "Recognition",
        path: "/recognition",
        icon: PenLine,
    },
    {
        name: "Models",
        path: "/comparison",
        icon: Layers3,
    },
    {
        name: "Analysis",
        path: "/analysis",
        icon: ChartNoAxesCombined,
    },
    {
        name: "Report",
        path: "/report",
        icon: FileText,
    },
];

const statusLabels = {
    checking: "Connecting",
    online: "API Online",
    unavailable: "Model Unavailable",
    offline: "API Offline",
};

export default function Navbar({ backendStatus }) {
    return (
        <header className="studio-navbar">

            <NavLink to="/" className="studio-brand">
                <div className="studio-logo">
                    <BrainCircuit size={25} />
                </div>

                <div className="brand-text">
                    <strong>Pattern<span>Lab</span></strong>
                    <small>Machine Learning Lab</small>
                </div>
            </NavLink>

            <nav className="studio-navigation" aria-label="Main navigation">

                {navigation.map(({ name, path, icon: Icon }) => (
                    <NavLink
                        key={path}
                        to={path}
                        end={path === "/"}
                        className={({ isActive }) =>
                            `studio-nav-link ${isActive ? "active" : ""}`
                        }
                    >
                        {({ isActive }) => (
                            <>
                                <Icon size={17} />
                                <span>{name}</span>

                                {isActive && (
                                    <motion.div
                                        layoutId="navigation-indicator"
                                        className="navigation-indicator"
                                        transition={{
                                            type: "spring",
                                            stiffness: 350,
                                            damping: 30,
                                        }}
                                    />
                                )}
                            </>
                        )}
                    </NavLink>
                ))}

            </nav>

            <div
                className={`connection-status ${backendStatus}`}
                role="status"
            >
                <span className="status-dot" />
                {statusLabels[backendStatus]}
            </div>

        </header>
    );
}