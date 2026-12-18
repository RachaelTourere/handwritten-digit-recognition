import { NavLink } from "react-router-dom";

import {
    BrainCircuit,
    LayoutDashboard,
    PenLine,
    GitCompareArrows,
    ChartNoAxesCombined,
    FileText,
} from "lucide-react";

const navigation = [
    {
        name: "Overview",
        path: "/",
        icon: LayoutDashboard,
    },
    {
        name: "Digit Recognition",
        path: "/recognition",
        icon: PenLine,
    },
    {
        name: "Model Comparison",
        path: "/comparison",
        icon: GitCompareArrows,
    },
    {
        name: "Experimental Analysis",
        path: "/analysis",
        icon: ChartNoAxesCombined,
    },
    {
        name: "Research Report",
        path: "/report",
        icon: FileText,
    },
];

export default function Sidebar() {
    return (
        <aside className="sidebar">
            <div className="brand">
                <div className="brand-icon">
                    <BrainCircuit size={27} />
                </div>

                <div>
                    <h2>Digit Recognition</h2>
                    <span>Machine Learning Lab</span>
                </div>
            </div>

            <div className="navigation-label">
                WORKSPACE
            </div>

            <nav className="navigation">
                {navigation.map(({ name, path, icon: Icon }) => (
                    <NavLink
                        key={path}
                        to={path}
                        end={path === "/"}
                        className={({ isActive }) =>
                            `nav-link ${isActive ? "active" : ""}`
                        }
                    >
                        <Icon size={19} />
                        <span>{name}</span>
                    </NavLink>
                ))}
            </nav>

            <div className="sidebar-footer">
                <span className="footer-label">
                    RESEARCH PROJECT
                </span>

                <p>Handwritten Digit Classification</p>
                <span>MNIST · Machine Learning</span>
            </div>
        </aside>
    );
}