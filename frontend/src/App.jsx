import { useEffect, useState } from "react";

import {
    BrowserRouter,
    Routes,
    Route,
    Navigate,
    useLocation,
} from "react-router-dom";

import {
    AnimatePresence,
    motion,
    MotionConfig,
} from "motion/react";

import Navbar from "./components/Navbar";

import Overview from "./pages/Overview";
import Recognition from "./pages/Recognition";
import Comparison from "./pages/Comparison";
import Analysis from "./pages/Analysis";
import ResearchReport from "./pages/ResearchReport";

import { checkHealth } from "./services/api";

import "./App.css";

function AnimatedRoutes() {
    const location = useLocation();

    return (
        <AnimatePresence mode="wait" initial={false}>
            <motion.div
                key={location.pathname}
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -6 }}
                transition={{ duration: 0.2 }}
            >
                <Routes location={location}>
                    <Route path="/" element={<Overview />} />

                    <Route
                        path="/recognition"
                        element={<Recognition />}
                    />

                    <Route
                        path="/comparison"
                        element={<Comparison />}
                    />

                    <Route
                        path="/analysis"
                        element={<Analysis />}
                    />

                    <Route
                        path="/report"
                        element={<ResearchReport />}
                    />

                    <Route
                        path="*"
                        element={<Navigate to="/" replace />}
                    />
                </Routes>
            </motion.div>
        </AnimatePresence>
    );
}

export default function App() {
    const [backendStatus, setBackendStatus] = useState("checking");

    useEffect(() => {
        let active = true;

        async function updateStatus() {
            try {
                const result = await checkHealth();

                if (active) {
                    setBackendStatus(
                        result.status === "healthy" &&
                        result.model_ready
                            ? "online"
                            : "unavailable"
                    );
                }
            } catch {
                if (active) {
                    setBackendStatus("offline");
                }
            }
        }

        updateStatus();

        const interval = setInterval(updateStatus, 15000);

        return () => {
            active = false;
            clearInterval(interval);
        };
    }, []);

    return (
        <MotionConfig reducedMotion="user">
            <BrowserRouter>

                <div className="ambient-background" aria-hidden="true">
                    <div className="ambient-orb orb-purple" />
                    <div className="ambient-orb orb-pink" />
                    <div className="ambient-orb orb-blue" />
                </div>

                <div className="app-shell">

                    <Navbar backendStatus={backendStatus} />

                    <main className="main-content">
                        <AnimatedRoutes />
                    </main>

                    <footer className="studio-footer">
                        <span>
                            PatternLab — Handwritten Digit Recognition
                        </span>

                        <span>
                            Machine Learning · MNIST · Interactive Research
                        </span>
                    </footer>

                </div>

            </BrowserRouter>
        </MotionConfig>
    );
}