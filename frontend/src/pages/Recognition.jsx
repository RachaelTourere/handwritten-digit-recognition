import { useEffect, useRef, useState } from "react";

import {
    PenLine,
    Upload,
    Eraser,
    Sparkles,
    Image as ImageIcon,
    AlertCircle,
    BrainCircuit,
    Info,
    LoaderCircle,
    Layers3,
    RefreshCw,
} from "lucide-react";

import DrawingCanvas from "../components/DrawingCanvas";
import PredictionResult from "../components/PredictionResult";
import ProbabilityChart from "../components/ProbabilityChart";
import ProcessedImage from "../components/ProcessedImage";
import ModelSelector from "../components/ModelSelector";
import ComparisonResults from "../components/ComparisonResults";

import {
    getModels,
    predictDigit,
    compareModels,
} from "../services/api";


const MAX_FILE_SIZE = 5 * 1024 * 1024;

const SUPPORTED_TYPES = [
    "image/png",
    "image/jpeg",
    "image/webp",
    "image/bmp",
    "image/x-ms-bmp",
];

const MODEL_DESCRIPTIONS = {
    cnn: (
        "The convolutional neural network learns spatial features " +
        "through convolution and pooling layers. It recognizes " +
        "local patterns such as curves, edges, and digit shapes."
    ),

    mlp: (
        "The multilayer perceptron processes flattened images " +
        "through fully connected layers with nonlinear activation. " +
        "It learns relationships between pixel intensities."
    ),

    linear: (
        "The linear classifier calculates weighted combinations " +
        "of pixel intensities. It was trained using squared-error " +
        "loss and gradient-based parameter updates."
    ),

    naive_bayes: (
        "Bernoulli Naive Bayes converts pixels into binary features " +
        "and estimates class probabilities using learned pixel " +
        "likelihoods and class priors."
    ),

    knn_1: (
        "K-Nearest Neighbors identifies the single closest " +
        "training image using Euclidean distance and predicts " +
        "its associated digit."
    ),

    knn_3: (
        "K-Nearest Neighbors identifies the three closest " +
        "training images using Euclidean distance and selects " +
        "the digit receiving the most votes."
    ),

    knn_5: (
        "K-Nearest Neighbors identifies the five closest " +
        "training images using Euclidean distance and selects " +
        "the digit receiving the most votes."
    ),
};


export default function Recognition() {
    const canvasRef = useRef(null);
    const fileInputRef = useRef(null);

    const [inputMode, setInputMode] = useState("draw");
    const [hasDrawing, setHasDrawing] = useState(false);

    const [uploadedFile, setUploadedFile] = useState(null);
    const [previewUrl, setPreviewUrl] = useState(null);

    const [models, setModels] = useState([]);
    const [selectedModel, setSelectedModel] = useState("cnn");
    const [predictionMode, setPredictionMode] = useState("single");

    const [modelsLoading, setModelsLoading] = useState(true);
    const [modelsError, setModelsError] = useState("");
    const [reloadCount, setReloadCount] = useState(0);

    const [result, setResult] = useState(null);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState("");


    // Retrieve available classifiers from the backend.
    useEffect(() => {
        let cancelled = false;

        async function loadAvailableModels() {
            try {
                const response = await getModels();

                if (cancelled) {
                    return;
                }

                const availableModels = response.models.filter(
                    model => model.available
                );

                setModels(response.models);

                setSelectedModel(current => {
                    if (
                        availableModels.some(
                            model => model.id === current
                        )
                    ) {
                        return current;
                    }

                    const defaultModel = availableModels.find(
                        model => model.id === response.default_model
                    );

                    return (
                        defaultModel?.id ||
                        availableModels[0]?.id ||
                        ""
                    );
                });

                if (availableModels.length === 0) {
                    setModelsError(
                        "No classifiers are currently available."
                    );
                } else {
                    setModelsError("");
                }

            } catch {
                if (!cancelled) {
                    setModels([]);

                    setModelsError(
                        "Unable to load classifiers. " +
                        "Make sure the PatternLab backend is running."
                    );
                }

            } finally {
                if (!cancelled) {
                    setModelsLoading(false);
                }
            }
        }

        loadAvailableModels();

        return () => {
            cancelled = true;
        };

    }, [reloadCount]);


    // Release uploaded image preview URLs.
    useEffect(() => {
        return () => {
            if (previewUrl) {
                URL.revokeObjectURL(previewUrl);
            }
        };
    }, [previewUrl]);


    const activeModel = models.find(
        model => model.id === selectedModel
    );

    const availableModelCount = models.filter(
        model => model.available
    ).length;


    function resetPrediction() {
        setResult(null);
        setError("");
    }


    function handleReloadModels() {
        if (loading || modelsLoading) {
            return;
        }

        setModelsLoading(true);
        setModelsError("");

        resetPrediction();

        setReloadCount(current => current + 1);
    }


    function handleModelChange(modelId) {
        if (loading || modelId === selectedModel) {
            return;
        }

        setSelectedModel(modelId);

        resetPrediction();
    }


    function handlePredictionModeChange(mode) {
        if (loading || mode === predictionMode) {
            return;
        }

        setPredictionMode(mode);

        resetPrediction();
    }


    function handleDrawingChange() {
        setHasDrawing(true);

        resetPrediction();
    }


    function handleModeChange(mode) {
        if (loading || mode === inputMode) {
            return;
        }

        setInputMode(mode);
        setHasDrawing(false);
        setUploadedFile(null);
        setPreviewUrl(null);

        resetPrediction();
    }


    function handleClear() {
        if (loading) {
            return;
        }

        canvasRef.current?.clear();

        setHasDrawing(false);
        setUploadedFile(null);
        setPreviewUrl(null);

        if (fileInputRef.current) {
            fileInputRef.current.value = "";
        }

        resetPrediction();
    }


    function handleFileSelection(file) {
        if (!file || loading) {
            return;
        }

        resetPrediction();

        setUploadedFile(null);
        setPreviewUrl(null);

        if (!SUPPORTED_TYPES.includes(file.type)) {
            setError(
                "Please select a PNG, JPEG, WEBP, or BMP image."
            );

            return;
        }

        if (file.size > MAX_FILE_SIZE) {
            setError("The image must not exceed 5 MB.");

            return;
        }

        if (file.size === 0) {
            setError("The selected image is empty.");

            return;
        }

        setUploadedFile(file);
        setPreviewUrl(URL.createObjectURL(file));
    }


    function handleFileChange(event) {
        handleFileSelection(event.target.files?.[0]);

        event.target.value = "";
    }


    function handleDrop(event) {
        event.preventDefault();

        handleFileSelection(
            event.dataTransfer.files?.[0]
        );
    }


    const modelsReady =
        !modelsLoading &&
        !modelsError &&
        (
            predictionMode === "compare"
                ? availableModelCount === 7
                : Boolean(activeModel?.available)
        );


    const hasInput =
        inputMode === "draw"
            ? hasDrawing
            : Boolean(uploadedFile);


    const canPredict = hasInput && modelsReady;


    async function handlePredict() {
        if (loading) {
            return;
        }

        if (!modelsReady) {
            setError(
                "The selected classification mode is unavailable."
            );

            return;
        }

        if (inputMode === "draw" && !hasDrawing) {
            setError(
                "Draw a digit before requesting a prediction."
            );

            return;
        }

        if (inputMode === "upload" && !uploadedFile) {
            setError(
                "Upload an image before requesting a prediction."
            );

            return;
        }

        setLoading(true);
        setError("");
        setResult(null);

        try {
            const file =
                inputMode === "draw"
                    ? await canvasRef.current.getImage()
                    : uploadedFile;

            const prediction =
                predictionMode === "compare"
                    ? await compareModels(file)
                    : await predictDigit(file, selectedModel);

            setResult(prediction);

        } catch (predictionError) {
            setError(
                predictionError instanceof Error
                    ? predictionError.message
                    : "Unable to generate a prediction."
            );

        } finally {
            setLoading(false);
        }
    }


    return (
        <div className="page recognition-page">

            <div className="page-heading recognition-heading">

                <div>
                    <span className="eyebrow">
                        INTERACTIVE MACHINE LEARNING
                    </span>

                    <h1>
                        Recognition{" "}
                        <span className="gradient-text">
                            Studio
                        </span>
                    </h1>

                    <p>
                        Draw. Predict. Explore how different
                        machine learning algorithms interpret
                        handwritten digits.
                    </p>
                </div>

                <div className="active-model-badge">

                    {predictionMode === "compare"
                        ? <Layers3 size={20} />
                        : <BrainCircuit size={20} />}

                    <div>
                        <span>
                            {predictionMode === "compare"
                                ? "CLASSIFICATION MODE"
                                : "ACTIVE CLASSIFIER"}
                        </span>

                        <strong>
                            {predictionMode === "compare"
                                ? "All Model Variants"
                                : activeModel?.name || "Unavailable"}
                        </strong>
                    </div>

                </div>

            </div>


            <ModelSelector
                models={models}
                selectedModel={selectedModel}
                onModelChange={handleModelChange}
                predictionMode={predictionMode}
                onModeChange={handlePredictionModeChange}
                disabled={loading || modelsLoading}
            />


            {modelsLoading && (
                <div className="model-service-status">

                    <LoaderCircle
                        size={19}
                        className="spinning"
                    />

                    <span>
                        Retrieving available classifiers...
                    </span>

                </div>
            )}


            {modelsError && (
                <div
                    className="model-service-error"
                    role="alert"
                >

                    <AlertCircle size={20} />

                    <span>{modelsError}</span>

                    <button
                        type="button"
                        className="button button-secondary"
                        onClick={handleReloadModels}
                        disabled={modelsLoading || loading}
                    >
                        <RefreshCw size={16} />
                        Retry
                    </button>

                </div>
            )}


            <div
                className={`recognition-grid ${
                    predictionMode === "compare"
                        ? "comparison-workspace-grid"
                        : ""
                }`}
            >

                <div className="workspace-column">

                    <section className="studio-panel input-panel">

                        <div className="panel-heading">
                            <PenLine size={20} />
                            <h2>Input Workspace</h2>
                        </div>

                        <p className="panel-description">
                            Provide a single handwritten digit
                            from 0 to 9.
                        </p>


                        <div className="input-tabs">

                            <button
                                type="button"
                                className={
                                    inputMode === "draw"
                                        ? "input-tab active"
                                        : "input-tab"
                                }
                                onClick={() =>
                                    handleModeChange("draw")
                                }
                                disabled={loading}
                                aria-pressed={inputMode === "draw"}
                            >
                                <PenLine size={17} />
                                Draw Digit
                            </button>

                            <button
                                type="button"
                                className={
                                    inputMode === "upload"
                                        ? "input-tab active"
                                        : "input-tab"
                                }
                                onClick={() =>
                                    handleModeChange("upload")
                                }
                                disabled={loading}
                                aria-pressed={inputMode === "upload"}
                            >
                                <Upload size={17} />
                                Upload Image
                            </button>

                        </div>


                        {inputMode === "draw" ? (

                            <div className="canvas-wrapper">

                                <DrawingCanvas
                                    ref={canvasRef}
                                    onChange={handleDrawingChange}
                                    disabled={loading}
                                />

                                {!hasDrawing && (
                                    <div className="canvas-placeholder">
                                        <PenLine size={28} />
                                        <span>
                                            Draw your digit here
                                        </span>
                                    </div>
                                )}

                                {loading && (
                                    <div
                                        className="canvas-scanner"
                                        aria-hidden="true"
                                    />
                                )}

                            </div>

                        ) : (

                            <div
                                className="upload-workspace"
                                onDragOver={event =>
                                    event.preventDefault()
                                }
                                onDrop={handleDrop}
                            >

                                <input
                                    ref={fileInputRef}
                                    type="file"
                                    accept=".png,.jpg,.jpeg,.webp,.bmp"
                                    onChange={handleFileChange}
                                    disabled={loading}
                                    hidden
                                />

                                {uploadedFile && previewUrl ? (

                                    <>
                                        <img
                                            src={previewUrl}
                                            alt="Uploaded handwritten digit"
                                            className="uploaded-preview"
                                        />

                                        <p className="uploaded-filename">
                                            {uploadedFile.name}
                                        </p>

                                        <button
                                            type="button"
                                            className="button button-secondary"
                                            onClick={() =>
                                                fileInputRef.current?.click()
                                            }
                                            disabled={loading}
                                        >
                                            Change Image
                                        </button>
                                    </>

                                ) : (

                                    <>
                                        <div className="upload-icon">
                                            <ImageIcon size={34} />
                                        </div>

                                        <h3>
                                            Upload a handwritten digit
                                        </h3>

                                        <p>
                                            Drag and drop an image here
                                            or browse your files.
                                        </p>

                                        <button
                                            type="button"
                                            className="button button-secondary"
                                            onClick={() =>
                                                fileInputRef.current?.click()
                                            }
                                            disabled={loading}
                                        >
                                            <Upload size={17} />
                                            Browse Files
                                        </button>

                                        <small>
                                            PNG, JPEG, WEBP, BMP · Max 5 MB
                                        </small>
                                    </>

                                )}

                            </div>

                        )}


                        <div className="workspace-actions">

                            <button
                                type="button"
                                className="button button-secondary"
                                onClick={handleClear}
                                disabled={loading}
                            >
                                <Eraser size={18} />
                                Clear
                            </button>

                            <button
                                type="button"
                                className="button button-primary predict-button"
                                onClick={handlePredict}
                                disabled={!canPredict || loading}
                            >

                                {loading ? (
                                    <LoaderCircle
                                        size={19}
                                        className="spinning"
                                    />
                                ) : predictionMode === "compare" ? (
                                    <Layers3 size={19} />
                                ) : (
                                    <Sparkles size={19} />
                                )}

                                {loading
                                    ? predictionMode === "compare"
                                        ? "Comparing..."
                                        : "Analyzing..."
                                    : predictionMode === "compare"
                                        ? "Compare All Models"
                                        : "Recognize Digit"}

                            </button>

                        </div>


                        {error && (
                            <div
                                className="error-message"
                                role="alert"
                            >
                                <AlertCircle size={18} />
                                <span>{error}</span>
                            </div>
                        )}


                        <div className="workspace-tip">

                            <Info size={16} />

                            <span>
                                For best results, draw one large,
                                clearly defined digit.
                            </span>

                        </div>

                    </section>


                    <ProcessedImage result={result} />


                </div>


                <div className="workspace-column">

                    {predictionMode === "single" ? (

                        <>
                            <PredictionResult
                                result={result}
                                loading={loading}
                            />

                            <ProbabilityChart
                                result={result}
                            />
                        </>

                    ) : (

                        <ComparisonResults
                            result={result}
                            loading={loading}
                        />

                    )}

                </div>

            </div>


            <section className="studio-panel inference-information">

                <div className="panel-heading">

                    {predictionMode === "compare"
                        ? <Layers3 size={20} />
                        : <BrainCircuit size={20} />}

                    <h2>
                        {predictionMode === "compare"
                            ? "About Model Comparison"
                            : "About the Active Model"}
                    </h2>

                </div>


                {predictionMode === "compare" ? (

                    <>
                        <p>
                            PatternLab compares five machine learning
                            classifier families across seven model
                            variants. Every classifier receives the
                            same normalized input image. Differences
                            in predictions reveal how distinct
                            classification approaches interpret
                            handwritten patterns.
                        </p>

                        <div className="inference-details">

                            <div>
                                <span>Classifier Families</span>
                                <strong>5</strong>
                            </div>

                            <div>
                                <span>Model Variants</span>
                                <strong>7</strong>
                            </div>

                            <div>
                                <span>Training Images</span>
                                <strong>51,000</strong>
                            </div>

                            <div>
                                <span>Execution Device</span>
                                <strong>CPU</strong>
                            </div>

                        </div>
                    </>

                ) : activeModel ? (

                    <>
                        <p>
                            {MODEL_DESCRIPTIONS[activeModel.id]}
                            {" "}
                            This model uses the development training
                            partition of the MNIST dataset.
                        </p>

                        <div className="inference-details">

                            <div>
                                <span>Architecture</span>
                                <strong>
                                    {activeModel.name}
                                </strong>
                            </div>

                            <div>
                                <span>
                                    {activeModel.family === "KNN"
                                        ? "Training Examples"
                                        : "Model Parameters"}
                                </span>

                                <strong>
                                    {activeModel.family === "KNN"
                                        ? "51,000"
                                        : activeModel.parameters != null
                                            ? activeModel.parameters
                                                .toLocaleString()
                                            : "Class statistics"}
                                </strong>
                            </div>

                            <div>
                                <span>Validation Accuracy</span>

                                <strong>
                                    {(
                                        activeModel.validation_accuracy
                                        * 100
                                    ).toFixed(2)}%
                                </strong>
                            </div>

                            <div>
                                <span>Execution Device</span>
                                <strong>CPU</strong>
                            </div>

                        </div>
                    </>

                ) : (

                    <p>
                        Classifier information will appear when
                        the backend becomes available.
                    </p>

                )}

            </section>

        </div>
    );
}