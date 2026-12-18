const API_BASE_URL = (
    import.meta.env.VITE_API_BASE_URL ||
    "http://127.0.0.1:8000"
).replace(/\/+$/, "");

async function parseResponse(response, fallbackMessage) {
    let result;

    try {
        result = await response.json();
    } catch {
        throw new Error(fallbackMessage);
    }

    if (!response.ok) {
        throw new Error(
            typeof result.detail === "string"
                ? result.detail
                : fallbackMessage
        );
    }

    return result;
}

export async function checkHealth() {
    const response = await fetch(
        `${API_BASE_URL}/api/health`
    );

    return parseResponse(
        response,
        "Backend is unavailable."
    );
}

export async function getModels() {
    const response = await fetch(
        `${API_BASE_URL}/api/models`
    );

    return parseResponse(
        response,
        "Unable to retrieve models."
    );
}

export async function predictDigit(file, model = "cnn") {
    const formData = new FormData();

    formData.append("file", file, file.name || "digit.png");
    formData.append("model", model);

    const response = await fetch(
        `${API_BASE_URL}/api/predict`,
        {
            method: "POST",
            body: formData,
        }
    );

    return parseResponse(
        response,
        "Prediction failed."
    );
}

export async function compareModels(file) {
    const formData = new FormData();

    formData.append("file", file, file.name || "digit.png");

    const response = await fetch(
        `${API_BASE_URL}/api/compare`,
        {
            method: "POST",
            body: formData,
        }
    );

    return parseResponse(
        response,
        "Model comparison failed."
    );
}