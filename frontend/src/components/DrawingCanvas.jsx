import {
    useEffect,
    useRef,
    useImperativeHandle,
    forwardRef,
} from "react";

const CANVAS_SIZE = 320;
const BRUSH_SIZE = 22;

const DrawingCanvas = forwardRef(function DrawingCanvas(
    { onChange, disabled = false },
    ref
) {
    const canvasRef = useRef(null);
    const drawingRef = useRef(false);

    function clearCanvas() {
        const canvas = canvasRef.current;
        const context = canvas.getContext("2d");

        context.fillStyle = "#000000";
        context.fillRect(0, 0, canvas.width, canvas.height);

        drawingRef.current = false;
    }

    useEffect(() => {
        clearCanvas();
    }, []);

    useImperativeHandle(ref, () => ({
        clear() {
            clearCanvas();
        },

        getImage() {
            return new Promise((resolve, reject) => {
                canvasRef.current.toBlob(blob => {
                    if (!blob) {
                        reject(
                            new Error("Unable to export drawing.")
                        );
                        return;
                    }

                    resolve(
                        new File([blob], "drawing.png", {
                            type: "image/png",
                        })
                    );
                }, "image/png");
            });
        },
    }));

    function getPosition(event) {
        const canvas = canvasRef.current;
        const bounds = canvas.getBoundingClientRect();

        return {
            x:
                (event.clientX - bounds.left) *
                (canvas.width / bounds.width),

            y:
                (event.clientY - bounds.top) *
                (canvas.height / bounds.height),
        };
    }

    function startDrawing(event) {
        if (disabled || !event.isPrimary || event.button !== 0) {
            return;
        }

        const canvas = canvasRef.current;
        const context = canvas.getContext("2d");
        const position = getPosition(event);

        canvas.setPointerCapture(event.pointerId);

        drawingRef.current = true;

        context.strokeStyle = "#ffffff";
        context.fillStyle = "#ffffff";
        context.lineWidth = BRUSH_SIZE;
        context.lineCap = "round";
        context.lineJoin = "round";

        context.beginPath();
        context.arc(
            position.x,
            position.y,
            BRUSH_SIZE / 2,
            0,
            Math.PI * 2
        );
        context.fill();

        context.beginPath();
        context.moveTo(position.x, position.y);

        onChange?.();
    }

    function draw(event) {
        if (!drawingRef.current || disabled || !event.isPrimary) {
            return;
        }

        const context = canvasRef.current.getContext("2d");
        const position = getPosition(event);

        context.lineTo(position.x, position.y);
        context.stroke();

        context.beginPath();
        context.moveTo(position.x, position.y);
    }

    function stopDrawing(event) {
        if (!event.isPrimary) {
            return;
        }

        drawingRef.current = false;
    }

    return (
        <canvas
            ref={canvasRef}
            width={CANVAS_SIZE}
            height={CANVAS_SIZE}
            className="drawing-canvas"
            onPointerDown={startDrawing}
            onPointerMove={draw}
            onPointerUp={stopDrawing}
            onPointerCancel={stopDrawing}
            onLostPointerCapture={stopDrawing}
            aria-label="Canvas for drawing a handwritten digit"
        />
    );
});

export default DrawingCanvas;