const WIDTH = Math.max(240, Math.min(500, document.documentElement.clientWidth - 90));
const HEIGHT = WIDTH;
const STROKE_WEIGHT = 3;
const CROP_PADDING = 2;
const REPOS_PADDING = 2;

let model;
let clicked = false;
let $predict, $status, $results, $empty;
let mousePosition = [];

// Coordinates of the current drawn stroke [[x1, x2, ..., xn], [y1, y2, ..., yn]]
let strokePixels = [[], []];

// Coordinates of all canvas strokes [[[x1, x2, ..., xn], [y1, y2, ..., yn]], [[x1, x2, ..., xn], [y1, y2, ..., yn]], ...]
let imageStrokes = [];

function inRange(n, from, to) {
    return n >= from && n < to;
}

function setup() {
    createCanvas(WIDTH, HEIGHT).parent("sketch");
    strokeWeight(STROKE_WEIGHT);
    stroke("black");
    background("#FFFFFF");
}

function mouseDown() {
    clicked = true;
    mousePosition = [mouseX, mouseY];
}

function mouseMoved() {
    // Check whether mouse position is within canvas
    if (clicked && inRange(mouseX, 0, WIDTH) && inRange(mouseY, 0, HEIGHT)) {
        strokePixels[0].push(Math.floor(mouseX));
        strokePixels[1].push(Math.floor(mouseY));

        line(mouseX, mouseY, mousePosition[0], mousePosition[1]);
        mousePosition = [mouseX, mouseY];
    }
}

function mouseReleased() {
    if (strokePixels[0].length) {
        imageStrokes.push(strokePixels);
        strokePixels = [[], []];
    }
    clicked = false;
}

const loadModel = async () => {
    try {
        model = await tflite.loadTFLiteModel("./models/model.tflite");
        model.predict(tf.zeros([1, 28, 28, 1])); // warmup

        setStatus("Model ready", "ready");
        $predict.disabled = false;
    } catch (err) {
        console.error(err);
        setStatus("Failed to load model", "error");
    }
};

const preprocess = async (cb) => {
    const {min, max} = getBoundingBox();

    // Resize to 28x28 pixel & crop
    const imageBlob = await fetch("/transform", {
        method: "POST",
        headers: {
            "Content-Type": "application/json",
        },
        redirect: "follow",
        referrerPolicy: "no-referrer",
        body: JSON.stringify({
            strokes: imageStrokes,
            box: [min.x, min.y, max.x, max.y],
        }),
    }).then((response) => {
        if (!response.ok) throw new Error(`Transform failed: ${response.status}`);
        return response.blob();
    });

    const img = new Image(28, 28);
    img.src = URL.createObjectURL(imageBlob);

    img.onload = () => {
        const tensor = tf.tidy(() =>
            tf.browser.fromPixels(img, 1).toFloat().expandDims(0)
        );
        URL.revokeObjectURL(img.src);
        cb(tensor);
    };
};

const renderResults = (top3) => {
    $results.replaceChildren(
        ...top3.map(({ className, probability }) => {
            const pct = probability * 100;

            const row = document.createElement("li");
            row.className = "result-row";

            const name = document.createElement("span");
            name.className = "result-name";
            name.textContent = className;

            const value = document.createElement("span");
            value.className = "result-pct";
            value.textContent = `${pct < 1 ? pct.toFixed(1) : Math.round(pct)}%`;

            const bar = document.createElement("div");
            bar.className = "bar";
            const fill = document.createElement("div");
            fill.className = "bar-fill";
            bar.append(fill);

            row.append(name, value, bar);
            // Animate the bar once it is in the DOM
            requestAnimationFrame(() => (fill.style.width = `${pct}%`));
            return row;
        })
    );
    $empty.hidden = true;
};

const setStatus = (text, state) => {
    $status.textContent = text;
    $status.className = `status ${state || ""}`;
};

const getMinimumCoordinates = () => {
    let min_x = Number.MAX_SAFE_INTEGER;
    let min_y = Number.MAX_SAFE_INTEGER;

    for (const stroke of imageStrokes) {
        for (let i = 0; i < stroke[0].length; i++) {
            min_x = Math.min(min_x, stroke[0][i]);
            min_y = Math.min(min_y, stroke[1][i]);
        }
    }

    return [Math.max(0, min_x), Math.max(0, min_y)];
};

const getBoundingBox = () => {
    repositionImage();

    const coords_x = [];
    const coords_y = [];

    for (const stroke of imageStrokes) {
        for (let i = 0; i < stroke[0].length; i++) {
            coords_x.push(stroke[0][i]);
            coords_y.push(stroke[1][i]);
        }
    }

    const x_min = Math.min(...coords_x);
    const x_max = Math.max(...coords_x);
    const y_min = Math.min(...coords_y);
    const y_max = Math.max(...coords_y);

    // New width & height of cropped image
    const width = Math.max(...coords_x) - Math.min(...coords_x);
    const height = Math.max(...coords_y) - Math.min(...coords_y);

    const coords_min = {
        x: Math.max(0, x_min - CROP_PADDING), // Left edge
        y: Math.max(0, y_min - CROP_PADDING), // Upper edge
    };
    let coords_max;

    if (width > height)
        // Left + right edge as boundary
        coords_max = {
            x: Math.min(WIDTH, x_max + CROP_PADDING), // Right edge
            y: Math.max(0, y_min + CROP_PADDING) + width, // Lower edge
        };
    // Upper + lower edge as boundary
    else
        coords_max = {
            x: Math.max(0, x_min + CROP_PADDING) + height, // Right edge
            y: Math.min(HEIGHT, y_max + CROP_PADDING), // Lower edge
        };

    return {
        min: coords_min,
        max: coords_max,
    };
};

// Reposition image to top left corner
const repositionImage = () => {
    const [min_x, min_y] = getMinimumCoordinates();
    for (const stroke of imageStrokes) {
        for (let i = 0; i < stroke[0].length; i++) {
            stroke[0][i] = stroke[0][i] - min_x + REPOS_PADDING;
            stroke[1][i] = stroke[1][i] - min_y + REPOS_PADDING;
        }
    }
};

const predict = async () => {
    if (!imageStrokes.length) return;
    if (!LABELS.length) throw new Error("No labels found!");

    preprocess((tensor) => {
        const output = model.predict(tensor);
        const predictions = output.dataSync();
        tensor.dispose();
        output.dispose();

        const top3 = Array.from(predictions)
            .map((p, i) => ({
                probability: p,
                className: LABELS[i],
                index: i,
            }))
            .sort((a, b) => b.probability - a.probability)
            .slice(0, 3);

        renderResults(top3);
    });
};

const clearCanvas = () => {
    clear();
    $results.replaceChildren();
    $empty.hidden = false;
    background("#FFFFFF");
    imageStrokes = [];
    strokePixels = [[], []];
};

window.onload = () => {
    $predict = document.getElementById("predict");
    $status = document.getElementById("status");
    $results = document.getElementById("results");
    $empty = document.getElementById("empty");
    const $clear = document.getElementById("clear");
    const $canvas = document.getElementById("defaultCanvas0");

    document.getElementById("class-count").textContent = LABELS.length;

    loadModel();
    $canvas.addEventListener("mousedown", mouseDown);
    $canvas.addEventListener("mousemove", mouseMoved);

    // Touch support: p5 updates mouseX/mouseY on touch events as well
    $canvas.addEventListener("touchstart", mouseDown, { passive: true });
    $canvas.addEventListener("touchmove", mouseMoved, { passive: true });

    $predict.addEventListener("click", predict);
    $clear.addEventListener("click", clearCanvas);
};
