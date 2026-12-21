import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const pickers = new Set();
let catalog;
let pending;

async function fetchCatalog() {
    try {
        const response = await api.fetchApi("/distributed/model_catalog", { cache: "no-store" });
        if (response.ok) {
            const { complete, categories, workers } = await response.json();
            if (complete) return { categories, status: "No shared models" };
            if (workers?.length === 0) return { categories: {}, status: "No workers enabled" };
        }
    } catch {
        // A missing or unreachable catalog must never replace a saved path.
    }
    return { categories: {}, status: "Catalog unavailable" };
}

// All model nodes in one workflow share the same worker intersection. Ignore
// late responses if a worker change or explicit refresh superseded a request.
async function refreshCatalog() {
    catalog = undefined;
    if (!pickers.size) return;
    for (const render of pickers) render();
    const request = fetchCatalog();
    pending = request;
    const result = await request;
    if (pending !== request) return;
    pending = undefined;
    catalog = result;
    for (const render of pickers) render();
}

window.addEventListener("distributed:workers-changed", refreshCatalog);

function addControl(node, type, name, value, callback) {
    // ComfyUI checks options.serialize for API prompts and widget.serialize
    // for saved workflows. Only the original text widget supplies a value.
    const options = { serialize: false };
    if (type === "combo") options.values = [value];
    const widget = node.addWidget(type, name, value, callback, options);
    widget.serialize = false;
    return widget;
}

app.registerExtension({
    name: "Distributed.ModelName",
    nodeCreated(node) {
        if (node.comfyClass !== "DistributedModelName") return;
        const text = node.widgets?.find((widget) => widget.name === "text");
        if (!text) return;
        text.label = "path";
        const category = addControl(node, "combo", "category", "Loading…", (name) => {
            if (!Object.hasOwn(catalog?.categories ?? {}, name)) return;
            node.properties.distributed_model_category = name;
            render();
        });
        const model = addControl(node, "combo", "model", "Use path above", (path) => {
            if (!catalog?.categories[category.value]?.includes(path)) return;
            node.properties.distributed_model_category = category.value;
            text.value = path;
            text.callback?.(path);
        });
        addControl(node, "button", "Refresh worker models", null, refreshCatalog);

        function render() {
            const categories = catalog?.categories ?? {};
            const keys = Object.keys(categories);
            const path = text.value;
            let group = node.properties.distributed_model_category;
            if (!keys.includes(group)) {
                group = keys.find((key) => categories[key].includes(path))
                    ?? keys.find((key) => categories[key].length) ?? keys[0];
            }
            const paths = group ? categories[group] : [];
            category.value = group ?? catalog?.status ?? "Loading…";
            category.options.values = keys.length ? keys : [category.value];
            if (paths.includes(path)) {
                model.options.values = paths;
                model.value = path;
            } else {
                model.value = path ? "Use path above" : "Choose a model…";
                if (!paths.length) model.value = "Enter path above";
                model.options.values = [model.value, ...paths];
            }
            node.setDirtyCanvas?.(true, true);
        }

        const onText = text.callback;
        text.callback = function (...args) {
            const result = onText?.apply(this, args);
            render();
            return result;
        };
        const onConfigure = node.onConfigure;
        node.onConfigure = function (...args) {
            const result = onConfigure?.apply(this, args);
            // Older PNG metadata stored a single path inside a list.
            if (Array.isArray(text.value) && text.value.length === 1) text.value = text.value[0];
            render();
            node.setSize([Math.max(node.size[0], 300), Math.max(node.size[1], node.computeSize()[1])]);
            return result;
        };
        // Graph previews may create nodes without ever adding them. Track
        // attached nodes only, including removals and re-adds during undo.
        function attach() {
            pickers.add(render);
            if (!catalog && !pending) return refreshCatalog();
            render();
        }
        const onAdded = node.onAdded;
        node.onAdded = function (...args) {
            const result = onAdded?.apply(this, args);
            attach();
            return result;
        };
        const onRemoved = node.onRemoved;
        node.onRemoved = function (...args) {
            pickers.delete(render);
            if (!pickers.size) catalog = pending = undefined;
            return onRemoved?.apply(this, args);
        };
        if (node.graph) return attach();
    },
});
