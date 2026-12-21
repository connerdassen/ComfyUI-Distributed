import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("../../scripts/app.js", () => ({ app: { registerExtension: vi.fn() } }));
vi.mock("../../scripts/api.js", () => ({ api: { fetchApi: vi.fn() } }));

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

function response(categories, workers = [{ id: "gpu", ok: true }], complete = true) {
    return { ok: true, json: async () => ({ categories, workers, complete }) };
}

function makeNode(path = "") {
    const text = { name: "text", type: "string", value: path, callback: vi.fn(), options: {} };
    return {
        comfyClass: "DistributedModelName", graph: {}, properties: {}, widgets: [text],
        outputs: [{ type: "*", links: null }], size: [460, 85],
        computeSize: () => [300, 140],
        setSize(size) { this.size = size; },
        setDirtyCanvas: vi.fn(),
        addWidget(type, name, value, callback, options) {
            const widget = { type, name, value, callback, options };
            this.widgets.push(widget);
            return widget;
        },
    };
}

describe("Distributed Model Name", () => {
    let extension;
    let workersChanged;
    beforeEach(async () => {
        vi.resetModules();
        vi.stubGlobal("window", { addEventListener(event, callback) {
            if (event === "distributed:workers-changed") workersChanged = callback;
        } });
        await import("../distributedModelName.js");
        extension = app.registerExtension.mock.calls[0][0];
    });
    afterEach(() => {
        vi.unstubAllGlobals();
        vi.resetAllMocks();
    });

    it("selects arbitrary worker categories on an unconnected node and only serializes text", async () => {
        api.fetchApi.mockResolvedValue(response({ empty: [], vae: ["v.pt"], custom: ["sub/m.gguf"] }));
        const node = makeNode();
        await extension.nodeCreated(node);
        const [text, category, model] = node.widgets;
        expect(api.fetchApi).toHaveBeenCalledWith("/distributed/model_catalog", { cache: "no-store" });
        expect(category.options.values).toEqual(["empty", "vae", "custom"]);
        expect(category.value).toBe("vae");
        category.callback("custom");
        expect(text.value).toBe("");
        expect(model.options.values).toContain("sub/m.gguf");
        model.callback("sub/m.gguf");
        expect(model.value).toBe("sub/m.gguf");
        expect(node.properties.distributed_model_category).toBe("custom");
        expect(node.widgets.filter(w => w.serialize !== false).map(w => w.value)).toEqual(["sub/m.gguf"]);
        expect(node.widgets.filter(w => w.options.serialize !== false)).toEqual([text]);
        expect(node.outputs).toEqual([{ type: "*", links: null }]);
    });

    it("matches saved names on either side of one shared async load, including old PNG metadata", async () => {
        api.fetchApi.mockResolvedValue(response({ vae: ["v.pt"], llm: ["sub/m.gguf"] }));
        const first = makeNode();
        const second = makeNode();
        const loading = extension.nodeCreated(first);
        extension.nodeCreated(second);
        first.widgets[0].value = ["sub/m.gguf"];
        first.onConfigure();
        await loading;
        second.widgets[0].value = "v.pt";
        second.onConfigure();
        expect(api.fetchApi).toHaveBeenCalledTimes(1);
        expect(first.widgets.slice(0, 3).map(w => w.value)).toEqual(["sub/m.gguf", "llm", "sub/m.gguf"]);
        expect(second.widgets.slice(0, 3).map(w => w.value)).toEqual(["v.pt", "vae", "v.pt"]);
        expect(first.size).toEqual([460, 140]);
    });

    it("restores the saved category when the same file name exists in several groups", async () => {
        const node = makeNode("v.pt");
        node.properties.distributed_model_category = "shared";
        api.fetchApi.mockResolvedValue(response({ vae: ["v.pt"], shared: ["v.pt", "x.pt"] }));
        await extension.nodeCreated(node);
        expect(node.widgets[1].value).toBe("shared");
        expect(node.widgets[2].options.values).toEqual(["v.pt", "x.pt"]);
    });

    it("preserves manual paths across unavailable, incomplete and refreshed catalogs", async () => {
        api.fetchApi.mockRejectedValueOnce(new Error("offline"))
            .mockResolvedValueOnce(response({ vae: ["partial.pt"] }, [{ ok: false }], false))
            .mockResolvedValueOnce(response({}, [], false))
            .mockResolvedValueOnce(response({ vae: ["replacement.pt"] }));
        const node = makeNode("saved.pt");
        await extension.nodeCreated(node);
        const [text, category, model, refresh] = node.widgets;
        expect(text.value).toBe("saved.pt");
        expect(category.value).toBe("Catalog unavailable");
        text.value = "manual.pt";
        text.callback(text.value);
        await workersChanged();
        expect(model.options.values).not.toContain("partial.pt");
        await workersChanged();
        expect(category.value).toBe("No workers enabled");
        await refresh.callback();
        expect(model.options.values).toContain("replacement.pt");
        expect(text.value).toBe("manual.pt");
        model.callback("replacement.pt");
        expect(text.value).toBe("replacement.pt");
    });

    it("ignores stale requests after changing workers and skips detached nodes", async () => {
        let resolve;
        api.fetchApi.mockImplementationOnce(() => new Promise(done => { resolve = done; }))
            .mockResolvedValueOnce(response({ vae: ["new.pt"] }));
        const node = makeNode();
        const old = extension.nodeCreated(node);
        await workersChanged();
        resolve(response({ vae: ["old.pt"] }));
        await old;
        expect(node.widgets[2].options.values).toContain("new.pt");
        node.onRemoved();
        await workersChanged();
        expect(api.fetchApi).toHaveBeenCalledTimes(2);
    });
});
