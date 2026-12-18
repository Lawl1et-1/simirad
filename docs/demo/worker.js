// SimiRad web demo: the ONNX models run in this worker, off the page's main thread (onnxruntime-web, WebGPU when
// the browser offers it, else WebAssembly). Messages: {id, op, ...} -> {id, ...result} or {id, error}.

let ort = null;
const sessions = {};

function reply(id, result, transfer = []) {
  self.postMessage({ id, ...result }, transfer);
}

self.onmessage = async (e) => {
  const { id, op } = e.data;
  try {
    if (op === "init") {
      let gpu = false;
      if (e.data.preferGpu && self.navigator && navigator.gpu) {
        try { gpu = !!(await navigator.gpu.requestAdapter()); } catch { gpu = false; }
      }
      try {
        ort = await import(e.data.cdn + (gpu ? "ort.webgpu.min.mjs" : "ort.wasm.min.mjs"));
      } catch (err) {                                    // the WebGPU build failed to load: use the plain one
        if (!gpu) throw err;
        gpu = false;
        ort = await import(e.data.cdn + "ort.wasm.min.mjs");
      }
      ort.env.wasm.wasmPaths = e.data.cdn;
      ort.env.wasm.numThreads = e.data.threads;
      ort.env.logLevel = "error";                        // no warnings about shape ops placed on the CPU
      reply(id, { gpu });
    } else if (op === "load") {
      if (e.data.fail) throw new Error("simulated WebGPU failure (debug)");
      if (sessions[e.data.name]) await sessions[e.data.name].release();
      sessions[e.data.name] = await ort.InferenceSession.create(e.data.buf, { executionProviders: [e.data.backend], logSeverityLevel: 3 });
      reply(id, {});
    } else if (op === "image") {
      const r = await sessions.image.run({ pixels: new ort.Tensor("float32", e.data.px, [e.data.b, 3, 224, 224]) });
      const embedding = new Float32Array(r.embedding.data), cells = e.data.cells ? new Float32Array(r.cells.data) : null;
      reply(id, { embedding, cells }, cells ? [embedding.buffer, cells.buffer] : [embedding.buffer]);
    } else if (op === "findings") {                     // RAD-DINO + projection head -> unit vector [b, 256]
      const n = e.data.size;
      const r = await sessions.findings.run({ pixels: new ort.Tensor("float32", e.data.px, [e.data.b, 3, n, n]) });
      const embedding = new Float32Array(r.embedding.data);
      reply(id, { embedding }, [embedding.buffer]);
    } else if (op === "text") {
      const ids = BigInt64Array.from(e.data.ids, BigInt);
      const r = await sessions.text.run({ input_ids: new ort.Tensor("int64", ids, [1, ids.length]) });
      const embedding = new Float32Array(r.embedding.data);
      reply(id, { embedding }, [embedding.buffer]);
    } else {
      throw new Error("unknown op " + op);
    }
  } catch (err) {
    self.postMessage({ id, error: String((err && err.message) || err) });
  }
};
