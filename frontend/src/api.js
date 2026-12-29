const API_BASE = import.meta.env.VITE_API_BASE || "/api/v1";

async function handleResponse(res) {
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      if (data.detail) msg = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
    } catch {
      // ignore json parse failure
    }
    throw new Error(msg);
  }
  return res.json();
}

export async function fetchSamples() {
  const res = await fetch(`${API_BASE}/svd/samples`);
  return handleResponse(res);
}

export async function runCompress({
  file,
  sampleName,
  k,
  mode,
  method,
  blockSize,
  maxDim,
  jpegQuality,
}) {
  const fd = new FormData();
  if (file) fd.append("file", file);
  fd.append("sample_name", sampleName);
  fd.append("k", String(k));
  fd.append("mode", mode);
  fd.append("method", method);
  fd.append("block_size", String(blockSize));
  fd.append("max_dim", String(maxDim));
  fd.append("jpeg_quality", String(jpegQuality));

  const res = await fetch(`${API_BASE}/svd/compress`, { method: "POST", body: fd });
  return handleResponse(res);
}

export async function runDenoise({
  file,
  sampleName,
  noiseSigma,
  autoMethod,
  kManual,
  energyThreshold,
  svdMethod,
  grayscale,
  medianKernel,
  maxDim,
}) {
  const fd = new FormData();
  if (file) fd.append("file", file);
  fd.append("sample_name", sampleName);
  fd.append("noise_sigma", String(noiseSigma));
  fd.append("auto_method", autoMethod);
  fd.append("k_manual", String(kManual));
  fd.append("energy_threshold", String(energyThreshold));
  fd.append("svd_method", svdMethod);
  fd.append("grayscale", String(grayscale));
  fd.append("median_kernel", String(medianKernel));
  fd.append("max_dim", String(maxDim));

  const res = await fetch(`${API_BASE}/svd/denoise`, { method: "POST", body: fd });
  return handleResponse(res);
}

export async function runBenchmark(payload) {
  const res = await fetch(`${API_BASE}/svd/benchmark`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return handleResponse(res);
}
