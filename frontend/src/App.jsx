import React, { useEffect, useState } from "react";
import { fetchSamples, runBenchmark, runCompress, runDenoise } from "./api";
import SpectrumChart from "./components/SpectrumChart";

export default function App() {
  const [tab, setTab] = useState("compress");
  const [samples, setSamples] = useState([]);
  const [sampleName, setSampleName] = useState("geometric");
  const [uploadFile, setUploadFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  // Compress state (TV2)
  const [k, setK] = useState(20);
  const [colorMode, setColorMode] = useState("rgb");
  const [svdMethod, setSvdMethod] = useState("power");
  const [blockSize, setBlockSize] = useState(0);
  const [jpegQuality, setJpegQuality] = useState(50);
  const [compressRes, setCompressRes] = useState(null);

  // Denoise state (TV3)
  const [noiseSigma, setNoiseSigma] = useState(25);
  const [autoMethod, setAutoMethod] = useState("gavish_donoho");
  const [kManual, setKManual] = useState(18);
  const [energyThreshold, setEnergyThreshold] = useState(0.95);
  const [denoiseMethod, setDenoiseMethod] = useState("numpy");
  const [denoiseGray, setDenoiseGray] = useState(false);
  const [medianKernel, setMedianKernel] = useState(3);
  const [denoiseRes, setDenoiseRes] = useState(null);

  // Benchmark state (TV1)
  const [benchRows, setBenchRows] = useState(64);
  const [benchCols, setBenchCols] = useState(64);
  const [benchK, setBenchK] = useState(15);
  const [benchType, setBenchType] = useState("image");
  const [benchRes, setBenchRes] = useState(null);

  useEffect(() => {
    fetchSamples()
      .then((d) => setSamples(d.samples || []))
      .catch((e) => setError(`Không tải được danh sách ảnh mẫu: ${e.message}`));
  }, []);

  const handleCompress = async (e) => {
    e?.preventDefault();
    setLoading(true);
    setError("");
    try {
      const data = await runCompress({
        file: uploadFile,
        sampleName,
        k,
        mode: colorMode,
        method: svdMethod,
        blockSize,
        maxDim: 192,
        jpegQuality,
      });
      setCompressRes(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleDenoise = async (e) => {
    e?.preventDefault();
    setLoading(true);
    setError("");
    try {
      const data = await runDenoise({
        file: uploadFile,
        sampleName,
        noiseSigma,
        autoMethod,
        kManual,
        energyThreshold,
        svdMethod: denoiseMethod,
        grayscale: denoiseGray,
        medianKernel,
        maxDim: 192,
      });
      setDenoiseRes(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleBenchmark = async (e) => {
    e?.preventDefault();
    setLoading(true);
    setError("");
    try {
      const data = await runBenchmark({
        rows: Number(benchRows),
        cols: Number(benchCols),
        rank_k: Number(benchK),
        matrix_type: benchType,
        sample_name: sampleName,
      });
      setBenchRes(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const renderImagePicker = () => (
    <>
      <div className="field">
        <label>
          <span>Ảnh đầu vào (tải lên hoặc chọn mẫu)</span>
        </label>
        <input
          type="file"
          accept="image/*"
          onChange={(e) => setUploadFile(e.target.files?.[0] || null)}
        />
        {uploadFile && (
          <div style={{ fontSize: "0.78rem", color: "#34d399", marginTop: 4 }}>
            Đang dùng file: {uploadFile.name}{" "}
            <button
              type="button"
              onClick={() => setUploadFile(null)}
              style={{
                background: "none",
                border: "none",
                color: "#fb7185",
                cursor: "pointer",
                textDecoration: "underline",
              }}
            >
              Xóa
            </button>
          </div>
        )}
      </div>

      {!uploadFile && samples.length > 0 && (
        <div className="field">
          <label>
            <span>Ảnh mẫu có sẵn</span>
            <strong>{samples.find((s) => s.id === sampleName)?.name}</strong>
          </label>
          <div className="sample-grid">
            {samples.map((s) => (
              <button
                key={s.id}
                type="button"
                className={`sample-thumb ${sampleName === s.id ? "active" : ""}`}
                onClick={() => setSampleName(s.id)}
                title={s.name}
              >
                <img src={s.preview_base64} alt={s.name} />
              </button>
            ))}
          </div>
        </div>
      )}
    </>
  );

  return (
    <div className="app">
      <header className="header">
        <div>
          <h1>SVD Image Lab — Đề tài 1</h1>
          <p>Xấp xỉ hạng thấp trong Nén ảnh &amp; Khử nhiễu Gauss (Power Iteration / Jacobi / Eckart–Young)</p>
        </div>
        <nav className="tabs">
          <button
            className={`tab-btn ${tab === "compress" ? "active" : ""}`}
            onClick={() => setTab("compress")}
          >
            Nén ảnh (TV2)
          </button>
          <button
            className={`tab-btn ${tab === "denoise" ? "active" : ""}`}
            onClick={() => setTab("denoise")}
          >
            Khử nhiễu Gauss (TV3)
          </button>
          <button
            className={`tab-btn ${tab === "benchmark" ? "active" : ""}`}
            onClick={() => setTab("benchmark")}
          >
            Kiểm chứng SVD (TV1)
          </button>
        </nav>
      </header>

      {error && <div className="error-box">{error}</div>}

      {tab === "compress" && (
        <div className="layout">
          <form className="panel" onSubmit={handleCompress}>
            <h2>Tham số nén SVD</h2>
            {renderImagePicker()}

            <div className="field">
              <label>
                <span>Hạng giữ lại (k)</span>
                <strong>{k}</strong>
              </label>
              <input
                type="range"
                min={1}
                max={blockSize >= 4 ? blockSize : 120}
                value={Math.min(k, blockSize >= 4 ? blockSize : 120)}
                onChange={(e) => setK(Number(e.target.value))}
              />
            </div>

            <div className="field">
              <label><span>Hệ màu</span></label>
              <select value={colorMode} onChange={(e) => setColorMode(e.target.value)}>
                <option value="rgb">Ảnh màu RGB</option>
                <option value="ycbcr">Ảnh màu YCbCr</option>
                <option value="grayscale">Ảnh xám (Grayscale)</option>
              </select>
            </div>

            <div className="field">
              <label><span>Thuật toán SVD lõi</span></label>
              <select value={svdMethod} onChange={(e) => setSvdMethod(e.target.value)}>
                <option value="power">Tự cài đặt: Power Iteration + Deflation</option>
                <option value="jacobi">Tự cài đặt: One-Sided Jacobi</option>
                <option value="numpy">Đối chiếu: NumPy LAPACK</option>
              </select>
            </div>

            <div className="field">
              <label><span>Chế độ nén</span></label>
              <select
                value={blockSize}
                onChange={(e) => {
                  const bs = Number(e.target.value);
                  setBlockSize(bs);
                  if (bs >= 4 && k > bs) setK(Math.max(1, Math.floor(bs / 3)));
                }}
              >
                <option value={0}>Toàn ảnh (Full-frame SVD)</option>
                <option value={8}>Theo khối 8 × 8</option>
                <option value={16}>Theo khối 16 × 16</option>
                <option value={32}>Theo khối 32 × 32</option>
              </select>
            </div>

            <div className="field">
              <label>
                <span>Chất lượng JPEG đối chiếu</span>
                <strong>Q = {jpegQuality}</strong>
              </label>
              <input
                type="range"
                min={5}
                max={95}
                step={5}
                value={jpegQuality}
                onChange={(e) => setJpegQuality(Number(e.target.value))}
              />
            </div>

            <button className="primary-btn" type="submit" disabled={loading}>
              {loading ? "Đang tính SVD..." : "Chạy nén ảnh"}
            </button>
          </form>

          <div className="results-stack">
            {!compressRes ? (
              <div className="panel" style={{ color: "#94a3b8" }}>
                Nhấn <strong>Chạy nén ảnh</strong> để xem ảnh tái tạo, PSNR/SSIM, tỉ lệ nén, đối chiếu JPEG và phổ trị kỳ dị.
              </div>
            ) : (
              <>
                <div className="metrics-grid">
                  <div className="metric-box">
                    <div className="label">PSNR (SVD)</div>
                    <div className="value">{compressRes.metrics.psnr} dB</div>
                    <div className="hint">JPEG: {compressRes.jpeg_baseline.psnr} dB</div>
                  </div>
                  <div className="metric-box">
                    <div className="label">SSIM (SVD)</div>
                    <div className="value">{compressRes.metrics.ssim}</div>
                    <div className="hint">JPEG: {compressRes.jpeg_baseline.ssim}</div>
                  </div>
                  <div className="metric-box">
                    <div className="label">Tỉ lệ nén (tham số)</div>
                    <div className="value">{compressRes.metrics.param_compression_ratio}×</div>
                    <div className="hint">JPEG bytes: {compressRes.jpeg_baseline.byte_compression_ratio}×</div>
                  </div>
                  <div className="metric-box">
                    <div className="label">Năng lượng giữ lại</div>
                    <div className="value">{(compressRes.metrics.energy_retained * 100).toFixed(2)}%</div>
                    <div className="hint">Thời gian: {compressRes.metrics.elapsed_ms} ms</div>
                  </div>
                </div>

                <div className="image-grid">
                  <div className="img-card">
                    <img src={compressRes.original_base64} alt="Original" />
                    <div className="caption">Ảnh gốc ({compressRes.shape[0]}×{compressRes.shape[1]})</div>
                    <div className="sub">Chế độ: {compressRes.mode.toUpperCase()}</div>
                  </div>
                  <div className="img-card">
                    <img src={compressRes.reconstructed_base64} alt="SVD Compressed" />
                    <div className="caption">
                      SVD (k = {compressRes.k}, {compressRes.block_size ? `khối ${compressRes.block_size}×${compressRes.block_size}` : "toàn ảnh"})
                    </div>
                    <div className="sub">
                      PSNR {compressRes.metrics.psnr} dB · SSIM {compressRes.metrics.ssim}
                    </div>
                  </div>
                  <div className="img-card">
                    <img src={compressRes.jpeg_baseline.image_base64} alt="JPEG Baseline" />
                    <div className="caption">JPEG Baseline (Q = {compressRes.jpeg_baseline.quality})</div>
                    <div className="sub">
                      PSNR {compressRes.jpeg_baseline.psnr} dB · SSIM {compressRes.jpeg_baseline.ssim}
                    </div>
                  </div>
                </div>

                <SpectrumChart
                  singularValues={compressRes.spectrum.singular_values}
                  cumulativeEnergy={compressRes.spectrum.cumulative_energy}
                  selectedK={compressRes.block_size ? null : compressRes.k}
                  title="Phổ trị kỳ dị & Năng lượng tích lũy (Eckart–Young)"
                />
              </>
            )}
          </div>
        </div>
      )}

      {tab === "denoise" && (
        <div className="layout">
          <form className="panel" onSubmit={handleDenoise}>
            <h2>Tham số khử nhiễu Gauss</h2>
            {renderImagePicker()}

            <div className="field">
              <label>
                <span>Mức nhiễu Gauss (σ)</span>
                <strong>σ = {noiseSigma}</strong>
              </label>
              <input
                type="range"
                min={5}
                max={60}
                step={5}
                value={noiseSigma}
                onChange={(e) => setNoiseSigma(Number(e.target.value))}
              />
            </div>

            <div className="field">
              <label><span>Chọn hạng k</span></label>
              <select value={autoMethod} onChange={(e) => setAutoMethod(e.target.value)}>
                <option value="gavish_donoho">Tự động: Gavish–Donoho (Optimal Hard Threshold)</option>
                <option value="energy">Tự động: Ngưỡng năng lượng tích lũy</option>
                <option value="elbow">Tự động: Điểm khuỷu tay (Elbow)</option>
                <option value="manual">Thủ công (Manual k)</option>
              </select>
            </div>

            {autoMethod === "manual" && (
              <div className="field">
                <label>
                  <span>Hạng k thủ công</span>
                  <strong>{kManual}</strong>
                </label>
                <input
                  type="range"
                  min={1}
                  max={80}
                  value={kManual}
                  onChange={(e) => setKManual(Number(e.target.value))}
                />
              </div>
            )}

            {autoMethod === "energy" && (
              <div className="field">
                <label>
                  <span>Ngưỡng năng lượng</span>
                  <strong>{(energyThreshold * 100).toFixed(0)}%</strong>
                </label>
                <input
                  type="range"
                  min={0.7}
                  max={0.99}
                  step={0.01}
                  value={energyThreshold}
                  onChange={(e) => setEnergyThreshold(Number(e.target.value))}
                />
              </div>
            )}

            <div className="field">
              <label><span>Thuật toán SVD</span></label>
              <select value={denoiseMethod} onChange={(e) => setDenoiseMethod(e.target.value)}>
                <option value="numpy">NumPy LAPACK (nhanh cho toàn phổ)</option>
                <option value="power">Tự cài đặt: Power Iteration + Deflation</option>
                <option value="jacobi">Tự cài đặt: One-Sided Jacobi (96×96)</option>
              </select>
            </div>

            <div className="field">
              <label><span>Bộ lọc trung vị (Median kernel)</span></label>
              <select value={medianKernel} onChange={(e) => setMedianKernel(Number(e.target.value))}>
                <option value={3}>3 × 3</option>
                <option value={5}>5 × 5</option>
                <option value={7}>7 × 7</option>
              </select>
            </div>

            <label className="checkbox-row">
              <input
                type="checkbox"
                checked={denoiseGray}
                onChange={(e) => setDenoiseGray(e.target.checked)}
              />
              Chạy trên ảnh xám (Grayscale)
            </label>

            <button className="primary-btn" type="submit" disabled={loading}>
              {loading ? "Đang khử nhiễu..." : "Chạy khử nhiễu"}
            </button>
          </form>

          <div className="results-stack">
            {!denoiseRes ? (
              <div className="panel" style={{ color: "#94a3b8" }}>
                Nhấn <strong>Chạy khử nhiễu</strong> để so sánh Ảnh gốc, Ảnh nhiễu Gauss, Khử nhiễu SVD (tự chọn k) và Bộ lọc trung vị.
              </div>
            ) : (
              <>
                <div className="panel table-wrap">
                  <h2>
                    So sánh hiệu quả khử nhiễu — <span className="badge">k tự chọn = {denoiseRes.chosen_k}</span>
                  </h2>
                  <table>
                    <thead>
                      <tr>
                        <th>Phương pháp</th>
                        <th>PSNR (dB)</th>
                        <th>SSIM</th>
                        <th>MSE</th>
                        <th>Thời gian</th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr>
                        <td>Ảnh nhiễu Gauss (σ = {denoiseRes.noise_sigma})</td>
                        <td>{denoiseRes.metrics.noisy.psnr}</td>
                        <td>{denoiseRes.metrics.noisy.ssim}</td>
                        <td>{denoiseRes.metrics.noisy.mse}</td>
                        <td>—</td>
                      </tr>
                      <tr>
                        <td>
                          <strong>SVD ({denoiseRes.auto_method}, k={denoiseRes.chosen_k})</strong>
                        </td>
                        <td><strong>{denoiseRes.metrics.svd.psnr}</strong></td>
                        <td><strong>{denoiseRes.metrics.svd.ssim}</strong></td>
                        <td>{denoiseRes.metrics.svd.mse}</td>
                        <td>{denoiseRes.metrics.svd.elapsed_ms} ms</td>
                      </tr>
                      <tr>
                        <td>Bộ lọc trung vị ({denoiseRes.metrics.median.kernel_size}×{denoiseRes.metrics.median.kernel_size})</td>
                        <td>{denoiseRes.metrics.median.psnr}</td>
                        <td>{denoiseRes.metrics.median.ssim}</td>
                        <td>{denoiseRes.metrics.median.mse}</td>
                        <td>{denoiseRes.metrics.median.elapsed_ms} ms</td>
                      </tr>
                    </tbody>
                  </table>
                </div>

                <div className="image-grid">
                  <div className="img-card">
                    <img src={denoiseRes.images.clean_base64} alt="Clean" />
                    <div className="caption">Ảnh sạch (Gốc)</div>
                  </div>
                  <div className="img-card">
                    <img src={denoiseRes.images.noisy_base64} alt="Noisy" />
                    <div className="caption">Nhiễu Gauss (σ={denoiseRes.noise_sigma})</div>
                    <div className="sub">PSNR {denoiseRes.metrics.noisy.psnr} dB</div>
                  </div>
                  <div className="img-card">
                    <img src={denoiseRes.images.svd_denoised_base64} alt="SVD Denoised" />
                    <div className="caption">Khử nhiễu SVD (k={denoiseRes.chosen_k})</div>
                    <div className="sub">PSNR {denoiseRes.metrics.svd.psnr} dB · SSIM {denoiseRes.metrics.svd.ssim}</div>
                  </div>
                  <div className="img-card">
                    <img src={denoiseRes.images.median_denoised_base64} alt="Median" />
                    <div className="caption">Bộ lọc trung vị</div>
                    <div className="sub">PSNR {denoiseRes.metrics.median.psnr} dB · SSIM {denoiseRes.metrics.median.ssim}</div>
                  </div>
                </div>

                <SpectrumChart
                  singularValues={denoiseRes.singular_values}
                  selectedK={denoiseRes.chosen_k}
                  thresholdValue={denoiseRes.threshold_value}
                  title="Phổ trị kỳ dị của ảnh nhiễu & Ngưỡng cắt (Threshold)"
                />
              </>
            )}
          </div>
        </div>
      )}

      {tab === "benchmark" && (
        <div className="layout">
          <form className="panel" onSubmit={handleBenchmark}>
            <h2>Kiểm chứng SVD tự cài đặt</h2>
            <div className="field">
              <label><span>Loại ma trận</span></label>
              <select value={benchType} onChange={(e) => setBenchType(e.target.value)}>
                <option value="image">Ma trận ảnh xám (ảnh mẫu)</option>
                <option value="low_rank">Ma trận hạng thấp + nhiễu nhẹ</option>
                <option value="random">Ma trận ngẫu nhiên Gauss</option>
              </select>
            </div>
            <div className="field">
              <label><span>Số hàng (m)</span><strong>{benchRows}</strong></label>
              <input type="range" min={16} max={128} step={8} value={benchRows} onChange={(e) => setBenchRows(Number(e.target.value))} />
            </div>
            <div className="field">
              <label><span>Số cột (n)</span><strong>{benchCols}</strong></label>
              <input type="range" min={16} max={128} step={8} value={benchCols} onChange={(e) => setBenchCols(Number(e.target.value))} />
            </div>
            <div className="field">
              <label><span>Hạng kiểm thử (k)</span><strong>{benchK}</strong></label>
              <input
                type="range"
                min={1}
                max={Math.min(benchRows, benchCols)}
                value={Math.min(benchK, Math.min(benchRows, benchCols))}
                onChange={(e) => setBenchK(Number(e.target.value))}
              />
            </div>
            <button className="primary-btn" type="submit" disabled={loading}>
              {loading ? "Đang đo đạc..." : "Chạy Benchmark TV1"}
            </button>
          </form>

          <div className="results-stack">
            {!benchRes ? (
              <div className="panel" style={{ color: "#94a3b8" }}>
                So sánh trực tiếp <strong>Power Iteration + Deflation</strong>, <strong>One-Sided Jacobi</strong> và <strong>NumPy LAPACK</strong> về thời gian, sai số trực giao và định lý Eckart–Young.
              </div>
            ) : (
              <>
                <div className="panel table-wrap">
                  <h2>
                    Kết quả đối chiếu trên ma trận {benchRes.shape[0]}×{benchRes.shape[1]} (k = {benchRes.rank_k})
                  </h2>
                  <table>
                    <thead>
                      <tr>
                        <th>Thuật toán</th>
                        <th>Thời gian (ms)</th>
                        <th>Sai số σ (rel)</th>
                        <th>‖UᵀU − I‖_F</th>
                        <th>‖VᵀV − I‖_F</th>
                        <th>‖A − A_k‖_F (thực tế)</th>
                        <th>Lệch Eckart–Young</th>
                      </tr>
                    </thead>
                    <tbody>
                      {benchRes.results.map((r) => (
                        <tr key={r.method}>
                          <td><strong>{r.method}</strong></td>
                          <td>{r.elapsed_ms}</td>
                          <td>{r.singular_value_rel_error.toExponential(2)}</td>
                          <td>{r.u_orthogonality_error.toExponential(2)}</td>
                          <td>{r.v_orthogonality_error.toExponential(2)}</td>
                          <td>{r.empirical_frobenius_error.toFixed(4)}</td>
                          <td>{r.frobenius_gap.toExponential(2)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <SpectrumChart
                  singularValues={benchRes.reference_singular_values}
                  selectedK={benchRes.rank_k}
                  title="Phổ trị kỳ dị tham chiếu"
                />
              </>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
