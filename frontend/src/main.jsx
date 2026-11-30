import React, { useState, useEffect, useRef } from "react";
import { createRoot } from "react-dom/client";
import "./style.css";

const API_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";

const SAMPLE_THALI_IMAGE = "data:image/svg+xml;utf8," + encodeURIComponent(`
<svg xmlns="http://www.w3.org/2000/svg" width="600" height="600" viewBox="0 0 600 600">
  <defs>
    <radialGradient id="thaliPlatter" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#E2E8F0"/>
      <stop offset="85%" stop-color="#CBD5E1"/>
      <stop offset="100%" stop-color="#94A3B8"/>
    </radialGradient>
    <radialGradient id="riceGrad" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#FFFFFF"/>
      <stop offset="90%" stop-color="#F1F5F9"/>
      <stop offset="100%" stop-color="#E2E8F0"/>
    </radialGradient>
    <radialGradient id="dalGrad" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#FBBF24"/>
      <stop offset="90%" stop-color="#D97706"/>
      <stop offset="100%" stop-color="#B45309"/>
    </radialGradient>
    <radialGradient id="paneerGrad" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#FB923C"/>
      <stop offset="85%" stop-color="#EA580C"/>
      <stop offset="100%" stop-color="#C2410C"/>
    </radialGradient>
    <radialGradient id="rotiGrad" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#FDE68A"/>
      <stop offset="70%" stop-color="#D97706"/>
      <stop offset="100%" stop-color="#92400E"/>
    </radialGradient>
  </defs>
  <!-- Stainless Steel Thali Plate -->
  <circle cx="300" cy="300" r="280" fill="url(#thaliPlatter)" stroke="#64748B" stroke-width="8"/>
  <circle cx="300" cy="300" r="260" fill="#F8FAFC" stroke="#94A3B8" stroke-width="2"/>
  
  <!-- Steamed Basmati Rice (Center Bottom) -->
  <ellipse cx="370" cy="380" rx="100" ry="80" fill="url(#riceGrad)" stroke="#CBD5E1" stroke-width="2"/>
  <text x="370" y="385" font-family="sans-serif" font-size="14" font-weight="bold" fill="#475569" text-anchor="middle">Basmati Rice</text>
  
  <!-- Dal Tadka Katori (Top Right) -->
  <circle cx="430" cy="180" r="70" fill="#E2E8F0" stroke="#94A3B8" stroke-width="4"/>
  <circle cx="430" cy="180" r="62" fill="url(#dalGrad)"/>
  <text x="430" y="185" font-family="sans-serif" font-size="13" font-weight="bold" fill="#78350F" text-anchor="middle">Dal Tadka</text>
  
  <!-- Paneer Butter Masala Katori (Top Left) -->
  <circle cx="170" cy="170" r="70" fill="#E2E8F0" stroke="#94A3B8" stroke-width="4"/>
  <circle cx="170" cy="170" r="62" fill="url(#paneerGrad)"/>
  <text x="170" y="175" font-family="sans-serif" font-size="12" font-weight="bold" fill="#FFFFFF" text-anchor="middle">Paneer Butter</text>
  
  <!-- Roti / Phulka (Bottom Left) -->
  <circle cx="180" cy="370" r="75" fill="url(#rotiGrad)" stroke="#78350F" stroke-width="2" opacity="0.95"/>
  <text x="180" y="375" font-family="sans-serif" font-size="14" font-weight="bold" fill="#451A03" text-anchor="middle">Roti</text>
</svg>
`);

const DISH_COLORS = [
  "rgba(59, 130, 246, 0.45)",  // Blue
  "rgba(245, 158, 11, 0.45)",  // Amber
  "rgba(16, 185, 129, 0.45)",  // Emerald
  "rgba(239, 68, 68, 0.45)",   // Red
  "rgba(168, 85, 247, 0.45)",  // Purple
];

function App() {
  const [imagePreview, setImagePreview] = useState(SAMPLE_THALI_IMAGE);
  const [imageBase64, setImageBase64] = useState("");
  const [analysis, setAnalysis] = useState(null);
  const [editableItems, setEditableItems] = useState([]);
  const [taxonomyList, setTaxonomyList] = useState([]);
  const [activeItemIndex, setActiveItemIndex] = useState(null);
  const [ragData, setRagData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [recalculating, setRecalculating] = useState(false);
  const [modelStatus, setModelStatus] = useState(null);
  const [modelMode, setModelMode] = useState("mock");
  const [error, setError] = useState("");
  const canvasRef = useRef(null);

  // Load initial taxonomy and status
  useEffect(() => {
    fetch(`${API_URL}/taxonomy/foods`)
      .then((r) => r.json())
      .then((data) => setTaxonomyList(data))
      .catch((e) => console.log("Taxonomy fetch note:", e.message));

    fetch(`${API_URL}/models/status`)
      .then((r) => r.json())
      .then((status) => setModelStatus(status))
      .catch((e) => console.log("Status fetch note:", e.message));
  }, []);

  // Sync editable items when analysis updates
  useEffect(() => {
    if (analysis && analysis.items) {
      setEditableItems(
        analysis.items.map((item) => ({
          canonical_id: item.canonical_id,
          name: item.name,
          hindi_name: item.hindi_name,
          quantity_grams: item.quantity_grams || 100,
          cooking_method: item.cooking_method,
          category: item.category,
          nutrition: item.nutrition,
          uncertainty: item.uncertainty,
          confidence: item.identification_confidence,
          ingredients: item.ingredients || [],
          mask: item.mask,
          bounding_box: item.bounding_box,
        }))
      );
      // Fetch Level 4 RAG knowledge for top item
      if (analysis.items.length > 0) {
        fetchRAG(analysis.items[0].canonical_id);
      }
    }
  }, [analysis]);

  // Redraw segmentation canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !imagePreview) return;
    const ctx = canvas.getContext("2d");
    const img = new Image();
    img.src = imagePreview;
    img.onload = () => {
      canvas.width = 600;
      canvas.height = 600;
      ctx.clearRect(0, 0, 600, 600);
      ctx.drawImage(img, 0, 0, 600, 600);

      // Draw mask overlays and bounding boxes
      editableItems.forEach((item, idx) => {
        const color = DISH_COLORS[idx % DISH_COLORS.length];
        const isSelected = activeItemIndex === idx;

        // Draw polygon mask if available
        if (item.mask && item.mask.polygon && item.mask.polygon.length > 2) {
          ctx.beginPath();
          const poly = item.mask.polygon;
          ctx.moveTo(poly[0][0], poly[0][1]);
          for (let p = 1; p < poly.length; p++) {
            ctx.lineTo(poly[p][0], poly[p][1]);
          }
          ctx.closePath();
          ctx.fillStyle = isSelected ? color.replace("0.45", "0.75") : color;
          ctx.fill();
          ctx.lineWidth = isSelected ? 4 : 2;
          ctx.strokeStyle = isSelected ? "#FFFFFF" : "#1E293B";
          ctx.stroke();
        } else if (item.bounding_box) {
          // Fallback to bounding box
          const bbox = item.bounding_box;
          const x = bbox.xmin * 600;
          const y = bbox.ymin * 600;
          const w = (bbox.xmax - bbox.xmin) * 600;
          const h = (bbox.ymax - bbox.ymin) * 600;
          ctx.fillStyle = isSelected ? color.replace("0.45", "0.75") : color;
          ctx.fillRect(x, y, w, h);
          ctx.lineWidth = isSelected ? 4 : 2;
          ctx.strokeStyle = isSelected ? "#FFFFFF" : "#1E293B";
          ctx.strokeRect(x, y, w, h);
        }
      });
    };
  }, [imagePreview, editableItems, activeItemIndex]);

  function handleFileSelect(e) {
    const file = e.target.files[0];
    if (!file) return;
    setError("");
    const reader = new FileReader();
    reader.onload = () => {
      setImagePreview(reader.result);
      setImageBase64(String(reader.result).split(",")[1]);
    };
    reader.readAsDataURL(file);
  }

  function loadSampleThali() {
    setImagePreview(SAMPLE_THALI_IMAGE);
    setImageBase64("");
    triggerAnalysis();
  }

  async function triggerAnalysis() {
    setLoading(true);
    setError("");
    try {
      const response = await fetch(`${API_URL}/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          image_base64: imageBase64 || "mock_thali_sample",
          model_mode: modelMode,
          prompt: "Identify and segment visible Indian dishes and compute IFCT nutrition.",
        }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Analysis failed.");
      setAnalysis(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function fetchRAG(query) {
    try {
      const res = await fetch(`${API_URL}/rag/retrieve`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: query, level: "knowledge", top_k: 1 }),
      });
      const body = await res.json();
      if (body.results && body.results.length > 0) {
        setRagData(body.results[0]);
      }
    } catch (e) {
      console.log("RAG fetch notice:", e);
    }
  }

  async function handlePortionChange(idx, newGrams) {
    const updated = [...editableItems];
    updated[idx].quantity_grams = Math.max(10, Number(newGrams));
    setEditableItems(updated);
    recalculateNutrition(updated);
  }

  async function handleDishIdentityChange(idx, newCanonicalId) {
    const updated = [...editableItems];
    const found = taxonomyList.find((t) => t.canonical_id === newCanonicalId);
    updated[idx].canonical_id = newCanonicalId;
    updated[idx].name = found ? found.english_name : newCanonicalId;
    updated[idx].hindi_name = found ? found.hindi_name : "";
    setEditableItems(updated);
    recalculateNutrition(updated);
    fetchRAG(newCanonicalId);
  }

  async function recalculateNutrition(items) {
    setRecalculating(true);
    try {
      const payload = {
        items: items.map((i) => ({
          canonical_id: i.canonical_id,
          quantity_grams: i.quantity_grams,
          custom_name: i.name,
        })),
      };
      const res = await fetch(`${API_URL}/correct`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const newNutrition = await res.json();
      if (res.ok && analysis) {
        setAnalysis({
          ...analysis,
          nutrition: newNutrition,
          items: newNutrition.items,
        });
      }
    } catch (e) {
      console.error("Recalculation error:", e);
    } finally {
      setRecalculating(false);
    }
  }

  return (
    <div className="app-container">
      {/* Top Navbar */}
      <header className="navbar">
        <div className="brand">
          <span className="brand-badge">Nutrify</span>
          <h1>Indian Food Intelligence & Nutrition System</h1>
        </div>
        <div className="nav-controls">
          <div className="mode-selector">
            <label>Model Engine:</label>
            <select value={modelMode} onChange={(e) => setModelMode(e.target.value)}>
              <option value="mock">Mock Engine (Local CPU Safe)</option>
              <option value="vllm">vLLM Server (Qwen2.5-VL 7B)</option>
              <option value="remote">Remote Colab / GPU Endpoint</option>
              <option value="local_pytorch">Local LISA PyTorch (CUDA required)</option>
            </select>
          </div>
          <span className={`status-pill ${modelStatus?.is_gpu_available ? "gpu-on" : "cpu-mode"}`}>
            {modelStatus?.is_gpu_available ? "⚡ GPU Active" : "💻 CPU Safe Mode"}
          </span>
        </div>
      </header>

      {/* Persistent Simulated Result Banner */}
      {(analysis?.is_simulated || modelMode === "mock") && (
        <div className="simulated-result-banner" role="alert">
          <span className="banner-icon">⚠️</span>
          <span className="banner-text">
            <strong>SIMULATED RESULT, image not analyzed.</strong> Running in local CPU mock mode with synthetic demonstration fixtures. Real vision recognition has not been executed on image pixels.
          </span>
        </div>
      )}

      {/* Main Content Layout */}
      <main className="dashboard-grid">
        {/* Left Column: Image Canvas & Upload */}
        <section className="card visual-panel">
          {modelMode === "mock" && (
            <div className="alert-warning" role="status">
              Mock mode returns simulated fixture results; it does not analyze uploaded image pixels.
            </div>
          )}
          <div className="card-header">
            <h2>Meal Photograph & Segmentation</h2>
            <div className="btn-group">
              <button className="btn-secondary" onClick={loadSampleThali}>Load Sample Thali</button>
              <label className="btn-primary file-label">
                Upload Photo
                <input type="file" accept="image/*" onChange={handleFileSelect} hidden />
              </label>
            </div>
          </div>

          <div className="canvas-wrapper">
            <canvas ref={canvasRef} className="meal-canvas" />
          </div>

          <div className="action-row">
            <button className="btn-analyze" disabled={loading} onClick={triggerAnalysis}>
              {loading ? "Analyzing Multimodal Features..." : "Analyze Meal Photograph"}
            </button>
            {analysis?.inference_latency_ms && (
              <span className="latency-tag">⚡ Latency: {analysis.inference_latency_ms} ms</span>
            )}
          </div>

          {error && <div className="alert-error">{error}</div>}
          {analysis?.warnings?.length > 0 && (
            <div className="alert-warning">
              {analysis.warnings.map((w, i) => <p key={i}>⚠️ {w}</p>)}
            </div>
          )}
        </section>

        {/* Right Column: Nutrition Intelligence Dashboard */}
        <section className="card nutrition-panel">
          <div className="card-header">
            <h2>Nutrition Calculation (IFCT-Attributed Records)</h2>
            <span className="provenance-tag">Source references included</span>
          </div>

          {analysis?.nutrition?.total ? (
            <div className="nutrition-summary">
              {/* Macro Cards */}
              <div className="macros-grid">
                <div className="macro-card calories">
                  <span className="macro-label">Total Calories</span>
                  <span className="macro-value">{Math.round(analysis.nutrition.total.calories_kcal)}</span>
                  <span className="macro-unit">kcal</span>
                  {analysis.nutrition.total_uncertainty && (
                    <span className="macro-range">
                      [{analysis.nutrition.total_uncertainty.calories_min.toFixed(0)} - {analysis.nutrition.total_uncertainty.calories_max.toFixed(0)}]
                    </span>
                  )}
                </div>
                <div className="macro-card protein">
                  <span className="macro-label">Protein</span>
                  <span className="macro-value">{analysis.nutrition.total.protein_g.toFixed(1)}</span>
                  <span className="macro-unit">grams</span>
                </div>
                <div className="macro-card carbs">
                  <span className="macro-label">Carbohydrates</span>
                  <span className="macro-value">{analysis.nutrition.total.carbohydrates_g.toFixed(1)}</span>
                  <span className="macro-unit">grams</span>
                </div>
                <div className="macro-card fat">
                  <span className="macro-label">Total Fat</span>
                  <span className="macro-value">{analysis.nutrition.total.fat_g.toFixed(1)}</span>
                  <span className="macro-unit">grams</span>
                </div>
                <div className="macro-card fiber">
                  <span className="macro-label">Dietary Fiber</span>
                  <span className="macro-value">{analysis.nutrition.total.fiber_g.toFixed(1)}</span>
                  <span className="macro-unit">grams</span>
                </div>
              </div>

              {/* Inferred Dishes & Human-in-the-Loop Corrections */}
              <div className="items-section">
                <div className="section-title-row">
                  <h3>Recognized Components & Interactive Corrections</h3>
                  {recalculating && <span className="updating-tag">Recalculating nutrients...</span>}
                </div>

                <div className="item-cards-list">
                  {editableItems.map((item, idx) => (
                    <div
                      key={idx}
                      className={`item-row ${activeItemIndex === idx ? "active-row" : ""}`}
                      onMouseEnter={() => setActiveItemIndex(idx)}
                      onMouseLeave={() => setActiveItemIndex(null)}
                    >
                      <div className="item-color-indicator" style={{ backgroundColor: DISH_COLORS[idx % DISH_COLORS.length] }} />
                      <div className="item-info">
                        <div className="item-header-line">
                          {/* Dish Selector Dropdown */}
                          <select
                            className="dish-select"
                            value={item.canonical_id}
                            onChange={(e) => handleDishIdentityChange(idx, e.target.value)}
                          >
                            {taxonomyList.map((t) => (
                              <option key={t.canonical_id} value={t.canonical_id}>
                                {t.english_name} ({t.hindi_name})
                              </option>
                            ))}
                          </select>
                          <span className="confidence-pill">
                            {item.confidence != null ? `${Math.round(item.confidence * 100)}% match` : "unknown match"}
                          </span>
                        </div>

                        {item.cooking_method && (
                          <div className="tags-row">
                            <span className="badge-method">Method: {item.cooking_method.replace(/_/g, " ")}</span>
                            {item.ingredients?.slice(0, 3).map((ing, i) => (
                              <span key={i} className="badge-ing">{ing}</span>
                            ))}
                          </div>
                        )}

                        <div className="portion-controls">
                          <label>Portion Weight:</label>
                          <input
                            type="range"
                            min="20"
                            max="500"
                            step="10"
                            value={item.quantity_grams}
                            onChange={(e) => handlePortionChange(idx, e.target.value)}
                          />
                          <span className="weight-display">
                            {Math.round(item.quantity_grams)} g
                            {item.quantity_confidence != null ? (
                              <span className="portion-note"> (conf: {Math.round(item.quantity_confidence * 100)}%)</span>
                            ) : (
                              <span className="portion-note"> (±35% default assumption)</span>
                            )}
                          </span>
                        </div>
                      </div>

                      {item.nutrition && (
                        <div className="item-nutrition-pill">
                          <div><strong>{Math.round(item.nutrition.calories_kcal)}</strong> kcal</div>
                          <div className="mini-macros">
                            P: {item.nutrition.protein_g.toFixed(1)}g | C: {item.nutrition.carbohydrates_g.toFixed(1)}g | F: {item.nutrition.fat_g.toFixed(1)}g
                          </div>
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              </div>

              {/* RAG & Culinary Intelligence Card */}
              {ragData && (
                <div className="rag-card">
                  <h4>💡 Culinary Intelligence & Dietary Insights ({ragData.dish_name})</h4>
                  <p><strong>Cultural Heritage:</strong> {ragData.data.cultural_context}</p>
                  <p><strong>Dietary Profile:</strong> {ragData.data.dietary_notes}</p>
                  <p><strong>Health Advice:</strong> {ragData.data.healthy_swaps}</p>
                </div>
              )}
            </div>
          ) : (
            <div className="empty-state">
              <div className="empty-icon">🍽️</div>
              <p>
                Mock mode shows simulated sample results and does not process uploaded photos.
                Other model modes require a configured compatible adapter.
              </p>
            </div>
          )}
        </section>
      </main>
    </div>
  );
}

createRoot(document.getElementById("root")).render(<App />);
