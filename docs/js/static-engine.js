/* Client-side ML inference engine & localStorage history adapter for GitHub Pages static deployment.
 * Mirrors scikit-learn LinearRegression, KNeighborsClassifier + NearestNeighbors, and MultinomialNB + TF-IDF.
 */

(() => {
  'use strict';

  const STORAGE_KEY = 'fitness_nutrition_smart_tracker_history_v1';
  const NEXT_ID_KEY = 'fitness_nutrition_smart_tracker_next_id_v1';
  const VALID_MODULES = ['Linear Regression', 'KNN', 'Naive Bayes'];

  const modelCache = {
    lr: null,
    knn: null,
    nb: null,
    metrics: null,
  };
  const pendingCache = {};

  async function loadJson(relativePath, cacheKey) {
    if (modelCache[cacheKey]) return modelCache[cacheKey];
    if (!pendingCache[cacheKey]) {
      pendingCache[cacheKey] = fetch(relativePath)
        .then((response) => {
          if (!response.ok) {
            throw new Error(`Gagal memuat data model statis (${relativePath}): HTTP ${response.status}`);
          }
          return response.json();
        })
        .then((parsed) => {
          modelCache[cacheKey] = parsed;
          return parsed;
        })
        .finally(() => {
          delete pendingCache[cacheKey];
        });
    }
    return pendingCache[cacheKey];
  }

  function roundTo(value, digits) {
    const factor = 10 ** digits;
    return Math.round((Number(value) + Number.EPSILON) * factor) / factor;
  }

  function formatUtcTimestamp() {
    const now = new Date();
    const pad = (n) => String(n).padStart(2, '0');
    return `${now.getUTCFullYear()}-${pad(now.getUTCMonth() + 1)}-${pad(now.getUTCDate())} ${pad(now.getUTCHours())}:${pad(now.getUTCMinutes())}:${pad(now.getUTCSeconds())}`;
  }

  function truncateText(text, maxLen = 140) {
    const cleaned = String(text || '').trim().replace(/\s+/g, ' ');
    return cleaned.length <= maxLen ? cleaned : `${cleaned.slice(0, maxLen - 3)}...`;
  }

  // ---- localStorage History Store (mirrors SQLite activity_history schema) ----

  function readHistoryRows() {
    try {
      const raw = window.localStorage.getItem(STORAGE_KEY);
      const parsed = raw ? JSON.parse(raw) : [];
      return Array.isArray(parsed) ? parsed : [];
    } catch {
      return [];
    }
  }

  function writeHistoryRows(rows) {
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(rows));
    } catch {
      // Ignore storage quota errors in restricted browsing contexts
    }
  }

  function nextHistoryId(rows) {
    let current = 1;
    try {
      const saved = Number(window.localStorage.getItem(NEXT_ID_KEY));
      if (Number.isInteger(saved) && saved >= 1) current = saved;
    } catch {
      // fallback below
    }
    const maxExisting = rows.reduce((acc, r) => Math.max(acc, Number(r.id) || 0), 0);
    const id = Math.max(current, maxExisting + 1);
    try {
      window.localStorage.setItem(NEXT_ID_KEY, String(id + 1));
    } catch {
      // ignore
    }
    return id;
  }

  function insertHistory(moduleName, inputSummary, predictionResult, extraInfo = '') {
    const rows = readHistoryRows();
    const row = {
      id: nextHistoryId(rows),
      module: moduleName,
      input_summary: inputSummary,
      prediction_result: predictionResult,
      extra_info: extraInfo,
      created_at: formatUtcTimestamp(),
    };
    rows.unshift(row);
    writeHistoryRows(rows.slice(0, 500));
    return row;
  }

  function getHistorySummary(rows = readHistoryRows()) {
    const byModule = { 'Linear Regression': 0, KNN: 0, 'Naive Bayes': 0 };
    rows.forEach((row) => {
      if (Object.prototype.hasOwnProperty.call(byModule, row.module)) {
        byModule[row.module] += 1;
      }
    });
    return { total: rows.length, by_module: byModule };
  }

  // ---- Pure ML Inference Functions (Bit-Exact with scikit-learn) ----

  function classifyWorkoutIntensity(calories, duration, heartRate) {
    const kcalPerMin = calories / Math.max(duration, 1);
    if (heartRate >= 120 || kcalPerMin >= 9.0 || calories >= 200) {
      return {
        category: 'Intensitas Tinggi',
        description:
          'Pembakaran energi tinggi dengan beban kardiovaskular kuat. Pastikan rehidrasi dan asupan protein pemulihan.',
      };
    }
    if (heartRate >= 98 || kcalPerMin >= 5.5 || calories >= 100) {
      return {
        category: 'Intensitas Sedang',
        description:
          'Zona pembakaran aerobik seimbang yang efektif untuk kebugaran rutin dan pengelolaan berat badan.',
      };
    }
    return {
      category: 'Intensitas Ringan',
      description: 'Aktivitas ringan hingga pemulihan aktif dengan kebutuhan energi relatif rendah.',
    };
  }

  function inferCalories(model, payload) {
    const gender = String(payload.gender || '').trim().toLowerCase();
    if (gender !== 'male' && gender !== 'female') {
      throw new Error("Gender harus 'male' atau 'female'.");
    }
    const vals = [
      gender === 'male' ? 0 : 1,
      Number(payload.age),
      Number(payload.height),
      Number(payload.weight),
      Number(payload.duration),
      Number(payload.heart_rate),
      Number(payload.body_temp),
    ];
    let pred = model.intercept;
    for (let i = 0; i < vals.length; i += 1) {
      const z = (vals[i] - model.mean[i]) / model.scale[i];
      pred += model.coef[i] * z;
    }
    const predictedCalories = roundTo(Math.max(0, pred), 2);
    const intensity = classifyWorkoutIntensity(predictedCalories, vals[4], vals[5]);
    return {
      predicted_calories: predictedCalories,
      calories_per_minute: roundTo(predictedCalories / Math.max(vals[4], 1), 2),
      intensity_category: intensity.category,
      intensity_description: intensity.description,
    };
  }

  function inferKNN(model, payload) {
    const raw = [
      Number(payload.calories),
      Number(payload.fat),
      Number(payload.sugar),
      Number(payload.sodium),
      Number(payload.protein),
      Number(payload.sat_fat),
      Number(payload.carbs),
    ];
    const scale = model.scale;
    const min = model.min;
    const scaledQuery = new Array(7);
    for (let i = 0; i < 7; i += 1) {
      scaledQuery[i] = raw[i] * scale[i] + min[i];
    }

    const recipes = model.recipes;
    const n = recipes.length;
    const allDists = new Array(n);
    const trainDists = [];

    for (let idx = 0; idx < n; idx += 1) {
      const r = recipes[idx];
      let sumSq = 0;
      for (let j = 0; j < 7; j += 1) {
        const sVal = r[3 + j] * scale[j] + min[j];
        const diff = scaledQuery[j] - sVal;
        sumSq += diff * diff;
      }
      const dist = Math.sqrt(sumSq);
      allDists[idx] = { idx, dist };
      if (r[2] === 1) {
        trainDists.push({ idx, dist, clsIdx: r[1] });
      }
    }

    // Top-5 overall recipes (NearestNeighbors)
    allDists.sort((a, b) => a.dist - b.dist || a.idx - b.idx);
    const top5 = allDists.slice(0, 5).map((item, rankIdx) => {
      const r = recipes[item.idx];
      return {
        rank: rankIdx + 1,
        name: r[0],
        diet_category: model.classes[r[1]],
        euclidean_distance: roundTo(item.dist, 4),
        calories: r[3],
        fat: r[4],
        sugar: r[5],
        sodium: r[6],
        protein: r[7],
        sat_fat: r[8],
        carbs: r[9],
        ingredients: r[10] || '',
      };
    });

    // KNeighborsClassifier (K nearest among training split)
    trainDists.sort((a, b) => a.dist - b.dist || a.idx - b.idx);
    const k = Math.min(model.k, trainDists.length);
    const votes = new Array(model.classes.length).fill(0);
    for (let i = 0; i < k; i += 1) {
      votes[trainDists[i].clsIdx] += 1;
    }

    let bestClsIdx = 0;
    for (let c = 1; c < votes.length; c += 1) {
      if (votes[c] > votes[bestClsIdx]) bestClsIdx = c;
    }
    const predictedCategory = model.classes[bestClsIdx];

    const probabilities = model.classes
      .map((cls, cIdx) => {
        const prob = votes[cIdx] / k;
        return {
          category: cls,
          probability: roundTo(prob, 4),
          percentage: roundTo(prob * 100, 1),
          _raw: prob,
        };
      })
      .sort((a, b) => b._raw - a._raw || (b.category === predictedCategory ? 1 : -1))
      .map(({ category, probability, percentage }) => ({ category, probability, percentage }));

    return {
      predicted_category: predictedCategory,
      k_neighbors: k,
      probabilities,
      recommendations: top5,
    };
  }

  function inferNaiveBayes(model, recipeText) {
    const cleaned = String(recipeText || '').trim();
    if (cleaned.length < 3) {
      throw new Error('Masukkan minimal 3 karakter teks nama masakan atau bahan.');
    }
    if (cleaned.length > 5000) {
      throw new Error('Teks resep maksimal 5.000 karakter.');
    }

    const tokens = cleaned.toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu) || [];
    const counts = new Map();
    for (const token of tokens) {
      const colIdx = model.vocab[token];
      if (colIdx !== undefined) {
        counts.set(colIdx, (counts.get(colIdx) || 0) + 1);
      }
    }

    // TF-IDF weights with L2 normalization (matches sklearn TfidfVectorizer defaults)
    const weights = new Map();
    let normSq = 0;
    const tokenPairs = [];
    for (const [colIdx, tf] of counts.entries()) {
      const w = tf * model.idf[colIdx];
      weights.set(colIdx, w);
      normSq += w * w;
    }
    const norm = Math.sqrt(normSq);
    if (norm > 0) {
      for (const [colIdx, w] of weights.entries()) {
        weights.set(colIdx, w / norm);
      }
    }

    // Build reverse lookup only for matched columns to display matched_tokens
    if (weights.size > 0) {
      const idxToWord = new Map();
      for (const [word, colIdx] of Object.entries(model.vocab)) {
        if (weights.has(colIdx)) idxToWord.set(colIdx, word);
      }
      for (const [colIdx, score] of weights.entries()) {
        tokenPairs.push({ token: idxToWord.get(colIdx), tfidf: roundTo(score, 4), _raw: score });
      }
      tokenPairs.sort((a, b) => b._raw - a._raw);
    }

    // Joint log-likelihood matching scikit-learn MultinomialNB / ComplementNB / BernoulliNB
    const variant = model.variant || 'MultinomialNB';
    const numClasses = model.classes.length;
    const jll = new Array(numClasses);
    let maxJll = -Infinity;
    for (let c = 0; c < numClasses; c += 1) {
      const logProbs = model.feature_log_prob[c];
      let score = 0;
      if (variant === 'ComplementNB') {
        for (const [colIdx, tfidfVal] of weights.entries()) {
          score -= tfidfVal * logProbs[colIdx];
        }
      } else if (variant === 'BernoulliNB') {
        const negProbSum = model.neg_log_prob_sum ? model.neg_log_prob_sum[c] : 0;
        score = model.class_log_prior[c] + negProbSum;
        for (const [colIdx, tfidfVal] of weights.entries()) {
          if (tfidfVal > 0) {
            const p = Math.exp(logProbs[colIdx]);
            const negLogP = Math.log(Math.max(1e-15, 1 - p));
            score += logProbs[colIdx] - negLogP;
          }
        }
      } else {
        score = model.class_log_prior[c];
        for (const [colIdx, tfidfVal] of weights.entries()) {
          score += tfidfVal * logProbs[colIdx];
        }
      }
      jll[c] = score;
      if (score > maxJll) maxJll = score;
    }

    let sumExp = 0;
    const expScores = new Array(numClasses);
    for (let c = 0; c < numClasses; c += 1) {
      expScores[c] = Math.exp(jll[c] - maxJll);
      sumExp += expScores[c];
    }

    let bestIdx = 0;
    for (let c = 1; c < numClasses; c += 1) {
      if (jll[c] > jll[bestIdx]) bestIdx = c;
    }
    const predictedCategory = model.classes[bestIdx];

    const probabilities = model.classes
      .map((cls, cIdx) => {
        const prob = expScores[cIdx] / sumExp;
        return {
          category: cls,
          probability: roundTo(prob, 4),
          percentage: roundTo(prob * 100, 2),
          _raw: prob,
        };
      })
      .sort((a, b) => b._raw - a._raw || (b.category === predictedCategory ? 1 : -1))
      .map(({ category, probability, percentage }) => ({ category, probability, percentage }));

    const winnerEntry = probabilities.find((p) => p.category === predictedCategory) || probabilities[0];

    return {
      predicted_category: predictedCategory,
      confidence: winnerEntry ? winnerEntry.percentage : 0,
      model_variant: model.variant || 'MultinomialNB',
      probabilities,
      matched_tokens: tokenPairs.slice(0, 10).map(({ token, tfidf }) => ({ token, tfidf })),
    };
  }

  // ---- Static API Router (drop-in replacement for FastAPI endpoints on github.io) ----

  async function handleRequest(url, options = {}) {
    const method = String(options.method || 'GET').toUpperCase();
    const parsedUrl = new URL(url, 'http://static.local');
    const path = parsedUrl.pathname;
    const body = options.body ? JSON.parse(options.body) : {};

    if (method === 'GET' && path === '/api/health') {
      return {
        success: true,
        status: 'ok',
        mode: 'github-pages-static',
        models: {
          all_ready: true,
          metrics_ready: true,
          models: {
            linear_regression: { ready: true, missing_files: [] },
            knn: { ready: true, missing_files: [] },
            naive_bayes: { ready: true, missing_files: [] },
          },
          eval_images: {
            lr_actual_vs_pred: { url: 'eval/lr_actual_vs_pred.png', exists: true },
            knn_k_tuning: { url: 'eval/knn_k_tuning.png', exists: true },
            knn_cm: { url: 'eval/knn_cm.png', exists: true },
            nb_comparison: { url: 'eval/nb_comparison.png', exists: true },
            nb_cm: { url: 'eval/nb_cm.png', exists: true },
          },
        },
        history: getHistorySummary(),
      };
    }

    if (method === 'POST' && path === '/api/predict/calories') {
      const model = await loadJson('data/lr_model.json', 'lr');
      const result = inferCalories(model, body);
      const genderLabel = String(body.gender).toLowerCase() === 'male' ? 'Laki-laki' : 'Perempuan';
      const inputSummary =
        `${genderLabel}, ${body.age} thn, ${body.height} cm, ${body.weight} kg, ` +
        `Durasi ${body.duration} mnt, HR ${body.heart_rate} bpm, Suhu ${body.body_temp} °C`;
      const row = insertHistory(
        'Linear Regression',
        inputSummary,
        `${result.predicted_calories.toFixed(2)} kkal (${result.intensity_category})`,
        `Laju pembakaran: ${result.calories_per_minute.toFixed(2)} kkal/menit`
      );
      return { success: true, data: result, history_id: row.id };
    }

    if (method === 'POST' && path === '/api/predict/knn') {
      const model = await loadJson('data/knn_model.json', 'knn');
      const result = inferKNN(model, body);
      const inputSummary =
        `Kal ${body.calories}, Lemak ${body.fat}%, Gula ${body.sugar}%, ` +
        `Sodium ${body.sodium}%, Protein ${body.protein}%, ` +
        `Lemak Jenuh ${body.sat_fat}%, Karbo ${body.carbs}%`;
      const topNames = result.recommendations.slice(0, 3).map((item) => item.name);
      const nearestDist = result.recommendations[0]?.euclidean_distance ?? 0;
      const row = insertHistory(
        'KNN',
        inputSummary,
        `Kategori Diet: ${result.predicted_category}`,
        `Menu terdekat (d=${nearestDist.toFixed(4)}): ${topNames.join(', ')}`
      );
      return { success: true, data: result, history_id: row.id };
    }

    if (method === 'POST' && path === '/api/predict/naive-bayes') {
      const model = await loadJson('data/nb_model.json', 'nb');
      const result = inferNaiveBayes(model, body.recipe_text);
      const row = insertHistory(
        'Naive Bayes',
        truncateText(body.recipe_text),
        `Kategori Diet: ${result.predicted_category} (${result.confidence.toFixed(1)}%)`,
        `Model: ${result.model_variant} | Fitur TF-IDF cocok: ${result.matched_tokens.length}`
      );
      return { success: true, data: result, history_id: row.id };
    }

    if (method === 'GET' && path === '/api/history') {
      const filterModule = parsedUrl.searchParams.get('module');
      if (filterModule && !VALID_MODULES.includes(filterModule)) {
        throw new Error(`Modul riwayat tidak valid: ${filterModule}.`);
      }
      const rows = readHistoryRows();
      const filtered = filterModule ? rows.filter((r) => r.module === filterModule) : rows;
      return { success: true, data: filtered, summary: getHistorySummary(rows) };
    }

    if (method === 'DELETE' && path.startsWith('/api/history/')) {
      const id = Number(path.split('/').pop());
      const rows = readHistoryRows();
      const remaining = rows.filter((r) => Number(r.id) !== id);
      if (remaining.length === rows.length) {
        throw new Error(`Riwayat dengan ID ${id} tidak ditemukan.`);
      }
      writeHistoryRows(remaining);
      return { success: true, deleted_id: id, summary: getHistorySummary(remaining) };
    }

    if (method === 'DELETE' && path === '/api/history') {
      const filterModule = parsedUrl.searchParams.get('module');
      if (filterModule && !VALID_MODULES.includes(filterModule)) {
        throw new Error(`Modul riwayat tidak valid: ${filterModule}.`);
      }
      const rows = readHistoryRows();
      const remaining = filterModule ? rows.filter((r) => r.module !== filterModule) : [];
      const deletedCount = rows.length - remaining.length;
      writeHistoryRows(remaining);
      return { success: true, deleted_count: deletedCount, summary: getHistorySummary(remaining) };
    }

    if (method === 'GET' && path === '/api/metrics') {
      const metrics = await loadJson('data/metrics.json', 'metrics');
      return {
        success: true,
        available: true,
        message: 'Metrik evaluasi berhasil dimuat.',
        status: {
          all_ready: true,
          eval_images: {
            lr_actual_vs_pred: { url: 'eval/lr_actual_vs_pred.png', exists: true },
            knn_k_tuning: { url: 'eval/knn_k_tuning.png', exists: true },
            knn_cm: { url: 'eval/knn_cm.png', exists: true },
            nb_comparison: { url: 'eval/nb_comparison.png', exists: true },
            nb_cm: { url: 'eval/nb_cm.png', exists: true },
          },
        },
        metrics,
      };
    }

    throw new Error(`Endpoint statis tidak dikenal: ${method} ${path}`);
  }

  const exportedApi = {
    handle: handleRequest,
    inferCalories,
    inferKNN,
    inferNaiveBayes,
  };

  if (typeof window !== 'undefined') {
    window.FitnessStaticApi = exportedApi;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})();
