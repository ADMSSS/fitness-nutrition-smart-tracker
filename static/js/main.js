/* Frontend controller for Fitness & Nutrition Smart Tracker desktop dashboard */

(() => {
  'use strict';

  const MENU_META = {
    calories: {
      title: 'Prediksi Kalori Terbakar',
      subtitle: 'Estimasi pembakaran energi latihan menggunakan Multiple Linear Regression dengan StandardScaler.',
    },
    knn: {
      title: 'Pencari Menu & Klasifikasi Nutrisi',
      subtitle: 'Klasifikasi kategori diet (KNeighborsClassifier) dan pencarian 5 menu terdekat berbasis jarak Euclidean.',
    },
    'naive-bayes': {
      title: 'Klasifikasi Resep dari Teks Bahan',
      subtitle: 'Ekstraksi fitur teks TF-IDF dan prediksi probabilitas kategori diet menggunakan Naive Bayes.',
    },
    history: {
      title: 'Riwayat Aktivitas Prediksi',
      subtitle: 'Catatan seluruh prediksi Linear Regression, KNN, dan Naive Bayes yang tersimpan di SQLite.',
    },
    evaluation: {
      title: 'Evaluasi Model Machine Learning',
      subtitle: 'Ringkasan eksperimen 3 skenario split (80:20, 70:30, 60:40), tuning hyperparameter, dan grafik presentasi.',
    },
  };

  const LR_PRESETS = {
    light: { gender: 'female', age: 23, height: 162, weight: 56, duration: 15, heart_rate: 92, body_temp: 39.8 },
    moderate: { gender: 'male', age: 26, height: 174, weight: 70, duration: 22, heart_rate: 106, body_temp: 40.5 },
    intense: { gender: 'male', age: 29, height: 178, weight: 76, duration: 30, heart_rate: 124, body_temp: 40.9 },
  };

  const KNN_PRESETS = {
    'high-protein': { calories: 360, fat: 14, sugar: 4, sodium: 22, protein: 62, sat_fat: 10, carbs: 8 },
    'low-carb': { calories: 290, fat: 26, sugar: 3, sodium: 18, protein: 24, sat_fat: 18, carbs: 5 },
    balanced: { calories: 420, fat: 20, sugar: 14, sodium: 24, protein: 24, sat_fat: 14, carbs: 26 },
    'high-calorie': { calories: 780, fat: 54, sugar: 32, sodium: 40, protein: 35, sat_fat: 48, carbs: 36 },
  };

  const NB_PRESETS = {
    chicken: 'grilled chicken breast with garlic spinach, chicken breast, olive oil, garlic, fresh spinach, lemon juice, black pepper, salt',
    salad: 'spinach egg white omelette, egg whites, baby spinach, mushrooms, olive oil, salt, pepper, herbs',
    pasta: 'creamy baked mac and cheese, macaroni pasta, heavy cream, cheddar cheese, butter, flour, parmesan, breadcrumbs',
    soup: 'classic garden vegetable soup, carrots, celery, tomatoes, onion, vegetable broth, potatoes, green beans, herbs',
  };

  const state = {
    activeMenu: 'calories',
    activeHistoryFilter: '',
    activeEvalTab: 'lr',
    historyRequestSeq: 0,
    metricsRequestSeq: 0,
    pendingConfirmAction: null,
    lastFocusedElement: null,
  };

  function escapeHtml(value) {
    return String(value ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function formatNumber(value, digits = 2) {
    const num = Number(value);
    if (Number.isNaN(num)) return '-';
    return num.toLocaleString('id-ID', {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    });
  }

  function categoryBadgeClass(category) {
    const map = {
      'High-Protein': 'bg-spruce-50 text-spruce-700 border-spruce-600/30',
      'Low-Carb': 'bg-sky-50 text-sky-800 border-sky-600/30',
      'High-Calorie': 'bg-terracotta-50 text-terracotta-700 border-terracotta-600/30',
      Balanced: 'bg-slate-100 text-slate-800 border-slate-300',
    };
    return map[category] || 'bg-slate-100 text-slate-800 border-slate-300';
  }

  function moduleBadgeClass(moduleName) {
    const map = {
      'Linear Regression': 'bg-terracotta-50 text-terracotta-700 border-terracotta-600/25',
      KNN: 'bg-spruce-50 text-spruce-700 border-spruce-600/25',
      'Naive Bayes': 'bg-slate-100 text-slate-800 border-slate-300',
    };
    return map[moduleName] || 'bg-slate-100 text-slate-700 border-slate-300';
  }

  function renderLoadingBox(message) {
    return `
      <div class="rounded-lg border border-line bg-canvas p-5 text-sm text-slate-700 flex items-center gap-3">
        <span class="inline-block w-4 h-4 rounded-full border-2 border-spruce-600 border-t-transparent animate-spin" aria-hidden="true"></span>
        <span>${escapeHtml(message)}</span>
      </div>
    `;
  }

  function renderErrorBox(title, detail, hint = '') {
    return `
      <div class="rounded-lg border border-red-200 bg-red-50 p-5 text-sm text-red-900 space-y-1.5" role="alert">
        <p class="font-bold">${escapeHtml(title)}</p>
        <p class="text-red-800">${escapeHtml(detail)}</p>
        ${hint ? `<p class="text-xs font-mono bg-white/80 border border-red-200 rounded px-2.5 py-1.5 text-red-900 mt-2">${escapeHtml(hint)}</p>` : ''}
      </div>
    `;
  }

  async function apiRequest(url, options = {}) {
    if (window.FitnessStaticApi && typeof window.FitnessStaticApi.handle === 'function') {
      return window.FitnessStaticApi.handle(url, options);
    }
    const response = await fetch(url, {
      headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
      ...options,
    });
    let payload = null;
    try {
      payload = await response.json();
    } catch {
      payload = null;
    }
    if (!response.ok) {
      let detail = 'Terjadi kesalahan pada server.';
      if (payload) {
        if (typeof payload.detail === 'string') {
          detail = payload.detail;
        } else if (Array.isArray(payload.detail)) {
          detail = payload.detail.map((err) => `${err.loc?.slice(-1)[0] || 'input'}: ${err.msg}`).join('; ');
        }
      }
      const error = new Error(detail);
      error.status = response.status;
      error.payload = payload;
      throw error;
    }
    return payload;
  }

  // ---- Navigation & Mobile Drawer ----

  function setDrawerOpen(isOpen) {
    const drawer = document.getElementById('sidebar-drawer');
    const backdrop = document.getElementById('sidebar-backdrop');
    const menuBtn = document.getElementById('mobile-menu-btn');
    if (!drawer || !backdrop || !menuBtn) return;

    menuBtn.setAttribute('aria-expanded', String(isOpen));
    drawer.classList.toggle('-translate-x-full', !isOpen);
    backdrop.classList.toggle('hidden', !isOpen);
  }

  function switchMenu(menuKey) {
    if (!MENU_META[menuKey]) return;
    state.activeMenu = menuKey;

    document.querySelectorAll('[data-panel]').forEach((panel) => {
      panel.classList.toggle('hidden', panel.dataset.panel !== menuKey);
    });
    document.querySelectorAll('.nav-btn').forEach((btn) => {
      if (btn.dataset.menu === menuKey) {
        btn.setAttribute('aria-current', 'page');
      } else {
        btn.removeAttribute('aria-current');
      }
    });

    document.getElementById('page-title').textContent = MENU_META[menuKey].title;
    document.getElementById('page-subtitle').textContent = MENU_META[menuKey].subtitle;
    setDrawerOpen(false);

    if (menuKey === 'history') loadHistory();
    if (menuKey === 'evaluation') loadMetrics();
  }

  // ---- Health & Counts ----

  function updateHistoryCountsUI(summary) {
    if (!summary) return;
    const total = Number(summary.total || 0);
    const byMod = summary.by_module || {};
    const badge = document.getElementById('sidebar-history-badge');
    if (badge) badge.textContent = String(total);

    const targets = [
      ['[data-count-all]', total],
      ['[data-count-lr]', byMod['Linear Regression'] || 0],
      ['[data-count-knn]', byMod.KNN || 0],
      ['[data-count-nb]', byMod['Naive Bayes'] || 0],
    ];
    targets.forEach(([sel, val]) => {
      const node = document.querySelector(sel);
      if (node) node.textContent = String(val);
    });
  }

  async function refreshHealthStatus() {
    const statusList = document.getElementById('sidebar-model-status');
    const warningBanner = document.getElementById('model-warning-banner');
    try {
      const res = await apiRequest('/api/health');
      const models = res.models?.models || {};
      Object.entries(models).forEach(([key, info]) => {
        const el = statusList.querySelector(`[data-status-key="${key}"]`);
        if (!el) return;
        el.textContent = info.ready ? 'Siap' : 'Belum dilatih';
        el.className = info.ready
          ? 'font-mono text-[11px] px-1.5 py-0.5 rounded bg-emerald-400/20 text-emerald-100'
          : 'font-mono text-[11px] px-1.5 py-0.5 rounded bg-amber-400/20 text-amber-200';
      });
      if (warningBanner) warningBanner.classList.toggle('hidden', Boolean(res.models?.all_ready));
      updateHistoryCountsUI(res.history);
    } catch {
      statusList.querySelectorAll('[data-status-key]').forEach((el) => {
        el.textContent = 'Offline';
        el.className = 'font-mono text-[11px] text-red-200';
      });
    }
  }

  // ---- Menu 1: Linear Regression ----

  function applyLRPreset(presetKey) {
    const preset = LR_PRESETS[presetKey];
    if (!preset) return;
    document.getElementById('lr-gender').value = preset.gender;
    document.getElementById('lr-age').value = preset.age;
    document.getElementById('lr-height').value = preset.height;
    document.getElementById('lr-weight').value = preset.weight;
    document.getElementById('lr-duration').value = preset.duration;
    document.getElementById('lr-heart-rate').value = preset.heart_rate;
    document.getElementById('lr-body-temp').value = preset.body_temp;
  }

  function renderCaloriesResult(data, historyId) {
    const intensityStyle =
      data.intensity_category === 'Intensitas Tinggi'
        ? 'bg-terracotta-50 text-terracotta-700 border-terracotta-600/30'
        : data.intensity_category === 'Intensitas Sedang'
          ? 'bg-spruce-50 text-spruce-700 border-spruce-600/30'
          : 'bg-slate-100 text-slate-800 border-slate-300';

    return `
      <div class="rounded-xl bg-pine-800 text-white p-6">
        <p class="text-xs font-semibold uppercase tracking-wider text-emerald-200">Estimasi Kalori Terbakar</p>
        <div class="mt-2 flex items-baseline gap-2">
          <span class="font-mono text-4xl font-bold tabular-nums">${escapeHtml(formatNumber(data.predicted_calories, 2))}</span>
          <span class="text-base font-medium text-emerald-100">kkal</span>
        </div>
        <div class="mt-4 pt-4 border-t border-pine-700 flex flex-wrap items-center justify-between gap-2 text-xs text-emerald-100">
          <span>Laju pembakaran: <strong class="font-mono">${escapeHtml(formatNumber(data.calories_per_minute, 2))} kkal/menit</strong></span>
          <span>Tersimpan di SQLite (#${escapeHtml(historyId)})</span>
        </div>
      </div>
      <div class="mt-4 rounded-lg border border-line bg-canvas p-4 space-y-2">
        <div class="flex items-center justify-between gap-2">
          <span class="text-xs font-semibold text-slate-600">Kategori Intensitas Latihan</span>
          <span class="inline-flex items-center px-2.5 py-1 rounded-md border text-xs font-semibold ${intensityStyle}">
            ${escapeHtml(data.intensity_category)}
          </span>
        </div>
        <p class="text-xs leading-relaxed text-slate-700">${escapeHtml(data.intensity_description)}</p>
      </div>
    `;
  }

  async function handleCaloriesSubmit(event) {
    event.preventDefault();
    const form = event.currentTarget;
    const container = document.getElementById('lr-result-container');
    const submitBtn = document.getElementById('btn-submit-calories');

    const payload = {
      gender: form.gender.value,
      age: Number(form.age.value),
      height: Number(form.height.value),
      weight: Number(form.weight.value),
      duration: Number(form.duration.value),
      heart_rate: Number(form.heart_rate.value),
      body_temp: Number(form.body_temp.value),
    };

    const invalid = Object.entries(payload).some(
      ([k, v]) => k !== 'gender' && (form[k].value === '' || Number.isNaN(v))
    );
    if (invalid) {
      container.innerHTML = renderErrorBox(
        'Input belum lengkap',
        'Pastikan seluruh 7 kolom parameter fisik dan latihan diisi dengan angka yang valid.'
      );
      return;
    }

    submitBtn.disabled = true;
    container.innerHTML = renderLoadingBox('Menghitung estimasi kalori terbakar...');

    try {
      const res = await apiRequest('/api/predict/calories', { method: 'POST', body: JSON.stringify(payload) });
      container.innerHTML = renderCaloriesResult(res.data, res.history_id);
      refreshHealthStatus();
    } catch (err) {
      container.innerHTML = renderErrorBox(
        'Gagal memprediksi kalori',
        err.message,
        err.status === 503 ? 'python ml/train_all_models.py' : ''
      );
    } finally {
      submitBtn.disabled = false;
    }
  }

  // ---- Menu 2: KNN Nutrition & 5 Nearest Recipes ----

  function applyKNNPreset(presetKey) {
    const preset = KNN_PRESETS[presetKey];
    if (!preset) return;
    document.getElementById('knn-calories').value = preset.calories;
    document.getElementById('knn-fat').value = preset.fat;
    document.getElementById('knn-sugar').value = preset.sugar;
    document.getElementById('knn-sodium').value = preset.sodium;
    document.getElementById('knn-protein').value = preset.protein;
    document.getElementById('knn-sat-fat').value = preset.sat_fat;
    document.getElementById('knn-carbs').value = preset.carbs;
  }

  function renderKNNResult(data, historyId) {
    const voteChips = (data.probabilities || [])
      .map(
        (item) => `
          <div class="flex items-center justify-between text-xs py-1">
            <span class="text-slate-700">${escapeHtml(item.category)}</span>
            <span class="font-mono font-semibold text-slate-900 tabular-nums">${escapeHtml(formatNumber(item.percentage, 1))}%</span>
          </div>
        `
      )
      .join('');

    const rowsHtml = (data.recommendations || [])
      .map(
        (rec) => `
          <tr class="border-t border-line hover:bg-canvas/70">
            <td class="px-4 py-3 font-mono text-xs text-slate-500">#${escapeHtml(rec.rank)}</td>
            <td class="px-4 py-3">
              <p class="text-sm font-semibold text-pine-900 capitalize">${escapeHtml(rec.name)}</p>
              ${rec.ingredients ? `<p class="text-xs text-slate-500 mt-0.5 line-clamp-1">${escapeHtml(rec.ingredients)}</p>` : ''}
            </td>
            <td class="px-4 py-3">
              <span class="inline-flex px-2 py-0.5 rounded border text-xs font-semibold ${categoryBadgeClass(rec.diet_category)}">
                ${escapeHtml(rec.diet_category)}
              </span>
            </td>
            <td class="px-3 py-3 text-right font-mono text-xs tabular-nums">${escapeHtml(formatNumber(rec.calories, 1))}</td>
            <td class="px-3 py-3 text-right font-mono text-xs tabular-nums">${escapeHtml(formatNumber(rec.protein, 1))}%</td>
            <td class="px-3 py-3 text-right font-mono text-xs tabular-nums">${escapeHtml(formatNumber(rec.carbs, 1))}%</td>
            <td class="px-3 py-3 text-right font-mono text-xs tabular-nums">${escapeHtml(formatNumber(rec.fat, 1))}%</td>
            <td class="px-4 py-3 text-right font-mono text-xs font-bold text-spruce-700 tabular-nums">${escapeHtml(formatNumber(rec.euclidean_distance, 4))}</td>
          </tr>
        `
      )
      .join('');

    return `
      <div class="space-y-5">
        <div class="grid grid-cols-1 lg:grid-cols-12 gap-5">
          <div class="lg:col-span-5 bg-surface border border-line rounded-xl p-5 flex flex-col justify-between">
            <div>
              <p class="text-xs font-semibold uppercase tracking-wider text-slate-500">Prediksi Kategori Diet (KNN)</p>
              <div class="mt-3">
                <span class="inline-flex items-center px-3.5 py-1.5 rounded-lg border text-lg font-bold ${categoryBadgeClass(data.predicted_category)}">
                  ${escapeHtml(data.predicted_category)}
                </span>
              </div>
              <p class="mt-3 text-xs text-slate-600">
                Klasifikasi menggunakan <span class="font-mono font-semibold">K = ${escapeHtml(data.k_neighbors)}</span> dengan metrik jarak Euclidean pada ruang fitur MinMaxScaler.
              </p>
            </div>
            <p class="mt-4 pt-3 border-t border-line text-xs text-slate-500">
              Riwayat tersimpan di SQLite (#${escapeHtml(historyId)})
            </p>
          </div>
          <div class="lg:col-span-7 bg-surface border border-line rounded-xl p-5">
            <p class="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-2">Proporsi Voting Tetangga Terdekat</p>
            <div class="divide-y divide-line">${voteChips || '<p class="text-xs text-slate-500">Tidak ada detail probabilitas.</p>'}</div>
          </div>
        </div>

        <div class="bg-surface border border-line rounded-xl overflow-hidden">
          <div class="px-5 py-4 border-b border-line flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 class="text-sm font-bold text-pine-900">Top 5 Rekomendasi Menu Terdekat</h3>
              <p class="text-xs text-slate-600">Diurutkan dari jarak Euclidean terkecil (paling mendekati target makronutrisi Anda).</p>
            </div>
            <span class="font-mono text-xs text-slate-500">NearestNeighbors(n=5, euclidean)</span>
          </div>
          <div class="overflow-x-auto">
            <table class="w-full text-left border-collapse">
              <thead class="bg-canvas text-[11px] uppercase tracking-wider text-slate-600">
                <tr>
                  <th class="px-4 py-3 font-semibold">Rank</th>
                  <th class="px-4 py-3 font-semibold">Nama Menu</th>
                  <th class="px-4 py-3 font-semibold">Kategori</th>
                  <th class="px-3 py-3 text-right font-semibold">Kalori</th>
                  <th class="px-3 py-3 text-right font-semibold">Protein</th>
                  <th class="px-3 py-3 text-right font-semibold">Karbo</th>
                  <th class="px-3 py-3 text-right font-semibold">Lemak</th>
                  <th class="px-4 py-3 text-right font-semibold">Jarak Euclidean</th>
                </tr>
              </thead>
              <tbody>${rowsHtml}</tbody>
            </table>
          </div>
        </div>
      </div>
    `;
  }

  async function handleKNNSubmit(event) {
    event.preventDefault();
    const form = event.currentTarget;
    const container = document.getElementById('knn-result-container');
    const submitBtn = document.getElementById('btn-submit-knn');

    const fields = ['calories', 'fat', 'sugar', 'sodium', 'protein', 'sat_fat', 'carbs'];
    const payload = {};
    for (const field of fields) {
      if (form[field].value === '' || Number.isNaN(Number(form[field].value))) {
        container.innerHTML = renderErrorBox(
          'Input makronutrisi belum lengkap',
          'Isi ketujuh kolom nutrisi dengan nilai angka non-negatif sebelum mencari menu.'
        );
        return;
      }
      payload[field] = Number(form[field].value);
    }

    submitBtn.disabled = true;
    container.innerHTML = renderLoadingBox('Mencari 5 menu terdekat dan mengklasifikasi profil nutrisi...');

    try {
      const res = await apiRequest('/api/predict/knn', { method: 'POST', body: JSON.stringify(payload) });
      container.innerHTML = renderKNNResult(res.data, res.history_id);
      refreshHealthStatus();
    } catch (err) {
      container.innerHTML = renderErrorBox(
        'Gagal menjalankan pencarian KNN',
        err.message,
        err.status === 503 ? 'python ml/train_all_models.py' : ''
      );
    } finally {
      submitBtn.disabled = false;
    }
  }

  // ---- Menu 3: Naive Bayes ----

  function applyNBPreset(presetKey) {
    const text = NB_PRESETS[presetKey];
    if (text) document.getElementById('nb-recipe-text').value = text;
  }

  function renderNBResult(data, historyId) {
    const barsHtml = (data.probabilities || [])
      .map((item) => {
        const isWinner = item.category === data.predicted_category;
        const pct = Number(item.percentage) || 0;
        const width = Math.max(2, Math.min(100, pct));
        return `
          <div class="space-y-1.5">
            <div class="flex items-center justify-between text-xs">
              <span class="${isWinner ? 'font-bold text-pine-900' : 'font-medium text-slate-700'}">${escapeHtml(item.category)}</span>
              <span class="font-mono tabular-nums ${isWinner ? 'font-bold text-spruce-700' : 'text-slate-600'}">${escapeHtml(formatNumber(pct, 2))}%</span>
            </div>
            <div class="w-full h-2.5 rounded-full bg-slate-200 overflow-hidden" role="progressbar" aria-valuenow="${escapeHtml(pct)}" aria-valuemin="0" aria-valuemax="100" aria-label="Probabilitas ${escapeHtml(item.category)}">
              <div class="h-full rounded-full ${isWinner ? 'bg-spruce-600' : 'bg-slate-400'}" style="width: ${width}%"></div>
            </div>
          </div>
        `;
      })
      .join('');

    const tokensHtml =
      data.matched_tokens && data.matched_tokens.length > 0
        ? data.matched_tokens
            .map(
              (t) => `
                <span class="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-canvas border border-line font-mono text-[11px] text-slate-700">
                  ${escapeHtml(t.token)} <span class="text-slate-400">${escapeHtml(formatNumber(t.tfidf, 2))}</span>
                </span>
              `
            )
            .join('')
        : '<p class="text-xs text-amber-800">Tidak ada kata bahan yang cocok dengan kosakata TF-IDF (gunakan istilah bahan berbahasa Inggris).</p>';

    return `
      <div class="space-y-5">
        <div class="rounded-xl border border-line bg-canvas p-5 flex flex-wrap items-center justify-between gap-3">
          <div>
            <p class="text-xs font-semibold uppercase tracking-wider text-slate-500">Kategori Diet Prediksi</p>
            <div class="mt-2">
              <span class="inline-flex items-center px-3.5 py-1.5 rounded-lg border text-lg font-bold ${categoryBadgeClass(data.predicted_category)}">
                ${escapeHtml(data.predicted_category)}
              </span>
            </div>
          </div>
          <div class="text-right">
            <p class="text-xs text-slate-500">Probabilitas Tertinggi</p>
            <p class="font-mono text-2xl font-bold text-pine-900 tabular-nums">${escapeHtml(formatNumber(data.confidence, 2))}%</p>
            <p class="text-[11px] font-mono text-slate-500">${escapeHtml(data.model_variant)} | SQLite #${escapeHtml(historyId)}</p>
          </div>
        </div>

        <div class="space-y-3">
          <p class="text-xs font-semibold uppercase tracking-wider text-slate-500">Distribusi Probabilitas Tiap Kelas</p>
          <div class="space-y-3">${barsHtml}</div>
        </div>

        <div class="pt-4 border-t border-line space-y-2">
          <p class="text-xs font-semibold uppercase tracking-wider text-slate-500">Kata Kunci TF-IDF Terdeteksi</p>
          <div class="flex flex-wrap gap-1.5">${tokensHtml}</div>
        </div>
      </div>
    `;
  }

  async function handleNBSubmit(event) {
    event.preventDefault();
    const form = event.currentTarget;
    const container = document.getElementById('nb-result-container');
    const submitBtn = document.getElementById('btn-submit-nb');
    const recipeText = form.recipe_text.value.trim();

    if (recipeText.length < 3) {
      container.innerHTML = renderErrorBox(
        'Teks terlalu pendek',
        'Masukkan minimal 3 karakter nama masakan atau daftar bahan.'
      );
      return;
    }

    submitBtn.disabled = true;
    container.innerHTML = renderLoadingBox('Mengekstrak fitur TF-IDF dan menghitung probabilitas Naive Bayes...');

    try {
      const res = await apiRequest('/api/predict/naive-bayes', {
        method: 'POST',
        body: JSON.stringify({ recipe_text: recipeText }),
      });
      container.innerHTML = renderNBResult(res.data, res.history_id);
      refreshHealthStatus();
    } catch (err) {
      container.innerHTML = renderErrorBox(
        'Gagal mengklasifikasi resep',
        err.message,
        err.status === 503 ? 'python ml/train_all_models.py' : ''
      );
    } finally {
      submitBtn.disabled = false;
    }
  }

  // ---- Menu 4: History (SQLite) ----

  function setHistoryFilter(moduleValue) {
    state.activeHistoryFilter = moduleValue;
    document.querySelectorAll('.filter-btn').forEach((btn) => {
      btn.setAttribute('aria-pressed', String(btn.dataset.historyFilter === moduleValue));
    });
    loadHistory();
  }

  async function loadHistory({ preserveFeedback = false } = {}) {
    const seq = ++state.historyRequestSeq;
    const container = document.getElementById('history-content');
    const feedback = document.getElementById('history-feedback');
    if (!preserveFeedback) feedback.classList.add('hidden');
    container.innerHTML = `<div class="p-6">${renderLoadingBox('Mengambil riwayat aktivitas dari database SQLite...')}</div>`;

    try {
      const qs = state.activeHistoryFilter ? `?module=${encodeURIComponent(state.activeHistoryFilter)}` : '';
      const res = await apiRequest(`/api/history${qs}`);
      if (seq !== state.historyRequestSeq) return;

      updateHistoryCountsUI(res.summary);
      const rows = res.data || [];
      if (rows.length === 0) {
        const emptyMsg = state.activeHistoryFilter
          ? `Belum ada riwayat tersimpan untuk modul ${state.activeHistoryFilter}. Jalankan prediksi pada modul tersebut agar tercatat di SQLite.`
          : 'Belum ada riwayat aktivitas di SQLite. Lakukan prediksi pada menu Linear Regression, KNN, atau Naive Bayes untuk mulai mencatat data.';
        container.innerHTML = `
          <div class="p-10 text-center space-y-2">
            <p class="text-sm font-bold text-pine-900">Riwayat masih kosong</p>
            <p class="text-xs text-slate-600 max-w-md mx-auto">${escapeHtml(emptyMsg)}</p>
          </div>
        `;
        return;
      }

      const tbodyHtml = rows
        .map(
          (row) => `
            <tr class="border-t border-line hover:bg-canvas/70 align-top">
              <td class="px-4 py-3 font-mono text-xs text-slate-500">#${escapeHtml(row.id)}</td>
              <td class="px-4 py-3 font-mono text-xs text-slate-600 whitespace-nowrap">${escapeHtml(row.created_at)}</td>
              <td class="px-4 py-3 whitespace-nowrap">
                <span class="inline-flex px-2 py-0.5 rounded border text-xs font-semibold ${moduleBadgeClass(row.module)}">
                  ${escapeHtml(row.module)}
                </span>
              </td>
              <td class="px-4 py-3 text-xs text-slate-700 max-w-xs">${escapeHtml(row.input_summary)}</td>
              <td class="px-4 py-3 text-xs font-semibold text-pine-900">${escapeHtml(row.prediction_result)}</td>
              <td class="px-4 py-3 text-xs text-slate-600 max-w-xs">${escapeHtml(row.extra_info || '-')}</td>
              <td class="px-4 py-3 text-right whitespace-nowrap">
                <button
                  type="button"
                  data-delete-id="${escapeHtml(row.id)}"
                  class="min-h-[36px] px-3 py-1 rounded-md border border-red-200 bg-white text-xs font-semibold text-red-700 hover:bg-red-50"
                >
                  Hapus
                </button>
              </td>
            </tr>
          `
        )
        .join('');

      container.innerHTML = `
        <table class="w-full text-left border-collapse">
          <thead class="bg-canvas text-[11px] uppercase tracking-wider text-slate-600">
            <tr>
              <th class="px-4 py-3 font-semibold">ID</th>
              <th class="px-4 py-3 font-semibold">Waktu (UTC)</th>
              <th class="px-4 py-3 font-semibold">Modul</th>
              <th class="px-4 py-3 font-semibold">Ringkasan Input</th>
              <th class="px-4 py-3 font-semibold">Hasil Prediksi</th>
              <th class="px-4 py-3 font-semibold">Info Tambahan</th>
              <th class="px-4 py-3 text-right font-semibold">Aksi</th>
            </tr>
          </thead>
          <tbody>${tbodyHtml}</tbody>
        </table>
      `;
    } catch (err) {
      if (seq !== state.historyRequestSeq) return;
      container.innerHTML = `<div class="p-6">${renderErrorBox('Gagal memuat riwayat SQLite', err.message)}</div>`;
    }
  }

  async function deleteSingleHistory(recordId, triggerBtn) {
    const feedback = document.getElementById('history-feedback');
    if (triggerBtn) triggerBtn.disabled = true;
    try {
      await apiRequest(`/api/history/${recordId}`, { method: 'DELETE' });
      feedback.className = 'rounded-lg border border-spruce-600/30 bg-spruce-50 px-4 py-2.5 text-xs text-spruce-700 font-medium';
      feedback.textContent = `Riwayat #${recordId} berhasil dihapus dari SQLite.`;
      await loadHistory({ preserveFeedback: true });
    } catch (err) {
      if (triggerBtn) triggerBtn.disabled = false;
      feedback.className = 'rounded-lg border border-red-200 bg-red-50 px-4 py-2.5 text-xs text-red-800';
      feedback.textContent = `Gagal menghapus riwayat #${recordId}: ${err.message}`;
    }
  }

  function openConfirmModal(description, onConfirm) {
    state.lastFocusedElement = document.activeElement;
    state.pendingConfirmAction = onConfirm;
    document.getElementById('confirm-modal-desc').textContent = description;
    document.getElementById('confirm-modal').classList.remove('hidden');
    document.getElementById('confirm-cancel-btn').focus();
  }

  function closeConfirmModal() {
    document.getElementById('confirm-modal').classList.add('hidden');
    state.pendingConfirmAction = null;
    if (state.lastFocusedElement) {
      state.lastFocusedElement.focus();
      state.lastFocusedElement = null;
    }
  }

  async function executeClearHistory() {
    const feedback = document.getElementById('history-feedback');
    const qs = state.activeHistoryFilter ? `?module=${encodeURIComponent(state.activeHistoryFilter)}` : '';
    try {
      const res = await apiRequest(`/api/history${qs}`, { method: 'DELETE' });
      feedback.className = 'rounded-lg border border-spruce-600/30 bg-spruce-50 px-4 py-2.5 text-xs text-spruce-700 font-medium';
      feedback.textContent = `${res.deleted_count} baris riwayat berhasil dihapus dari database SQLite.`;
      await loadHistory({ preserveFeedback: true });
    } catch (err) {
      feedback.className = 'rounded-lg border border-red-200 bg-red-50 px-4 py-2.5 text-xs text-red-800';
      feedback.textContent = `Gagal menghapus riwayat: ${err.message}`;
    }
  }

  // ---- Menu 5: Evaluation Dashboard ----

  function switchEvalTab(tabKey) {
    state.activeEvalTab = tabKey;
    document.querySelectorAll('.eval-tab').forEach((btn) => {
      btn.setAttribute('aria-selected', String(btn.dataset.evalTab === tabKey));
    });
    ['lr', 'knn', 'nb'].forEach((key) => {
      const pane = document.getElementById(`eval-pane-${key}`);
      if (pane) pane.classList.toggle('hidden', key !== tabKey);
    });
  }

  async function loadMetrics() {
    const seq = ++state.metricsRequestSeq;
    const emptyEl = document.getElementById('eval-empty-or-error');
    const panesEl = document.getElementById('eval-panes-wrapper');
    const tsEl = document.getElementById('metrics-timestamp');

    emptyEl.classList.remove('hidden');
    panesEl.classList.add('hidden');
    emptyEl.innerHTML = renderLoadingBox('Memuat ringkasan metrik evaluasi dari models/metrics.json...');

    try {
      const res = await apiRequest('/api/metrics');
      if (seq !== state.metricsRequestSeq) return;

      if (!res.available || !res.metrics) {
        tsEl.textContent = '';
        emptyEl.innerHTML = `
          <div class="bg-surface border border-amber-300 rounded-xl p-6 space-y-3">
            <h2 class="text-base font-bold text-pine-900">Hasil Evaluasi Model Belum Tersedia</h2>
            <p class="text-sm text-slate-700">${escapeHtml(res.message)}</p>
            <ol class="list-decimal list-inside text-xs text-slate-700 space-y-1.5 pt-1">
              <li>Unduh dataset Kaggle (<code class="font-mono">exercise.csv</code>, <code class="font-mono">calories.csv</code>, dan <code class="font-mono">RAW_recipes.csv</code>) ke folder <code class="font-mono">dataset/</code>.</li>
              <li>Jalankan skrip training: <code class="font-mono bg-canvas px-2 py-0.5 rounded border border-line">python ml/train_all_models.py</code></li>
              <li>Klik tombol <strong>Muat Ulang Metrik</strong> di kanan atas untuk menampilkan seluruh tabel dan grafik.</li>
            </ol>
          </div>
        `;
        return;
      }

      emptyEl.classList.add('hidden');
      panesEl.classList.remove('hidden');
      tsEl.textContent = res.metrics.generated_at
        ? `Dilatih: ${new Date(res.metrics.generated_at).toLocaleString('id-ID')}`
        : '';
      window.FitnessEvalRenderer.renderAllPanes(res.metrics, res.status?.eval_images || {});
      switchEvalTab(state.activeEvalTab);
    } catch (err) {
      if (seq !== state.metricsRequestSeq) return;
      emptyEl.innerHTML = renderErrorBox('Gagal memuat evaluasi model', err.message);
    }
  }

  // ---- Lightbox Modal ----

  function openLightbox(src, title) {
    state.lastFocusedElement = document.activeElement;
    document.getElementById('lightbox-title').textContent = title;
    const img = document.getElementById('lightbox-image');
    img.src = src;
    img.alt = title;
    document.getElementById('chart-lightbox').classList.remove('hidden');
    document.getElementById('lightbox-close-btn').focus();
  }

  function closeLightbox() {
    document.getElementById('chart-lightbox').classList.add('hidden');
    if (state.lastFocusedElement) {
      state.lastFocusedElement.focus();
      state.lastFocusedElement = null;
    }
  }

  // ---- Event Wiring ----

  function bindEvents() {
    document.querySelectorAll('.nav-btn').forEach((btn) => {
      btn.addEventListener('click', () => switchMenu(btn.dataset.menu));
    });
    document.getElementById('mobile-menu-btn')?.addEventListener('click', () => {
      const expanded = document.getElementById('mobile-menu-btn').getAttribute('aria-expanded') === 'true';
      setDrawerOpen(!expanded);
    });
    document.getElementById('mobile-close-btn')?.addEventListener('click', () => setDrawerOpen(false));
    document.getElementById('sidebar-backdrop')?.addEventListener('click', () => setDrawerOpen(false));
    document.getElementById('refresh-status-btn')?.addEventListener('click', refreshHealthStatus);

    document.querySelectorAll('[data-lr-preset]').forEach((btn) => {
      btn.addEventListener('click', () => applyLRPreset(btn.dataset.lrPreset));
    });
    document.getElementById('form-calories')?.addEventListener('submit', handleCaloriesSubmit);

    document.querySelectorAll('[data-knn-preset]').forEach((btn) => {
      btn.addEventListener('click', () => applyKNNPreset(btn.dataset.knnPreset));
    });
    document.getElementById('form-knn')?.addEventListener('submit', handleKNNSubmit);

    document.querySelectorAll('[data-nb-preset]').forEach((btn) => {
      btn.addEventListener('click', () => applyNBPreset(btn.dataset.nbPreset));
    });
    document.getElementById('form-nb')?.addEventListener('submit', handleNBSubmit);

    document.querySelectorAll('.filter-btn').forEach((btn) => {
      btn.addEventListener('click', () => setHistoryFilter(btn.dataset.historyFilter));
    });
    document.getElementById('btn-refresh-history')?.addEventListener('click', () => loadHistory());
    document.getElementById('btn-clear-history')?.addEventListener('click', () => {
      const scope = state.activeHistoryFilter
        ? `seluruh riwayat modul ${state.activeHistoryFilter}`
        : 'seluruh riwayat aktivitas dari ketiga modul';
      openConfirmModal(`Anda yakin ingin menghapus ${scope} secara permanen dari SQLite?`, executeClearHistory);
    });
    document.getElementById('history-content')?.addEventListener('click', (event) => {
      const deleteBtn = event.target.closest('[data-delete-id]');
      if (!deleteBtn || deleteBtn.disabled) return;
      deleteSingleHistory(Number(deleteBtn.dataset.deleteId), deleteBtn);
    });

    document.querySelectorAll('.eval-tab').forEach((btn) => {
      btn.addEventListener('click', () => switchEvalTab(btn.dataset.evalTab));
    });
    document.getElementById('btn-reload-metrics')?.addEventListener('click', loadMetrics);
    document.getElementById('eval-panes-wrapper')?.addEventListener('click', (event) => {
      const zoomBtn = event.target.closest('[data-zoom-src]');
      if (!zoomBtn) return;
      openLightbox(zoomBtn.dataset.zoomSrc, zoomBtn.dataset.zoomTitle);
    });

    document.getElementById('lightbox-close-btn')?.addEventListener('click', closeLightbox);
    document.getElementById('chart-lightbox')?.addEventListener('click', (event) => {
      if (event.target.id === 'chart-lightbox') closeLightbox();
    });
    document.getElementById('confirm-cancel-btn')?.addEventListener('click', closeConfirmModal);
    document.getElementById('confirm-accept-btn')?.addEventListener('click', async () => {
      const action = state.pendingConfirmAction;
      closeConfirmModal();
      if (action) await action();
    });
    document.getElementById('confirm-modal')?.addEventListener('click', (event) => {
      if (event.target.id === 'confirm-modal') closeConfirmModal();
    });

    document.addEventListener('keydown', (event) => {
      if (event.key !== 'Escape') return;
      if (!document.getElementById('chart-lightbox').classList.contains('hidden')) {
        closeLightbox();
      } else if (!document.getElementById('confirm-modal').classList.contains('hidden')) {
        closeConfirmModal();
      } else {
        setDrawerOpen(false);
      }
    });
  }

  document.addEventListener('DOMContentLoaded', () => {
    bindEvents();
    refreshHealthStatus();
  });
})();
