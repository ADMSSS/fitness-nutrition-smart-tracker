/* Frontend controller for Fitness & Nutrition Smart Tracker */

(() => {
  'use strict';

  const MENU_META = {
    calories: {
      title: 'Prediksi Kalori Terbakar',
      subtitle: 'Hitung perkiraan kalori latihan dari 7 parameter fisik dengan Multiple Linear Regression.',
      pipeline: 'StandardScaler · LinearRegression',
    },
    knn: {
      title: 'Pencari Menu & Nutrisi',
      subtitle: 'Klasifikasi kategori diet (KNeighborsClassifier) dan pencarian 5 menu terdekat berdasarkan jarak Euclidean.',
      pipeline: 'MinMaxScaler · KNN (Euclidean)',
    },
    'naive-bayes': {
      title: 'Klasifikasi Resep',
      subtitle: 'Prediksi kategori diet dan probabilitas tiap kelas dari teks nama masakan serta daftar bahan.',
      pipeline: 'TF-IDF 3.000 · Naive Bayes',
    },
    history: {
      title: 'Riwayat Aktivitas',
      subtitle: 'Daftar prediksi dari ketiga algoritma, lengkap dengan filter per modul dan tombol hapus.',
      pipeline: 'Riwayat · SQLite / Browser',
    },
    evaluation: {
      title: 'Evaluasi Model',
      subtitle: 'Perbandingan 3 skenario split (80:20, 70:30, 60:40), tuning nilai K, dan grafik evaluasi.',
      pipeline: 'Split 80:20 · 70:30 · 60:40',
    },
  };

  const LR_RULES = [
    { id: 'lr-age', name: 'age', label: 'Usia', min: 5, max: 120, unit: 'tahun' },
    { id: 'lr-height', name: 'height', label: 'Tinggi badan', min: 50, max: 250, unit: 'cm' },
    { id: 'lr-weight', name: 'weight', label: 'Berat badan', min: 20, max: 300, unit: 'kg' },
    { id: 'lr-duration', name: 'duration', label: 'Durasi latihan', min: 1, max: 300, unit: 'menit' },
    { id: 'lr-heart-rate', name: 'heart_rate', label: 'Detak jantung', min: 40, max: 230, unit: 'bpm' },
    { id: 'lr-body-temp', name: 'body_temp', label: 'Suhu tubuh', min: 34, max: 43, unit: '°C' },
  ];

  const KNN_RULES = [
    { id: 'knn-calories', name: 'calories', label: 'Kalori', min: 0, max: 5000, unit: 'kkal' },
    { id: 'knn-fat', name: 'fat', label: 'Lemak total', min: 0, max: 500, unit: '% DV' },
    { id: 'knn-sugar', name: 'sugar', label: 'Gula', min: 0, max: 500, unit: '% DV' },
    { id: 'knn-sodium', name: 'sodium', label: 'Sodium', min: 0, max: 500, unit: '% DV' },
    { id: 'knn-protein', name: 'protein', label: 'Protein', min: 0, max: 500, unit: '% DV' },
    { id: 'knn-sat-fat', name: 'sat_fat', label: 'Lemak jenuh', min: 0, max: 500, unit: '% DV' },
    { id: 'knn-carbs', name: 'carbs', label: 'Karbohidrat', min: 0, max: 500, unit: '% DV' },
  ];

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

  function isStaticMode() {
    return Boolean(window.FitnessStaticApi && typeof window.FitnessStaticApi.handle === 'function');
  }

  function storageLabel() {
    return isStaticMode() ? 'penyimpanan browser' : 'SQLite';
  }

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
      'High-Protein': 'bg-positive-50 text-positive-700 border-positive-700/25',
      'Low-Carb': 'bg-harbour-50 text-harbour-700 border-harbour-700/25',
      'High-Calorie': 'bg-negative-50 text-negative-700 border-negative-700/25',
      Balanced: 'bg-linen text-ink border-hairline',
    };
    return map[category] || 'bg-linen text-ink border-hairline';
  }

  function moduleBadgeClass(moduleName) {
    const map = {
      'Linear Regression': 'bg-negative-50 text-negative-700 border-negative-700/25',
      KNN: 'bg-harbour-50 text-harbour-700 border-harbour-700/25',
      'Naive Bayes': 'bg-linen text-ink border-hairline',
    };
    return map[moduleName] || 'bg-linen text-ink border-hairline';
  }

  function renderLoadingBox(message) {
    return `
      <div class="app-inset p-4 text-sm text-ink flex items-center gap-3">
        <span class="inline-block w-4 h-4 rounded-full border-2 border-harbour-700 border-t-transparent animate-spin motion-reduce:animate-none" aria-hidden="true"></span>
        <span>${escapeHtml(message)}</span>
      </div>
    `;
  }

  function renderErrorBox(title, detail, hint = '') {
    return `
      <div class="rounded-xl border border-red-300 bg-red-50 p-4 text-sm text-red-900 space-y-1.5" role="alert">
        <p class="font-medium">${escapeHtml(title)}</p>
        <p class="text-red-900">${escapeHtml(detail)}</p>
        ${hint ? `<p class="text-xs font-mono bg-card border border-red-200 rounded-lg px-2.5 py-1.5 text-red-900 mt-2">${escapeHtml(hint)}</p>` : ''}
      </div>
    `;
  }

  // ---- Inline Field Validation ----

  function setFieldError(inputId, message) {
    const input = document.getElementById(inputId);
    const errEl = document.getElementById(`${inputId}-error`);
    if (!input || !errEl) return;
    if (message) {
      input.setAttribute('aria-invalid', 'true');
      errEl.textContent = message;
      errEl.classList.remove('hidden');
    } else {
      input.removeAttribute('aria-invalid');
      errEl.textContent = '';
      errEl.classList.add('hidden');
    }
  }

  function validateNumericRule(rule) {
    const input = document.getElementById(rule.id);
    if (!input) return null;
    if (input.validity && input.validity.badInput) {
      const msg = `${rule.label} harus berupa angka yang valid (${rule.min} sampai ${rule.max} ${rule.unit}).`;
      setFieldError(rule.id, msg);
      return { id: rule.id, message: msg };
    }
    const raw = input.value.trim();
    if (raw === '') {
      const msg = `${rule.label} wajib diisi (${rule.min} sampai ${rule.max} ${rule.unit}).`;
      setFieldError(rule.id, msg);
      return { id: rule.id, message: msg };
    }
    const num = Number(raw);
    if (Number.isNaN(num) || num < rule.min || num > rule.max) {
      const msg = `${rule.label} harus di antara ${rule.min} dan ${rule.max} ${rule.unit}.`;
      setFieldError(rule.id, msg);
      return { id: rule.id, message: msg };
    }
    setFieldError(rule.id, '');
    return null;
  }

  function renderErrorSummary(summaryId, errors, { focus = true } = {}) {
    const el = document.getElementById(summaryId);
    if (!el) return;
    if (!errors || errors.length === 0) {
      el.classList.add('hidden');
      el.innerHTML = '';
      delete el.dataset.errSig;
      return;
    }
    const sig = errors.map((e) => `${e.id}:${e.message}`).join('|');
    if (!focus && el.dataset.errSig === sig) return;
    el.dataset.errSig = sig;

    const items = errors
      .map(
        (err) =>
          `<li><a href="#${escapeHtml(err.id)}" data-focus-field="${escapeHtml(err.id)}" class="m-link text-red-900 hover:text-red-950">${escapeHtml(err.message)}</a></li>`
      )
      .join('');
    el.className = 'mt-4 rounded-xl border border-red-300 bg-red-50 p-4 text-[13px] text-red-900 space-y-1.5';
    el.innerHTML = `
      <p class="font-medium text-sm">Periksa kembali input berikut (${errors.length} kolom):</p>
      <ul class="list-disc list-inside space-y-1">${items}</ul>
    `;
    if (focus) el.focus();
  }

  function refreshOpenErrorSummary(rules, summaryId) {
    const el = document.getElementById(summaryId);
    if (!el || el.classList.contains('hidden')) return;
    const remaining = rules.map(validateNumericRule).filter(Boolean);
    renderErrorSummary(summaryId, remaining, { focus: false });
  }

  function validateNBText() {
    const textarea = document.getElementById('nb-recipe-text');
    if (!textarea) return false;
    const recipeText = textarea.value.trim();
    if (recipeText.length < 3) {
      setFieldError('nb-recipe-text', 'Masukkan minimal 3 karakter nama masakan atau bahan.');
      return false;
    }
    if (recipeText.length > 5000) {
      setFieldError('nb-recipe-text', 'Teks resep maksimal 5.000 karakter.');
      return false;
    }
    setFieldError('nb-recipe-text', '');
    return true;
  }

  function clearFormValidation(rules, summaryId) {
    rules.forEach((rule) => setFieldError(rule.id, ''));
    if (summaryId) renderErrorSummary(summaryId, []);
  }

  async function apiRequest(url, options = {}) {
    if (isStaticMode()) {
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

  const desktopMediaQuery = window.matchMedia('(min-width: 1024px)');

  function isDesktopViewport() {
    return desktopMediaQuery.matches;
  }

  function syncDrawerInert() {
    const drawer = document.getElementById('sidebar-drawer');
    const backdrop = document.getElementById('sidebar-backdrop');
    const menuBtn = document.getElementById('mobile-menu-btn');
    if (!drawer || !menuBtn) return;

    if (isDesktopViewport()) {
      drawer.inert = false;
      drawer.removeAttribute('aria-hidden');
      backdrop?.classList.add('hidden');
      menuBtn.setAttribute('aria-expanded', 'false');
    } else {
      const isOpen = !drawer.classList.contains('-translate-x-full');
      drawer.inert = !isOpen;
      drawer.setAttribute('aria-hidden', String(!isOpen));
    }
  }

  function setDrawerOpen(isOpen, { restoreFocus = false } = {}) {
    const drawer = document.getElementById('sidebar-drawer');
    const backdrop = document.getElementById('sidebar-backdrop');
    const menuBtn = document.getElementById('mobile-menu-btn');
    if (!drawer || !backdrop || !menuBtn) return;

    const wasOpen = !drawer.classList.contains('-translate-x-full');
    menuBtn.setAttribute('aria-expanded', String(isOpen));
    drawer.classList.toggle('-translate-x-full', !isOpen);
    backdrop.classList.toggle('hidden', !isOpen);
    syncDrawerInert();

    if (isOpen) {
      document.getElementById('mobile-close-btn')?.focus();
    } else if (restoreFocus && wasOpen && !isDesktopViewport()) {
      menuBtn.focus();
    }
  }

  // ---- Sliding Tab Indicator (taste-skill FLIP motion) ----

  const reducedMotionQuery = window.matchMedia('(prefers-reduced-motion: reduce)');
  const tabIndicatorRects = new WeakMap();

  function syncTabIndicator(groupEl, activeBtn, { animate = true } = {}) {
    if (!groupEl || !activeBtn) return;
    const ind = groupEl.querySelector('.m-tab-ind');
    if (!ind) return;

    const groupRect = groupEl.getBoundingClientRect();
    const btnRect = activeBtn.getBoundingClientRect();
    if (btnRect.width === 0 || btnRect.height === 0) return;

    const next = {
      x: btnRect.left - groupRect.left - groupEl.clientLeft,
      y: btnRect.top - groupRect.top - groupEl.clientTop,
      w: btnRect.width,
      h: btnRect.height,
    };

    const prev = tabIndicatorRects.get(groupEl);
    if (
      !animate &&
      prev &&
      Math.abs(prev.x - next.x) < 0.5 &&
      Math.abs(prev.y - next.y) < 0.5 &&
      Math.abs(prev.w - next.w) < 0.5 &&
      Math.abs(prev.h - next.h) < 0.5
    ) {
      return;
    }

    tabIndicatorRects.set(groupEl, next);
    groupEl.classList.add('m-has-ind');

    const sameRow = prev ? Math.abs(prev.y - next.y) <= 4 : false;
    const shouldAnimate = animate && prev && sameRow && !reducedMotionQuery.matches;
    ind.style.setProperty('--w', `${next.w}px`);
    ind.style.setProperty('--h', `${next.h}px`);

    if (!shouldAnimate) {
      ind.classList.add('is-jump');
      ind.style.setProperty('--x', `${next.x}px`);
      ind.style.setProperty('--y', `${next.y}px`);
      ind.style.setProperty('--sx', '1');
      ind.style.setProperty('--sy', '1');
      void ind.offsetWidth;
      ind.classList.remove('is-jump');
      return;
    }

    ind.classList.add('is-jump');
    ind.style.setProperty('--x', `${prev.x}px`);
    ind.style.setProperty('--y', `${prev.y}px`);
    ind.style.setProperty('--sx', String(prev.w / next.w));
    ind.style.setProperty('--sy', String(prev.h / next.h));
    void ind.offsetWidth;
    ind.classList.remove('is-jump');
    ind.style.setProperty('--x', `${next.x}px`);
    ind.style.setProperty('--y', `${next.y}px`);
    ind.style.setProperty('--sx', '1');
    ind.style.setProperty('--sy', '1');
  }

  function syncActiveTabIndicators() {
    const historyGroup = document.getElementById('history-filter-group');
    const activeFilterBtn = historyGroup?.querySelector('.filter-btn[aria-pressed="true"]');
    if (historyGroup && activeFilterBtn) syncTabIndicator(historyGroup, activeFilterBtn, { animate: false });

    const evalGroup = document.getElementById('eval-tablist');
    const activeEvalBtn = evalGroup?.querySelector('.eval-tab[aria-selected="true"]');
    if (evalGroup && activeEvalBtn) syncTabIndicator(evalGroup, activeEvalBtn, { animate: false });
  }

  function switchMenu(menuKey) {
    if (!MENU_META[menuKey]) return;
    state.activeMenu = menuKey;

    document.querySelectorAll('[data-panel]').forEach((panel) => {
      const isTarget = panel.dataset.panel === menuKey;
      panel.classList.toggle('hidden', !isTarget);
      if (isTarget) {
        panel.classList.remove('panel-enter');
        void panel.offsetWidth;
        panel.classList.add('panel-enter');
      }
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
    const pipelineTag = document.getElementById('page-pipeline-tag');
    if (pipelineTag) {
      pipelineTag.textContent =
        menuKey === 'history'
          ? `Riwayat · ${isStaticMode() ? 'Penyimpanan Browser' : 'Database SQLite'}`
          : MENU_META[menuKey].pipeline;
    }

    const closedFromMobileDrawer = !isDesktopViewport() && !document.getElementById('sidebar-drawer')?.classList.contains('-translate-x-full');
    setDrawerOpen(false);
    if (closedFromMobileDrawer) {
      document.getElementById('main-content')?.focus();
    }

    if (menuKey === 'history') {
      syncActiveTabIndicators();
      loadHistory();
    }
    if (menuKey === 'evaluation') {
      syncActiveTabIndicators();
      loadMetrics();
    }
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
    if (state.activeMenu === 'history') {
      syncActiveTabIndicators();
    }
  }

  async function refreshHealthStatus() {
    const statusList = document.getElementById('sidebar-model-status');
    const warningBanner = document.getElementById('model-warning-banner');
    const storageCaption = document.getElementById('sidebar-storage-caption');
    if (storageCaption) {
      storageCaption.textContent = isStaticMode() ? 'Penyimpanan Browser' : 'Database SQLite';
    }

    try {
      const res = await apiRequest('/api/health');
      const models = res.models?.models || {};
      Object.entries(models).forEach(([key, info]) => {
        const safeKey = typeof CSS !== 'undefined' && CSS.escape ? CSS.escape(key) : key;
        const el = statusList.querySelector(`[data-status-key="${safeKey}"]`);
        if (!el) return;
        el.textContent = info.ready ? 'Siap' : 'Belum dilatih';
        el.className = info.ready
          ? 'font-mono text-xs px-2 py-0.5 rounded bg-harbour-50 text-harbour-700 border border-harbour-700/20'
          : 'font-mono text-xs px-2 py-0.5 rounded bg-amber-100 text-amber-950 border border-amber-300';
      });
      if (warningBanner) warningBanner.classList.toggle('hidden', Boolean(res.models?.all_ready));
      updateHistoryCountsUI(res.history);
    } catch {
      statusList.querySelectorAll('[data-status-key]').forEach((el) => {
        el.textContent = 'Offline';
        el.className = 'font-mono text-xs px-2 py-0.5 rounded bg-red-100 text-red-900 border border-red-200';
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
    clearFormValidation(LR_RULES, 'lr-error-summary');
  }

  const rollAnimationFrames = new WeakMap();

  function animateNumericReadout(el, duration = 520) {
    if (!el) return;
    const rawVal = Number(el.dataset.rollValue);
    if (!Number.isFinite(rawVal)) return;
    const digits = Number(el.dataset.rollDigits ?? 2);
    const suffix = el.dataset.rollSuffix || '';
    const finalText = `${formatNumber(rawVal, digits)}${suffix}`;

    const prevRaf = rollAnimationFrames.get(el);
    if (prevRaf) cancelAnimationFrame(prevRaf);

    if (reducedMotionQuery.matches) {
      el.textContent = finalText;
      return;
    }

    const dur = Math.max(1, duration);
    el.textContent = `${formatNumber(0, digits)}${suffix}`;
    let startTime = null;
    const step = (now) => {
      if (!el.isConnected) return;
      if (startTime === null) startTime = now;
      const progress = Math.max(0, Math.min(1, (now - startTime) / dur));
      const eased = 1 - (1 - progress) ** 3;
      if (progress >= 1) {
        el.textContent = finalText;
        rollAnimationFrames.delete(el);
        return;
      }
      el.textContent = `${formatNumber(rawVal * eased, digits)}${suffix}`;
      rollAnimationFrames.set(el, requestAnimationFrame(step));
    };
    rollAnimationFrames.set(el, requestAnimationFrame(step));
  }

  function renderCaloriesResult(data, historyId) {
    const intensityStyle =
      data.intensity_category === 'Intensitas Tinggi'
        ? 'bg-negative-50 text-negative-700 border-negative-700/25'
        : data.intensity_category === 'Intensitas Sedang'
          ? 'bg-harbour-50 text-harbour-700 border-harbour-700/25'
          : 'bg-linen text-ink border-hairline';

    const formattedCal = formatNumber(data.predicted_calories, 2);

    return `
      <div class="surface-deep rounded-xl text-linen p-6">
        <p class="text-[13px] font-medium text-muted-inv">Perkiraan Kalori Terbakar</p>
        <div class="mt-2.5 flex items-baseline gap-2.5">
          <span class="sr-only">${escapeHtml(formattedCal)}</span>
          <span
            aria-hidden="true"
            class="font-mono text-4xl font-medium tabular-nums"
            data-roll-value="${escapeHtml(Number(data.predicted_calories))}"
            data-roll-digits="2"
          >${escapeHtml(formattedCal)}</span>
          <span class="text-base text-muted-inv">kkal</span>
        </div>
        <div class="mt-5 pt-4 border-t border-white/15 flex flex-wrap items-center justify-between gap-2 text-[13px] text-muted-inv">
          <span>Laju: <strong class="font-mono font-medium text-linen">${escapeHtml(formatNumber(data.calories_per_minute, 2))} kkal/menit</strong></span>
          <span>Tercatat di ${escapeHtml(storageLabel())} (#${escapeHtml(historyId)})</span>
        </div>
      </div>
      <div class="mt-4 app-inset p-4 space-y-2.5">
        <div class="flex items-center justify-between gap-2">
          <span class="text-[13px] font-medium text-muted">Kategori Intensitas</span>
          <span class="inline-flex items-center px-2.5 py-1 rounded-md border text-xs font-medium ${intensityStyle}">
            ${escapeHtml(data.intensity_category)}
          </span>
        </div>
        <p class="text-[13px] leading-relaxed text-ink">${escapeHtml(data.intensity_description)}</p>
      </div>
    `;
  }

  async function handleCaloriesSubmit(event) {
    event.preventDefault();
    const form = event.currentTarget;
    const container = document.getElementById('lr-result-container');
    const submitBtn = document.getElementById('btn-submit-calories');

    const errors = LR_RULES.map(validateNumericRule).filter(Boolean);
    renderErrorSummary('lr-error-summary', errors);
    if (errors.length > 0) return;

    const payload = {
      gender: form.gender.value,
      age: Number(form.age.value),
      height: Number(form.height.value),
      weight: Number(form.weight.value),
      duration: Number(form.duration.value),
      heart_rate: Number(form.heart_rate.value),
      body_temp: Number(form.body_temp.value),
    };

    submitBtn.disabled = true;
    container.innerHTML = renderLoadingBox('Menghitung estimasi kalori terbakar...');

    try {
      const res = await apiRequest('/api/predict/calories', { method: 'POST', body: JSON.stringify(payload) });
      container.innerHTML = renderCaloriesResult(res.data, res.history_id);
      animateNumericReadout(container.querySelector('[data-roll-value]'));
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
    clearFormValidation(KNN_RULES, 'knn-error-summary');
  }

  function renderKNNResult(data, historyId) {
    const voteChips = (data.probabilities || [])
      .map(
        (item) => `
          <div class="flex items-center justify-between text-[13px] py-2">
            <span class="text-ink font-medium">${escapeHtml(item.category)}</span>
            <span class="font-mono font-medium text-ink tabular-nums">${escapeHtml(formatNumber(item.percentage, 1))}%</span>
          </div>
        `
      )
      .join('');

    const rowsHtml = (data.recommendations || [])
      .map(
        (rec) => `
          <tr class="border-t border-hairline hover:bg-linen/70">
            <td class="px-5 py-3.5 font-mono text-[13px] text-muted">#${escapeHtml(rec.rank)}</td>
            <td class="px-5 py-3.5">
              <p class="text-sm font-medium text-ink capitalize">${escapeHtml(rec.name)}</p>
              ${rec.ingredients ? `<p class="text-xs text-muted mt-0.5 line-clamp-1">${escapeHtml(rec.ingredients)}</p>` : ''}
            </td>
            <td class="px-5 py-3.5">
              <span class="inline-flex px-2.5 py-0.5 rounded-md border text-xs font-medium ${categoryBadgeClass(rec.diet_category)}">
                ${escapeHtml(rec.diet_category)}
              </span>
            </td>
            <td class="px-3 py-3.5 text-right font-mono text-[13px] tabular-nums">${escapeHtml(formatNumber(rec.calories, 1))}</td>
            <td class="px-3 py-3.5 text-right font-mono text-[13px] tabular-nums">${escapeHtml(formatNumber(rec.protein, 1))}%</td>
            <td class="px-3 py-3.5 text-right font-mono text-[13px] tabular-nums">${escapeHtml(formatNumber(rec.carbs, 1))}%</td>
            <td class="px-3 py-3.5 text-right font-mono text-[13px] tabular-nums">${escapeHtml(formatNumber(rec.fat, 1))}%</td>
            <td class="px-5 py-3.5 text-right font-mono text-[13px] font-medium text-harbour-700 tabular-nums">${escapeHtml(formatNumber(rec.euclidean_distance, 4))}</td>
          </tr>
        `
      )
      .join('');

    return `
      <div class="space-y-6">
        <div class="grid grid-cols-1 lg:grid-cols-12 gap-px bg-hairline border border-hairline rounded-2xl overflow-hidden">
          <div class="lg:col-span-5 bg-card p-6 flex flex-col justify-between">
            <div>
              <p class="text-[13px] font-medium text-muted">Kategori Diet (KNN, K = ${escapeHtml(data.k_neighbors)})</p>
              <div class="mt-3">
                <span class="inline-flex items-center px-3 py-1.5 rounded-md border text-base font-medium ${categoryBadgeClass(data.predicted_category)}">
                  ${escapeHtml(data.predicted_category)}
                </span>
              </div>
              <p class="mt-3 text-[13px] text-muted">
                Klasifikasi dihitung menggunakan jarak Euclidean pada 7 fitur hasil MinMaxScaler.
              </p>
            </div>
            <p class="mt-4 pt-3 border-t border-hairline text-xs text-muted">
              Tercatat di ${escapeHtml(storageLabel())} (#${escapeHtml(historyId)})
            </p>
          </div>
          <div class="lg:col-span-7 bg-card p-6">
            <p class="text-[13px] font-medium text-muted mb-2">Proporsi Voting Tetangga Terdekat</p>
            <div class="divide-y divide-hairline">${voteChips || '<p class="text-xs text-muted">Tidak ada rincian voting.</p>'}</div>
          </div>
        </div>

        <div class="app-card overflow-hidden">
          <div class="px-6 py-4 border-b border-hairline flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 class="display-heading text-base text-ink">5 Rekomendasi Menu Terdekat</h2>
              <p class="text-[13px] text-muted mt-0.5">Urutan dari jarak Euclidean terkecil terhadap target makronutrisi Anda.</p>
            </div>
            <span class="font-mono text-xs text-muted">NearestNeighbors(n=5)</span>
          </div>
          <div class="overflow-x-auto">
            <table class="w-full text-left border-collapse">
              <thead class="bg-linen text-[13px] text-muted">
                <tr>
                  <th scope="col" class="px-5 py-3 font-medium">Rank</th>
                  <th scope="col" class="px-5 py-3 font-medium">Nama Menu</th>
                  <th scope="col" class="px-5 py-3 font-medium">Kategori</th>
                  <th scope="col" class="px-3 py-3 text-right font-medium">Kalori</th>
                  <th scope="col" class="px-3 py-3 text-right font-medium">Protein</th>
                  <th scope="col" class="px-3 py-3 text-right font-medium">Karbo</th>
                  <th scope="col" class="px-3 py-3 text-right font-medium">Lemak</th>
                  <th scope="col" class="px-5 py-3 text-right font-medium">Jarak Euclidean</th>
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

    const errors = KNN_RULES.map(validateNumericRule).filter(Boolean);
    renderErrorSummary('knn-error-summary', errors);
    if (errors.length > 0) return;

    const payload = {};
    KNN_RULES.forEach((rule) => {
      payload[rule.name] = Number(form[rule.name].value);
    });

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
    if (!text) return;
    document.getElementById('nb-recipe-text').value = text;
    setFieldError('nb-recipe-text', '');
  }

  function renderNBResult(data, historyId) {
    const barsHtml = (data.probabilities || [])
      .map((item) => {
        const isWinner = item.category === data.predicted_category;
        const pct = Number(item.percentage) || 0;
        const width = Math.max(2, Math.min(100, pct));
        return `
          <div class="space-y-1.5">
            <div class="flex items-center justify-between text-[13px]">
              <span class="${isWinner ? 'font-medium text-ink' : 'text-muted'}">${escapeHtml(item.category)}</span>
              <span class="font-mono tabular-nums ${isWinner ? 'font-medium text-harbour-700' : 'text-muted'}">${escapeHtml(formatNumber(pct, 2))}%</span>
            </div>
            <div class="w-full h-2 rounded-full bg-stone overflow-hidden" role="progressbar" aria-valuenow="${escapeHtml(pct)}" aria-valuemin="0" aria-valuemax="100" aria-label="Probabilitas ${escapeHtml(item.category)}">
              <div class="h-full rounded-full ${isWinner ? 'bg-harbour-700' : 'bg-muted'}" style="width: ${width}%"></div>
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
                <span class="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-linen border border-hairline font-mono text-xs text-ink">
                  ${escapeHtml(t.token)} <span class="text-muted">${escapeHtml(formatNumber(t.tfidf, 2))}</span>
                </span>
              `
            )
            .join('')
        : '<p class="text-[13px] text-amber-900">Tidak ada kata yang cocok dengan kosakata TF-IDF. Coba gunakan nama bahan dalam bahasa Inggris.</p>';

    return `
      <div class="space-y-5">
        <div class="app-inset p-5 flex flex-wrap items-center justify-between gap-3">
          <div>
            <p class="text-[13px] font-medium text-muted">Kategori Diet Prediksi</p>
            <div class="mt-2">
              <span class="inline-flex items-center px-3 py-1 rounded-md border text-base font-medium ${categoryBadgeClass(data.predicted_category)}">
                ${escapeHtml(data.predicted_category)}
              </span>
            </div>
          </div>
          <div class="text-right">
            <p class="text-[13px] text-muted">Probabilitas Tertinggi</p>
            <p class="font-mono text-2xl font-medium text-ink tabular-nums">${escapeHtml(formatNumber(data.confidence, 2))}%</p>
            <p class="text-xs font-mono text-muted mt-0.5">${escapeHtml(data.model_variant)} · ${escapeHtml(storageLabel())} #${escapeHtml(historyId)}</p>
          </div>
        </div>

        <div class="space-y-3">
          <p class="text-[13px] font-medium text-ink">Probabilitas Tiap Kelas</p>
          <div class="space-y-3">${barsHtml}</div>
        </div>

        <div class="pt-4 border-t border-hairline space-y-2.5">
          <p class="text-[13px] font-medium text-ink">Kata Kunci TF-IDF yang Cocok</p>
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

    if (!validateNBText()) {
      document.getElementById('nb-recipe-text').focus();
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

  // ---- Menu 4: History ----

  function setHistoryFilter(moduleValue) {
    state.activeHistoryFilter = moduleValue;
    let activeBtn = null;
    document.querySelectorAll('.filter-btn').forEach((btn) => {
      const pressed = btn.dataset.historyFilter === moduleValue;
      btn.setAttribute('aria-pressed', String(pressed));
      if (pressed) activeBtn = btn;
    });
    const group = document.getElementById('history-filter-group');
    if (group && activeBtn) syncTabIndicator(group, activeBtn, { animate: true });
    loadHistory();
  }

  async function loadHistory({ preserveFeedback = false } = {}) {
    const seq = ++state.historyRequestSeq;
    const container = document.getElementById('history-content');
    const feedback = document.getElementById('history-feedback');
    if (!preserveFeedback) feedback.classList.add('hidden');
    container.innerHTML = `<div class="p-6">${renderLoadingBox(`Mengambil riwayat dari ${storageLabel()}...`)}</div>`;

    try {
      const qs = state.activeHistoryFilter ? `?module=${encodeURIComponent(state.activeHistoryFilter)}` : '';
      const res = await apiRequest(`/api/history${qs}`);
      if (seq !== state.historyRequestSeq) return;

      updateHistoryCountsUI(res.summary);
      const rows = res.data || [];
      if (rows.length === 0) {
        const emptyMsg = state.activeHistoryFilter
          ? `Belum ada catatan untuk modul ${state.activeHistoryFilter}. Jalankan prediksi di modul tersebut agar tersimpan.`
          : `Belum ada riwayat di ${storageLabel()}. Lakukan prediksi pada menu Kalori, KNN, atau Naive Bayes untuk mulai mencatat.`;
        container.innerHTML = `
          <div class="p-10 text-center space-y-2">
            <p class="display-heading text-base text-ink">Belum ada catatan riwayat</p>
            <p class="text-[13px] text-muted max-w-md mx-auto">${escapeHtml(emptyMsg)}</p>
          </div>
        `;
        return;
      }

      const tbodyHtml = rows
        .map(
          (row) => `
            <tr class="border-t border-hairline hover:bg-linen/70 align-top">
              <td class="px-5 py-3.5 font-mono text-[13px] text-muted">#${escapeHtml(row.id)}</td>
              <td class="px-5 py-3.5 font-mono text-[13px] text-ink whitespace-nowrap">${escapeHtml(row.created_at)}</td>
              <td class="px-5 py-3.5 whitespace-nowrap">
                <span class="inline-flex px-2.5 py-0.5 rounded-md border text-xs font-medium ${moduleBadgeClass(row.module)}">
                  ${escapeHtml(row.module)}
                </span>
              </td>
              <td class="px-5 py-3.5 text-[13px] text-ink max-w-xs">${escapeHtml(row.input_summary)}</td>
              <td class="px-5 py-3.5 text-[13px] font-medium text-ink">${escapeHtml(row.prediction_result)}</td>
              <td class="px-5 py-3.5 text-[13px] text-muted max-w-xs">${escapeHtml(row.extra_info || '-')}</td>
              <td class="px-5 py-3.5 text-right whitespace-nowrap">
                <button
                  type="button"
                  data-delete-id="${escapeHtml(row.id)}"
                  class="btn-danger min-h-[44px] px-3.5 py-1.5 text-xs"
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
          <thead class="bg-linen text-[13px] text-muted">
            <tr>
              <th scope="col" class="px-5 py-3 font-medium">ID</th>
              <th scope="col" class="px-5 py-3 font-medium">Waktu (UTC)</th>
              <th scope="col" class="px-5 py-3 font-medium">Modul</th>
              <th scope="col" class="px-5 py-3 font-medium">Ringkasan Input</th>
              <th scope="col" class="px-5 py-3 font-medium">Hasil Prediksi</th>
              <th scope="col" class="px-5 py-3 font-medium">Catatan</th>
              <th scope="col" class="px-5 py-3 text-right font-medium">Aksi</th>
            </tr>
          </thead>
          <tbody>${tbodyHtml}</tbody>
        </table>
      `;
    } catch (err) {
      if (seq !== state.historyRequestSeq) return;
      container.innerHTML = `<div class="p-6">${renderErrorBox('Gagal memuat riwayat', err.message)}</div>`;
    }
  }

  async function deleteSingleHistory(recordId, triggerBtn) {
    const feedback = document.getElementById('history-feedback');
    if (triggerBtn) triggerBtn.disabled = true;
    try {
      await apiRequest(`/api/history/${recordId}`, { method: 'DELETE' });
      feedback.className = 'rounded-xl border border-harbour-700/25 bg-harbour-50 px-4 py-3 text-[13px] text-harbour-700 font-medium';
      feedback.textContent = `Riwayat #${recordId} dihapus dari ${storageLabel()}.`;
      await loadHistory({ preserveFeedback: true });
    } catch (err) {
      if (triggerBtn) triggerBtn.disabled = false;
      feedback.className = 'rounded-xl border border-red-300 bg-red-50 px-4 py-3 text-[13px] text-red-900';
      feedback.textContent = `Gagal menghapus riwayat #${recordId}: ${err.message}`;
    }
  }

  // ---- Modals & Focus Trap ----

  function getFocusableElements(container) {
    return Array.from(
      container.querySelectorAll('a[href], button:not(:disabled), input:not(:disabled), select:not(:disabled), textarea:not(:disabled), [tabindex]:not([tabindex="-1"])')
    );
  }

  function trapFocus(modalEl, event) {
    if (event.key !== 'Tab') return;
    const focusables = getFocusableElements(modalEl);
    if (focusables.length === 0) return;
    const first = focusables[0];
    const last = focusables[focusables.length - 1];
    if (!modalEl.contains(document.activeElement)) {
      event.preventDefault();
      (event.shiftKey ? last : first).focus();
      return;
    }
    if (event.shiftKey && document.activeElement === first) {
      event.preventDefault();
      last.focus();
    } else if (!event.shiftKey && document.activeElement === last) {
      event.preventDefault();
      first.focus();
    }
  }

  function restoreLastFocus() {
    if (state.lastFocusedElement && state.lastFocusedElement.isConnected) {
      state.lastFocusedElement.focus();
    }
    state.lastFocusedElement = null;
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
    restoreLastFocus();
  }

  async function executeClearHistory() {
    const feedback = document.getElementById('history-feedback');
    const qs = state.activeHistoryFilter ? `?module=${encodeURIComponent(state.activeHistoryFilter)}` : '';
    try {
      const res = await apiRequest(`/api/history${qs}`, { method: 'DELETE' });
      feedback.className = 'rounded-xl border border-harbour-700/25 bg-harbour-50 px-4 py-3 text-[13px] text-harbour-700 font-medium';
      feedback.textContent = `${res.deleted_count} baris riwayat dihapus dari ${storageLabel()}.`;
      await loadHistory({ preserveFeedback: true });
    } catch (err) {
      feedback.className = 'rounded-xl border border-red-300 bg-red-50 px-4 py-3 text-[13px] text-red-900';
      feedback.textContent = `Gagal menghapus riwayat: ${err.message}`;
    }
  }

  // ---- Menu 5: Evaluation Dashboard ----

  function switchEvalTab(tabKey, { animate = true } = {}) {
    const changed = state.activeEvalTab !== tabKey;
    state.activeEvalTab = tabKey;
    let activeBtn = null;
    document.querySelectorAll('.eval-tab').forEach((btn) => {
      const selected = btn.dataset.evalTab === tabKey;
      btn.setAttribute('aria-selected', String(selected));
      btn.setAttribute('tabindex', selected ? '0' : '-1');
      if (selected) activeBtn = btn;
    });
    const evalGroup = document.getElementById('eval-tablist');
    if (evalGroup && activeBtn) syncTabIndicator(evalGroup, activeBtn, { animate });

    const archDiagram = document.getElementById('ml-arch-diagram');
    if (archDiagram) archDiagram.dataset.activeTab = tabKey;

    ['lr', 'knn', 'nb'].forEach((key) => {
      const pane = document.getElementById(`eval-pane-${key}`);
      if (pane) pane.classList.toggle('hidden', key !== tabKey);
    });

    if (animate && changed) {
      const activePane = document.getElementById(`eval-pane-${tabKey}`);
      if (activePane) {
        animateNumericReadout(activePane.querySelector('[data-roll-value]'), 460);
      }
    }
  }

  async function loadMetrics() {
    const seq = ++state.metricsRequestSeq;
    const emptyEl = document.getElementById('eval-empty-or-error');
    const panesEl = document.getElementById('eval-panes-wrapper');
    const tsEl = document.getElementById('metrics-timestamp');

    emptyEl.classList.remove('hidden');
    panesEl.classList.add('hidden');
    const metricsSource = isStaticMode() ? 'data/metrics.json' : 'models/metrics.json';
    emptyEl.innerHTML = renderLoadingBox(`Memuat metrik evaluasi dari ${metricsSource}...`);

    try {
      const res = await apiRequest('/api/metrics');
      if (seq !== state.metricsRequestSeq) return;

      if (!res.available || !res.metrics) {
        tsEl.textContent = '';
        window.FitnessEvalRenderer?.mountArchitectureDiagram(null);
        emptyEl.innerHTML = `
          <div class="app-card border-amber-400 p-6 space-y-2.5">
            <h2 class="display-heading text-base text-ink">Metrik Evaluasi Belum Tersedia</h2>
            <p class="text-sm text-ink">${escapeHtml(res.message)}</p>
            <ol class="list-decimal list-inside text-[13px] text-muted space-y-1">
              <li>Letakkan <code class="font-mono text-ink">exercise.csv</code>, <code class="font-mono text-ink">calories.csv</code>, dan <code class="font-mono text-ink">RAW_recipes.csv</code> di folder <code class="font-mono text-ink">dataset/</code>.</li>
              <li>Jalankan <code class="font-mono bg-linen px-1.5 py-0.5 rounded border border-hairline text-ink">python ml/train_all_models.py</code>.</li>
              <li>Klik tombol <strong class="font-medium text-ink">Muat Ulang Metrik</strong> untuk menampilkan hasil dan grafik.</li>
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
      switchEvalTab(state.activeEvalTab, { animate: false });
    } catch (err) {
      if (seq !== state.metricsRequestSeq) return;
      emptyEl.innerHTML = renderErrorBox('Gagal memuat evaluasi model', err.message);
    }
  }

  function isSafeEvalSrc(src) {
    return typeof src === 'string' && /^(?:\/static\/eval\/|eval\/)[A-Za-z0-9._-]+\.png(?:\?v=[A-Za-z0-9%._:-]+)?$/.test(src);
  }

  function openLightbox(src, title) {
    if (!isSafeEvalSrc(src)) return;
    state.lastFocusedElement = document.activeElement;
    document.getElementById('lightbox-title').textContent = title;
    const img = document.getElementById('lightbox-image');
    img.src = src;
    img.alt = title;
    document.getElementById('chart-lightbox').classList.remove('hidden');
    document.getElementById('lightbox-close-btn').focus();
  }

  function closeLightbox() {
    const img = document.getElementById('lightbox-image');
    if (img) img.removeAttribute('src');
    document.getElementById('chart-lightbox').classList.add('hidden');
    restoreLastFocus();
  }

  // ---- Event Wiring ----

  function bindValidationListeners(rules, summaryId) {
    rules.forEach((rule) => {
      const input = document.getElementById(rule.id);
      if (!input) return;
      input.addEventListener('blur', () => {
        validateNumericRule(rule);
        refreshOpenErrorSummary(rules, summaryId);
      });
      input.addEventListener('input', () => {
        if (input.getAttribute('aria-invalid') === 'true') {
          validateNumericRule(rule);
          refreshOpenErrorSummary(rules, summaryId);
        }
      });
    });

    const summaryEl = document.getElementById(summaryId);
    summaryEl?.addEventListener('click', (event) => {
      const link = event.target.closest('[data-focus-field]');
      if (!link) return;
      event.preventDefault();
      document.getElementById(link.dataset.focusField)?.focus();
    });
  }

  function bindEvents() {
    document.querySelectorAll('.nav-btn').forEach((btn) => {
      btn.addEventListener('click', () => switchMenu(btn.dataset.menu));
    });
    document.getElementById('mobile-menu-btn')?.addEventListener('click', () => {
      const expanded = document.getElementById('mobile-menu-btn').getAttribute('aria-expanded') === 'true';
      setDrawerOpen(!expanded, { restoreFocus: expanded });
    });
    document.getElementById('mobile-close-btn')?.addEventListener('click', () => setDrawerOpen(false, { restoreFocus: true }));
    document.getElementById('sidebar-backdrop')?.addEventListener('click', () => setDrawerOpen(false, { restoreFocus: true }));
    desktopMediaQuery.addEventListener('change', syncDrawerInert);
    document.getElementById('refresh-status-btn')?.addEventListener('click', refreshHealthStatus);

    // Menu 1
    document.querySelectorAll('[data-lr-preset]').forEach((btn) => {
      btn.addEventListener('click', () => applyLRPreset(btn.dataset.lrPreset));
    });
    document.getElementById('form-calories')?.addEventListener('submit', handleCaloriesSubmit);
    document.getElementById('form-calories')?.addEventListener('reset', () => {
      clearFormValidation(LR_RULES, 'lr-error-summary');
    });
    bindValidationListeners(LR_RULES, 'lr-error-summary');

    // Menu 2
    document.querySelectorAll('[data-knn-preset]').forEach((btn) => {
      btn.addEventListener('click', () => applyKNNPreset(btn.dataset.knnPreset));
    });
    document.getElementById('form-knn')?.addEventListener('submit', handleKNNSubmit);
    bindValidationListeners(KNN_RULES, 'knn-error-summary');

    // Menu 3
    document.querySelectorAll('[data-nb-preset]').forEach((btn) => {
      btn.addEventListener('click', () => applyNBPreset(btn.dataset.nbPreset));
    });
    document.getElementById('form-nb')?.addEventListener('submit', handleNBSubmit);
    document.getElementById('form-nb')?.addEventListener('reset', () => setFieldError('nb-recipe-text', ''));
    const nbTextarea = document.getElementById('nb-recipe-text');
    nbTextarea?.addEventListener('blur', validateNBText);
    nbTextarea?.addEventListener('input', () => {
      if (nbTextarea.getAttribute('aria-invalid') === 'true') validateNBText();
    });

    // Menu 4
    document.querySelectorAll('.filter-btn').forEach((btn) => {
      btn.addEventListener('click', () => setHistoryFilter(btn.dataset.historyFilter));
    });
    document.getElementById('btn-refresh-history')?.addEventListener('click', () => loadHistory());
    document.getElementById('btn-clear-history')?.addEventListener('click', () => {
      const scope = state.activeHistoryFilter
        ? `seluruh riwayat modul ${state.activeHistoryFilter}`
        : 'seluruh riwayat dari ketiga modul';
      openConfirmModal(`Hapus ${scope} dari ${storageLabel()}? Tindakan ini tidak dapat dibatalkan.`, executeClearHistory);
    });
    document.getElementById('history-content')?.addEventListener('click', (event) => {
      const deleteBtn = event.target.closest('[data-delete-id]');
      if (!deleteBtn || deleteBtn.disabled) return;
      const recordId = Number(deleteBtn.dataset.deleteId);
      if (!Number.isInteger(recordId) || recordId <= 0) return;
      deleteSingleHistory(recordId, deleteBtn);
    });

    // Menu 5 Tabs (click + arrow-key navigation per ARIA Tabs)
    const evalTabs = Array.from(document.querySelectorAll('.eval-tab'));
    evalTabs.forEach((btn, idx) => {
      btn.addEventListener('click', () => switchEvalTab(btn.dataset.evalTab));
      btn.addEventListener('keydown', (event) => {
        let nextIdx = null;
        if (event.key === 'ArrowRight') nextIdx = (idx + 1) % evalTabs.length;
        else if (event.key === 'ArrowLeft') nextIdx = (idx - 1 + evalTabs.length) % evalTabs.length;
        else if (event.key === 'Home') nextIdx = 0;
        else if (event.key === 'End') nextIdx = evalTabs.length - 1;
        if (nextIdx !== null) {
          event.preventDefault();
          evalTabs[nextIdx].focus();
          switchEvalTab(evalTabs[nextIdx].dataset.evalTab);
        }
      });
    });

    document.getElementById('btn-reload-metrics')?.addEventListener('click', loadMetrics);
    document.getElementById('ml-arch-diagram')?.addEventListener('click', (event) => {
      const node = event.target.closest('.dg-node[data-id]');
      if (!node) return;
      const targetTab = node.dataset.id;
      if (targetTab === 'lr' || targetTab === 'knn' || targetTab === 'nb') {
        switchEvalTab(targetTab);
      }
    });
    document.getElementById('eval-panes-wrapper')?.addEventListener('click', (event) => {
      const zoomBtn = event.target.closest('[data-zoom-src]');
      if (!zoomBtn) return;
      openLightbox(zoomBtn.dataset.zoomSrc, zoomBtn.dataset.zoomTitle);
    });

    // Modals + Document-Level Focus Trap + Escape
    const lightboxEl = document.getElementById('chart-lightbox');
    const confirmEl = document.getElementById('confirm-modal');
    const drawerEl = document.getElementById('sidebar-drawer');

    document.getElementById('lightbox-close-btn')?.addEventListener('click', closeLightbox);
    lightboxEl?.addEventListener('click', (event) => {
      if (event.target === lightboxEl) closeLightbox();
    });

    document.getElementById('confirm-cancel-btn')?.addEventListener('click', closeConfirmModal);
    document.getElementById('confirm-accept-btn')?.addEventListener('click', async () => {
      const action = state.pendingConfirmAction;
      closeConfirmModal();
      if (action) await action();
    });
    confirmEl?.addEventListener('click', (event) => {
      if (event.target === confirmEl) closeConfirmModal();
    });

    document.addEventListener('keydown', (event) => {
      const lightboxOpen = lightboxEl && !lightboxEl.classList.contains('hidden');
      const confirmOpen = confirmEl && !confirmEl.classList.contains('hidden');
      const drawerOpen = drawerEl && !isDesktopViewport() && !drawerEl.classList.contains('-translate-x-full');

      if (event.key === 'Tab') {
        if (lightboxOpen) trapFocus(lightboxEl, event);
        else if (confirmOpen) trapFocus(confirmEl, event);
        else if (drawerOpen) trapFocus(drawerEl, event);
        return;
      }

      if (event.key !== 'Escape') return;
      if (lightboxOpen) {
        closeLightbox();
      } else if (confirmOpen) {
        closeConfirmModal();
      } else if (drawerOpen) {
        setDrawerOpen(false, { restoreFocus: true });
      }
    });
    window.addEventListener('resize', syncActiveTabIndicators);
    if (document.fonts && document.fonts.ready) {
      document.fonts.ready.then(syncActiveTabIndicators);
    }
  }

  document.addEventListener('DOMContentLoaded', () => {
    bindEvents();
    syncDrawerInert();
    refreshHealthStatus();
  });
})();
