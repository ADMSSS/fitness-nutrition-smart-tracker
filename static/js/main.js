/* Frontend controller for Fitness & Nutrition Smart Tracker */

(() => {
  'use strict';

  const MENU_META = {
    calories: {
      title: 'Prediksi Kalori Terbakar',
      subtitle: 'Hitung perkiraan kalori latihan dari 7 parameter fisik dengan Multiple Linear Regression.',
    },
    knn: {
      title: 'Pencari Menu & Nutrisi',
      subtitle: 'Klasifikasi kategori diet (KNeighborsClassifier) dan pencarian 5 menu terdekat berdasarkan jarak Euclidean.',
    },
    'naive-bayes': {
      title: 'Klasifikasi Resep',
      subtitle: 'Prediksi kategori diet dan probabilitas tiap kelas dari teks nama masakan serta daftar bahan.',
    },
    history: {
      title: 'Riwayat Aktivitas',
      subtitle: 'Daftar prediksi dari ketiga algoritma, lengkap dengan filter per modul dan tombol hapus.',
    },
    evaluation: {
      title: 'Evaluasi Model',
      subtitle: 'Perbandingan 3 skenario split (80:20, 70:30, 60:40), tuning nilai K, dan grafik evaluasi.',
    },
  };

  const MODULE_TO_MENU = {
    'Linear Regression': 'calories',
    KNN: 'knn',
    'Naive Bayes': 'naive-bayes',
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
    if (category === 'High-Protein') return 'cat-badge--accent';
    if (category === 'High-Calorie') return 'cat-badge--warm';
    return 'cat-badge--neutral';
  }

  function moduleBadgeClass(moduleName) {
    if (moduleName === 'Linear Regression') return 'cat-badge--warm';
    if (moduleName === 'KNN') return 'cat-badge--accent';
    return 'cat-badge--neutral';
  }

  function renderLoadingBox(message) {
    return `
      <div class="loading-box">
        <span class="spinner" aria-hidden="true"></span>
        <span>${escapeHtml(message)}</span>
      </div>
    `;
  }

  function renderErrorBox(title, detail, { hint = '', retryAction = '', retryLabel = 'Coba Lagi' } = {}) {
    return `
      <div class="alert-box" role="alert">
        <p class="alert-title">${escapeHtml(title)}</p>
        <p>${escapeHtml(detail)}</p>
        ${hint ? `<p><code class="code-cmd">${escapeHtml(hint)}</code></p>` : ''}
        ${
          retryAction
            ? `<div class="action-row"><button type="button" data-retry-action="${escapeHtml(retryAction)}" class="btn-secondary">${escapeHtml(retryLabel)}</button></div>`
            : ''
        }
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
    } else {
      input.removeAttribute('aria-invalid');
      errEl.textContent = '';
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
          `<li><a href="#${escapeHtml(err.id)}" data-focus-field="${escapeHtml(err.id)}" class="alert-link">${escapeHtml(err.message)}</a></li>`
      )
      .join('');
    el.innerHTML = `
      <div class="alert-box">
        <p class="alert-title">Periksa kembali input berikut (${errors.length} kolom):</p>
        <ul class="alert-list">${items}</ul>
      </div>
    `;
    if (focus) el.focus();
  }

  function refreshOpenErrorSummary(rules, summaryId) {
    const el = document.getElementById(summaryId);
    if (!el || !el.firstElementChild) return;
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

  function syncScrollLock() {
    const lightboxOpen = !document.getElementById('chart-lightbox')?.classList.contains('hidden');
    const confirmOpen = !document.getElementById('confirm-modal')?.classList.contains('hidden');
    const drawerOpen = !isDesktopViewport() && document.getElementById('sidebar-drawer')?.classList.contains('is-open');
    document.body.classList.toggle('modal-open', Boolean(lightboxOpen || confirmOpen || drawerOpen));
  }

  function syncDrawerInert() {
    const drawer = document.getElementById('sidebar-drawer');
    const backdrop = document.getElementById('sidebar-backdrop');
    const menuBtn = document.getElementById('mobile-menu-btn');
    const workspace = document.getElementById('workspace-region');
    const mobileBar = document.getElementById('mobile-bar');
    if (!drawer || !menuBtn) return;

    if (isDesktopViewport()) {
      drawer.classList.remove('is-open');
      drawer.inert = false;
      drawer.removeAttribute('aria-hidden');
      drawer.removeAttribute('role');
      drawer.removeAttribute('aria-modal');
      backdrop?.classList.add('hidden');
      menuBtn.setAttribute('aria-expanded', 'false');
      if (workspace) workspace.inert = false;
      if (mobileBar) mobileBar.inert = false;
    } else {
      const isOpen = drawer.classList.contains('is-open');
      drawer.inert = !isOpen;
      drawer.setAttribute('aria-hidden', String(!isOpen));
      if (isOpen) {
        drawer.setAttribute('role', 'dialog');
        drawer.setAttribute('aria-modal', 'true');
      } else {
        drawer.removeAttribute('role');
        drawer.removeAttribute('aria-modal');
      }
      if (workspace) workspace.inert = isOpen;
      if (mobileBar) mobileBar.inert = isOpen;
    }
    syncScrollLock();
  }

  function setDrawerOpen(isOpen, { restoreFocus = false, focusTarget = null } = {}) {
    const drawer = document.getElementById('sidebar-drawer');
    const backdrop = document.getElementById('sidebar-backdrop');
    const menuBtn = document.getElementById('mobile-menu-btn');
    const workspace = document.getElementById('workspace-region');
    const mobileBar = document.getElementById('mobile-bar');
    if (!drawer || !backdrop || !menuBtn) return;

    const wasOpen = drawer.classList.contains('is-open');
    if (!isOpen) {
      if (workspace) workspace.inert = false;
      if (mobileBar) mobileBar.inert = false;
      if (drawer.contains(document.activeElement)) {
        if (focusTarget) focusTarget.focus();
        else if (restoreFocus && wasOpen && !isDesktopViewport()) menuBtn.focus();
        else document.activeElement.blur();
      }
    }

    menuBtn.setAttribute('aria-expanded', String(isOpen));
    drawer.classList.toggle('is-open', isOpen);
    backdrop.classList.toggle('hidden', !isOpen);
    syncDrawerInert();

    if (isOpen) {
      document.getElementById('mobile-close-btn')?.focus();
    }
  }

  // ---- Sliding Tab Indicator (MOTION 1: only animates on user selection) ----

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
    const prevPanel = document.querySelector(`[data-panel="${state.activeMenu}"]`);
    const focusWasInsidePrevPanel = Boolean(prevPanel && prevPanel.contains(document.activeElement));
    const mainEl = document.getElementById('main-content');
    const drawerEl = document.getElementById('sidebar-drawer');
    const closedFromMobileDrawer = !isDesktopViewport() && drawerEl?.classList.contains('is-open');

    state.activeMenu = menuKey;

    if (closedFromMobileDrawer) {
      setDrawerOpen(false, { focusTarget: mainEl });
    } else {
      setDrawerOpen(false);
    }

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

    if (focusWasInsidePrevPanel && !closedFromMobileDrawer) {
      mainEl?.focus();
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

  // ---- Health, Runtime Storage Labels & Counts ----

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

  function syncStorageLabels() {
    const storageCaption = document.getElementById('sidebar-storage-caption');
    if (storageCaption) {
      storageCaption.textContent = isStaticMode() ? 'Penyimpanan Browser' : 'Database SQLite';
    }
    const footerStorage = document.getElementById('footer-storage-mode');
    if (footerStorage) {
      footerStorage.textContent = isStaticMode()
        ? 'Mode penyimpanan: Penyimpanan browser lokal (GitHub Pages)'
        : 'Mode penyimpanan: Database SQLite lokal';
    }
  }

  async function refreshHealthStatus() {
    const statusList = document.getElementById('sidebar-model-status');
    const warningBanner = document.getElementById('model-warning-banner');
    syncStorageLabels();
    if (!statusList) return;

    try {
      const res = await apiRequest('/api/health');
      const models = res.models?.models || {};
      Object.entries(models).forEach(([key, info]) => {
        const safeKey = typeof CSS !== 'undefined' && CSS.escape ? CSS.escape(key) : key;
        const el = statusList.querySelector(`[data-status-key="${safeKey}"]`);
        if (!el) return;
        el.textContent = info.ready ? 'Siap' : 'Belum dilatih';
        el.className = info.ready ? 'status-chip status-chip--ready' : 'status-chip status-chip--warn';
      });
      if (warningBanner) warningBanner.classList.toggle('hidden', Boolean(res.models?.all_ready));
      updateHistoryCountsUI(res.history);
    } catch {
      statusList.querySelectorAll('[data-status-key]').forEach((el) => {
        el.textContent = 'Offline';
        el.className = 'status-chip status-chip--error';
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

  function renderCaloriesResult(data, historyId) {
    const intensityClass =
      data.intensity_category === 'Intensitas Tinggi'
        ? 'cat-badge--warm'
        : data.intensity_category === 'Intensitas Sedang'
          ? 'cat-badge--accent'
          : 'cat-badge--neutral';

    return `
      <div class="stack-md">
        <div class="focal-result">
          <p class="focal-label">Perkiraan Kalori Terbakar</p>
          <div class="focal-figure-row">
            <span class="focal-figure">${escapeHtml(formatNumber(data.predicted_calories, 2))}</span>
            <span class="focal-unit">kkal</span>
          </div>
          <div class="focal-meta">
            <span>Laju: <strong class="font-mono-num">${escapeHtml(formatNumber(data.calories_per_minute, 2))} kkal/menit</strong></span>
            <span>Tercatat di ${escapeHtml(storageLabel())} (<span class="font-mono-num">#${escapeHtml(historyId)}</span>)</span>
          </div>
        </div>
        <div class="app-inset stack-sm">
          <div class="status-row">
            <span class="text-sm text-muted">Kategori Intensitas</span>
            <span class="cat-badge ${intensityClass}">${escapeHtml(data.intensity_category)}</span>
          </div>
          <p class="text-sm">${escapeHtml(data.intensity_description)}</p>
        </div>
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
      refreshHealthStatus();
    } catch (err) {
      container.innerHTML = renderErrorBox('Gagal memprediksi kalori', err.message, {
        hint: err.status === 503 ? 'python ml/train_all_models.py' : '',
      });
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
    const voteRows = (data.probabilities || [])
      .map(
        (item) => `
          <div class="vote-row">
            <span><strong>${escapeHtml(item.category)}</strong></span>
            <span class="font-mono-num">${escapeHtml(formatNumber(item.percentage, 1))}%</span>
          </div>
        `
      )
      .join('');

    const rowsHtml = (data.recommendations || [])
      .map(
        (rec) => `
          <tr>
            <td class="font-mono-num text-muted col-nowrap">#${escapeHtml(rec.rank)}</td>
            <td>
              <p class="recipe-title">${escapeHtml(rec.name)}</p>
              ${rec.ingredients ? `<p class="recipe-ing">${escapeHtml(rec.ingredients)}</p>` : ''}
            </td>
            <td class="col-nowrap">
              <span class="cat-badge ${categoryBadgeClass(rec.diet_category)}">${escapeHtml(rec.diet_category)}</span>
            </td>
            <td class="col-num">${escapeHtml(formatNumber(rec.calories, 1))}</td>
            <td class="col-num">${escapeHtml(formatNumber(rec.protein, 1))}%</td>
            <td class="col-num">${escapeHtml(formatNumber(rec.carbs, 1))}%</td>
            <td class="col-num">${escapeHtml(formatNumber(rec.fat, 1))}%</td>
            <td class="col-num val-pos">${escapeHtml(formatNumber(rec.euclidean_distance, 4))}</td>
          </tr>
        `
      )
      .join('');

    return `
      <div class="section-stack">
        <div class="knn-summary-grid">
          <div class="knn-summary-cell">
            <div class="stack-sm">
              <p class="text-sm text-muted">Kategori Diet (KNN, K = <span class="font-mono-num">${escapeHtml(data.k_neighbors)}</span>)</p>
              <div>
                <span class="cat-badge cat-badge--lg ${categoryBadgeClass(data.predicted_category)}">
                  ${escapeHtml(data.predicted_category)}
                </span>
              </div>
              <p class="text-xs text-muted">
                Klasifikasi dihitung menggunakan jarak Euclidean pada 7 fitur hasil MinMaxScaler.
              </p>
            </div>
            <p class="text-xs text-muted" style="padding-top:12px;border-top:1px solid var(--line);">
              Tercatat di ${escapeHtml(storageLabel())} (<span class="font-mono-num">#${escapeHtml(historyId)}</span>)
            </p>
          </div>
          <div class="knn-summary-cell">
            <div>
              <p class="text-sm text-muted" style="margin-bottom:8px;">Proporsi Voting Tetangga Terdekat</p>
              <div class="vote-list">${voteRows || '<p class="text-xs text-muted">Tidak ada rincian voting.</p>'}</div>
            </div>
          </div>
        </div>

        <div class="app-card app-card--clipped">
          <div class="card-head">
            <div>
              <h2 class="display-heading card-title--sm">5 Rekomendasi Menu Terdekat</h2>
              <p class="card-desc">Diurutkan dari jarak Euclidean terkecil terhadap target makronutrisi Anda.</p>
            </div>
          </div>
          <div class="table-scroll">
            <table class="data-table">
              <thead>
                <tr>
                  <th scope="col">Rank</th>
                  <th scope="col">Nama Menu</th>
                  <th scope="col">Kategori</th>
                  <th scope="col" class="col-num">Kalori</th>
                  <th scope="col" class="col-num">Protein</th>
                  <th scope="col" class="col-num">Karbo</th>
                  <th scope="col" class="col-num">Lemak</th>
                  <th scope="col" class="col-num">Jarak Euclidean</th>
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
      container.innerHTML = renderErrorBox('Gagal menjalankan pencarian KNN', err.message, {
        hint: err.status === 503 ? 'python ml/train_all_models.py' : '',
      });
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
        const rawPct = Number(item.percentage);
        const pct = Number.isFinite(rawPct) ? Math.max(0, Math.min(100, rawPct)) : 0;
        const width = Math.max(2, pct);
        return `
          <div class="prob-item">
            <div class="prob-head">
              <span class="${isWinner ? '' : 'text-muted'}">${isWinner ? `<strong>${escapeHtml(item.category)}</strong>` : escapeHtml(item.category)}</span>
              <span class="font-mono-num ${isWinner ? 'val-pos' : 'text-muted'}">${escapeHtml(formatNumber(pct, 2))}%</span>
            </div>
            <div class="prob-track" role="progressbar" aria-valuenow="${escapeHtml(pct)}" aria-valuetext="${escapeHtml(formatNumber(pct, 2))}%" aria-valuemin="0" aria-valuemax="100" aria-label="Probabilitas ${escapeHtml(item.category)}">
              <div class="prob-fill ${isWinner ? 'prob-fill--winner' : ''}" style="width: ${width}%"></div>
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
                <span class="token-chip">
                  <span>${escapeHtml(t.token)}</span>
                  <span class="token-weight">${escapeHtml(formatNumber(t.tfidf, 2))}</span>
                </span>
              `
            )
            .join('')
        : '<p class="text-sm text-muted">Tidak ada kata yang cocok dengan kosakata TF-IDF. Coba gunakan nama bahan dalam bahasa Inggris.</p>';

    return `
      <div class="stack-md">
        <div class="app-inset status-row" style="flex-wrap:wrap;gap:14px;">
          <div class="stack-sm" style="gap:6px;">
            <p class="text-xs text-muted">Kategori Diet Prediksi</p>
            <div>
              <span class="cat-badge cat-badge--lg ${categoryBadgeClass(data.predicted_category)}">
                ${escapeHtml(data.predicted_category)}
              </span>
            </div>
          </div>
          <div class="nb-confidence-col">
            <p class="text-xs text-muted">Probabilitas Tertinggi</p>
            <p class="font-mono-num" style="font-size:1.5rem;font-weight:500;">${escapeHtml(formatNumber(data.confidence, 2))}%</p>
            <p class="text-xs text-muted">${escapeHtml(data.model_variant)}, ${escapeHtml(storageLabel())} <span class="font-mono-num">#${escapeHtml(historyId)}</span></p>
          </div>
        </div>

        <div class="stack-sm">
          <p class="form-legend">Probabilitas Tiap Kelas</p>
          <div class="stack-sm">${barsHtml}</div>
        </div>

        <div class="stack-sm" style="padding-top:14px;border-top:1px solid var(--line);">
          <p class="form-legend">Kata Kunci TF-IDF yang Cocok</p>
          <div class="token-list">${tokensHtml}</div>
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
      container.innerHTML = renderErrorBox('Gagal mengklasifikasi resep', err.message, {
        hint: err.status === 503 ? 'python ml/train_all_models.py' : '',
      });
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

  function renderHistoryEmptyState() {
    if (state.activeHistoryFilter) {
      const targetMenu = MODULE_TO_MENU[state.activeHistoryFilter] || 'calories';
      return `
        <div class="empty-state">
          <p class="display-heading empty-state-title">Belum ada catatan untuk modul ${escapeHtml(state.activeHistoryFilter)}</p>
          <p class="empty-state-desc">
            Filter aktif saat ini tidak memiliki baris riwayat. Jalankan prediksi di modul tersebut atau tampilkan seluruh catatan.
          </p>
          <div class="empty-state-actions">
            <button type="button" data-empty-nav="${escapeHtml(targetMenu)}" class="btn-primary">
              Buka Modul ${escapeHtml(state.activeHistoryFilter)}
            </button>
            <button type="button" data-empty-reset-filter class="btn-secondary">
              Tampilkan Semua
            </button>
          </div>
        </div>
      `;
    }

    return `
      <div class="empty-state">
        <p class="display-heading empty-state-title">Belum ada catatan riwayat</p>
        <p class="empty-state-desc">
          Riwayat masih kosong di ${escapeHtml(storageLabel())}. Jalankan prediksi pada salah satu modul di bawah untuk menyimpan hasil pertama Anda.
        </p>
        <div class="empty-state-actions">
          <button type="button" data-empty-nav="calories" class="btn-primary">Mulai Prediksi Kalori</button>
          <button type="button" data-empty-nav="knn" class="btn-secondary">Cari Menu KNN</button>
        </div>
      </div>
    `;
  }

  function setHistoryFeedback(message, variant = 'info') {
    const feedback = document.getElementById('history-feedback');
    if (!feedback) return;
    if (!message) {
      feedback.innerHTML = '';
      return;
    }
    const cls = variant === 'error' ? 'alert-box' : 'alert-box alert-box--info';
    feedback.innerHTML = `<div class="${cls}">${escapeHtml(message)}</div>`;
  }

  async function loadHistory({ preserveFeedback = false } = {}) {
    const seq = ++state.historyRequestSeq;
    const container = document.getElementById('history-content');
    if (!preserveFeedback) setHistoryFeedback('');
    container.innerHTML = `<div class="app-card--padded">${renderLoadingBox(`Mengambil riwayat dari ${storageLabel()}...`)}</div>`;

    try {
      const qs = state.activeHistoryFilter ? `?module=${encodeURIComponent(state.activeHistoryFilter)}` : '';
      const res = await apiRequest(`/api/history${qs}`);
      if (seq !== state.historyRequestSeq) return;

      updateHistoryCountsUI(res.summary);
      const rows = res.data || [];
      if (rows.length === 0) {
        container.innerHTML = renderHistoryEmptyState();
        return;
      }

      const tbodyHtml = rows
        .map(
          (row) => `
            <tr>
              <td class="font-mono-num text-muted col-nowrap">#${escapeHtml(row.id)}</td>
              <td class="font-mono-num col-nowrap">${escapeHtml(row.created_at)}</td>
              <td class="col-nowrap">
                <span class="cat-badge ${moduleBadgeClass(row.module)}">${escapeHtml(row.module)}</span>
              </td>
              <td class="col-limit">${escapeHtml(row.input_summary)}</td>
              <td><strong>${escapeHtml(row.prediction_result)}</strong></td>
              <td class="text-muted col-limit">${escapeHtml(row.extra_info || '-')}</td>
              <td class="col-nowrap" style="text-align:right;">
                <button
                  type="button"
                  data-delete-id="${escapeHtml(row.id)}"
                  aria-label="Hapus riwayat #${escapeHtml(row.id)} (${escapeHtml(row.module)})"
                  class="btn-danger"
                >Hapus</button>
              </td>
            </tr>
          `
        )
        .join('');

      container.innerHTML = `
        <table class="data-table">
          <thead>
            <tr>
              <th scope="col">ID</th>
              <th scope="col">Waktu (UTC)</th>
              <th scope="col">Modul</th>
              <th scope="col">Ringkasan Input</th>
              <th scope="col">Hasil Prediksi</th>
              <th scope="col">Catatan</th>
              <th scope="col" style="text-align:right;">Aksi</th>
            </tr>
          </thead>
          <tbody>${tbodyHtml}</tbody>
        </table>
      `;
    } catch (err) {
      if (seq !== state.historyRequestSeq) return;
      container.innerHTML = `<div class="app-card--padded">${renderErrorBox('Gagal memuat riwayat', err.message, {
        retryAction: 'history',
        retryLabel: 'Coba Muat Ulang',
      })}</div>`;
    }
  }

  async function deleteSingleHistory(recordId, triggerBtn) {
    const feedback = document.getElementById('history-feedback');
    if (triggerBtn) triggerBtn.disabled = true;
    try {
      await apiRequest(`/api/history/${recordId}`, { method: 'DELETE' });
      setHistoryFeedback(`Riwayat #${recordId} dihapus dari ${storageLabel()}.`, 'info');
      await loadHistory({ preserveFeedback: true });
      feedback?.focus();
    } catch (err) {
      if (triggerBtn) triggerBtn.disabled = false;
      setHistoryFeedback(`Gagal menghapus riwayat #${recordId}: ${err.message}`, 'error');
      feedback?.focus();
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

  function setAppShellInert(isInert) {
    const shell = document.getElementById('app-shell');
    if (shell) shell.inert = isInert;
    syncScrollLock();
  }

  function openConfirmModal(description, onConfirm) {
    state.lastFocusedElement = document.activeElement;
    state.pendingConfirmAction = onConfirm;
    document.getElementById('confirm-modal-desc').textContent = description;
    document.getElementById('confirm-modal').classList.remove('hidden');
    setAppShellInert(true);
    document.getElementById('confirm-cancel-btn').focus();
  }

  function closeConfirmModal() {
    document.getElementById('confirm-modal').classList.add('hidden');
    state.pendingConfirmAction = null;
    setAppShellInert(false);
    restoreLastFocus();
  }

  async function executeClearHistory() {
    const feedback = document.getElementById('history-feedback');
    const qs = state.activeHistoryFilter ? `?module=${encodeURIComponent(state.activeHistoryFilter)}` : '';
    try {
      const res = await apiRequest(`/api/history${qs}`, { method: 'DELETE' });
      setHistoryFeedback(`${res.deleted_count} baris riwayat dihapus dari ${storageLabel()}.`, 'info');
      await loadHistory({ preserveFeedback: true });
      feedback?.focus();
    } catch (err) {
      setHistoryFeedback(`Gagal menghapus riwayat: ${err.message}`, 'error');
      feedback?.focus();
    }
  }

  // ---- Menu 5: Evaluation Dashboard ----

  function switchEvalTab(tabKey, { animate = true, scrollTop = false } = {}) {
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

    window.FitnessEvalRenderer?.syncPipelineActiveState(tabKey);

    ['lr', 'knn', 'nb'].forEach((key) => {
      const pane = document.getElementById(`eval-pane-${key}`);
      if (pane) pane.classList.toggle('hidden', key !== tabKey);
    });

    if (scrollTop) {
      evalGroup?.scrollIntoView({ behavior: reducedMotionQuery.matches ? 'auto' : 'smooth', block: 'nearest' });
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
        window.FitnessEvalRenderer?.renderPipelineOverview(null, state.activeEvalTab);
        emptyEl.innerHTML = `
          <div class="alert-box alert-box--warn">
            <p class="alert-title">Metrik Evaluasi Belum Tersedia</p>
            <p>${escapeHtml(res.message)}</p>
            <ol class="alert-list">
              <li>Letakkan <code class="code-cmd">exercise.csv</code>, <code class="code-cmd">calories.csv</code>, dan <code class="code-cmd">RAW_recipes.csv</code> di folder <code class="code-cmd">dataset/</code>.</li>
              <li>Jalankan <code class="code-cmd">python ml/train_all_models.py</code>.</li>
              <li>Tekan tombol <strong>Coba Muat Ulang</strong> di bawah untuk menampilkan hasil dan grafik.</li>
            </ol>
            <div class="action-row">
              <button type="button" data-retry-action="metrics" class="btn-secondary">Coba Muat Ulang</button>
            </div>
          </div>
        `;
        return;
      }

      emptyEl.classList.add('hidden');
      panesEl.classList.remove('hidden');
      const parsedDate = res.metrics.generated_at ? new Date(res.metrics.generated_at) : null;
      tsEl.textContent =
        parsedDate && !Number.isNaN(parsedDate.getTime())
          ? `Dilatih: ${parsedDate.toLocaleString('id-ID')}`
          : '';
      window.FitnessEvalRenderer.renderAllPanes(res.metrics, res.status?.eval_images || {}, state.activeEvalTab);
      switchEvalTab(state.activeEvalTab, { animate: false });
    } catch (err) {
      if (seq !== state.metricsRequestSeq) return;
      window.FitnessEvalRenderer?.renderPipelineOverview(null, state.activeEvalTab);
      emptyEl.innerHTML = renderErrorBox('Gagal memuat evaluasi model', err.message, {
        retryAction: 'metrics',
        retryLabel: 'Coba Muat Ulang',
      });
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
    setAppShellInert(true);
    document.getElementById('lightbox-close-btn').focus();
  }

  function closeLightbox() {
    const img = document.getElementById('lightbox-image');
    if (img) img.removeAttribute('src');
    document.getElementById('chart-lightbox').classList.add('hidden');
    setAppShellInert(false);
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
      const retryBtn = event.target.closest('[data-retry-action="history"]');
      if (retryBtn) {
        loadHistory();
        return;
      }
      const navBtn = event.target.closest('[data-empty-nav]');
      if (navBtn) {
        switchMenu(navBtn.dataset.emptyNav);
        return;
      }
      const resetFilterBtn = event.target.closest('[data-empty-reset-filter]');
      if (resetFilterBtn) {
        setHistoryFilter('');
        return;
      }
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
    document.getElementById('eval-empty-or-error')?.addEventListener('click', (event) => {
      if (event.target.closest('[data-retry-action="metrics"]')) loadMetrics();
    });
    document.getElementById('ml-pipeline-overview')?.addEventListener('click', (event) => {
      const btn = event.target.closest('[data-pipeline-tab]');
      if (!btn) return;
      const targetTab = btn.dataset.pipelineTab;
      if (targetTab === 'lr' || targetTab === 'knn' || targetTab === 'nb') {
        switchEvalTab(targetTab, { scrollTop: true });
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
      const drawerOpen = drawerEl && !isDesktopViewport() && drawerEl.classList.contains('is-open');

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
    let resizeRaf = 0;
    window.addEventListener('resize', () => {
      if (resizeRaf) return;
      resizeRaf = requestAnimationFrame(() => {
        resizeRaf = 0;
        syncActiveTabIndicators();
      });
    });
    if (document.fonts && document.fonts.ready) {
      document.fonts.ready.then(syncActiveTabIndicators);
    }
  }

  document.addEventListener('DOMContentLoaded', () => {
    bindEvents();
    syncDrawerInert();
    syncStorageLabels();
    refreshHealthStatus();
  });
})();
