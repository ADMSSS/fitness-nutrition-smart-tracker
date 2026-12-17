/* Evaluation tab renderer for Menu 5: taste-skill linen-harbour metrics strip, tables, and charts. */

(() => {
  'use strict';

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

  function isSafeEvalUrl(url) {
    return typeof url === 'string' && /^(?:\/static\/eval\/|eval\/)[A-Za-z0-9._-]+\.png$/.test(url);
  }

  let archDiagramInstance = null;
  let archMountTimer = null;

  function buildArchDiagramSpec(metrics) {
    const ds = metrics?.dataset_summary || {};
    const lr = metrics?.linear_regression || {};
    const knn = metrics?.knn || {};
    const nb = metrics?.naive_bayes || {};
    const calRows = ds.calories_rows ? `${Number(ds.calories_rows).toLocaleString('id-ID')} sesi` : '15.000 sesi';
    const recRows = ds.recipes_rows ? `${Number(ds.recipes_rows).toLocaleString('id-ID')} resep` : '5.000 resep';
    const lrR2 = lr.best_metrics?.r2_score != null ? `R² ${formatNumber(lr.best_metrics.r2_score, 4)}` : 'Regresi kkal';
    const knnSub =
      knn.best_k != null && knn.accuracy_80_20 != null
        ? `K=${knn.best_k} · ${formatNumber(knn.accuracy_80_20 * 100, 1)}%`
        : 'Klasifikasi & Top-5';
    const nbSub =
      nb.best_metrics?.accuracy != null
        ? `${nb.best_variant || 'Naive Bayes'} · ${formatNumber(nb.best_metrics.accuracy * 100, 1)}%`
        : 'TF-IDF 3.000';

    return {
      layout: 'bowtie',
      ground: 'dots glow',
      size: 'band',
      motion: { cycle: 3.4 },
      alt: 'Diagram arsitektur aliran dataset exercise.csv, calories.csv, dan RAW_recipes.csv melalui Pipeline ML bebas leakage menuju Linear Regression, KNN, dan Naive Bayes.',
      sources: [
        { id: 'src-ex', label: 'exercise.csv', icon: 'ui:activity', sub: calRows },
        { id: 'src-cal', label: 'calories.csv', icon: 'ui:flame', sub: 'Target kalori' },
        { id: 'src-food', label: 'RAW_recipes.csv', icon: 'ui:database', sub: recRows },
      ],
      core: {
        id: 'core',
        label: 'Pipeline ML',
        icon: 'ui:cpu',
        kind: 'core-pill',
      },
      targets: [
        { id: 'lr', label: 'Linear Regression', icon: 'ui:trending-up', sub: lrR2, done: true },
        { id: 'knn', label: 'KNN Nutrisi', icon: 'ui:git-branch', sub: knnSub, done: true },
        { id: 'nb', label: 'Naive Bayes', icon: 'ui:file-text', sub: nbSub, done: true },
      ],
    };
  }

  function mountArchitectureDiagram(metrics) {
    const el = document.getElementById('ml-arch-diagram');
    if (!el) return;
    if (archMountTimer) {
      clearTimeout(archMountTimer);
      archMountTimer = null;
    }
    const spec = buildArchDiagramSpec(metrics);
    const tryMount = (attempt = 0) => {
      if (window.TPDiagram && typeof window.TPDiagram.mount === 'function') {
        if (archDiagramInstance && typeof archDiagramInstance.destroy === 'function') {
          archDiagramInstance.destroy();
          archDiagramInstance = null;
        }
        archDiagramInstance = window.TPDiagram.mount(el, spec);
        return;
      }
      if (attempt < 40) {
        archMountTimer = setTimeout(() => tryMount(attempt + 1), 80);
      } else {
        el.innerHTML =
          '<div class="p-6 text-xs text-muted">Alur data: exercise.csv + calories.csv + RAW_recipes.csv &rarr; Pipeline ML &rarr; Linear Regression, KNN Nutrisi, Naive Bayes.</div>';
      }
    };
    tryMount(0);
  }

  function renderMetricStrip(items) {
    const colsClass = items.length === 3 ? 'md:grid-cols-3' : 'sm:grid-cols-2 lg:grid-cols-4';
    const cells = items
      .map((item, idx) => {
        const emphasis = idx === 0 ? 'surface-deep text-linen' : 'bg-card text-ink';
        const labelCls = idx === 0 ? 'text-muted-inv' : 'text-muted';
        const valueCls = idx === 0 ? 'text-linen' : item.accent ? 'text-harbour-700' : 'text-ink';
        const subCls = idx === 0 ? 'text-muted-inv' : 'text-muted';
        const hasRoll = idx === 0 && typeof item.rollValue === 'number' && Number.isFinite(item.rollValue);
        const valueMarkup = hasRoll
          ? `<span class="sr-only">${escapeHtml(item.value)}</span><span aria-hidden="true" data-roll-value="${escapeHtml(item.rollValue)}" data-roll-digits="${escapeHtml(item.rollDigits ?? 2)}" data-roll-suffix="${escapeHtml(item.rollSuffix || '')}">${escapeHtml(item.value)}</span>`
          : `<span>${escapeHtml(item.value)}</span>`;
        const unitHtml = item.unit
          ? ` <span class="text-sm font-sans font-normal ${idx === 0 ? 'text-muted-inv' : 'text-muted'}">${escapeHtml(item.unit)}</span>`
          : '';
        return `
          <div class="p-6 ${emphasis}">
            <p class="text-[13px] font-medium ${labelCls}">${escapeHtml(item.label)}</p>
            <p class="mt-2.5 font-mono text-2xl sm:text-[30px] leading-none font-medium tabular-nums ${valueCls}">${valueMarkup}${unitHtml}</p>
            <p class="mt-2.5 text-[13px] ${subCls}">${escapeHtml(item.subtext)}</p>
          </div>
        `;
      })
      .join('');

    return `
      <div class="grid grid-cols-1 ${colsClass} gap-px bg-hairline border border-hairline rounded-2xl overflow-hidden">
        ${cells}
      </div>
    `;
  }

  function renderChartCard(title, caption, imgInfo, cacheBust) {
    if (!imgInfo || !imgInfo.exists || !isSafeEvalUrl(imgInfo.url)) {
      return `
        <div class="app-card p-6 flex flex-col justify-center">
          <h2 class="display-heading text-base text-ink">${escapeHtml(title)}</h2>
          <p class="mt-2 text-[13px] text-muted">Grafik belum tersedia. Jalankan <code class="font-mono">python ml/train_all_models.py</code> untuk membuatnya.</p>
        </div>
      `;
    }
    const src = `${imgInfo.url}?v=${cacheBust}`;
    return `
      <figure class="app-card chart-card overflow-hidden flex flex-col">
        <div class="px-6 py-4 border-b border-hairline flex items-center justify-between gap-3">
          <div>
            <h2 class="display-heading text-base text-ink">${escapeHtml(title)}</h2>
            <p class="text-[13px] text-muted mt-0.5">${escapeHtml(caption)}</p>
          </div>
          <button
            type="button"
            data-zoom-src="${escapeHtml(src)}"
            data-zoom-title="${escapeHtml(title)}"
            class="btn-preset min-h-[44px] sm:min-h-[38px] shrink-0 px-3.5 py-1.5 text-[13px]"
          >
            Perbesar
          </button>
        </div>
        <div class="m-zoom p-5 bg-card flex items-center justify-center">
          <img
            src="${escapeHtml(src)}"
            alt="${escapeHtml(title)}"
            width="900"
            height="620"
            class="w-full h-auto max-h-[380px] object-contain"
          />
        </div>
      </figure>
    `;
  }

  function renderClassificationReportTable(report) {
    if (!report || !Array.isArray(report.per_class)) return '';
    const rows = report.per_class
      .map(
        (item) => `
          <tr class="border-t border-hairline">
            <td class="px-5 py-3 text-[13px] font-medium text-ink">${escapeHtml(item.class)}</td>
            <td class="px-5 py-3 text-right font-mono text-[13px] tabular-nums">${escapeHtml(formatNumber(item.precision, 4))}</td>
            <td class="px-5 py-3 text-right font-mono text-[13px] tabular-nums">${escapeHtml(formatNumber(item.recall, 4))}</td>
            <td class="px-5 py-3 text-right font-mono text-[13px] tabular-nums">${escapeHtml(formatNumber(item.f1_score, 4))}</td>
            <td class="px-5 py-3 text-right font-mono text-[13px] tabular-nums">${escapeHtml(item.support)}</td>
          </tr>
        `
      )
      .join('');

    const weighted = report.weighted_avg || {};
    return `
      <div class="app-card overflow-hidden">
        <div class="px-6 py-4 border-b border-hairline">
          <h2 class="display-heading text-base text-ink">Classification Report (Split 80%:20%)</h2>
        </div>
        <div class="overflow-x-auto">
          <table class="w-full text-left border-collapse">
            <thead class="bg-linen text-[13px] text-muted">
              <tr>
                <th scope="col" class="px-5 py-3 font-medium">Kategori Diet</th>
                <th scope="col" class="px-5 py-3 text-right font-medium">Precision</th>
                <th scope="col" class="px-5 py-3 text-right font-medium">Recall</th>
                <th scope="col" class="px-5 py-3 text-right font-medium">F1-Score</th>
                <th scope="col" class="px-5 py-3 text-right font-medium">Support</th>
              </tr>
            </thead>
            <tbody>
              ${rows}
              <tr class="border-t border-hairline bg-linen font-medium">
                <td class="px-5 py-3 text-[13px] text-ink">Weighted Avg</td>
                <td class="px-5 py-3 text-right font-mono text-[13px] tabular-nums">${escapeHtml(formatNumber(weighted.precision, 4))}</td>
                <td class="px-5 py-3 text-right font-mono text-[13px] tabular-nums">${escapeHtml(formatNumber(weighted.recall, 4))}</td>
                <td class="px-5 py-3 text-right font-mono text-[13px] tabular-nums">${escapeHtml(formatNumber(weighted.f1_score, 4))}</td>
                <td class="px-5 py-3 text-right font-mono text-[13px] tabular-nums">${escapeHtml(weighted.support)}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    `;
  }

  function renderLinearRegressionPane(lr, ds, evalImages, cacheBust) {
    const strip = renderMetricStrip([
      {
        label: 'R² Score (Split 80%:20%)',
        value: formatNumber(lr.best_metrics?.r2_score, 4),
        rollValue: Number(lr.best_metrics?.r2_score),
        rollDigits: 4,
        subtext: `Total ${ds.calories_rows ?? lr.total_rows ?? '-'} sampel latihan`,
      },
      {
        label: 'MAE (Mean Absolute Error)',
        value: formatNumber(lr.best_metrics?.mae, 2),
        unit: 'kkal',
        subtext: 'Rata-rata selisih absolut prediksi',
        accent: true,
      },
      {
        label: 'RMSE (Root Mean Squared Error)',
        value: formatNumber(lr.best_metrics?.rmse, 2),
        unit: 'kkal',
        subtext: `Intercept b0 = ${formatNumber(lr.intercept, 2)}`,
      },
    ]);

    const lrScenarios = (lr.scenarios || [])
      .map(
        (s) => `
          <tr class="border-t border-hairline ${s.Skenario === lr.exported_scenario ? 'bg-harbour-50 font-medium' : ''}">
            <td class="px-4 py-3 text-[13px] text-ink whitespace-nowrap">${escapeHtml(s.Skenario)}</td>
            <td class="px-4 py-3 text-right font-mono text-[13px] tabular-nums whitespace-nowrap">${escapeHtml(s.train_size)} / ${escapeHtml(s.test_size)}</td>
            <td class="px-4 py-3 text-right font-mono text-[13px] tabular-nums whitespace-nowrap">${escapeHtml(formatNumber(s.R2_Score, 4))}</td>
            <td class="px-4 py-3 text-right font-mono text-[13px] tabular-nums whitespace-nowrap">${escapeHtml(formatNumber(s.MAE, 2))}&nbsp;kkal</td>
            <td class="px-4 py-3 text-right font-mono text-[13px] tabular-nums whitespace-nowrap">${escapeHtml(formatNumber(s.RMSE, 2))}&nbsp;kkal</td>
          </tr>
        `
      )
      .join('');

    const lrCoefs = (lr.coefficients || [])
      .map(
        (c) => `
          <tr class="border-t border-hairline">
            <td class="px-5 py-2.5 text-[13px] font-mono text-ink">${escapeHtml(c.feature)}</td>
            <td class="px-5 py-2.5 text-right font-mono text-[13px] tabular-nums font-medium ${c.coefficient_std >= 0 ? 'text-positive-700' : 'text-negative-700'}">${escapeHtml(formatNumber(c.coefficient_std, 4))}</td>
            <td class="px-5 py-2.5 text-right font-mono text-[13px] tabular-nums">${escapeHtml(formatNumber(c.pearson_r, 4))}</td>
          </tr>
        `
      )
      .join('');

    return `
      ${strip}
      <div class="grid grid-cols-1 xl:grid-cols-12 gap-6">
        <div class="xl:col-span-6 space-y-6">
          <div class="app-card overflow-hidden">
            <div class="px-6 py-4 border-b border-hairline">
              <h2 class="display-heading text-base text-ink">Perbandingan 3 Skenario Split (StandardScaler Tanpa Leakage)</h2>
            </div>
            <div class="overflow-x-auto">
              <table class="w-full text-left border-collapse">
                <thead class="bg-linen text-[13px] text-muted">
                  <tr>
                    <th scope="col" class="px-4 py-3 font-medium whitespace-nowrap">Skenario</th>
                    <th scope="col" class="px-4 py-3 text-right font-medium whitespace-nowrap">Train / Test</th>
                    <th scope="col" class="px-4 py-3 text-right font-medium whitespace-nowrap">R² Score</th>
                    <th scope="col" class="px-4 py-3 text-right font-medium whitespace-nowrap">MAE</th>
                    <th scope="col" class="px-4 py-3 text-right font-medium whitespace-nowrap">RMSE</th>
                  </tr>
                </thead>
                <tbody>${lrScenarios}</tbody>
              </table>
            </div>
          </div>

          <div class="app-card overflow-hidden">
            <div class="px-6 py-4 border-b border-hairline">
              <h2 class="display-heading text-base text-ink">Koefisien Model &amp; Korelasi Pearson terhadap Calories</h2>
            </div>
            <div class="overflow-x-auto">
              <table class="w-full text-left border-collapse">
                <thead class="bg-linen text-[13px] text-muted">
                  <tr>
                    <th scope="col" class="px-5 py-3 font-medium">Fitur</th>
                    <th scope="col" class="px-5 py-3 text-right font-medium">Koefisien (Scaled)</th>
                    <th scope="col" class="px-5 py-3 text-right font-medium">Korelasi Pearson (r)</th>
                  </tr>
                </thead>
                <tbody>${lrCoefs}</tbody>
              </table>
            </div>
          </div>
        </div>

        <div class="xl:col-span-6">
          ${renderChartCard(
            'Actual vs Predicted Calories (Split 80%:20%)',
            'Sebaran prediksi terhadap garis ideal y = x pada data uji.',
            evalImages.lr_actual_vs_pred,
            cacheBust
          )}
        </div>
      </div>
    `;
  }

  function renderKNNPane(knn, ds, evalImages, cacheBust) {
    const strip = renderMetricStrip([
      {
        label: 'Akurasi Terbaik (80%:20%)',
        value: `${formatNumber((knn.accuracy_80_20 || 0) * 100, 2)}%`,
        rollValue: Number((knn.accuracy_80_20 || 0) * 100),
        rollDigits: 2,
        rollSuffix: '%',
        subtext: `${ds.recipes_rows ?? '-'} sampel resep Food.com`,
      },
      {
        label: 'Nilai K Optimal',
        value: `K = ${knn.best_k ?? '-'}`,
        subtext: 'Rentang uji K = 1 s.d. 20 (Euclidean)',
        accent: true,
      },
      {
        label: 'Precision (Weighted)',
        value: `${formatNumber((knn.best_metrics?.precision_weighted || 0) * 100, 2)}%`,
        subtext: 'MinMaxScaler di-fit pada data latih',
      },
      {
        label: 'F1-Score (Weighted)',
        value: `${formatNumber((knn.best_metrics?.f1_weighted || 0) * 100, 2)}%`,
        subtext: '4 kategori profil nutrisi',
      },
    ]);

    const knnScenariosHtml = (knn.scenarios || [])
      .map(
        (s) => `
          <tr class="border-t border-hairline ${s.Skenario === knn.exported_scenario ? 'bg-harbour-50 font-medium' : ''}">
            <td class="px-4 py-3 text-[13px] text-ink whitespace-nowrap">${escapeHtml(s.Skenario)}</td>
            <td class="px-4 py-3 text-right font-mono text-[13px] tabular-nums whitespace-nowrap">${escapeHtml(s.train_size)} / ${escapeHtml(s.test_size)}</td>
            <td class="px-4 py-3 text-right font-mono text-[13px] tabular-nums whitespace-nowrap">K&nbsp;=&nbsp;${escapeHtml(s.best_k)}</td>
            <td class="px-4 py-3 text-right font-mono text-[13px] tabular-nums whitespace-nowrap">${escapeHtml(formatNumber(s.best_accuracy * 100, 2))}%</td>
          </tr>
        `
      )
      .join('');

    const kRowsHtml = (knn.k_tuning_table || [])
      .map(
        (row) => `
          <tr class="border-t border-hairline ${row.K === knn.best_k ? 'bg-harbour-50 font-medium' : ''}">
            <td class="px-5 py-2.5 font-mono text-[13px] text-ink">K = ${escapeHtml(row.K)}</td>
            <td class="px-5 py-2.5 text-right font-mono text-[13px] tabular-nums">${escapeHtml(formatNumber(row['80%:20%'] * 100, 2))}%</td>
            <td class="px-5 py-2.5 text-right font-mono text-[13px] tabular-nums">${escapeHtml(formatNumber(row['70%:30%'] * 100, 2))}%</td>
            <td class="px-5 py-2.5 text-right font-mono text-[13px] tabular-nums">${escapeHtml(formatNumber(row['60%:40%'] * 100, 2))}%</td>
          </tr>
        `
      )
      .join('');

    return `
      ${strip}
      <div class="grid grid-cols-1 xl:grid-cols-2 gap-6">
        ${renderChartCard(
          'Kurva Tuning Nilai K (K = 1 s.d. 20)',
          'Perbandingan akurasi tiga skenario split pada variasi jumlah tetangga.',
          evalImages.knn_k_tuning,
          cacheBust
        )}
        ${renderChartCard(
          `Confusion Matrix KNN (K = ${knn.best_k})`,
          'Distribusi prediksi benar dan kesalahan klasifikasi per kategori diet.',
          evalImages.knn_cm,
          cacheBust
        )}
      </div>

      <div class="grid grid-cols-1 xl:grid-cols-12 gap-6">
        <div class="xl:col-span-6 space-y-6">
          <div class="app-card overflow-hidden">
            <div class="px-6 py-4 border-b border-hairline">
              <h2 class="display-heading text-base text-ink">Ringkasan 3 Skenario Split KNN</h2>
            </div>
            <div class="overflow-x-auto">
              <table class="w-full text-left border-collapse">
                <thead class="bg-linen text-[13px] text-muted">
                  <tr>
                    <th scope="col" class="px-4 py-3 font-medium whitespace-nowrap">Skenario</th>
                    <th scope="col" class="px-4 py-3 text-right font-medium whitespace-nowrap">Train / Test</th>
                    <th scope="col" class="px-4 py-3 text-right font-medium whitespace-nowrap">K Terbaik</th>
                    <th scope="col" class="px-4 py-3 text-right font-medium whitespace-nowrap">Akurasi Tertinggi</th>
                  </tr>
                </thead>
                <tbody>${knnScenariosHtml}</tbody>
              </table>
            </div>
          </div>
          ${renderClassificationReportTable(knn.classification_report)}
        </div>

        <div class="xl:col-span-6 app-card overflow-hidden">
          <div class="px-6 py-4 border-b border-hairline">
            <h2 class="display-heading text-base text-ink">Tabel Akurasi K = 1 s.d. 20</h2>
          </div>
          <div class="overflow-x-auto max-h-[460px] overflow-y-auto">
            <table class="w-full text-left border-collapse">
              <thead class="bg-linen sticky top-0 text-[13px] text-muted">
                <tr>
                  <th scope="col" class="px-5 py-3 font-medium">Nilai K</th>
                  <th scope="col" class="px-5 py-3 text-right font-medium">80%:20%</th>
                  <th scope="col" class="px-5 py-3 text-right font-medium">70%:30%</th>
                  <th scope="col" class="px-5 py-3 text-right font-medium">60%:40%</th>
                </tr>
              </thead>
              <tbody>${kRowsHtml}</tbody>
            </table>
          </div>
        </div>
      </div>
    `;
  }

  function renderNaiveBayesPane(nb, evalImages, cacheBust) {
    const strip = renderMetricStrip([
      {
        label: `Akurasi (${nb.best_variant || 'Naive Bayes'})`,
        value: `${formatNumber((nb.best_metrics?.accuracy || 0) * 100, 2)}%`,
        rollValue: Number((nb.best_metrics?.accuracy || 0) * 100),
        rollDigits: 2,
        rollSuffix: '%',
        subtext: `Split ekspor: ${nb.exported_scenario || '80%:20%'}`,
      },
      {
        label: 'Precision (Weighted)',
        value: `${formatNumber((nb.best_metrics?.precision_weighted || 0) * 100, 2)}%`,
        subtext: 'TF-IDF maks 3.000 fitur',
        accent: true,
      },
      {
        label: 'Recall (Weighted)',
        value: `${formatNumber((nb.best_metrics?.recall_weighted || 0) * 100, 2)}%`,
        subtext: 'Fitur teks nama dan bahan',
      },
      {
        label: 'F1-Score (Weighted)',
        value: `${formatNumber((nb.best_metrics?.f1_weighted || 0) * 100, 2)}%`,
        subtext: 'Varian tertinggi di 80%:20%',
      },
    ]);

    const nbCompRows = (nb.comparison_table || [])
      .map(
        (row) => `
          <tr class="border-t border-hairline ${row.Skenario === nb.exported_scenario && row['Varian NB'] === nb.best_variant ? 'bg-harbour-50 font-medium' : ''}">
            <td class="px-5 py-3 text-[13px] text-ink">${escapeHtml(row.Skenario)}</td>
            <td class="px-5 py-3 text-[13px] font-mono text-ink">${escapeHtml(row['Varian NB'])}</td>
            <td class="px-5 py-3 text-right font-mono text-[13px] tabular-nums">${escapeHtml(formatNumber(row.Akurasi * 100, 2))}%</td>
            <td class="px-5 py-3 text-right font-mono text-[13px] tabular-nums">${escapeHtml(formatNumber((row.Precision || 0) * 100, 2))}%</td>
            <td class="px-5 py-3 text-right font-mono text-[13px] tabular-nums">${escapeHtml(formatNumber((row.Recall || 0) * 100, 2))}%</td>
            <td class="px-5 py-3 text-right font-mono text-[13px] tabular-nums">${escapeHtml(formatNumber((row.F1_Score || 0) * 100, 2))}%</td>
          </tr>
        `
      )
      .join('');

    return `
      ${strip}
      <div class="grid grid-cols-1 xl:grid-cols-2 gap-6">
        ${renderChartCard(
          'Perbandingan 3 Varian Naive Bayes (3 Skenario)',
          'Akurasi MultinomialNB, ComplementNB, dan BernoulliNB pada 80:20, 70:30, dan 60:40.',
          evalImages.nb_comparison,
          cacheBust
        )}
        ${renderChartCard(
          `Confusion Matrix ${nb.best_variant || 'Naive Bayes'} (80%:20%)`,
          'Evaluasi prediksi kategori diet dari teks bahan resep.',
          evalImages.nb_cm,
          cacheBust
        )}
      </div>

      <div class="grid grid-cols-1 xl:grid-cols-12 gap-6">
        <div class="xl:col-span-7 app-card overflow-hidden">
          <div class="px-6 py-4 border-b border-hairline">
            <h2 class="display-heading text-base text-ink">Eksperimen 3 Skenario Split x 3 Varian Naive Bayes</h2>
          </div>
          <div class="overflow-x-auto">
            <table class="w-full text-left border-collapse">
              <thead class="bg-linen text-[13px] text-muted">
                <tr>
                  <th scope="col" class="px-5 py-3 font-medium">Skenario</th>
                  <th scope="col" class="px-5 py-3 font-medium">Varian NB</th>
                  <th scope="col" class="px-5 py-3 text-right font-medium">Akurasi</th>
                  <th scope="col" class="px-5 py-3 text-right font-medium">Precision</th>
                  <th scope="col" class="px-5 py-3 text-right font-medium">Recall</th>
                  <th scope="col" class="px-5 py-3 text-right font-medium">F1-Score</th>
                </tr>
              </thead>
              <tbody>${nbCompRows}</tbody>
            </table>
          </div>
        </div>
        <div class="xl:col-span-5">
          ${renderClassificationReportTable(nb.classification_report)}
        </div>
      </div>
    `;
  }

  window.FitnessEvalRenderer = {
    mountArchitectureDiagram,
    renderAllPanes(metrics, evalImages) {
      const cacheBust = encodeURIComponent(metrics.generated_at || Date.now());
      const ds = metrics.dataset_summary || {};
      mountArchitectureDiagram(metrics);
      document.getElementById('eval-pane-lr').innerHTML = renderLinearRegressionPane(
        metrics.linear_regression || {},
        ds,
        evalImages,
        cacheBust
      );
      document.getElementById('eval-pane-knn').innerHTML = renderKNNPane(
        metrics.knn || {},
        ds,
        evalImages,
        cacheBust
      );
      document.getElementById('eval-pane-nb').innerHTML = renderNaiveBayesPane(
        metrics.naive_bayes || {},
        evalImages,
        cacheBust
      );
    },
  };
})();
