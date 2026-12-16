/* Evaluation tab renderer for Menu 5: metrics strip, tables, and charts. */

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

  function renderMetricStrip(items) {
    const colsClass = items.length === 3 ? 'md:grid-cols-3' : 'sm:grid-cols-2 lg:grid-cols-4';
    const cells = items
      .map((item, idx) => {
        const emphasis = idx === 0 ? 'bg-pine-800 text-white' : 'bg-surface text-pine-900';
        const labelCls = idx === 0 ? 'text-[#D6EBE4]' : 'text-slate-600';
        const valueCls = idx === 0 ? 'text-white' : item.accent ? 'text-spruce-700' : 'text-pine-900';
        const subCls = idx === 0 ? 'text-[#E2ECE8]' : 'text-slate-600';
        const unitHtml = item.unit
          ? ` <span class="text-sm font-sans font-medium ${idx === 0 ? 'text-[#E2ECE8]' : 'text-slate-600'}">${escapeHtml(item.unit)}</span>`
          : '';
        return `
          <div class="p-5 ${emphasis}">
            <p class="text-xs font-medium ${labelCls}">${escapeHtml(item.label)}</p>
            <p class="mt-2 font-mono text-2xl sm:text-3xl font-bold tabular-nums ${valueCls}">${escapeHtml(item.value)}${unitHtml}</p>
            <p class="mt-1.5 text-xs ${subCls}">${escapeHtml(item.subtext)}</p>
          </div>
        `;
      })
      .join('');

    return `
      <div class="grid grid-cols-1 ${colsClass} gap-px bg-line border border-line rounded-lg overflow-hidden">
        ${cells}
      </div>
    `;
  }

  function renderChartCard(title, caption, imgInfo, cacheBust) {
    if (!imgInfo || !imgInfo.exists || !isSafeEvalUrl(imgInfo.url)) {
      return `
        <div class="bg-surface border border-line rounded-lg p-5 flex flex-col justify-center">
          <h2 class="text-sm font-bold text-pine-900">${escapeHtml(title)}</h2>
          <p class="mt-2 text-xs text-slate-600">Grafik belum tersedia. Jalankan <code class="font-mono">python ml/train_all_models.py</code> untuk membuatnya.</p>
        </div>
      `;
    }
    const src = `${imgInfo.url}?v=${cacheBust}`;
    return `
      <figure class="bg-surface border border-line rounded-lg overflow-hidden flex flex-col">
        <div class="px-5 py-3 border-b border-line flex items-center justify-between gap-3">
          <div>
            <h2 class="text-sm font-bold text-pine-900">${escapeHtml(title)}</h2>
            <p class="text-xs text-slate-600">${escapeHtml(caption)}</p>
          </div>
          <button
            type="button"
            data-zoom-src="${escapeHtml(src)}"
            data-zoom-title="${escapeHtml(title)}"
            class="min-h-[44px] sm:min-h-[38px] shrink-0 px-3 py-1.5 rounded-md border border-line bg-canvas text-xs font-semibold text-slate-800 hover:bg-slate-200/70 transition-colors"
          >
            Perbesar
          </button>
        </div>
        <div class="p-4 bg-white flex items-center justify-center">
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
          <tr class="border-t border-line">
            <td class="px-4 py-2.5 text-xs font-semibold text-pine-900">${escapeHtml(item.class)}</td>
            <td class="px-4 py-2.5 text-right font-mono text-xs tabular-nums">${escapeHtml(formatNumber(item.precision, 4))}</td>
            <td class="px-4 py-2.5 text-right font-mono text-xs tabular-nums">${escapeHtml(formatNumber(item.recall, 4))}</td>
            <td class="px-4 py-2.5 text-right font-mono text-xs tabular-nums">${escapeHtml(formatNumber(item.f1_score, 4))}</td>
            <td class="px-4 py-2.5 text-right font-mono text-xs tabular-nums">${escapeHtml(item.support)}</td>
          </tr>
        `
      )
      .join('');

    const weighted = report.weighted_avg || {};
    return `
      <div class="bg-surface border border-line rounded-lg overflow-hidden">
        <div class="px-5 py-3 border-b border-line">
          <h2 class="text-sm font-bold text-pine-900">Classification Report (Split 80%:20%)</h2>
        </div>
        <div class="overflow-x-auto">
          <table class="w-full text-left border-collapse">
            <thead class="bg-canvas text-xs text-slate-700">
              <tr>
                <th scope="col" class="px-4 py-2.5 font-semibold">Kategori Diet</th>
                <th scope="col" class="px-4 py-2.5 text-right font-semibold">Precision</th>
                <th scope="col" class="px-4 py-2.5 text-right font-semibold">Recall</th>
                <th scope="col" class="px-4 py-2.5 text-right font-semibold">F1-Score</th>
                <th scope="col" class="px-4 py-2.5 text-right font-semibold">Support</th>
              </tr>
            </thead>
            <tbody>
              ${rows}
              <tr class="border-t-2 border-slate-300 bg-canvas font-semibold">
                <td class="px-4 py-2.5 text-xs text-pine-900">Weighted Avg</td>
                <td class="px-4 py-2.5 text-right font-mono text-xs tabular-nums">${escapeHtml(formatNumber(weighted.precision, 4))}</td>
                <td class="px-4 py-2.5 text-right font-mono text-xs tabular-nums">${escapeHtml(formatNumber(weighted.recall, 4))}</td>
                <td class="px-4 py-2.5 text-right font-mono text-xs tabular-nums">${escapeHtml(formatNumber(weighted.f1_score, 4))}</td>
                <td class="px-4 py-2.5 text-right font-mono text-xs tabular-nums">${escapeHtml(weighted.support)}</td>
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
          <tr class="border-t border-line ${s.Skenario === lr.exported_scenario ? 'bg-spruce-50 font-semibold' : ''}">
            <td class="px-4 py-2.5 text-xs text-pine-900">${escapeHtml(s.Skenario)}</td>
            <td class="px-4 py-2.5 text-right font-mono text-xs tabular-nums">${escapeHtml(s.train_size)} / ${escapeHtml(s.test_size)}</td>
            <td class="px-4 py-2.5 text-right font-mono text-xs tabular-nums">${escapeHtml(formatNumber(s.R2_Score, 4))}</td>
            <td class="px-4 py-2.5 text-right font-mono text-xs tabular-nums">${escapeHtml(formatNumber(s.MAE, 2))} kkal</td>
            <td class="px-4 py-2.5 text-right font-mono text-xs tabular-nums">${escapeHtml(formatNumber(s.RMSE, 2))} kkal</td>
          </tr>
        `
      )
      .join('');

    const lrCoefs = (lr.coefficients || [])
      .map(
        (c) => `
          <tr class="border-t border-line">
            <td class="px-4 py-2 text-xs font-mono text-slate-900">${escapeHtml(c.feature)}</td>
            <td class="px-4 py-2 text-right font-mono text-xs tabular-nums font-medium ${c.coefficient_std >= 0 ? 'text-spruce-700' : 'text-terracotta-700'}">${escapeHtml(formatNumber(c.coefficient_std, 4))}</td>
            <td class="px-4 py-2 text-right font-mono text-xs tabular-nums">${escapeHtml(formatNumber(c.pearson_r, 4))}</td>
          </tr>
        `
      )
      .join('');

    return `
      ${strip}
      <div class="grid grid-cols-1 xl:grid-cols-12 gap-5">
        <div class="xl:col-span-6 space-y-5">
          <div class="bg-surface border border-line rounded-lg overflow-hidden">
            <div class="px-5 py-3 border-b border-line">
              <h2 class="text-sm font-bold text-pine-900">Perbandingan 3 Skenario Split (StandardScaler Tanpa Leakage)</h2>
            </div>
            <div class="overflow-x-auto">
              <table class="w-full text-left border-collapse">
                <thead class="bg-canvas text-xs text-slate-700">
                  <tr>
                    <th scope="col" class="px-4 py-2.5 font-semibold">Skenario</th>
                    <th scope="col" class="px-4 py-2.5 text-right font-semibold">Train / Test</th>
                    <th scope="col" class="px-4 py-2.5 text-right font-semibold">R² Score</th>
                    <th scope="col" class="px-4 py-2.5 text-right font-semibold">MAE</th>
                    <th scope="col" class="px-4 py-2.5 text-right font-semibold">RMSE</th>
                  </tr>
                </thead>
                <tbody>${lrScenarios}</tbody>
              </table>
            </div>
          </div>

          <div class="bg-surface border border-line rounded-lg overflow-hidden">
            <div class="px-5 py-3 border-b border-line">
              <h2 class="text-sm font-bold text-pine-900">Koefisien Model &amp; Korelasi Pearson terhadap Calories</h2>
            </div>
            <div class="overflow-x-auto">
              <table class="w-full text-left border-collapse">
                <thead class="bg-canvas text-xs text-slate-700">
                  <tr>
                    <th scope="col" class="px-4 py-2.5 font-semibold">Fitur</th>
                    <th scope="col" class="px-4 py-2.5 text-right font-semibold">Koefisien (Scaled)</th>
                    <th scope="col" class="px-4 py-2.5 text-right font-semibold">Korelasi Pearson (r)</th>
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
          <tr class="border-t border-line ${s.Skenario === knn.exported_scenario ? 'bg-spruce-50 font-semibold' : ''}">
            <td class="px-4 py-2.5 text-xs text-pine-900">${escapeHtml(s.Skenario)}</td>
            <td class="px-4 py-2.5 text-right font-mono text-xs tabular-nums">${escapeHtml(s.train_size)} / ${escapeHtml(s.test_size)}</td>
            <td class="px-4 py-2.5 text-right font-mono text-xs tabular-nums">K = ${escapeHtml(s.best_k)}</td>
            <td class="px-4 py-2.5 text-right font-mono text-xs tabular-nums">${escapeHtml(formatNumber(s.best_accuracy * 100, 2))}%</td>
          </tr>
        `
      )
      .join('');

    const kRowsHtml = (knn.k_tuning_table || [])
      .map(
        (row) => `
          <tr class="border-t border-line ${row.K === knn.best_k ? 'bg-spruce-50 font-semibold' : ''}">
            <td class="px-4 py-2 font-mono text-xs text-pine-900">K = ${escapeHtml(row.K)}</td>
            <td class="px-4 py-2 text-right font-mono text-xs tabular-nums">${escapeHtml(formatNumber(row['80%:20%'] * 100, 2))}%</td>
            <td class="px-4 py-2 text-right font-mono text-xs tabular-nums">${escapeHtml(formatNumber(row['70%:30%'] * 100, 2))}%</td>
            <td class="px-4 py-2 text-right font-mono text-xs tabular-nums">${escapeHtml(formatNumber(row['60%:40%'] * 100, 2))}%</td>
          </tr>
        `
      )
      .join('');

    return `
      ${strip}
      <div class="grid grid-cols-1 xl:grid-cols-2 gap-5">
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

      <div class="grid grid-cols-1 xl:grid-cols-12 gap-5">
        <div class="xl:col-span-6 space-y-5">
          <div class="bg-surface border border-line rounded-lg overflow-hidden">
            <div class="px-5 py-3 border-b border-line">
              <h2 class="text-sm font-bold text-pine-900">Ringkasan 3 Skenario Split KNN</h2>
            </div>
            <div class="overflow-x-auto">
              <table class="w-full text-left border-collapse">
                <thead class="bg-canvas text-xs text-slate-700">
                  <tr>
                    <th scope="col" class="px-4 py-2.5 font-semibold">Skenario</th>
                    <th scope="col" class="px-4 py-2.5 text-right font-semibold">Train / Test</th>
                    <th scope="col" class="px-4 py-2.5 text-right font-semibold">K Terbaik</th>
                    <th scope="col" class="px-4 py-2.5 text-right font-semibold">Akurasi Tertinggi</th>
                  </tr>
                </thead>
                <tbody>${knnScenariosHtml}</tbody>
              </table>
            </div>
          </div>
          ${renderClassificationReportTable(knn.classification_report)}
        </div>

        <div class="xl:col-span-6 bg-surface border border-line rounded-lg overflow-hidden">
          <div class="px-5 py-3 border-b border-line">
            <h2 class="text-sm font-bold text-pine-900">Tabel Akurasi K = 1 s.d. 20</h2>
          </div>
          <div class="overflow-x-auto max-h-[460px] overflow-y-auto">
            <table class="w-full text-left border-collapse">
              <thead class="bg-canvas sticky top-0 text-xs text-slate-700">
                <tr>
                  <th scope="col" class="px-4 py-2.5 font-semibold">Nilai K</th>
                  <th scope="col" class="px-4 py-2.5 text-right font-semibold">80%:20%</th>
                  <th scope="col" class="px-4 py-2.5 text-right font-semibold">70%:30%</th>
                  <th scope="col" class="px-4 py-2.5 text-right font-semibold">60%:40%</th>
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
          <tr class="border-t border-line ${row.Skenario === nb.exported_scenario && row['Varian NB'] === nb.best_variant ? 'bg-spruce-50 font-semibold' : ''}">
            <td class="px-4 py-2.5 text-xs text-pine-900">${escapeHtml(row.Skenario)}</td>
            <td class="px-4 py-2.5 text-xs font-mono text-slate-900">${escapeHtml(row['Varian NB'])}</td>
            <td class="px-4 py-2.5 text-right font-mono text-xs tabular-nums">${escapeHtml(formatNumber(row.Akurasi * 100, 2))}%</td>
            <td class="px-4 py-2.5 text-right font-mono text-xs tabular-nums">${escapeHtml(formatNumber((row.Precision || 0) * 100, 2))}%</td>
            <td class="px-4 py-2.5 text-right font-mono text-xs tabular-nums">${escapeHtml(formatNumber((row.Recall || 0) * 100, 2))}%</td>
            <td class="px-4 py-2.5 text-right font-mono text-xs tabular-nums">${escapeHtml(formatNumber((row.F1_Score || 0) * 100, 2))}%</td>
          </tr>
        `
      )
      .join('');

    return `
      ${strip}
      <div class="grid grid-cols-1 xl:grid-cols-2 gap-5">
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

      <div class="grid grid-cols-1 xl:grid-cols-12 gap-5">
        <div class="xl:col-span-7 bg-surface border border-line rounded-lg overflow-hidden">
          <div class="px-5 py-3 border-b border-line">
            <h2 class="text-sm font-bold text-pine-900">Eksperimen 3 Skenario Split x 3 Varian Naive Bayes</h2>
          </div>
          <div class="overflow-x-auto">
            <table class="w-full text-left border-collapse">
              <thead class="bg-canvas text-xs text-slate-700">
                <tr>
                  <th scope="col" class="px-4 py-2.5 font-semibold">Skenario</th>
                  <th scope="col" class="px-4 py-2.5 font-semibold">Varian NB</th>
                  <th scope="col" class="px-4 py-2.5 text-right font-semibold">Akurasi</th>
                  <th scope="col" class="px-4 py-2.5 text-right font-semibold">Precision</th>
                  <th scope="col" class="px-4 py-2.5 text-right font-semibold">Recall</th>
                  <th scope="col" class="px-4 py-2.5 text-right font-semibold">F1-Score</th>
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
    renderAllPanes(metrics, evalImages) {
      const cacheBust = encodeURIComponent(metrics.generated_at || Date.now());
      const ds = metrics.dataset_summary || {};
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
