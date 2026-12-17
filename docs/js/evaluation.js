/* Evaluation renderer for Menu 5: metrics strip, comparison tables, static Matplotlib charts,
 * and keyboard-accessible pipeline overview following DESIGN.md.
 */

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

  function renderPipelineOverview(metrics, activeTab = 'lr') {
    const container = document.getElementById('ml-pipeline-overview');
    if (!container) return;

    const ds = metrics?.dataset_summary || {};
    const lr = metrics?.linear_regression || {};
    const knn = metrics?.knn || {};
    const nb = metrics?.naive_bayes || {};

    const calRows = ds.calories_rows
      ? `${Number(ds.calories_rows).toLocaleString('id-ID')} baris gabungan (User_ID)`
      : 'Data sesi latihan dan kalori';
    const recRows = ds.recipes_rows
      ? `${Number(ds.recipes_rows).toLocaleString('id-ID')} sampel resep bersih`
      : 'Data resep dan profil makronutrisi';

    const lrMetric =
      lr.best_metrics?.r2_score != null ? `R² ${formatNumber(lr.best_metrics.r2_score, 4)}` : 'Regresi kkal';
    const knnMetric =
      knn.best_k != null && knn.accuracy_80_20 != null
        ? `K=${knn.best_k}, ${formatNumber(knn.accuracy_80_20 * 100, 1)}%`
        : 'Klasifikasi & Top-5';
    const nbMetric =
      nb.best_metrics?.accuracy != null
        ? `${formatNumber(nb.best_metrics.accuracy * 100, 1)}%`
        : 'TF-IDF 3.000';

    const models = [
      { id: 'lr', name: 'Linear Regression', detail: 'Prediksi kalori terbakar', metric: lrMetric },
      { id: 'knn', name: 'K-Nearest Neighbors', detail: 'Kategori diet & 5 menu terdekat', metric: knnMetric },
      { id: 'nb', name: 'Naive Bayes', detail: nb.best_variant || 'Klasifikasi teks bahan', metric: nbMetric },
    ];

    const modelButtons = models
      .map(
        (item) => `
          <button
            type="button"
            class="pipeline-model-btn"
            data-pipeline-tab="${escapeHtml(item.id)}"
            aria-pressed="${item.id === activeTab ? 'true' : 'false'}"
          >
            <span>
              <span class="pipeline-item-name" style="display:block;">${escapeHtml(item.name)}</span>
              <span class="pipeline-item-meta" style="display:block;">${escapeHtml(item.detail)}</span>
            </span>
            <span class="pipeline-model-metric">${escapeHtml(item.metric)}</span>
          </button>
        `
      )
      .join('');

    container.innerHTML = `
      <div class="pipeline-stage">
        <p class="pipeline-stage-label">1. Sumber Dataset</p>
        <div class="pipeline-item">
          <p class="pipeline-item-name">exercise.csv + calories.csv</p>
          <p class="pipeline-item-meta">${escapeHtml(calRows)}</p>
        </div>
        <div class="pipeline-item">
          <p class="pipeline-item-name">RAW_recipes.csv (Food.com)</p>
          <p class="pipeline-item-meta">${escapeHtml(recRows)}</p>
        </div>
      </div>

      <div class="pipeline-stage">
        <p class="pipeline-stage-label">2. Prapemrosesan Tanpa Leakage</p>
        <div class="pipeline-core">
          <p class="pipeline-item-name">Eksperimen 3 Skenario Split</p>
          <ul class="pipeline-core-list">
            <li>Pembagian latih dan uji: 80:20, 70:30, dan 60:40.</li>
            <li>StandardScaler dan MinMaxScaler hanya di-fit pada data latih.</li>
            <li>TF-IDF maksimal 3.000 fitur hanya di-fit pada data latih.</li>
          </ul>
        </div>
      </div>

      <div class="pipeline-stage">
        <p class="pipeline-stage-label">3. Pilih Evaluasi Model</p>
        ${modelButtons}
      </div>
    `;
  }

  function syncPipelineActiveState(activeTab) {
    document.querySelectorAll('[data-pipeline-tab]').forEach((btn) => {
      btn.setAttribute('aria-pressed', String(btn.dataset.pipelineTab === activeTab));
    });
  }

  function renderMetricStrip(items) {
    const modClass = items.length === 3 ? 'metric-strip--3' : 'metric-strip--4';
    const cells = items
      .map((item, idx) => {
        const cellClass = idx === 0 ? 'metric-cell metric-cell--lead' : 'metric-cell';
        const valClass = idx !== 0 && item.accent ? 'metric-value metric-value--accent' : 'metric-value';
        const unitHtml = item.unit ? ` <span class="metric-unit">${escapeHtml(item.unit)}</span>` : '';
        return `
          <div class="${cellClass}">
            <p class="metric-label">${escapeHtml(item.label)}</p>
            <p class="${valClass}">${escapeHtml(item.value)}${unitHtml}</p>
            <p class="metric-sub">${escapeHtml(item.subtext)}</p>
          </div>
        `;
      })
      .join('');

    return `<div class="metric-strip ${modClass}">${cells}</div>`;
  }

  function renderChartCard(title, caption, imgInfo, cacheBust) {
    if (!imgInfo || !imgInfo.exists || !isSafeEvalUrl(imgInfo.url)) {
      return `
        <div class="app-card app-card--padded stack-sm">
          <h2 class="display-heading card-title--sm">${escapeHtml(title)}</h2>
          <p class="text-sm text-muted">
            Grafik belum tersedia. Jalankan <code class="code-cmd">python ml/train_all_models.py</code> untuk membuatnya.
          </p>
        </div>
      `;
    }
    const src = `${imgInfo.url}?v=${cacheBust}`;
    return `
      <figure class="app-card app-card--clipped">
        <figcaption class="card-head">
          <div>
            <h2 class="display-heading card-title--sm">${escapeHtml(title)}</h2>
            <p class="card-desc">${escapeHtml(caption)}</p>
          </div>
          <button
            type="button"
            data-zoom-src="${escapeHtml(src)}"
            data-zoom-title="${escapeHtml(title)}"
            aria-label="Perbesar grafik ${escapeHtml(title)}"
            class="btn-preset"
          >
            Perbesar
          </button>
        </figcaption>
        <div class="chart-body">
          <img
            src="${escapeHtml(src)}"
            alt="${escapeHtml(title)}"
            width="900"
            height="620"
            class="chart-img"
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
          <tr>
            <td><strong>${escapeHtml(item.class)}</strong></td>
            <td class="col-num">${escapeHtml(formatNumber(item.precision, 4))}</td>
            <td class="col-num">${escapeHtml(formatNumber(item.recall, 4))}</td>
            <td class="col-num">${escapeHtml(formatNumber(item.f1_score, 4))}</td>
            <td class="col-num">${escapeHtml(item.support)}</td>
          </tr>
        `
      )
      .join('');

    const weighted = report.weighted_avg || {};
    return `
      <div class="app-card app-card--clipped">
        <div class="card-head">
          <h2 class="display-heading card-title--sm">Classification Report (Split 80%:20%)</h2>
        </div>
        <div class="table-scroll">
          <table class="data-table">
            <thead>
              <tr>
                <th scope="col">Kategori Diet</th>
                <th scope="col" class="col-num">Precision</th>
                <th scope="col" class="col-num">Recall</th>
                <th scope="col" class="col-num">F1-Score</th>
                <th scope="col" class="col-num">Support</th>
              </tr>
            </thead>
            <tbody>
              ${rows}
              <tr class="is-summary">
                <td>Weighted Avg</td>
                <td class="col-num">${escapeHtml(formatNumber(weighted.precision, 4))}</td>
                <td class="col-num">${escapeHtml(formatNumber(weighted.recall, 4))}</td>
                <td class="col-num">${escapeHtml(formatNumber(weighted.f1_score, 4))}</td>
                <td class="col-num">${escapeHtml(weighted.support)}</td>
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
          <tr class="${s.Skenario === lr.exported_scenario ? 'is-highlight' : ''}">
            <td class="col-nowrap">${escapeHtml(s.Skenario)}</td>
            <td class="col-num">${escapeHtml(s.train_size)} / ${escapeHtml(s.test_size)}</td>
            <td class="col-num">${escapeHtml(formatNumber(s.R2_Score, 4))}</td>
            <td class="col-num">${escapeHtml(formatNumber(s.MAE, 2))}&nbsp;kkal</td>
            <td class="col-num">${escapeHtml(formatNumber(s.RMSE, 2))}&nbsp;kkal</td>
          </tr>
        `
      )
      .join('');

    const lrCoefs = (lr.coefficients || [])
      .map(
        (c) => `
          <tr>
            <td>${escapeHtml(c.feature)}</td>
            <td class="col-num ${c.coefficient_std >= 0 ? 'val-pos' : 'val-neg'}">${escapeHtml(formatNumber(c.coefficient_std, 4))}</td>
            <td class="col-num">${escapeHtml(formatNumber(c.pearson_r, 4))}</td>
          </tr>
        `
      )
      .join('');

    return `
      ${strip}
      <div class="grid-eval-2col">
        <div class="section-stack">
          <div class="app-card app-card--clipped">
            <div class="card-head">
              <h2 class="display-heading card-title--sm">Perbandingan 3 Skenario Split (StandardScaler Tanpa Leakage)</h2>
            </div>
            <div class="table-scroll">
              <table class="data-table">
                <thead>
                  <tr>
                    <th scope="col">Skenario</th>
                    <th scope="col" class="col-num">Train / Test</th>
                    <th scope="col" class="col-num">R² Score</th>
                    <th scope="col" class="col-num">MAE</th>
                    <th scope="col" class="col-num">RMSE</th>
                  </tr>
                </thead>
                <tbody>${lrScenarios}</tbody>
              </table>
            </div>
          </div>

          <div class="app-card app-card--clipped">
            <div class="card-head">
              <h2 class="display-heading card-title--sm">Koefisien Model &amp; Korelasi Pearson terhadap Calories</h2>
            </div>
            <div class="table-scroll">
              <table class="data-table">
                <thead>
                  <tr>
                    <th scope="col">Fitur</th>
                    <th scope="col" class="col-num">Koefisien (Scaled)</th>
                    <th scope="col" class="col-num">Korelasi Pearson (r)</th>
                  </tr>
                </thead>
                <tbody>${lrCoefs}</tbody>
              </table>
            </div>
          </div>
        </div>

        <div>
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
          <tr class="${s.Skenario === knn.exported_scenario ? 'is-highlight' : ''}">
            <td class="col-nowrap">${escapeHtml(s.Skenario)}</td>
            <td class="col-num">${escapeHtml(s.train_size)} / ${escapeHtml(s.test_size)}</td>
            <td class="col-num">K&nbsp;=&nbsp;${escapeHtml(s.best_k)}</td>
            <td class="col-num">${escapeHtml(formatNumber(s.best_accuracy * 100, 2))}%</td>
          </tr>
        `
      )
      .join('');

    const kRowsHtml = (knn.k_tuning_table || [])
      .map(
        (row) => `
          <tr class="${row.K === knn.best_k ? 'is-highlight' : ''}">
            <td class="font-mono-num col-nowrap">K = ${escapeHtml(row.K)}</td>
            <td class="col-num">${escapeHtml(formatNumber(row['80%:20%'] * 100, 2))}%</td>
            <td class="col-num">${escapeHtml(formatNumber(row['70%:30%'] * 100, 2))}%</td>
            <td class="col-num">${escapeHtml(formatNumber(row['60%:40%'] * 100, 2))}%</td>
          </tr>
        `
      )
      .join('');

    return `
      ${strip}
      <div class="grid-eval-2col">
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

      <div class="grid-eval-2col">
        <div class="section-stack">
          <div class="app-card app-card--clipped">
            <div class="card-head">
              <h2 class="display-heading card-title--sm">Ringkasan 3 Skenario Split KNN</h2>
            </div>
            <div class="table-scroll">
              <table class="data-table">
                <thead>
                  <tr>
                    <th scope="col">Skenario</th>
                    <th scope="col" class="col-num">Train / Test</th>
                    <th scope="col" class="col-num">K Terbaik</th>
                    <th scope="col" class="col-num">Akurasi Tertinggi</th>
                  </tr>
                </thead>
                <tbody>${knnScenariosHtml}</tbody>
              </table>
            </div>
          </div>
          ${renderClassificationReportTable(knn.classification_report)}
        </div>

        <div class="app-card app-card--clipped">
          <div class="card-head">
            <h2 class="display-heading card-title--sm">Tabel Akurasi K = 1 s.d. 20</h2>
          </div>
          <div class="table-scroll table-scroll--tall" tabindex="0" role="region" aria-label="Tabel Akurasi K = 1 sampai 20">
            <table class="data-table data-table--sticky">
              <thead>
                <tr>
                  <th scope="col">Nilai K</th>
                  <th scope="col" class="col-num">80%:20%</th>
                  <th scope="col" class="col-num">70%:30%</th>
                  <th scope="col" class="col-num">60%:40%</th>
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
          <tr class="${row.Skenario === nb.exported_scenario && row['Varian NB'] === nb.best_variant ? 'is-highlight' : ''}">
            <td class="col-nowrap">${escapeHtml(row.Skenario)}</td>
            <td class="col-nowrap">${escapeHtml(row['Varian NB'])}</td>
            <td class="col-num">${escapeHtml(formatNumber(row.Akurasi * 100, 2))}%</td>
            <td class="col-num">${escapeHtml(formatNumber((row.Precision || 0) * 100, 2))}%</td>
            <td class="col-num">${escapeHtml(formatNumber((row.Recall || 0) * 100, 2))}%</td>
            <td class="col-num">${escapeHtml(formatNumber((row.F1_Score || 0) * 100, 2))}%</td>
          </tr>
        `
      )
      .join('');

    return `
      ${strip}
      <div class="grid-eval-2col">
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

      <div class="grid-eval-weighted">
        <div class="app-card app-card--clipped">
          <div class="card-head">
            <h2 class="display-heading card-title--sm">Eksperimen 3 Skenario Split x 3 Varian Naive Bayes</h2>
          </div>
          <div class="table-scroll">
            <table class="data-table">
              <thead>
                <tr>
                  <th scope="col">Skenario</th>
                  <th scope="col">Varian NB</th>
                  <th scope="col" class="col-num">Akurasi</th>
                  <th scope="col" class="col-num">Precision</th>
                  <th scope="col" class="col-num">Recall</th>
                  <th scope="col" class="col-num">F1-Score</th>
                </tr>
              </thead>
              <tbody>${nbCompRows}</tbody>
            </table>
          </div>
        </div>
        <div>
          ${renderClassificationReportTable(nb.classification_report)}
        </div>
      </div>
    `;
  }

  window.FitnessEvalRenderer = {
    renderPipelineOverview,
    syncPipelineActiveState,
    renderAllPanes(metrics, evalImages, activeTab = 'lr') {
      const cacheBust = encodeURIComponent(metrics.generated_at || Date.now());
      const ds = metrics.dataset_summary || {};
      renderPipelineOverview(metrics, activeTab);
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
