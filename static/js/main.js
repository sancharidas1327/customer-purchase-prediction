/**
 * Main JavaScript File for Customer Purchase Prediction Engine
 * Handles tab navigation, REST API integration, dynamic UI sliders, and live model predictions.
 */

document.addEventListener('DOMContentLoaded', () => {
    initTabs();
    initSliders();
    fetchStats();
    fetchLeaderboard();
    fetchCustomers();
    fetchPredictionLogs();
    initPredictionForm();
});

/* Tab Switching Logic */
function initTabs() {
    const navItems = document.querySelectorAll('.nav-item');
    const tabContents = document.querySelectorAll('.tab-content');

    navItems.forEach(item => {
        item.addEventListener('click', () => {
            const targetTab = item.getAttribute('data-tab');

            navItems.forEach(n => n.classList.remove('active'));
            tabContents.forEach(c => c.classList.remove('active'));

            item.classList.add('active');
            const targetElement = document.getElementById(`tab-${targetTab}`);
            if (targetElement) {
                targetElement.classList.add('active');
            }
        });
    });
}

/* Range Slider Dynamic Value Sync */
function initSliders() {
    const sliders = [
        { id: 'input-age', valId: 'val-age', suffix: '' },
        { id: 'input-income', valId: 'val-income', prefix: '$', suffix: 'k' },
        { id: 'input-spending', valId: 'val-spending', suffix: '' },
        { id: 'input-previous', valId: 'val-previous', suffix: '' },
        { id: 'input-time', valId: 'val-time', suffix: ' min' },
        { id: 'input-visits', valId: 'val-visits', suffix: '' }
    ];

    sliders.forEach(s => {
        const input = document.getElementById(s.id);
        const display = document.getElementById(s.valId);

        if (input && display) {
            input.addEventListener('input', (e) => {
                const p = s.prefix || '';
                const suf = s.suffix || '';
                display.textContent = `${p}${e.target.value}${suf}`;
            });
        }
    });
}

/* Fetch KPI Statistics */
async function fetchStats() {
    try {
        const response = await fetch('/api/stats');
        const data = await response.json();

        if (data) {
            document.getElementById('kpi-total-customers').textContent = (data.total_customers || 1000).toLocaleString();
            document.getElementById('kpi-conversion-rate').textContent = `${data.conversion_rate || 0}%`;
            document.getElementById('kpi-best-f1').textContent = `${data.best_model_f1 || 0}%`;
            document.getElementById('kpi-predictions-logged').textContent = (data.total_predictions_logged || 0).toLocaleString();
            
            if (data.best_model_name) {
                document.getElementById('sidebar-best-model').textContent = data.best_model_name;
            }
        }
    } catch (err) {
        console.error('Error fetching stats:', err);
    }
}

/* Fetch Leaderboard & Fill Comparative Matrix */
async function fetchLeaderboard() {
    try {
        const response = await fetch('/api/metrics');
        const data = await response.json();

        const tbody = document.querySelector('#leaderboard-table tbody');
        if (!tbody || !data.metrics_summary) return;

        tbody.innerHTML = '';
        const bestModel = data.best_model;

        Object.entries(data.metrics_summary).forEach(([modelName, metrics]) => {
            const isBest = modelName === bestModel;
            const tr = document.createElement('tr');

            tr.innerHTML = `
                <td>
                    <strong>${modelName}</strong>
                    ${isBest ? ' <span class="badge blue-badge">Best Model</span>' : ''}
                </td>
                <td>${(metrics.Accuracy * 100).toFixed(2)}%</td>
                <td>${(metrics.Precision * 100).toFixed(2)}%</td>
                <td>${(metrics.Recall * 100).toFixed(2)}%</td>
                <td><strong>${(metrics.F1_Score * 100).toFixed(2)}%</strong></td>
                <td>${(metrics.ROC_AUC * 100).toFixed(2)}%</td>
                <td>
                    <span class="trend ${isBest ? 'positive' : 'neutral'}">
                        ${isBest ? '<i class="fa-solid fa-crown"></i> Winner' : 'Evaluated'}
                    </span>
                </td>
            `;
            tbody.appendChild(tr);
        });
    } catch (err) {
        console.error('Error fetching leaderboard metrics:', err);
    }
}

/* Fetch Customers Dataset from SQLite */
async function fetchCustomers() {
    try {
        const response = await fetch('/api/customers?limit=50');
        const data = await response.json();

        const tbody = document.querySelector('#customers-table tbody');
        const countBadge = document.getElementById('db-customer-count');
        if (!tbody) return;

        if (countBadge) {
            countBadge.textContent = `${data.length} Sample Records Shown`;
        }

        tbody.innerHTML = '';
        data.forEach(c => {
            const tr = document.createElement('tr');
            const purchased = c.purchased === 1;

            tr.innerHTML = `
                <td><code>${c.customer_id}</code></td>
                <td>${c.age || 'N/A'}</td>
                <td>${c.gender}</td>
                <td>$${c.annual_income || 'N/A'}k</td>
                <td>${c.spending_score}</td>
                <td>${c.previous_purchases}</td>
                <td>${c.time_spent}m</td>
                <td>${c.site_visits}</td>
                <td>
                    <span class="trend ${purchased ? 'positive' : 'negative'}">
                        ${purchased ? 'Yes (1)' : 'No (0)'}
                    </span>
                </td>
            `;
            tbody.appendChild(tr);
        });
    } catch (err) {
        console.error('Error fetching customers:', err);
    }
}

/* Fetch Prediction Audit Logs */
async function fetchPredictionLogs() {
    try {
        const response = await fetch('/api/prediction_logs?limit=15');
        const data = await response.json();

        const tbody = document.querySelector('#logs-table tbody');
        if (!tbody) return;

        tbody.innerHTML = '';
        if (data.length === 0) {
            tbody.innerHTML = '<tr><td colspan="6" class="text-center text-muted">No predictions logged yet. Try the Live Predictor tab!</td></tr>';
            return;
        }

        data.forEach(log => {
            const tr = document.createElement('tr');
            const purchased = log.predicted_class === 1;

            tr.innerHTML = `
                <td>#${log.id}</td>
                <td><small>${log.timestamp}</small></td>
                <td>${log.gender}, ${log.age}y, $${log.annual_income}k, Score:${log.spending_score}</td>
                <td>${log.model_used}</td>
                <td><strong>${(log.purchase_probability * 100).toFixed(1)}%</strong></td>
                <td>
                    <span class="decision-badge-sm ${purchased ? 'purchase' : 'no-purchase'}">
                        ${purchased ? 'Will Purchase' : 'Will Not Purchase'}
                    </span>
                </td>
            `;
            tbody.appendChild(tr);
        });
    } catch (err) {
        console.error('Error fetching prediction logs:', err);
    }
}

/* Handle Interactive Live Prediction Form */
function initPredictionForm() {
    const form = document.getElementById('prediction-form');
    if (!form) return;

    form.addEventListener('submit', async (e) => {
        e.preventDefault();

        const payload = {
            age: parseFloat(document.getElementById('input-age').value),
            gender: document.getElementById('input-gender').value,
            annual_income: parseFloat(document.getElementById('input-income').value),
            spending_score: parseInt(document.getElementById('input-spending').value),
            previous_purchases: parseInt(document.getElementById('input-previous').value),
            time_spent: parseFloat(document.getElementById('input-time').value),
            site_visits: parseInt(document.getElementById('input-visits').value),
            model_name: document.getElementById('input-model').value
        };

        try {
            const response = await fetch('/api/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });

            const result = await response.json();

            if (result.success) {
                const placeholder = document.querySelector('.result-placeholder');
                const content = document.getElementById('result-content');
                const badge = document.getElementById('result-badge');
                const label = document.getElementById('result-label');
                const prob = document.getElementById('result-prob');
                const progress = document.getElementById('result-progress');
                const modelUsed = document.getElementById('result-model');
                const confidence = document.getElementById('result-confidence');
                const logId = document.getElementById('result-log-id');

                if (placeholder) placeholder.classList.add('hidden');
                if (content) content.classList.remove('hidden');

                const willPurchase = result.prediction === 1;
                badge.className = `decision-badge ${willPurchase ? 'purchase' : 'no-purchase'}`;
                label.textContent = result.prediction_label.toUpperCase();
                
                prob.textContent = `${result.purchase_probability}%`;
                progress.style.width = `${result.purchase_probability}%`;
                modelUsed.textContent = result.model_used;
                confidence.textContent = result.confidence;
                logId.textContent = `#${result.log_id}`;

                // Refresh stats & log tables
                fetchStats();
                fetchPredictionLogs();
            } else {
                alert(`Prediction Error: ${result.error}`);
            }
        } catch (err) {
            console.error('Error executing prediction:', err);
            alert('Failed to execute prediction. Make sure backend engine is running.');
        }
    });
}
