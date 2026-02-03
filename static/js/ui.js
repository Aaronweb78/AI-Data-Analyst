/**
 * UI manipulation functions for the AI Data Analyst
 */

// Timer for thinking indicator
let thinkingTimerInterval = null;
let thinkingStartTime = null;

/**
 * Show the loading overlay (legacy - for file uploads)
 * @param {string} message - Loading message to display
 */
export function showLoading(message = 'Processing...') {
    const overlay = document.getElementById('loading-overlay');
    const text = document.getElementById('loading-text');
    text.textContent = message;
    overlay.classList.remove('hidden');
}

/**
 * Hide the loading overlay
 */
export function hideLoading() {
    const overlay = document.getElementById('loading-overlay');
    overlay.classList.add('hidden');
}

/**
 * Show thinking indicator in chat
 * @returns {HTMLElement} The thinking message element
 */
export function showThinkingIndicator() {
    const history = document.getElementById('chat-history');
    const inputArea = document.getElementById('chat-input-area');
    const appContainer = document.querySelector('.app-container');

    // Add processing class to disable interactions
    appContainer.classList.add('app-disabled');
    inputArea.classList.add('processing');

    // Create thinking message
    const thinkingEl = document.createElement('div');
    thinkingEl.className = 'message thinking-message';
    thinkingEl.id = 'thinking-indicator';
    thinkingEl.innerHTML = `
        <div class="thinking-content">
            <div class="thinking-dots">
                <span></span>
                <span></span>
                <span></span>
            </div>
            <span class="thinking-text">Analyzing your question...</span>
            <span class="thinking-timer" id="thinking-timer">0.0s</span>
        </div>
    `;

    history.appendChild(thinkingEl);
    scrollToBottom();

    // Start timer
    thinkingStartTime = Date.now();
    thinkingTimerInterval = setInterval(() => {
        const elapsed = ((Date.now() - thinkingStartTime) / 1000).toFixed(1);
        const timerEl = document.getElementById('thinking-timer');
        if (timerEl) {
            timerEl.textContent = `${elapsed}s`;
        }
    }, 100);

    return thinkingEl;
}

/**
 * Hide thinking indicator
 * @returns {number} Elapsed time in milliseconds
 */
export function hideThinkingIndicator() {
    const thinkingEl = document.getElementById('thinking-indicator');
    const inputArea = document.getElementById('chat-input-area');
    const appContainer = document.querySelector('.app-container');

    // Remove processing class
    appContainer.classList.remove('app-disabled');
    inputArea.classList.remove('processing');

    // Stop timer
    if (thinkingTimerInterval) {
        clearInterval(thinkingTimerInterval);
        thinkingTimerInterval = null;
    }

    const elapsedTime = thinkingStartTime ? Date.now() - thinkingStartTime : 0;
    thinkingStartTime = null;

    // Remove thinking element
    if (thinkingEl) {
        thinkingEl.remove();
    }

    return elapsedTime;
}

/**
 * Show upload status message
 * @param {string} message - Status message
 * @param {string} type - 'success', 'error', or 'loading'
 */
export function showUploadStatus(message, type) {
    const status = document.getElementById('upload-status');
    status.textContent = message;
    status.className = `upload-status ${type}`;
    status.classList.remove('hidden');
}

/**
 * Hide upload status
 */
export function hideUploadStatus() {
    const status = document.getElementById('upload-status');
    status.classList.add('hidden');
}

/**
 * Display schema information in the sidebar
 * @param {object} schema - Schema object from API
 */
export function displaySchema(schema) {
    const section = document.getElementById('schema-section');
    const summary = document.getElementById('schema-summary');
    const columns = document.getElementById('schema-columns');

    // Show section
    section.classList.remove('hidden');

    // Display summary
    summary.innerHTML = `
        <p><strong>${schema.source_name}</strong></p>
        <p>Rows: ${schema.row_count.toLocaleString()}</p>
        <p>Columns: ${schema.column_count}</p>
    `;

    // Display columns
    columns.innerHTML = schema.columns.map(col => `
        <div class="column-item">
            <span class="column-name">${col.name}</span>
            <span class="column-type ${col.semantic_type}">${col.semantic_type}</span>
        </div>
    `).join('');
}

/**
 * Display sample questions
 * @param {string[]} questions - Array of sample questions
 * @param {function} onQuestionClick - Callback when question is clicked
 */
export function displaySampleQuestions(questions, onQuestionClick) {
    const section = document.getElementById('samples-section');
    const container = document.getElementById('sample-questions');

    section.classList.remove('hidden');

    container.innerHTML = questions.map(q => `
        <div class="sample-question" data-question="${escapeHtml(q)}">
            ${escapeHtml(q)}
        </div>
    `).join('');

    // Add click handlers
    container.querySelectorAll('.sample-question').forEach(el => {
        el.addEventListener('click', () => {
            onQuestionClick(el.dataset.question);
        });
    });
}

/**
 * Enable the chat input
 */
export function enableChatInput() {
    const input = document.getElementById('question-input');
    const button = document.getElementById('send-button');
    input.disabled = false;
    button.disabled = false;
    input.placeholder = 'Ask a question about your data...';
}

/**
 * Disable the chat input
 */
export function disableChatInput() {
    const input = document.getElementById('question-input');
    const button = document.getElementById('send-button');
    input.disabled = true;
    button.disabled = true;
}

/**
 * Clear the chat input
 */
export function clearChatInput() {
    const input = document.getElementById('question-input');
    input.value = '';
}

/**
 * Get the current question from input
 * @returns {string} The question text
 */
export function getChatInput() {
    const input = document.getElementById('question-input');
    return input.value.trim();
}

/**
 * Set the chat input value
 * @param {string} value - Value to set
 */
export function setChatInput(value) {
    const input = document.getElementById('question-input');
    input.value = value;
    input.focus();
}

/**
 * Add a user message to the chat
 * @param {string} message - The message text
 */
export function addUserMessage(message) {
    const history = document.getElementById('chat-history');

    // Remove welcome message if present
    const welcome = history.querySelector('.welcome-message');
    if (welcome) {
        welcome.remove();
    }

    const messageEl = document.createElement('div');
    messageEl.className = 'message user';
    messageEl.innerHTML = `
        <div class="message-content">
            ${escapeHtml(message)}
        </div>
    `;

    history.appendChild(messageEl);
    scrollToBottom();
}

/**
 * Format time in a readable way
 * @param {number} ms - Time in milliseconds
 * @returns {string} Formatted time
 */
function formatTime(ms) {
    if (ms < 1000) {
        return `${Math.round(ms)}ms`;
    }
    return `${(ms / 1000).toFixed(1)}s`;
}

/**
 * Add an assistant response to the chat
 * @param {object} result - Analysis result from API
 * @param {function} onFollowUpClick - Callback for follow-up question clicks
 * @param {number} clientTime - Client-side elapsed time in ms
 */
export function addAssistantMessage(result, onFollowUpClick, clientTime = 0) {
    const history = document.getElementById('chat-history');

    const messageEl = document.createElement('div');
    messageEl.className = 'message assistant';

    let content = '';

    // Check if successful
    if (!result.success) {
        content = `
            <div class="error-message">
                <strong>Error:</strong> ${escapeHtml(result.error?.message || 'Analysis failed')}
            </div>
        `;
    } else {
        const data = result.data;
        const metadata = result.metadata || {};

        // Answer section
        content += `
            <div class="answer-section">
                <div class="answer-label">Answer</div>
                <div class="answer-text">${escapeHtml(data.answer)}</div>
            </div>
        `;

        // Confidence badge
        if (data.confidence !== undefined) {
            const level = data.confidence >= 0.7 ? 'high' : data.confidence >= 0.4 ? 'medium' : 'low';
            content += `
                <div class="answer-section">
                    <span class="confidence-badge ${level}">
                        Confidence: ${Math.round(data.confidence * 100)}%
                    </span>
                </div>
            `;
        }

        // Reasoning section
        if (data.reasoning) {
            content += `
                <div class="answer-section">
                    <div class="answer-label">Methodology</div>
                    <div class="answer-text">${escapeHtml(data.reasoning)}</div>
                </div>
            `;
        }

        // Visualization placeholder
        if (data.visualizations && data.visualizations.length > 0) {
            const vizId = `chart-${Date.now()}`;
            content += `
                <div class="answer-section">
                    <div class="answer-label">Visualization</div>
                    <div class="chart-container">
                        <canvas id="${vizId}"></canvas>
                    </div>
                </div>
            `;

            // Store viz data for later rendering
            messageEl.dataset.vizId = vizId;
            messageEl.dataset.vizData = JSON.stringify(data.visualizations[0]);
        }

        // Follow-up suggestions
        if (data.follow_up_suggestions && data.follow_up_suggestions.length > 0) {
            content += `
                <div class="follow-up-section">
                    <div class="answer-label">You might also ask:</div>
                    ${data.follow_up_suggestions.map(q => `
                        <button class="follow-up-btn" data-question="${escapeHtml(q)}">
                            ${escapeHtml(q)}
                        </button>
                    `).join('')}
                </div>
            `;
        }

        // Metadata section
        const serverTime = metadata.execution_time_ms || 0;
        const questionType = metadata.question_type || 'unknown';
        const analyzer = metadata.analyzer_used || '';

        content += `
            <div class="response-metadata">
                <span class="metadata-tag type-${questionType}">
                    <span class="icon">📊</span>
                    ${questionType}
                </span>
                <span class="metadata-tag">
                    <span class="icon">⚡</span>
                    ${formatTime(clientTime || serverTime)}
                </span>
                ${analyzer ? `
                <span class="metadata-tag">
                    <span class="icon">🔧</span>
                    ${analyzer}
                </span>
                ` : ''}
            </div>
        `;
    }

    messageEl.innerHTML = `<div class="message-content">${content}</div>`;
    history.appendChild(messageEl);

    // Add follow-up click handlers
    messageEl.querySelectorAll('.follow-up-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            onFollowUpClick(btn.dataset.question);
        });
    });

    scrollToBottom();

    // Return the element for chart rendering
    return messageEl;
}

/**
 * Scroll chat to bottom
 */
export function scrollToBottom() {
    const history = document.getElementById('chat-history');
    history.scrollTop = history.scrollHeight;
}

/**
 * Escape HTML to prevent XSS
 * @param {string} text - Text to escape
 * @returns {string} Escaped text
 */
export function escapeHtml(text) {
    if (!text) return '';
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

/**
 * Format a number for display
 * @param {number} value - Number to format
 * @returns {string} Formatted number
 */
export function formatNumber(value) {
    if (typeof value !== 'number') return value;
    if (Number.isInteger(value)) {
        return value.toLocaleString();
    }
    return value.toLocaleString(undefined, { maximumFractionDigits: 2 });
}

/**
 * Show the data preview modal
 */
export function showDataModal() {
    const modal = document.getElementById('data-modal');
    modal.classList.remove('hidden');
    document.body.style.overflow = 'hidden';
}

/**
 * Hide the data preview modal
 */
export function hideDataModal() {
    const modal = document.getElementById('data-modal');
    modal.classList.add('hidden');
    document.body.style.overflow = '';
}

/**
 * Display data in the preview modal
 * @param {object} data - Data preview response
 * @param {function} onLoadMore - Callback for loading more rows
 */
export function displayDataPreview(data, onLoadMore) {
    const tableContainer = document.getElementById('data-table-container');
    const info = document.getElementById('data-modal-info');
    const loadMoreBtn = document.getElementById('load-more-btn');

    // Update info
    const start = data.offset + 1;
    const end = data.offset + data.rows.length;
    info.textContent = `Showing rows ${start.toLocaleString()}-${end.toLocaleString()} of ${data.total_rows.toLocaleString()}`;

    // Build table
    let tableHtml = '<table class="data-table"><thead><tr>';

    // Add row number column
    tableHtml += '<th>#</th>';

    // Add column headers
    for (const col of data.columns) {
        tableHtml += `<th>${escapeHtml(col)}</th>`;
    }
    tableHtml += '</tr></thead><tbody>';

    // Add rows
    for (let i = 0; i < data.rows.length; i++) {
        const row = data.rows[i];
        const rowNum = data.offset + i + 1;
        tableHtml += `<tr><td class="row-num">${rowNum}</td>`;

        for (const col of data.columns) {
            const value = row[col];
            const displayValue = formatCellValue(value);
            tableHtml += `<td>${escapeHtml(displayValue)}</td>`;
        }
        tableHtml += '</tr>';
    }
    tableHtml += '</tbody></table>';

    tableContainer.innerHTML = tableHtml;

    // Show/hide load more button
    if (data.has_more) {
        loadMoreBtn.classList.remove('hidden');
        loadMoreBtn.onclick = () => onLoadMore(data.offset + data.rows.length);
    } else {
        loadMoreBtn.classList.add('hidden');
    }
}

/**
 * Append more rows to the data preview table
 * @param {object} data - Data preview response
 * @param {function} onLoadMore - Callback for loading more rows
 */
export function appendDataPreview(data, onLoadMore) {
    const tableBody = document.querySelector('#data-table-container tbody');
    const info = document.getElementById('data-modal-info');
    const loadMoreBtn = document.getElementById('load-more-btn');

    // Update info
    const end = data.offset + data.rows.length;
    info.textContent = `Showing rows 1-${end.toLocaleString()} of ${data.total_rows.toLocaleString()}`;

    // Append rows
    for (let i = 0; i < data.rows.length; i++) {
        const row = data.rows[i];
        const rowNum = data.offset + i + 1;
        let rowHtml = `<tr><td class="row-num">${rowNum}</td>`;

        for (const col of data.columns) {
            const value = row[col];
            const displayValue = formatCellValue(value);
            rowHtml += `<td>${escapeHtml(displayValue)}</td>`;
        }
        rowHtml += '</tr>';

        tableBody.insertAdjacentHTML('beforeend', rowHtml);
    }

    // Show/hide load more button
    if (data.has_more) {
        loadMoreBtn.classList.remove('hidden');
        loadMoreBtn.onclick = () => onLoadMore(data.offset + data.rows.length);
    } else {
        loadMoreBtn.classList.add('hidden');
    }
}

/**
 * Format a cell value for display
 * @param {any} value - The value to format
 * @returns {string} Formatted value
 */
function formatCellValue(value) {
    if (value === null || value === undefined) {
        return '';
    }
    if (typeof value === 'number') {
        if (Number.isInteger(value)) {
            return value.toLocaleString();
        }
        return value.toLocaleString(undefined, { maximumFractionDigits: 4 });
    }
    if (typeof value === 'boolean') {
        return value ? 'true' : 'false';
    }
    return String(value);
}

/**
 * Show loading state in the data modal
 */
export function showDataModalLoading() {
    const tableContainer = document.getElementById('data-table-container');
    tableContainer.innerHTML = '<div class="data-loading">Loading data...</div>';
}
