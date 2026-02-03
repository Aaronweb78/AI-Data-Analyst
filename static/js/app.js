/**
 * Main application module for AI Data Analyst
 */

import * as api from './api.js';
import * as ui from './ui.js';
import { renderChart } from './charts.js';

// Application state
const state = {
    currentDataId: null,
    currentSchema: null,
    isProcessing: false,
};

/**
 * Initialize the application
 */
function init() {
    setupUploadHandlers();
    setupChatHandlers();
    setupDataPreviewHandlers();
    checkApiHealth();
}

/**
 * Check API health on startup
 */
async function checkApiHealth() {
    try {
        const response = await api.checkHealth();
        console.log('API health:', response.data);

        if (!response.data.llm_loaded) {
            console.warn('LLM not loaded - some features may be limited');
        }
    } catch (error) {
        console.error('API health check failed:', error);
    }
}

/**
 * Set up file upload handlers
 */
function setupUploadHandlers() {
    const uploadArea = document.getElementById('upload-area');
    const fileInput = document.getElementById('file-input');

    // Click to upload
    uploadArea.addEventListener('click', () => {
        fileInput.click();
    });

    // File selected
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFileUpload(e.target.files[0]);
        }
    });

    // Drag and drop
    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.classList.add('drag-over');
    });

    uploadArea.addEventListener('dragleave', () => {
        uploadArea.classList.remove('drag-over');
    });

    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.classList.remove('drag-over');

        if (e.dataTransfer.files.length > 0) {
            handleFileUpload(e.dataTransfer.files[0]);
        }
    });
}

/**
 * Handle file upload
 * @param {File} file - The file to upload
 */
async function handleFileUpload(file) {
    if (state.isProcessing) return;

    state.isProcessing = true;
    ui.showUploadStatus('Uploading file...', 'loading');

    try {
        ui.showLoading('Uploading and analyzing file...');

        const response = await api.uploadFile(file);

        // Store state
        state.currentDataId = response.data.data_id;
        state.currentSchema = response.data.schema;

        // Update UI
        ui.displaySchema(response.data.schema);
        ui.showUploadStatus(`Uploaded: ${response.data.filename}`, 'success');
        ui.enableChatInput();

        // Load sample questions
        try {
            const samples = await api.getSampleQuestions(state.currentDataId);
            ui.displaySampleQuestions(samples.data.questions, handleQuestionClick);
        } catch (e) {
            console.warn('Could not load sample questions:', e);
        }

    } catch (error) {
        console.error('Upload error:', error);
        ui.showUploadStatus(`Error: ${error.message}`, 'error');
    } finally {
        state.isProcessing = false;
        ui.hideLoading();
    }
}

/**
 * Set up chat input handlers
 */
function setupChatHandlers() {
    const input = document.getElementById('question-input');
    const button = document.getElementById('send-button');

    // Send button click
    button.addEventListener('click', handleSendQuestion);

    // Enter key (but allow Shift+Enter for newlines)
    input.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            handleSendQuestion();
        }
    });
}

/**
 * Set up data preview modal handlers
 */
function setupDataPreviewHandlers() {
    const viewDataBtn = document.getElementById('view-data-btn');
    const closeBtn = document.getElementById('modal-close-btn');
    const modal = document.getElementById('data-modal');

    // View data button click
    viewDataBtn.addEventListener('click', handleViewData);

    // Close button click
    closeBtn.addEventListener('click', () => {
        ui.hideDataModal();
    });

    // Click outside modal to close
    modal.addEventListener('click', (e) => {
        if (e.target === modal) {
            ui.hideDataModal();
        }
    });

    // Escape key to close
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && !modal.classList.contains('hidden')) {
            ui.hideDataModal();
        }
    });
}

/**
 * Handle view data button click
 */
async function handleViewData() {
    if (!state.currentDataId) return;

    ui.showDataModal();
    ui.showDataModalLoading();

    try {
        const response = await api.getDataPreview(state.currentDataId, 0, 100);
        ui.displayDataPreview(response.data, handleLoadMoreData);
    } catch (error) {
        console.error('Error loading data preview:', error);
        document.getElementById('data-table-container').innerHTML =
            `<div class="data-error">Error loading data: ${error.message}</div>`;
    }
}

/**
 * Handle loading more data rows
 * @param {number} offset - Starting row offset
 */
async function handleLoadMoreData(offset) {
    if (!state.currentDataId) return;

    const loadMoreBtn = document.getElementById('load-more-btn');
    loadMoreBtn.textContent = 'Loading...';
    loadMoreBtn.disabled = true;

    try {
        const response = await api.getDataPreview(state.currentDataId, offset, 100);
        ui.appendDataPreview(response.data, handleLoadMoreData);
    } catch (error) {
        console.error('Error loading more data:', error);
    } finally {
        loadMoreBtn.textContent = 'Load More Rows';
        loadMoreBtn.disabled = false;
    }
}

/**
 * Handle sending a question
 */
async function handleSendQuestion() {
    const question = ui.getChatInput();

    if (!question || state.isProcessing || !state.currentDataId) {
        return;
    }

    await askQuestion(question);
}

/**
 * Handle sample question click
 * @param {string} question - The question to ask
 */
function handleQuestionClick(question) {
    ui.setChatInput(question);
}

/**
 * Ask a question and display the result
 * @param {string} question - The question to ask
 */
async function askQuestion(question) {
    if (state.isProcessing || !state.currentDataId) return;

    state.isProcessing = true;
    ui.disableChatInput();

    // Add user message
    ui.addUserMessage(question);
    ui.clearChatInput();

    // Show thinking indicator
    ui.showThinkingIndicator();

    let elapsedTime = 0;

    try {
        const response = await api.askQuestion(question, state.currentDataId);

        // Hide thinking and get elapsed time
        elapsedTime = ui.hideThinkingIndicator();

        // Add assistant message with timing info
        const messageEl = ui.addAssistantMessage(response, handleQuestionClick, elapsedTime);

        // Render chart if present
        if (messageEl.dataset.vizId) {
            const vizData = JSON.parse(messageEl.dataset.vizData);
            setTimeout(() => {
                renderChart(messageEl.dataset.vizId, vizData);
            }, 100);
        }

    } catch (error) {
        console.error('Question error:', error);

        // Hide thinking indicator on error too
        elapsedTime = ui.hideThinkingIndicator();

        ui.addAssistantMessage({
            success: false,
            error: { message: error.message },
        }, handleQuestionClick, elapsedTime);
    } finally {
        state.isProcessing = false;
        ui.enableChatInput();
    }
}

// Initialize when DOM is ready
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
} else {
    init();
}
