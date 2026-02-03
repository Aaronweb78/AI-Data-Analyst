/**
 * API Client for the AI Data Analyst
 * Handles all HTTP communication with the backend
 */

const API_BASE = '/api';

/**
 * Make an API request
 * @param {string} endpoint - API endpoint
 * @param {object} options - Fetch options
 * @returns {Promise<object>} Response data
 */
async function apiRequest(endpoint, options = {}) {
    const url = `${API_BASE}${endpoint}`;

    const defaultOptions = {
        headers: {
            'Accept': 'application/json',
        },
    };

    // Don't set Content-Type for FormData (browser will set it with boundary)
    if (options.body && !(options.body instanceof FormData)) {
        defaultOptions.headers['Content-Type'] = 'application/json';
    }

    const response = await fetch(url, { ...defaultOptions, ...options });
    const data = await response.json();

    if (!response.ok || !data.success) {
        const error = new Error(data.error?.message || 'Request failed');
        error.type = data.error?.type || 'Error';
        error.details = data.error?.details || {};
        throw error;
    }

    return data;
}

/**
 * Upload a data file
 * @param {File} file - The file to upload
 * @returns {Promise<object>} Upload response with data_id and schema
 */
export async function uploadFile(file) {
    const formData = new FormData();
    formData.append('file', file);

    return apiRequest('/upload', {
        method: 'POST',
        body: formData,
    });
}

/**
 * Get schema for uploaded data
 * @param {string} dataId - The data identifier
 * @returns {Promise<object>} Schema information
 */
export async function getSchema(dataId) {
    return apiRequest(`/schema/${dataId}`);
}

/**
 * Ask a question about the data
 * @param {string} question - The natural language question
 * @param {string} dataId - The data identifier
 * @returns {Promise<object>} Analysis result
 */
export async function askQuestion(question, dataId) {
    return apiRequest('/ask', {
        method: 'POST',
        body: JSON.stringify({
            question,
            data_id: dataId,
        }),
    });
}

/**
 * List all uploaded datasets
 * @returns {Promise<object>} List of datasets
 */
export async function listData() {
    return apiRequest('/data');
}

/**
 * Delete uploaded data
 * @param {string} dataId - The data identifier
 * @returns {Promise<object>} Deletion result
 */
export async function deleteData(dataId) {
    return apiRequest(`/data/${dataId}`, {
        method: 'DELETE',
    });
}

/**
 * Get sample questions for a dataset
 * @param {string} dataId - The data identifier
 * @returns {Promise<object>} Sample questions
 */
export async function getSampleQuestions(dataId) {
    return apiRequest(`/sample-questions?data_id=${dataId}`);
}

/**
 * Check API health
 * @returns {Promise<object>} Health status
 */
export async function checkHealth() {
    return apiRequest('/health');
}

/**
 * Get available analyzers
 * @returns {Promise<object>} List of analyzers
 */
export async function getAnalyzers() {
    return apiRequest('/analyzers');
}

/**
 * Get data preview (file contents)
 * @param {string} dataId - The data identifier
 * @param {number} offset - Starting row index (default: 0)
 * @param {number} limit - Number of rows to return (default: 100)
 * @returns {Promise<object>} Data preview with columns and rows
 */
export async function getDataPreview(dataId, offset = 0, limit = 100) {
    return apiRequest(`/data/${dataId}/preview?offset=${offset}&limit=${limit}`);
}
