import axios from 'axios';

// Base API configuration. Points to the local Flask medical backend.
const API_BASE_URL = 'http://localhost:5000';

const apiClient = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'application/json',
  },
  timeout: 30000, // 30 seconds — BioBERT can be slow on first call
});

/**
 * Predicts disease from the given symptom description text.
 * (Original single-shot endpoint — untouched.)
 *
 * @param {string} text - The symptom text (e.g. "I have fever and headache")
 * @returns {Promise<Object>} The server response JSON
 */
export const predictDisease = async (text) => {
  try {
    const response = await apiClient.post('/api/predict/', { text });
    return response.data;
  } catch (error) {
    console.error('API Error in predictDisease:', error);
    throw new Error(
      error.response?.data?.message ||
      'Failed to connect to the medical server. Please ensure the backend is running.'
    );
  }
};

/**
 * Conversational multi-round symptom collection endpoint.
 *
 * Sends the current user message AND the session_id so the backend can
 * accumulate symptoms across multiple turns.
 *
 * @param {string} text      - User's natural language input for this turn
 * @param {string} sessionId - UUID identifying this conversation session
 * @returns {Promise<Object>} Response with status: NEEDS_MORE | SUCCESS | MAX_ROUNDS_REACHED | NO_SYMPTOMS
 */
export const predictChat = async (text, sessionId) => {
  try {
    const response = await apiClient.post('/api/predict/chat/', {
      text,
      session_id: sessionId,
    });
    return response.data;
  } catch (error) {
    console.error('API Error in predictChat:', error);
    throw new Error(
      error.response?.data?.message ||
      'Failed to connect to the medical server. Please ensure the backend is running.'
    );
  }
};

export default apiClient;

