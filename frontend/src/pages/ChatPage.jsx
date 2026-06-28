import React, { useState, useCallback } from 'react';
import ChatWindow from '../components/ChatWindow';
import ChatInput from '../components/ChatInput';
import { predictChat } from '../services/api';
import { ShieldCheck, MessageSquare, Info } from 'lucide-react';
import './ChatPage.css';

// ---------------------------------------------------------------------------
// Generate a browser-native UUID for session identification.
// Falls back to a simple timestamp-based ID if crypto.randomUUID is unavailable.
// ---------------------------------------------------------------------------
const generateSessionId = () => {
  try {
    return crypto.randomUUID();
  } catch {
    return `session-${Date.now()}-${Math.random().toString(36).slice(2, 9)}`;
  }
};

const ChatPage = () => {
  const [messages, setMessages]                 = useState([]);
  const [isLoading, setIsLoading]               = useState(false);

  // ── Conversation state ───────────────────────────────────────────────────
  // sessionId  : UUID sent to backend so it can accumulate symptoms per user.
  // conversationActive : true while a session is in-progress (NEEDS_MORE state).
  //   - When false, the next message starts a brand-new session.
  //   - When true,  the same sessionId is reused so the backend merges symptoms.
  const [sessionId, setSessionId]               = useState(() => generateSessionId());
  const [conversationActive, setConversationActive] = useState(false);

  // ---------------------------------------------------------------------------
  // resetSession — called after SUCCESS or MAX_ROUNDS_REACHED
  // ---------------------------------------------------------------------------
  const resetSession = useCallback(() => {
    setSessionId(generateSessionId());
    setConversationActive(false);
  }, []);

  // ---------------------------------------------------------------------------
  // handleSendMessage — main message dispatcher
  // ---------------------------------------------------------------------------
  const handleSendMessage = async (text) => {
    // 1. Add user message bubble immediately
    const userMessage = { sender: 'user', text };
    setMessages((prev) => [...prev, userMessage]);
    setIsLoading(true);

    // 2. Determine session: reuse existing if conversation is active
    const currentSessionId = sessionId;

    try {
      // 3. Always call the conversational /api/predict/chat endpoint
      const response = await predictChat(text, currentSessionId);

      // 4. Mark conversation as active so the next message reuses the session
      setConversationActive(true);

      // 5. Route response by status
      switch (response.status) {

        // ── Bot needs more symptoms ──────────────────────────────────────
        case 'NEEDS_MORE': {
          const botMessage = {
            sender:             'bot',
            isNeedsMore:        true,
            round:              response.round,
            recognizedSymptoms: response.recognized_symptoms  || [],
            accumulatedSymptoms:response.accumulated_symptoms || [],
            suggestedSymptoms:  response.suggested_symptoms   || [],
            message:            response.message              || '',
          };
          setMessages((prev) => [...prev, botMessage]);
          break;
        }

        // ── High confidence — full diagnosis ─────────────────────────────
        case 'SUCCESS': {
          const botMessage = {
            sender: 'bot',
            text:   'Here is the AI diagnostic assessment for your symptoms:',
            predictionData: {
              disease:        response.disease,
              confidence:     response.confidence,
              severity:       response.severity,
              description:    response.description,
              precautions:    response.precautions,
              medicine:       response.medicine,
              specialist:     response.specialist,
              recommendation: response.recommendation,
            },
          };
          setMessages((prev) => [...prev, botMessage]);
          // Reset so next message starts fresh
          resetSession();
          break;
        }

        // ── 3 rounds exhausted — defer to physician ───────────────────────
        case 'MAX_ROUNDS_REACHED': {
          const botMessage = {
            sender:      'bot',
            isMaxRounds: true,
            message:     response.message,
          };
          setMessages((prev) => [...prev, botMessage]);
          resetSession();
          break;
        }

        // ── NLP found nothing useful ──────────────────────────────────────
        case 'NO_SYMPTOMS': {
          setMessages((prev) => [
            ...prev,
            {
              sender: 'bot',
              text:   response.message ||
                      "I couldn't recognise any symptoms. Please describe what you're feeling.",
            },
          ]);
          // Don't reset — let the user try again in the same session
          break;
        }

        // ── Unexpected status — graceful fallback ─────────────────────────
        default: {
          setMessages((prev) => [
            ...prev,
            {
              sender: 'bot',
              text: response.message || 'An unexpected response was received. Please try again.',
            },
          ]);
          resetSession();
        }
      }
    } catch (error) {
      // Network / server error
      setMessages((prev) => [
        ...prev,
        { sender: 'bot', text: `⚠️ Error: ${error.message}` },
      ]);
      resetSession();
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="chatpage fade-in-up">
      <div className="chatpage-grid">
        {/* Sidebar Guidelines */}
        <div className="chat-sidebar">
          <div className="sidebar-card">
            <h4 className="sidebar-title">
              <Info size={16} />
              <span>Symptom Checker Guide</span>
            </h4>
            <p className="sidebar-desc">
              Get the most accurate predictive results by following these guidelines:
            </p>
            <ul className="guide-list">
              <li>
                <strong>Be Descriptive:</strong> Enter your main symptoms (e.g. "I have fever and shivering").
              </li>
              <li>
                <strong>Follow Up:</strong> When asked, add more symptoms — the bot remembers what you said before.
              </li>
              <li>
                <strong>Avoid Negations:</strong> Do not write "no fever" as it may extract incorrect symptom entities.
              </li>
            </ul>
          </div>

          <div className="sidebar-card status-card">
            <h4 className="sidebar-title">
              <ShieldCheck size={16} />
              <span>System Verification</span>
            </h4>
            <div className="status-item">
              <span className="dot active"></span>
              <span>BioBERT Matcher: Online</span>
            </div>
            <div className="status-item">
              <span className="dot active"></span>
              <span>Predictor API: Connected</span>
            </div>
            {conversationActive && (
              <div className="status-item">
                <span className="dot active" style={{ background: '#3b82f6' }}></span>
                <span>Session: Active</span>
              </div>
            )}
          </div>
        </div>

        {/* Chat Interface Container */}
        <div className="chat-main-container">
          <div className="chat-header-bar">
            <MessageSquare className="chat-header-icon" />
            <div>
              <h3>MediPredict Clinical Chat</h3>
              <p>State-of-the-art BioBERT symptom assessment</p>
            </div>
          </div>

          <ChatWindow messages={messages} isLoading={isLoading} />
          <ChatInput onSendMessage={handleSendMessage} disabled={isLoading} />
        </div>
      </div>
    </div>
  );
};

export default ChatPage;

