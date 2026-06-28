import React from 'react';
import { User, Activity, AlertTriangle, Stethoscope, XCircle } from 'lucide-react';
import PredictionCard from './PredictionCard';
import './MessageBubble.css';

const MessageBubble = ({ message }) => {
  const {
    sender,
    text,
    // Legacy low-confidence (kept for /api/predict/ backward compat)
    isLowConfidence,
    recognizedSymptoms,
    confidence,
    // New conversational types
    isNeedsMore,
    isMaxRounds,
    accumulatedSymptoms,
    suggestedSymptoms,
    round,
    // Full prediction
    predictionData,
  } = message;

  const isUser = sender === 'user';

  // ── NEEDS_MORE — doctor-style follow-up question card ─────────────────────
  // Replaces the old amber warning card. Blue/teal tone = "asking", not "error".
  if (!isUser && isNeedsMore) {
    const hasRecognized  = recognizedSymptoms  && recognizedSymptoms.length  > 0;
    const hasAccumulated = accumulatedSymptoms && accumulatedSymptoms.length > 0;
    const hasSuggested   = suggestedSymptoms   && suggestedSymptoms.length   > 0;

    return (
      <div className="message-row bot-row fade-in-up">
        <div className="avatar bot-avatar">
          <Stethoscope size={16} />
        </div>
        <div className="needs-more-card">
          {/* Header */}
          <div className="nm-header">
            <Stethoscope className="nm-icon" size={18} />
            <span className="nm-title">
              {round === 1 ? 'Just a few more details…' : 'Almost there…'}
            </span>
          </div>

          {/* What was recognised this turn */}
          {hasRecognized && (
            <div className="nm-section">
              <span className="nm-label">I recognised:</span>
              <ul className="nm-symptom-list">
                {recognizedSymptoms.map((sym, idx) => (
                  <li key={idx} className="nm-symptom-item nm-recognised">
                    ✓ {sym.replace(/_/g, ' ')}
                  </li>
                ))}
              </ul>
            </div>
          )}

          {/* All symptoms collected so far (round 2+) */}
          {round > 1 && hasAccumulated && (
            <div className="nm-section">
              <span className="nm-label">Current symptoms on file:</span>
              <ul className="nm-symptom-list">
                {accumulatedSymptoms.map((sym, idx) => (
                  <li key={idx} className="nm-symptom-item nm-accumulated">
                    • {sym.replace(/_/g, ' ')}
                  </li>
                ))}
              </ul>
            </div>
          )}

          {/* Suggested follow-up symptoms */}
          {hasSuggested && (
            <div className="nm-section">
              <span className="nm-label">Do you also have any of these?</span>
              <ul className="nm-symptom-list">
                {suggestedSymptoms.map((sym, idx) => (
                  <li key={idx} className="nm-symptom-item nm-suggested">
                    • {sym.replace(/_/g, ' ')}
                  </li>
                ))}
              </ul>
            </div>
          )}

          {/* Footer prompt */}
          <div className="nm-footer">
            Please tell me whichever symptoms apply to you.
          </div>
        </div>
      </div>
    );
  }

  // ── MAX_ROUNDS_REACHED — physician referral message ───────────────────────
  if (!isUser && isMaxRounds) {
    return (
      <div className="message-row bot-row fade-in-up">
        <div className="avatar bot-avatar">
          <XCircle size={16} />
        </div>
        <div className="max-rounds-card">
          <div className="mr-header">
            <XCircle className="mr-icon" size={18} />
            <span className="mr-title">Diagnosis Inconclusive</span>
          </div>
          <p className="mr-body">
            {message.message ||
              "I'm still not confident enough to identify your condition. " +
              'Please consult a qualified physician for a proper diagnosis.'}
          </p>
        </div>
      </div>
    );
  }

  // ── Legacy LOW_CONFIDENCE (backward compat for direct /api/predict/ calls) ─
  if (!isUser && isLowConfidence) {
    return (
      <div className="message-row bot-row fade-in-up">
        <div className="avatar bot-avatar">
          <Activity size={16} />
        </div>
        <div className="warning-card">
          <div className="warning-header">
            <AlertTriangle className="warning-icon" size={20} />
            <span className="warning-title">Please provide more symptoms.</span>
          </div>
          {recognizedSymptoms && recognizedSymptoms.length > 0 && (
            <div className="warning-section">
              <span className="warning-label">Recognized Symptoms:</span>
              <ul className="warning-symptom-list">
                {recognizedSymptoms.map((sym, idx) => (
                  <li key={idx} className="warning-symptom-item">
                    • {sym.replace(/_/g, ' ')}
                  </li>
                ))}
              </ul>
            </div>
          )}
          {confidence !== undefined && confidence !== null && (
            <div className="warning-section warning-confidence-box">
              <span className="warning-label">Confidence Score:</span>
              <span className="warning-value">{confidence}%</span>
            </div>
          )}
        </div>
      </div>
    );
  }

  // ── Standard message / prediction card ────────────────────────────────────
  return (
    <div className={`message-row ${isUser ? 'user-row' : 'bot-row'} fade-in-up`}>
      <div className={`avatar ${isUser ? 'user-avatar' : 'bot-avatar'}`}>
        {isUser ? <User size={16} /> : <Activity size={16} />}
      </div>
      <div className="message-content">
        {text && <div className="message-bubble">{text}</div>}
        {predictionData && <PredictionCard prediction={predictionData} />}
      </div>
    </div>
  );
};

export default MessageBubble;

