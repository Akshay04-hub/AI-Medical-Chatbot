import React, { useState } from 'react';
import { Send } from 'lucide-react';
import './ChatInput.css';

const ChatInput = ({ onSendMessage, disabled }) => {
  const [text, setText] = useState('');

  const handleSubmit = (e) => {
    e.preventDefault();
    if (!text.trim() || disabled) return;
    onSendMessage(text.trim());
    setText('');
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      handleSubmit(e);
    }
  };

  const suggestionTags = [
    'fever and headache',
    'cough, chest pain, and shortness of breath',
    'runny nose and continuous sneezing',
    'vomiting, sweating, and chest pain',
  ];

  return (
    <div className="chat-input-area">
      <div className="suggestions-container">
        <span className="suggestions-label">Suggestions:</span>
        <div className="suggestions-list">
          {suggestionTags.map((tag, idx) => (
            <button
              key={idx}
              type="button"
              className="suggestion-tag"
              onClick={() => {
                if (!disabled) {
                  setText(tag);
                }
              }}
              disabled={disabled}
            >
              {tag}
            </button>
          ))}
        </div>
      </div>

      <form onSubmit={handleSubmit} className="chat-form">
        <input
          type="text"
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Describe your symptoms in detail (e.g., I have high fever and muscle pain)..."
          disabled={disabled}
          className="chat-text-input"
        />
        <button
          type="submit"
          disabled={disabled || !text.trim()}
          className="chat-send-btn"
          aria-label="Send message"
        >
          <Send size={16} />
        </button>
      </form>
    </div>
  );
};

export default ChatInput;
