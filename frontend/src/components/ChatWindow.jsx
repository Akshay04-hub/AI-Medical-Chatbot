import React, { useEffect, useRef } from 'react';
import MessageBubble from './MessageBubble';
import LoadingSpinner from './LoadingSpinner';
import './ChatWindow.css';

const ChatWindow = ({ messages, isLoading }) => {
  const messagesEndRef = useRef(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, isLoading]);

  return (
    <div className="chat-window">
      <div className="messages-list">
        {messages.length === 0 ? (
          <div className="empty-chat-state">
            <div className="welcome-emoji">💬</div>
            <h3>Symptom Checker Chat</h3>
            <p>
              Please enter your current symptoms below. The AI model will process them, extract entities using BioBERT, and predict the potential disease along with self-care precautions or specialized doctor recommendations.
            </p>
          </div>
        ) : (
          messages.map((msg, index) => (
            <MessageBubble key={index} message={msg} />
          ))
        )}
        
        {isLoading && (
          <div className="loading-row">
            <LoadingSpinner />
          </div>
        )}
        
        <div ref={messagesEndRef} />
      </div>
    </div>
  );
};

export default ChatWindow;
