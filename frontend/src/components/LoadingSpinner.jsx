import React from 'react';
import './LoadingSpinner.css';

const LoadingSpinner = () => {
  return (
    <div className="typing-indicator">
      <span className="dot"></span>
      <span className="dot"></span>
      <span className="dot"></span>
      <span className="typing-text">MediPredict AI is analyzing your symptoms...</span>
    </div>
  );
};

export default LoadingSpinner;
