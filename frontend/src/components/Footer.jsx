import React from 'react';
import './Footer.css';

const Footer = () => {
  return (
    <footer className="footer">
      <div className="footer-container">
        <div className="footer-info">
          <p className="footer-title">MediPredict AI</p>
          <p className="footer-subtitle">
            Advanced Disease Prediction & Healthcare Recommendations using BioBERT NLP.
          </p>
        </div>
        <div className="footer-disclaimer">
          <p>
            <strong>Disclaimer:</strong> This chatbot is an AI-assisted diagnostic assistant designed for preliminary symptom assessment. It does NOT provide formal medical diagnoses or prescriptions. Always consult a qualified healthcare provider for clinical assessments and treatments.
          </p>
        </div>
        <div className="footer-bottom">
          <p>&copy; {new Date().getFullYear()} MediPredict AI. All rights reserved.</p>
        </div>
      </div>
    </footer>
  );
};

export default Footer;
