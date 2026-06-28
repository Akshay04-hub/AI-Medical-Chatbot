import React from 'react';
import { Link } from 'react-router-dom';
import { MessageSquare, ShieldCheck, HeartPulse, Brain, AlertTriangle } from 'lucide-react';
import './HomePage.css';

const HomePage = () => {
  return (
    <div className="homepage fade-in-up">
      {/* Hero Section */}
      <section className="hero-section">
        <div className="hero-content">
          <div className="hero-badge">
            <HeartPulse size={14} className="hero-badge-icon" />
            <span>AI-Driven Diagnosis</span>
          </div>
          <h1 className="hero-title">
            Smart Symptom Assessment <br />
            Powered by <span className="text-highlight">BioBERT</span>
          </h1>
          <p className="hero-subtitle">
            Instantly analyze symptoms, predict potential diseases, and receive trusted precautions or specialist referrals using advanced biomedical NLP models.
          </p>
          <div className="hero-cta">
            <Link to="/chat" className="btn btn-primary">
              <MessageSquare size={18} />
              <span>Start Symptom Check</span>
            </Link>
            <Link to="/about" className="btn btn-secondary">
              Learn How It Works
            </Link>
          </div>
        </div>
        <div className="hero-graphic">
          <div className="pulse-circle"></div>
          <div className="pulse-circle-outer"></div>
          <div className="graphic-card">
            <Brain size={48} className="graphic-icon" />
            <h3>BioBERT Model</h3>
            <p>94% Accuracy Entity Matcher</p>
          </div>
        </div>
      </section>

      {/* Disclaimer Card (below Hero, as requested) */}
      <section className="disclaimer-section">
        <div className="disclaimer-card">
          <div className="disclaimer-header">
            <AlertTriangle className="disclaimer-icon" size={24} />
            <h3 className="disclaimer-title">Medical Disclaimer</h3>
          </div>
          <p className="disclaimer-text">
            This chatbot provides AI-assisted preliminary health guidance and should not replace consultation with a qualified medical professional. In case of emergencies, seek immediate medical attention.
          </p>
        </div>
      </section>

      {/* Features Grid */}
      <section className="features-section">
        <div className="section-header">
          <h2 className="section-main-title">Core Chatbot Features</h2>
          <p className="section-subtitle-text">
            Connecting biomedical deep learning with practical clinical workflows.
          </p>
        </div>

        <div className="features-grid">
          <div className="feature-card">
            <div className="feature-icon-wrapper primary-bg">
              <Brain size={24} className="feature-icon" />
            </div>
            <h4>BioBERT Symptom Extraction</h4>
            <p>
              Interprets natural language queries using deep pre-trained BERT embeddings trained on massive PubMed literature.
            </p>
          </div>

          <div className="feature-card">
            <div className="feature-icon-wrapper success-bg">
              <ShieldCheck size={24} className="feature-icon" />
            </div>
            <h4>Automatic Severity Check</h4>
            <p>
              Instantly classifies predicted diseases into minor or severe categories to route your health priorities.
            </p>
          </div>

          <div className="feature-card">
            <div className="feature-icon-wrapper info-bg">
              <MessageSquare size={24} className="feature-icon" />
            </div>
            <h4>Medicine Guidelines</h4>
            <p>
              Provides description guidelines and standard self-care remedies derived from clinical precaution datasets.
            </p>
          </div>

          <div className="feature-card">
            <div className="feature-icon-wrapper warning-bg">
              <HeartPulse size={24} className="feature-icon" />
            </div>
            <h4>Specialist Referral</h4>
            <p>
              Directs severe conditions (such as cardiovascular or respiratory attacks) to relevant medical specialties instantly.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
};

export default HomePage;
