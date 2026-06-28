import React from 'react';
import { Activity, ShieldAlert, Cpu, Heart, CheckCircle } from 'lucide-react';
import './AboutPage.css';

const AboutPage = () => {
  return (
    <div className="about-page fade-in-up">
      <header className="about-header text-center">
        <div className="about-logo">
          <Activity size={32} />
        </div>
        <h1>About MediPredict AI</h1>
        <p className="subtitle">
          An intelligent healthcare assistant combining clinical NLP and machine learning.
        </p>
      </header>

      {/* Model Section */}
      <section className="about-section card-layout">
        <div className="section-content">
          <h2 className="section-title">
            <Cpu className="section-title-icon" />
            <span>AI Neural Architecture</span>
          </h2>
          <p>
            MediPredict AI uses a state-of-the-art multi-stage architecture to understand and predict health conditions based on natural descriptions.
          </p>
          
          <div className="architecture-steps">
            <div className="arch-step">
              <div className="step-num">1</div>
              <div>
                <h5>BioBERT Entity Extractor</h5>
                <p>
                  User inputs are processed through BioBERT (Bidirectional Encoder Representations from Transformers for Biomedical Text Mining), pre-trained on millions of medical journals from PubMed. It extracts relevant medical phrases while filtering out negation (e.g. "no fever").
                </p>
              </div>
            </div>

            <div className="arch-step">
              <div className="step-num">2</div>
              <div>
                <h5>Medical Entity Matcher</h5>
                <p>
                  Extracted phrases are normalized using exact token searches and fuzzy String similarity score thresholds to resolve colloquial terms to the official dataset lexicon.
                </p>
              </div>
            </div>

            <div className="arch-step">
              <div className="step-num">3</div>
              <div>
                <h5>Random Forest Classifier</h5>
                <p>
                  A pre-trained ML classifier (`best_model.joblib`) computes prediction probabilities across 41 distinct diseases. If prediction confidence drops below 80%, the system flags it as low confidence to prevent false diagnoses.
                </p>
              </div>
            </div>

            <div className="arch-step">
              <div className="step-num">4</div>
              <div>
                <h5>Healthcare Routing Services</h5>
                <p>
                  Diseases are dynamically classified as either `MINOR` or `SEVERE`. Minor cases receive descriptions, precaution checklists, and a default pharmacy advice disclaimer. Severe cases receive specialist doctor referrals and consultation advisories.
                </p>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Technology Specifications */}
      <section className="about-section spec-section">
        <h3>System Tech Stack</h3>
        <div className="specs-grid">
          <div className="spec-item">
            <strong>Frontend Framework</strong>
            <span>React 18 (Vite Bundler)</span>
          </div>
          <div className="spec-item">
            <strong>Routing</strong>
            <span>React Router DOM v6</span>
          </div>
          <div className="spec-item">
            <strong>HTTP Client</strong>
            <span>Axios</span>
          </div>
          <div className="spec-item">
            <strong>NLP Engine</strong>
            <span>BioBERT (PyTorch & Hugging Face)</span>
          </div>
          <div className="spec-item">
            <strong>ML Classifier</strong>
            <span>Random Forest (Scikit-Learn)</span>
          </div>
          <div className="spec-item">
            <strong>Backend Core</strong>
            <span>Flask (Python 3)</span>
          </div>
        </div>
      </section>

      {/* Safety & Compliance Disclaimer */}
      <section className="about-section disclaimer-box-about">
        <div className="disclaimer-title-row">
          <ShieldAlert className="disclaimer-alert-icon" size={24} />
          <h4>HIPAA & Clinical Guidelines Compliance Notice</h4>
        </div>
        <div className="disclaimer-content-about">
          <p>
            MediPredict AI is designed strictly as a diagnostic support demonstration tool. It does not replace real clinical decision-making. No personally identifiable medical records (PII) are stored, keeping consultations confidential and anonymous.
          </p>
          <ul className="guidelines-checklist">
            <li>
              <CheckCircle size={14} className="check-icon" />
              <span>Predictions are preliminary and educational.</span>
            </li>
            <li>
              <CheckCircle size={14} className="check-icon" />
              <span>Always verify predictions with standard clinical tests (blood profiles, physical exams).</span>
            </li>
            <li>
              <CheckCircle size={14} className="check-icon" />
              <span>For critical emergencies (chest pain, paralysis symptoms), bypass AI and call emergency services immediately.</span>
            </li>
          </ul>
        </div>
      </section>
    </div>
  );
};

export default AboutPage;
