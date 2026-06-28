import React from 'react';
import { ShieldCheck, AlertOctagon, HelpCircle, CheckCircle, Stethoscope, Pill } from 'lucide-react';
import './PredictionCard.css';

const PredictionCard = ({ prediction }) => {
  const { 
    disease, 
    confidence, 
    severity, 
    description, 
    precautions, 
    medicine, 
    specialist, 
    recommendation 
  } = prediction;

  // Determine progress color class based on user request mapping
  const getProgressColorClass = (conf) => {
    if (conf >= 90) return 'progress-green';
    if (conf >= 80) return 'progress-orange';
    return 'progress-red';
  };

  const isSevere = severity === 'SEVERE';
  const progressColorClass = getProgressColorClass(confidence);

  return (
    <div className={`prediction-card ${isSevere ? 'severe-border' : 'minor-border'}`}>
      <div className="prediction-header">
        <div className="disease-info-header">
          <span className="disease-label">Predicted Disease</span>
          <h3 className="disease-name">{disease}</h3>
        </div>
        <div className={`severity-badge ${isSevere ? 'severe' : 'minor'}`}>
          {isSevere ? <AlertOctagon size={14} /> : <ShieldCheck size={14} />}
          <span>{severity}</span>
        </div>
      </div>

      <div className="prediction-metrics">
        <div className="metric-box">
          <span className="metric-label">Confidence Score</span>
          <div className="confidence-indicator-container">
            <div className="progress-bar-wrapper">
              <div 
                className={`progress-bar-fill ${progressColorClass}`} 
                style={{ width: `${confidence}%` }}
              ></div>
            </div>
            <span className="confidence-text">{confidence}%</span>
          </div>
        </div>
      </div>

      {description && (
        <div className="prediction-section">
          <h4 className="section-title">
            <HelpCircle size={16} className="title-icon" />
            <span>About the Condition</span>
          </h4>
          <p className="description-text">{description}</p>
        </div>
      )}

      {precautions && precautions.length > 0 && (
        <div className="prediction-section">
          <h4 className="section-title">
            <CheckCircle size={16} className="title-icon" />
            <span>Recommended Precautions</span>
          </h4>
          <ul className="precautions-list">
            {precautions.map((prec, idx) => (
              <li key={idx} className="precaution-item">
                <span className="bullet">&bull;</span>
                <span className="item-text">{prec}</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      <div className="prediction-action-box">
        {isSevere ? (
          <>
            <div className="action-header">
              <Stethoscope className="action-icon severe-icon" />
              <div>
                <h5 className="action-title">Recommended Specialist</h5>
                <p className="action-value">{specialist}</p>
              </div>
            </div>
            <div className="action-body severe-bg">
              <p className="recommendation-text">
                <strong>Emergency Action:</strong> {recommendation || 'Consult immediately.'}
              </p>
            </div>
          </>
        ) : (
          <>
            <div className="action-header">
              <Pill className="action-icon minor-icon" />
              <div>
                <h5 className="action-title">First Aid Guidance</h5>
                <p className="action-value">{medicine || 'Consult physician before taking medicines.'}</p>
              </div>
            </div>
            <div className="action-body minor-bg">
              <p className="recommendation-text">
                Rest and follow the precautions list above. If symptoms persist, seek medical review.
              </p>
            </div>
          </>
        )}
      </div>
    </div>
  );
};

export default PredictionCard;
