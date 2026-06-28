import React from 'react';
import { Link, useLocation } from 'react-router-dom';
import { Activity, MessageSquare, Info, Home } from 'lucide-react';
import './Navbar.css';

const Navbar = () => {
  const location = useLocation();

  return (
    <nav className="navbar">
      <div className="navbar-container">
        <Link to="/" className="navbar-brand">
          <div className="navbar-brand-logo">
            <Activity className="navbar-brand-icon" size={24} />
          </div>
          <span className="navbar-brand-text">
            MediPredict<span className="text-ai">AI</span>
          </span>
        </Link>
        
        <div className="navbar-links">
          <Link to="/" className={`navbar-link ${location.pathname === '/' ? 'active' : ''}`}>
            <Home size={18} />
            <span>Home</span>
          </Link>
          <Link to="/chat" className={`navbar-link ${location.pathname === '/chat' ? 'active' : ''}`}>
            <MessageSquare size={18} />
            <span>Chatbot</span>
          </Link>
          <Link to="/about" className={`navbar-link ${location.pathname === '/about' ? 'active' : ''}`}>
            <Info size={18} />
            <span>About</span>
          </Link>
        </div>
      </div>
    </nav>
  );
};

export default Navbar;
