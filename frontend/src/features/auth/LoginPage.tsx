import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import LoginForm, { AuthSubmitHandler } from './LoginForm';
import BrandingPanel from './BrandingPanel';
import RoadIntelIntro from '../intro/RoadIntelIntro';
import './login.css';

interface LoginPageProps {
  onSubmit?: AuthSubmitHandler;
}

export default function LoginPage({ onSubmit }: LoginPageProps) {
  const [showIntro, setShowIntro] = useState(false);
  const navigate = useNavigate();

  const handleLoginSuccess = () => {
    setShowIntro(true);
  };

  const handleIntroComplete = () => {
    setShowIntro(false);
    navigate('/overview', { replace: true });
  };

  return (
    <main className="roadintel-login-page">
      {showIntro && (
        <RoadIntelIntro
          onComplete={handleIntroComplete}
          onSkip={handleIntroComplete}
        />
      )}
      <BrandingPanel />
      <section className="roadintel-form-panel" aria-labelledby="roadintel-login-title">
        <div className="roadintel-form-wrap">
          <div className="roadintel-wordmark"><span className="roadintel-wordmark-icon"><span /><span /><span /></span><span>ROADINTEL</span></div>
          <div className="roadintel-form-heading">
            <span className="roadintel-eyebrow">SECURE WORKSPACE ACCESS</span>
            <h2 id="roadintel-login-title">Welcome back.</h2>
            <p>Sign in to continue to your road intelligence workspace.</p>
            <p className="roadintel-login-subtitle">AI-POWERED ROAD NETWORK INTELLIGENCE</p>
          </div>
          <LoginForm onSubmit={onSubmit} onSuccess={handleLoginSuccess} />
          <p className="roadintel-form-footer">RoadIntel GeoAI Engine <span>·</span> v1.0</p>
        </div>
      </section>
    </main>
  );
}
