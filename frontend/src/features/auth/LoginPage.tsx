import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import LoginForm, { AuthSubmitHandler } from './LoginForm';
import BrandingPanel from './BrandingPanel';
import { useTransition } from '../../context/TransitionContext';
import './login.css';

interface LoginPageProps {
  onSubmit?: AuthSubmitHandler;
}

export default function LoginPage({ onSubmit }: LoginPageProps) {
  const [transitionState, setTransitionState] = useState<'idle' | 'button-transforming'>('idle');
  const navigate = useNavigate();
  const { startTransition } = useTransition();

  const handleLoginSuccess = () => {
    const prefersReducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    if (prefersReducedMotion) {
      navigate('/overview', { replace: true });
    } else {
      // 0.0s - 0.4s: Button transforms
      setTransitionState('button-transforming');

      setTimeout(() => {
        const buttonEl = document.querySelector('.roadintel-submit');
        let cx = window.innerWidth / 2;
        let cy = window.innerHeight / 2;

        if (buttonEl) {
          const rect = buttonEl.getBoundingClientRect();
          cx = rect.left + rect.width / 2;
          cy = rect.top + rect.height / 2;
        }

        const w = window.innerWidth;
        const h = window.innerHeight;
        const distTopLeft = Math.hypot(cx, cy);
        const distTopRight = Math.hypot(w - cx, cy);
        const distBottomLeft = Math.hypot(cx, h - cy);
        const distBottomRight = Math.hypot(w - cx, h - cy);
        const calculatedMaxRadius = Math.max(distTopLeft, distTopRight, distBottomLeft, distBottomRight);

        // Handoff to global transition context
        startTransition({ x: cx, y: cy }, calculatedMaxRadius);
      }, 400); // button transforms for 400ms
    }
  };

  return (
    <main className={`roadintel-login-page state-${transitionState}`}>
      <BrandingPanel />
      <section className="roadintel-form-panel" aria-labelledby="roadintel-login-title">
        <div className="roadintel-form-wrap">
          <div className="roadintel-wordmark">
            <span className="roadintel-wordmark-icon">
              <span />
              <span />
              <span />
            </span>
            <span>ROADINTEL</span>
          </div>
          <div className="roadintel-form-heading">
            <span className="roadintel-eyebrow">SECURE WORKSPACE ACCESS</span>
            <h2 id="roadintel-login-title">Welcome back.</h2>
            <p>Sign in to continue to your road intelligence workspace.</p>
            <p className="roadintel-login-subtitle">AI-POWERED ROAD NETWORK INTELLIGENCE</p>
          </div>
          <LoginForm onSubmit={onSubmit} onSuccess={handleLoginSuccess} />
          <p className="roadintel-form-footer">
            RoadIntel GeoAI Engine <span>·</span> v1.0
          </p>
        </div>
      </section>
    </main>
  );
}
