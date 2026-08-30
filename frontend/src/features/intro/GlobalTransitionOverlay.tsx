import { useEffect, useRef } from 'react';
import { useNavigate } from 'react-router-dom';
import { useTransition } from '../../context/TransitionContext';

export default function GlobalTransitionOverlay() {
  const { state, buttonCenter, maxRadius, setStage, resetTransition } = useTransition();
  const videoRef = useRef<HTMLVideoElement>(null);
  const navigate = useNavigate();

  const handleVideoEnded = () => {
    // Hold final frame
    setStage('settled');
  };

  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;

    if (state === 'playing-fullscreen') {
      // Start playing the video ONLY when the circle is full screen!
      video.play().catch(err => {
        console.warn("Video play failed:", err);
      });
    } else {
      video.pause();
    }
  }, [state]);

  useEffect(() => {
    if (state === 'revealing-gradual-init') {
      const timer = setTimeout(() => {
        setStage('revealing-gradual');
      }, 50);
      return () => clearTimeout(timer);
    }

    if (state === 'revealing-gradual') {
      const timer = setTimeout(() => {
        setStage('revealing-rapid');
      }, 1800); // 1.8s gradual expansion (0.4s to 2.2s)
      return () => clearTimeout(timer);
    }

    if (state === 'revealing-rapid') {
      const timer = setTimeout(() => {
        setStage('playing-fullscreen');
        // Pre-navigate to overview behind the video so it loads under the overlay
        navigate('/overview', { replace: true });
      }, 400); // 0.4s rapid cover (2.2s to 2.6s)
      return () => clearTimeout(timer);
    }

    if (state === 'settled') {
      // Hold for 300ms
      const timer = setTimeout(() => {
        setStage('sliding');
      }, 300);
      return () => clearTimeout(timer);
    }

    if (state === 'sliding') {
      const timer = setTimeout(() => {
        setStage('completed');
      }, 1200); // 1.2s slide left
      return () => clearTimeout(timer);
    }

    if (state === 'completed') {
      resetTransition();
    }
  }, [state, setStage, resetTransition, navigate]);

  if (state === 'idle') return null;

  const prefersReducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  if (prefersReducedMotion) {
    if (state === 'button-transforming') {
      // Trigger instant crossfade fallback
      setTimeout(() => {
        navigate('/overview', { replace: true });
        resetTransition();
      }, 500);
    }
    return null;
  }

  const gradualRadius = Math.max(120, maxRadius * 0.22);

  // Dynamic clip-path style based on state
  let clipPath = 'circle(0px at 0px 0px)';
  let clipTransition = 'none';

  if (state === 'button-transforming') {
    clipPath = `circle(0px at ${buttonCenter.x}px ${buttonCenter.y}px)`;
    clipTransition = 'none';
  } else if (state === 'revealing-gradual-init') {
    clipPath = `circle(20px at ${buttonCenter.x}px ${buttonCenter.y}px)`;
    clipTransition = 'none';
  } else if (state === 'revealing-gradual') {
    clipPath = `circle(${gradualRadius}px at ${buttonCenter.x}px ${buttonCenter.y}px)`;
    clipTransition = 'clip-path 1.8s cubic-bezier(0.25, 0.8, 0.25, 1)';
  } else if (state === 'revealing-rapid') {
    clipPath = `circle(${maxRadius}px at ${buttonCenter.x}px ${buttonCenter.y}px)`;
    clipTransition = 'clip-path 0.4s cubic-bezier(0.4, 0, 0.2, 1)';
  } else {
    clipPath = 'none';
    clipTransition = 'none';
  }

  const containerStyle: React.CSSProperties = {
    position: 'fixed',
    inset: 0,
    zIndex: 10000,
    background: '#080d15',
    overflow: 'hidden',
    clipPath,
    transition: clipTransition,
    opacity: state === 'completed' ? 0 : 1,
    pointerEvents: state === 'sliding' || state === 'completed' ? 'none' : 'auto',
  };

  const videoStyle: React.CSSProperties = {
    position: 'absolute',
    inset: 0,
    width: '100%',
    height: '100%',
    objectFit: 'cover',
    objectPosition: 'center',
    transform: state === 'sliding' ? 'translateX(-22%) scale(0.96)' : 'translateX(0%) scale(1)',
    opacity: state === 'sliding' ? 0 : 1,
    transition: 'transform 1.2s cubic-bezier(0.25, 0.8, 0.25, 1), opacity 1.2s cubic-bezier(0.25, 0.8, 0.25, 1)',
  };

  // Calculate coordinates and transitions for the glowing edge ring
  let currentRadius = 0;
  let transitionDuration = 'none';

  if (state === 'button-transforming') {
    currentRadius = 0;
    transitionDuration = 'none';
  } else if (state === 'revealing-gradual-init') {
    currentRadius = 20;
    transitionDuration = 'none';
  } else if (state === 'revealing-gradual') {
    currentRadius = gradualRadius;
    transitionDuration = 'all 1.8s cubic-bezier(0.25, 0.8, 0.25, 1)';
  } else if (state === 'revealing-rapid' || state === 'playing-fullscreen' || state === 'settled' || state === 'sliding' || state === 'completed') {
    currentRadius = maxRadius;
    transitionDuration = 'all 0.4s cubic-bezier(0.4, 0, 0.2, 1)';
  }

  const isGlowActive =
    state === 'revealing-gradual-init' ||
    state === 'revealing-gradual' ||
    state === 'revealing-rapid';

  const glowStyle: React.CSSProperties = {
    position: 'fixed',
    left: buttonCenter.x - currentRadius,
    top: buttonCenter.y - currentRadius,
    width: currentRadius * 2,
    height: currentRadius * 2,
    borderRadius: '50%',
    border: '2px solid #55e0c1',
    boxShadow: '0 0 35px rgba(85, 224, 193, 0.9), inset 0 0 20px rgba(85, 224, 193, 0.5)',
    pointerEvents: 'none',
    opacity: isGlowActive ? 1 : 0,
    transition: isGlowActive ? transitionDuration : 'opacity 0.3s ease',
    zIndex: 10001,
  };

  const showSkip = state === 'revealing-gradual' || state === 'revealing-rapid' || state === 'playing-fullscreen';

  const handleSkip = () => {
    navigate('/overview', { replace: true });
    setStage('completed');
  };

  return (
    <>
      <div style={containerStyle} aria-label="RoadIntel introduction">
        <video
          ref={videoRef}
          src="/roadintel-intro.mp4"
          playsInline
          muted={false}
          controls={false}
          onEnded={handleVideoEnded}
          style={videoStyle}
        />
        {showSkip && (
          <>
            <div className="roadintel-video-shade" style={{ opacity: state === 'playing-fullscreen' ? 1 : 0, transition: 'opacity 0.5s ease' }} aria-hidden="true" />
            <button
              className="roadintel-video-skip"
              type="button"
              onClick={handleSkip}
              style={{ opacity: state === 'playing-fullscreen' ? 1 : 0, transition: 'opacity 0.5s ease' }}
            >
              Skip Intro <span>↗</span>
            </button>
          </>
        )}
      </div>
      <div style={glowStyle} aria-hidden="true" />
    </>
  );
}
