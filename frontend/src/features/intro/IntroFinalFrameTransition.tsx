import { useEffect, useRef, useState } from 'react';

interface IntroFinalFrameTransitionProps {
  onComplete: () => void;
  onSlideStart: () => void;
}

type Stage = 'loading' | 'settled' | 'sliding' | 'done';

export default function IntroFinalFrameTransition({
  onComplete,
  onSlideStart
}: IntroFinalFrameTransitionProps) {
  const [stage, setStage] = useState<Stage>('loading');
  const videoRef = useRef<HTMLVideoElement>(null);

  const handleSeeked = () => {
    // 0.0s: Video has seeked to the final frame. Settle it.
    setStage('settled');
  };

  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;

    const handleLoadedMetadata = () => {
      video.currentTime = video.duration - 0.6;
    };

    if (video.duration) {
      video.currentTime = video.duration - 0.6;
    } else {
      video.addEventListener('loadedmetadata', handleLoadedMetadata);
    }

    return () => {
      video.removeEventListener('loadedmetadata', handleLoadedMetadata);
    };
  }, []);

  useEffect(() => {
    if (stage === 'settled') {
      // 0.0 - 0.3s: Settle phase (hold the final frame briefly)
      const slideTimeout = setTimeout(() => {
        setStage('sliding');
        onSlideStart();
      }, 300);
      return () => clearTimeout(slideTimeout);
    }
    
    if (stage === 'sliding') {
      // 0.3 - 1.5s: Slide phase (moves left and fades over 1.2 seconds)
      const doneTimeout = setTimeout(() => {
        setStage('done');
        onComplete();
      }, 1200);
      return () => clearTimeout(doneTimeout);
    }
  }, [stage, onSlideStart, onComplete]);

  const prefersReducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // Render a simple short crossfade if prefers-reduced-motion is active
  if (prefersReducedMotion) {
    return (
      <div
        className="intro-fade-transition-overlay"
        style={{
          position: 'fixed',
          inset: 0,
          zIndex: 10000,
          background: '#080d15',
          animation: 'intro-simple-crossfade 0.5s ease-in-out forwards',
          pointerEvents: 'none',
        }}
        onAnimationEnd={onComplete}
      />
    );
  }

  const containerStyle: React.CSSProperties = {
    position: 'fixed',
    inset: 0,
    zIndex: 10000,
    background: '#080d15',
    pointerEvents: 'none',
    opacity: stage === 'loading' ? 0 : 1,
    transition: 'opacity 0.2s ease',
    overflow: 'hidden',
  };

  const videoStyle: React.CSSProperties = {
    width: '100%',
    height: '100%',
    objectFit: 'cover',
    objectPosition: 'center',
    transform: stage === 'sliding' || stage === 'done' ? 'translateX(-22%) scale(0.96)' : 'translateX(0%) scale(1)',
    opacity: stage === 'sliding' || stage === 'done' ? 0 : 1,
    transition: 'transform 1.2s cubic-bezier(0.25, 0.8, 0.25, 1), opacity 1.2s cubic-bezier(0.25, 0.8, 0.25, 1)',
  };

  return (
    <div style={containerStyle} aria-hidden="true">
      <video
        ref={videoRef}
        src="/roadintel-intro.mp4"
        muted
        playsInline
        onSeeked={handleSeeked}
        style={videoStyle}
      />
    </div>
  );
}
