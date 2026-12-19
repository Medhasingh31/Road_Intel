import { useEffect, useRef } from 'react';
import './intro.css';

interface RoadIntelIntroProps {
  onComplete: () => void;
  onSkip?: () => void;
  isPlaying?: boolean;
  style?: React.CSSProperties;
  className?: string;
  onTimeUpdate?: (e: React.SyntheticEvent<HTMLVideoElement>) => void;
}

export default function RoadIntelIntro({
  onComplete,
  onSkip,
  isPlaying = true,
  style,
  className = '',
  onTimeUpdate
}: RoadIntelIntroProps) {
  console.log("🔥 ROADINTEL INTRO IS RENDERING, isPlaying:", isPlaying);
  const videoRef = useRef<HTMLVideoElement>(null);

  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;

    if (isPlaying) {
      video.play().catch(err => {
        console.warn("Video playback was interrupted or failed to start:", err);
      });
    } else {
      video.pause();
    }
  }, [isPlaying]);

  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;

    return () => {
      // Cleanup to ensure video and audio stop completely
      video.pause();
      video.removeAttribute('src');
      video.load();
    };
  }, []);

  const handleSkip = () => {
    if (onSkip) {
      onSkip();
    } else {
      onComplete();
    }
  };

  return (
    <div
      className={`roadintel-video-intro ${className}`}
      style={style}
      aria-label="RoadIntel introduction"
    >
      <video
        ref={videoRef}
        className="roadintel-intro-video"
        autoPlay={isPlaying}
        preload="auto"
        playsInline
        controls={false}
        onEnded={onComplete}
        onTimeUpdate={onTimeUpdate}
      >
        <source src="/roadintel-intro.mp4" type="video/mp4" />
      </video>
      <div className="roadintel-video-shade" aria-hidden="true" />
      <button className="roadintel-video-skip" type="button" onClick={handleSkip}>
        Skip Intro <span>↗</span>
      </button>
    </div>
  );
}
