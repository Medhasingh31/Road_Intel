import { useEffect, useRef } from 'react';
import './intro.css';

interface RoadIntelIntroProps {
  onComplete: () => void;
  onSkip?: () => void;
}

export default function RoadIntelIntro({ onComplete, onSkip }: RoadIntelIntroProps) {
  console.log("🔥 ROADINTEL INTRO IS RENDERING");
  const videoRef = useRef<HTMLVideoElement>(null);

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
    <div className="roadintel-video-intro" aria-label="RoadIntel introduction">
      <video
        ref={videoRef}
        className="roadintel-intro-video"
        autoPlay
        playsInline
        controls={false}
        onEnded={onComplete}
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
